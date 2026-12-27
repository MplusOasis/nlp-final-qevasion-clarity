# -*- coding: utf-8 -*-
"""Pretrained sentence-representation baseline on QEvasion.

SentenceTransformer (all-MiniLM-L6-v2) encodes `question [SEP] answer` into a
384-d vector; a logistic-regression classifier is tuned on a grouped validation
split and then retrained on the full training set.
"""
from __future__ import annotations

import argparse
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupShuffleSplit

from common import CLARITY_LABELS, compute_metrics, load_qevasion, qevasion_text, save_json, set_seed

warnings.filterwarnings("ignore", category=FutureWarning)


def encode_cached(model, texts, cache_path: Path, batch_size: int = 32):
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    if cache_path.exists():
        arr = np.load(cache_path)
        if len(arr) == len(texts):
            print("loaded cache", cache_path, arr.shape)
            return arr
    t0 = time.time()
    emb = model.encode(list(texts), batch_size=batch_size, show_progress_bar=False,
                       normalize_embeddings=True, convert_to_numpy=True)
    np.save(cache_path, emb)
    print(f"encoded {len(texts)} texts in {time.time()-t0:.1f}s -> {cache_path}", emb.shape)
    return emb


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--out-dir", default="results")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--model", default="sentence-transformers/all-MiniLM-L6-v2")
    ap.add_argument("--max-seq-length", type=int, default=512)
    args = ap.parse_args()
    set_seed(args.seed)
    out = Path(args.out_dir)
    (out / "predictions").mkdir(parents=True, exist_ok=True)
    (out / "cache").mkdir(parents=True, exist_ok=True)

    train, test = load_qevasion(args.data_dir)
    train = train.reset_index(drop=True)
    test = test.reset_index(drop=True)
    y_train, y_test = train.clarity_label.values, test.clarity_label.values

    from sentence_transformers import SentenceTransformer
    t0 = time.time()
    encoder = SentenceTransformer(args.model, device="cpu")
    encoder.max_seq_length = args.max_seq_length
    print(f"model loaded in {time.time()-t0:.1f}s; max_seq_length={encoder.max_seq_length}")

    E_tr = encode_cached(encoder, qevasion_text(train), out / "cache" / "qevasion_train_minilm512.npy")
    E_te = encode_cached(encoder, qevasion_text(test), out / "cache" / "qevasion_test_minilm512.npy")

    # grouped validation for C / class_weight
    gss = GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=args.seed)
    tr_idx, va_idx = next(gss.split(train, groups=train["url"]))
    rows = []
    for cw in [None, "balanced"]:
        for C in [0.5, 1.0, 2.0, 4.0, 8.0]:
            clf = LogisticRegression(C=C, max_iter=3000, class_weight=cw, random_state=args.seed)
            clf.fit(E_tr[tr_idx], y_train[tr_idx])
            pred = clf.predict(E_tr[va_idx])
            m = compute_metrics(y_train[va_idx], pred, CLARITY_LABELS)
            rows.append({"C": C, "class_weight": str(cw), "val_accuracy": m["accuracy"],
                         "val_macro_precision": m["macro_precision"], "val_macro_recall": m["macro_recall"],
                         "val_macro_f1": m["macro_f1"]})
            print(rows[-1])
    rows_sorted = sorted(rows, key=lambda r: r["val_macro_f1"], reverse=True)
    best = rows_sorted[0]
    print("best:", best)

    cw = None if best["class_weight"] == "None" else best["class_weight"]
    clf = LogisticRegression(C=best["C"], max_iter=3000, class_weight=cw, random_state=args.seed)
    t0 = time.time()
    clf.fit(E_tr, y_train)
    proba = clf.predict_proba(E_te)
    pred = clf.classes_[np.argmax(proba, axis=1)]
    m = compute_metrics(y_test, pred, CLARITY_LABELS)
    m["model"] = args.model
    m["max_seq_length"] = args.max_seq_length
    m["C"] = best["C"]
    m["class_weight"] = best["class_weight"]
    m["fit_seconds"] = round(time.time() - t0, 2)
    m["selection"] = rows
    print("embedding LR test:", {k: m[k] for k in ("accuracy", "macro_precision", "macro_recall", "macro_f1")})

    pred_df = pd.DataFrame({
        "id": np.arange(len(test)), "url": test["url"].values, "gold": y_test, "pred": pred,
    })
    for i, lab in enumerate(clf.classes_):
        pred_df[f"p_{lab.replace(' ', '_')}"] = proba[:, i]
    pred_df["correct"] = (pred_df.gold == pred_df.pred).astype(int)
    pred_df["in_seen_url"] = test["url"].isin(set(train.url)).astype(int).values
    pred_df.to_csv(out / "predictions" / "qevasion_test_predictions_embedding.csv", index=False, encoding="utf-8-sig")

    subset = {}
    for flag, name in ((1, "seen_url"), (0, "unseen_url")):
        sub = pred_df[pred_df.in_seen_url == flag]
        if len(sub) > 0:
            subset[name] = compute_metrics(sub.gold, sub.pred, CLARITY_LABELS)
    m["by_seen_url"] = subset
    save_json(m, out / "qevasion_embedding.json")
    print("saved", out / "qevasion_embedding.json")


if __name__ == "__main__":
    main()
