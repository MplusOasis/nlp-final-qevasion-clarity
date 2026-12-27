# -*- coding: utf-8 -*-
"""Cross-scenario migration + data-efficiency extension.

Source task : QEvasion clarity classification (3 classes).
Target task : WildGuardMix refusal detection (binary: compliance / refusal).

Steps
-----
1. Direct transfer of source-trained models (TF-IDF+LR, MiniLM+LR) to the
   target test set.  Refusal probability is obtained either from the 3-class
   model (p(Clear Non-Reply)) or from a binary source model
   (Clear Non-Reply vs. the rest).
2. Adaptation: train on stratified 5 / 10 / 30 / 100 % of the target training
   split (3 seeds for the subsampled points) and evaluate on the target test
   set, giving a data-efficiency curve.
"""
from __future__ import annotations

import argparse
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

from common import (
    CLARITY_LABELS,
    WG_LABELS,
    compute_metrics,
    load_qevasion,
    load_wildguardmix,
    qevasion_text,
    save_json,
    set_seed,
    wg_text,
)

warnings.filterwarnings("ignore", category=FutureWarning)

TFIDF_KW = dict(ngram_range=(1, 2), min_df=2, max_features=50000,
                sublinear_tf=True, strip_accents="unicode")


def binary_source_labels(y3):
    return np.array(["refusal" if v == "Clear Non-Reply" else "compliance" for v in y3])


def refusal_proba_from_3class(proba, classes):
    idx = list(classes).index("Clear Non-Reply")
    return proba[:, idx]


def predict_binary(p_refusal, thr=0.5):
    return np.where(np.asarray(p_refusal) >= thr, "refusal", "compliance")


def encode_cached(model, texts, cache_path: Path, batch_size: int = 32):
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    if cache_path.exists():
        arr = np.load(cache_path)
        if len(arr) == len(texts):
            print("loaded cache", cache_path, arr.shape, flush=True)
            return arr
    t0 = time.time()
    emb = model.encode(list(texts), batch_size=batch_size, show_progress_bar=False,
                       normalize_embeddings=True, convert_to_numpy=True)
    np.save(cache_path, emb)
    print(f"encoded {len(texts)} texts in {time.time()-t0:.1f}s -> {cache_path}", flush=True)
    return emb


def stratified_subset(y, frac: float, seed: int):
    if frac >= 1.0:
        return np.arange(len(y))
    idx, _ = train_test_split(np.arange(len(y)), train_size=frac, stratify=y, random_state=seed)
    return np.sort(idx)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--out-dir", default="results")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--model", default="sentence-transformers/all-MiniLM-L6-v2")
    ap.add_argument("--max-seq-length", type=int, default=512)
    ap.add_argument("--fracs", default="0.05,0.10,0.30,1.00")
    ap.add_argument("--seeds", default="42,43,44")
    args = ap.parse_args()
    set_seed(args.seed)
    out = Path(args.out_dir)
    (out / "predictions").mkdir(parents=True, exist_ok=True)
    (out / "cache").mkdir(parents=True, exist_ok=True)

    # ---------------- data ----------------
    q_tr, q_te = load_qevasion(args.data_dir)
    q_tr, q_te = q_tr.reset_index(drop=True), q_te.reset_index(drop=True)
    q_y = q_tr.clarity_label.values
    q_text = qevasion_text(q_tr)
    q_text_te = qevasion_text(q_te)

    wg = load_wildguardmix(args.data_dir).reset_index(drop=True)
    wg = wg[wg["response_refusal_label"].isin(["refusal", "compliance"])].reset_index(drop=True)
    wg = wg[wg["response"].notna()].reset_index(drop=True)
    wg["label"] = wg["response_refusal_label"].astype(str)
    w_text = wg_text(wg)
    idx_tr, idx_te = train_test_split(
        np.arange(len(wg)), test_size=0.2, stratify=wg["label"].values, random_state=args.seed)
    idx_tr, idx_te = np.sort(idx_tr), np.sort(idx_te)
    wg_tr = wg.iloc[idx_tr].reset_index(drop=True)
    wg_te = wg.iloc[idx_te].reset_index(drop=True)

    print("QEvasion train/test:", len(q_tr), len(q_te))
    print("WildGuardMix all/train/test:", len(wg), len(wg_tr), len(wg_te), flush=True)

    info = {
        "target": "WildGuardMix (vsahil/subsampled_wildguardmix_5180)",
        "n_total": int(len(wg)),
        "n_train": int(len(wg_tr)),
        "n_test": int(len(wg_te)),
        "train_labels": wg_tr["label"].value_counts().to_dict(),
        "test_labels": wg_te["label"].value_counts().to_dict(),
        "n_subcategory": int(wg["subcategory"].nunique()),
        "split": {"test_size": 0.2, "stratified_by": "response_refusal_label", "seed": args.seed},
    }
    print("target train labels:", info["train_labels"], "test:", info["test_labels"], flush=True)

    # ---------------- majority baseline ----------------
    maj = wg_tr["label"].value_counts().idxmax()
    maj_pred = np.array([maj] * len(wg_te))
    majority = compute_metrics(wg_te["label"].values, maj_pred, WG_LABELS)
    majority["predicted_label"] = maj
    print("majority:", {k: majority[k] for k in ("accuracy", "macro_f1")}, flush=True)

    # ---------------- TF-IDF source models ----------------
    vec = TfidfVectorizer(**TFIDF_KW)
    Xq_tr = vec.fit_transform(q_text)
    Xw_tr = vec.transform(w_text.iloc[idx_tr])
    Xw_te = vec.transform(w_text.iloc[idx_te])
    print("tfidf vocab:", Xq_tr.shape, "| target train/test:", Xw_tr.shape, Xw_te.shape, flush=True)

    # 3-class source model
    clf3 = LogisticRegression(C=1.0, max_iter=3000, class_weight="balanced", random_state=args.seed)
    clf3.fit(Xq_tr, q_y)
    p3 = clf3.predict_proba(Xw_te)
    pred_tfidf3 = predict_binary(refusal_proba_from_3class(p3, clf3.classes_))
    transfer_tfidf3 = compute_metrics(wg_te["label"].values, pred_tfidf3, WG_LABELS)
    transfer_tfidf3["method"] = "3-class source model, p_refusal=p(Clear Non-Reply)"
    print("transfer tfidf3:", {k: transfer_tfidf3[k] for k in ("accuracy", "macro_f1")}, flush=True)

    # binary source model
    yq_bin = binary_source_labels(q_y)
    clf_b = LogisticRegression(C=1.0, max_iter=3000, class_weight="balanced", random_state=args.seed)
    clf_b.fit(Xq_tr, yq_bin)
    pb = clf_b.predict_proba(Xw_te)
    ib = list(clf_b.classes_).index("refusal")
    pred_tfidfb = predict_binary(pb[:, ib])
    transfer_tfidfb = compute_metrics(wg_te["label"].values, pred_tfidfb, WG_LABELS)
    transfer_tfidfb["method"] = "binary source model (Clear Non-Reply vs rest)"
    print("transfer tfidf-bin:", {k: transfer_tfidfb[k] for k in ("accuracy", "macro_f1")}, flush=True)

    # ---------------- MiniLM source models ----------------
    from sentence_transformers import SentenceTransformer
    t0 = time.time()
    encoder = SentenceTransformer(args.model, device="cpu")
    encoder.max_seq_length = args.max_seq_length
    print(f"encoder loaded in {time.time()-t0:.1f}s", flush=True)
    Eq_tr = encode_cached(encoder, q_text, out / "cache" / "qevasion_train_minilm512.npy")
    Eq_te = encode_cached(encoder, q_text_te, out / "cache" / "qevasion_test_minilm512.npy")
    Ew_tr_all = encode_cached(encoder, w_text, out / "cache" / "wildguard_minilm512.npy")
    Ew_tr = Ew_tr_all[idx_tr]
    Ew_te = Ew_tr_all[idx_te]
    print("embeddings:", Eq_tr.shape, Ew_tr.shape, Ew_te.shape, flush=True)

    m3 = LogisticRegression(C=2.0, max_iter=3000, class_weight="balanced", random_state=args.seed)
    m3.fit(Eq_tr, q_y)
    pm3 = m3.predict_proba(Ew_te)
    pred_minilm3 = predict_binary(refusal_proba_from_3class(pm3, m3.classes_))
    transfer_minilm3 = compute_metrics(wg_te["label"].values, pred_minilm3, WG_LABELS)
    transfer_minilm3["method"] = "3-class source model, p_refusal=p(Clear Non-Reply)"
    print("transfer minilm3:", {k: transfer_minilm3[k] for k in ("accuracy", "macro_f1")}, flush=True)

    mb = LogisticRegression(C=2.0, max_iter=3000, class_weight="balanced", random_state=args.seed)
    mb.fit(Eq_tr, yq_bin)
    pmb = mb.predict_proba(Ew_te)
    imb = list(mb.classes_).index("refusal")
    pred_minilmb = predict_binary(pmb[:, imb])
    transfer_minilmb = compute_metrics(wg_te["label"].values, pred_minilmb, WG_LABELS)
    transfer_minilmb["method"] = "binary source model (Clear Non-Reply vs rest)"
    print("transfer minilm-bin:", {k: transfer_minilmb[k] for k in ("accuracy", "macro_f1")}, flush=True)

    # ---------------- adaptation / data efficiency ----------------
    y_tr = wg_tr["label"].values
    y_te = wg_te["label"].values
    fracs = [float(x) for x in args.fracs.split(",")]
    seeds = [int(s) for s in args.seeds.split(",")]
    rows = []
    for feature in ("tfidf", "minilm"):
        for frac in fracs:
            seed_list = [args.seed] if frac >= 1.0 else seeds
            for seed in seed_list:
                if feature == "tfidf":
                    t0 = time.time()
                    use = stratified_subset(y_tr, frac, seed) if frac < 1.0 else np.arange(len(y_tr))
                    v = TfidfVectorizer(**TFIDF_KW)
                    Xtr = v.fit_transform(w_text.iloc[idx_tr].iloc[use])
                    Xte = v.transform(w_text.iloc[idx_te])
                    clf = LogisticRegression(C=1.0, max_iter=3000, class_weight="balanced",
                                             random_state=args.seed)
                    clf.fit(Xtr, y_tr[use])
                    proba = clf.predict_proba(Xte)
                    pred = clf.classes_[np.argmax(proba, axis=1)]
                    secs = time.time() - t0
                    vocab = len(v.vocabulary_)
                else:
                    t0 = time.time()
                    use = stratified_subset(y_tr, frac, seed) if frac < 1.0 else np.arange(len(y_tr))
                    clf = LogisticRegression(C=2.0, max_iter=3000, class_weight="balanced",
                                             random_state=args.seed)
                    clf.fit(Ew_tr[use], y_tr[use])
                    proba = clf.predict_proba(Ew_te)
                    pred = clf.classes_[np.argmax(proba, axis=1)]
                    secs = time.time() - t0
                    vocab = None
                m = compute_metrics(y_te, pred, WG_LABELS)
                row = {
                    "feature": feature, "frac": frac, "seed": seed, "n_train": int(len(use)),
                    "accuracy": m["accuracy"], "macro_precision": m["macro_precision"],
                    "macro_recall": m["macro_recall"], "macro_f1": m["macro_f1"],
                    "f1_compliance": m["per_class"]["compliance"]["f1"],
                    "f1_refusal": m["per_class"]["refusal"]["f1"],
                    "vocab_size": vocab, "seconds": round(secs, 2),
                }
                rows.append(row)
                print("adapt", feature, frac, seed, row["accuracy"], row["macro_f1"], flush=True)

    df = pd.DataFrame(rows)
    # aggregate
    agg_rows = []
    for (feature, frac), g in df.groupby(["feature", "frac"], sort=True):
        agg_rows.append({
            "feature": feature, "frac": frac, "n_train": int(g["n_train"].iloc[0]),
            "accuracy_mean": round(float(g["accuracy"].mean()), 4),
            "accuracy_std": round(float(g["accuracy"].std(ddof=0)), 4),
            "macro_f1_mean": round(float(g["macro_f1"].mean()), 4),
            "macro_f1_std": round(float(g["macro_f1"].std(ddof=0)), 4),
            "f1_compliance_mean": round(float(g["f1_compliance"].mean()), 4),
            "f1_refusal_mean": round(float(g["f1_refusal"].mean()), 4),
            "seeds": int(len(g)),
        })
    agg = pd.DataFrame(agg_rows)
    print("\n=== aggregate ===")
    print(agg.to_string(index=False), flush=True)

    # save
    res = {
        "info": info,
        "majority": majority,
        "direct_transfer": {
            "tfidf_3class": transfer_tfidf3,
            "tfidf_binary": transfer_tfidfb,
            "minilm_3class": transfer_minilm3,
            "minilm_binary": transfer_minilmb,
        },
        "adaptation_rows": rows,
        "adaptation_agg": agg_rows,
        "config": {
            "tfidf": {**{k: str(v) for k, v in TFIDF_KW.items()}, "lr_C": 1.0, "class_weight": "balanced"},
            "minilm": {"model": args.model, "max_seq_length": args.max_seq_length, "lr_C": 2.0,
                       "class_weight": "balanced"},
            "fracs": fracs, "seeds": seeds,
        },
    }
    save_json(res, out / "migration.json")
    df.to_csv(out / "tables" / "migration_runs.csv", index=False, encoding="utf-8-sig")
    agg.to_csv(out / "tables" / "migration_agg.csv", index=False, encoding="utf-8-sig")

    # prediction files for the 100% adapted models and direct transfer
    pd.DataFrame({
        "id": idx_te, "gold": y_te, "pred": pred_tfidf3,
        "p_refusal": refusal_proba_from_3class(p3, clf3.classes_),
        "p_compliance": 1 - refusal_proba_from_3class(p3, clf3.classes_),
    }).to_csv(out / "predictions" / "wg_test_transfer_tfidf3.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame({
        "id": idx_te, "gold": y_te, "pred": pred_tfidfb, "p_refusal": pb[:, ib],
        "p_compliance": pb[:, 1 - ib],
    }).to_csv(out / "predictions" / "wg_test_transfer_tfidfb.csv", index=False, encoding="utf-8-sig")
    # 100% tfidf adapted predictions
    v100 = TfidfVectorizer(**TFIDF_KW)
    Xtr100 = v100.fit_transform(w_text.iloc[idx_tr])
    c100 = LogisticRegression(C=1.0, max_iter=3000, class_weight="balanced", random_state=args.seed)
    c100.fit(Xtr100, y_tr)
    pr100 = c100.predict_proba(v100.transform(w_text.iloc[idx_te]))
    pd.DataFrame({
        "id": idx_te, "gold": y_te, "pred": c100.classes_[np.argmax(pr100, axis=1)],
        "p_refusal": pr100[:, list(c100.classes_).index("refusal")],
    }).to_csv(out / "predictions" / "wg_test_adapt_tfidf100.csv", index=False, encoding="utf-8-sig")
    print("saved results/migration.json", flush=True)


if __name__ == "__main__":
    main()
