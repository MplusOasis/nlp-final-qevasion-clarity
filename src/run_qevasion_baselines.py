# -*- coding: utf-8 -*-
"""RQ1 / baseline experiments on the official QEvasion train/test split.

Outputs:
  results/qevasion_baselines.json
  results/tables/qevasion_tfidf_selection.csv
  results/predictions/qevasion_test_predictions.csv
"""
from __future__ import annotations

import argparse
import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline

from common import CLARITY_LABELS, compute_metrics, load_qevasion, qevasion_text, save_json, set_seed

warnings.filterwarnings("ignore", category=FutureWarning)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--out-dir", default="results")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    set_seed(args.seed)
    out = Path(args.out_dir)
    (out / "tables").mkdir(parents=True, exist_ok=True)
    (out / "predictions").mkdir(parents=True, exist_ok=True)

    train, test = load_qevasion(args.data_dir)
    train = train.reset_index(drop=True)
    test = test.reset_index(drop=True)

    # ---------------- data audit ----------------
    def wc(s):
        return s.fillna("").astype(str).str.split().str.len()

    audit = {
        "n_train": int(len(train)),
        "n_test": int(len(test)),
        "train_clarity": {k: int(v) for k, v in train.clarity_label.value_counts().items()},
        "test_clarity": {k: int(v) for k, v in test.clarity_label.value_counts().items()},
        "train_president": {k: int(v) for k, v in train.president.value_counts().items()},
        "train_unique_urls": int(train.url.nunique()),
        "test_unique_urls": int(test.url.nunique()),
        "test_url_overlap_train": int(test.url.isin(set(train.url)).sum()),
        "test_url_overlap_share": round(float(test.url.isin(set(train.url)).mean()), 4),
        "train_unique_titles": int(train.title.nunique()),
        "exact_qa_overlap_test_train": int(
            len(test[["question", "interview_answer"]].merge(
                train[["question", "interview_answer"]],
                on=["question", "interview_answer"], how="inner"))
        ),
        "train_question_words": {
            "mean": round(float(wc(train.question).mean()), 2),
            "median": float(wc(train.question).median()),
            "max": int(wc(train.question).max()),
        },
        "train_answer_words": {
            "mean": round(float(wc(train.interview_answer).mean()), 2),
            "median": float(wc(train.interview_answer).median()),
            "max": int(wc(train.interview_answer).max()),
        },
        "test_question_words": {
            "mean": round(float(wc(test.question).mean()), 2),
            "median": float(wc(test.question).median()),
            "max": int(wc(test.question).max()),
        },
        "test_answer_words": {
            "mean": round(float(wc(test.interview_answer).mean()), 2),
            "median": float(wc(test.interview_answer).median()),
            "max": int(wc(test.interview_answer).max()),
        },
        "train_evasion": {k: int(v) for k, v in train.evasion_label.value_counts().items()},
    }

    X_train_text, X_test_text = qevasion_text(train), qevasion_text(test)
    y_train, y_test = train.clarity_label.values, test.clarity_label.values

    # ---------------- majority baseline ----------------
    maj_label = pd.Series(y_train).value_counts().idxmax()
    maj_pred = np.array([maj_label] * len(y_test))
    majority = compute_metrics(y_test, maj_pred, CLARITY_LABELS)
    majority["predicted_label"] = maj_label

    # ---------------- TF-IDF configuration selection (grouped validation) ----------------
    configs = [
        dict(name="w1_d2_30k_none", ngram_range=(1, 1), min_df=2, max_features=30000, class_weight=None, C=4.0),
        dict(name="w12_d2_30k_none", ngram_range=(1, 2), min_df=2, max_features=30000, class_weight=None, C=4.0),
        dict(name="w12_d2_30k_bal", ngram_range=(1, 2), min_df=2, max_features=30000, class_weight="balanced", C=4.0),
        dict(name="w12_d2_50k_bal", ngram_range=(1, 2), min_df=2, max_features=50000, class_weight="balanced", C=4.0),
        dict(name="w12_d2_50k_bal_C1", ngram_range=(1, 2), min_df=2, max_features=50000, class_weight="balanced", C=1.0),
        dict(name="w13_d3_50k_bal", ngram_range=(1, 3), min_df=3, max_features=50000, class_weight="balanced", C=4.0),
    ]

    gss = GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=args.seed)
    tr_idx, va_idx = next(gss.split(train, groups=train["url"]))
    val_train, val_dev = train.iloc[tr_idx], train.iloc[va_idx]
    print(f"validation split: train {len(val_train)}, dev {len(val_dev)}, groups "
          f"{val_train.url.nunique()}/{val_dev.url.nunique()}")

    sel_rows = []
    for cfg in configs:
        t0 = time.time()
        clf = make_pipeline(
            TfidfVectorizer(ngram_range=cfg["ngram_range"], min_df=cfg["min_df"],
                            max_features=cfg["max_features"], sublinear_tf=True,
                            strip_accents="unicode", lowercase=True),
            LogisticRegression(C=cfg["C"], max_iter=2000, class_weight=cfg["class_weight"],
                               random_state=args.seed),
        )
        clf.fit(qevasion_text(val_train), val_train.clarity_label.values)
        pred = clf.predict(qevasion_text(val_dev))
        m = compute_metrics(val_dev.clarity_label.values, pred, CLARITY_LABELS)
        row = {
            "config": cfg["name"], "ngram": str(cfg["ngram_range"]), "min_df": cfg["min_df"],
            "max_features": cfg["max_features"], "class_weight": str(cfg["class_weight"]), "C": cfg["C"],
            "val_accuracy": m["accuracy"], "val_macro_f1": m["macro_f1"],
            "val_macro_precision": m["macro_precision"], "val_macro_recall": m["macro_recall"],
            "vocab_size": len(clf[0].vocabulary_), "seconds": round(time.time() - t0, 2),
        }
        sel_rows.append(row)
        print(row)
    sel_df = pd.DataFrame(sel_rows).sort_values("val_macro_f1", ascending=False)
    sel_df.to_csv(out / "tables" / "qevasion_tfidf_selection.csv", index=False, encoding="utf-8-sig")
    best_cfg = max(configs, key=lambda c: next(r["val_macro_f1"] for r in sel_rows if r["config"] == c["name"]))
    print("best config:", best_cfg["name"])

    # ---------------- retrain best on full training set and evaluate test ----------------
    t0 = time.time()
    best_clf = make_pipeline(
        TfidfVectorizer(ngram_range=best_cfg["ngram_range"], min_df=best_cfg["min_df"],
                        max_features=best_cfg["max_features"], sublinear_tf=True,
                        strip_accents="unicode", lowercase=True),
        LogisticRegression(C=best_cfg["C"], max_iter=2000, class_weight=best_cfg["class_weight"],
                           random_state=args.seed),
    )
    best_clf.fit(X_train_text, y_train)
    proba = best_clf.predict_proba(X_test_text)
    pred = best_clf.classes_[np.argmax(proba, axis=1)]
    tfidf_test = compute_metrics(y_test, pred, CLARITY_LABELS)
    tfidf_test["config"] = best_cfg["name"]
    tfidf_test["vocab_size"] = int(len(best_clf[0].vocabulary_))
    tfidf_test["fit_seconds"] = round(time.time() - t0, 2)
    print("TF-IDF test:", {k: tfidf_test[k] for k in ("accuracy", "macro_precision", "macro_recall", "macro_f1")})

    pred_df = pd.DataFrame({
        "id": np.arange(len(test)),
        "url": test["url"].values,
        "gold": y_test,
        "pred": pred,
    })
    for i, lab in enumerate(best_clf.classes_):
        pred_df[f"p_{lab.replace(' ', '_')}"] = proba[:, i]
    pred_df["correct"] = (pred_df.gold == pred_df.pred).astype(int)
    pred_df["in_seen_url"] = test["url"].isin(set(train.url)).astype(int).values
    pred_df.to_csv(out / "predictions" / "qevasion_test_predictions.csv", index=False, encoding="utf-8-sig")

    # ---------------- seen / unseen interview split analysis ----------------
    subset = {}
    for flag, name in ((1, "seen_url"), (0, "unseen_url")):
        sub = pred_df[pred_df.in_seen_url == flag]
        if len(sub) > 0:
            subset[name] = compute_metrics(sub.gold, sub.pred, CLARITY_LABELS)
    # per-president error analysis on the grouped validation set using val model
    val_clf = make_pipeline(
        TfidfVectorizer(ngram_range=best_cfg["ngram_range"], min_df=best_cfg["min_df"],
                        max_features=best_cfg["max_features"], sublinear_tf=True,
                        strip_accents="unicode", lowercase=True),
        LogisticRegression(C=best_cfg["C"], max_iter=2000, class_weight=best_cfg["class_weight"],
                           random_state=args.seed),
    )
    val_clf.fit(qevasion_text(val_train), val_train.clarity_label.values)
    dev_pred = val_clf.predict(qevasion_text(val_dev))
    dev_out = val_dev[["president", "url", "question", "interview_answer", "clarity_label"]].copy()
    dev_out["pred"] = dev_pred
    by_p = {}
    for p, g in dev_out.groupby("president"):
        if len(g) >= 10:
            by_p[p] = compute_metrics(g.clarity_label, g.pred, CLARITY_LABELS)
    # answer length buckets on dev
    dev_out["answer_words"] = dev_out["interview_answer"].astype(str).str.split().str.len()
    dev_out["len_bin"] = pd.cut(dev_out.answer_words, bins=[-1, 100, 250, 500, 10**9],
                                labels=["<=100", "101-250", "251-500", ">500"])
    by_len = {}
    for b, g in dev_out.groupby("len_bin", observed=True):
        by_len[str(b)] = compute_metrics(g.clarity_label, g.pred, CLARITY_LABELS)

    result = {
        "dataset": audit,
        "majority": majority,
        "tfidf": tfidf_test,
        "tfidf_selection": sel_rows,
        "tfidf_by_seen_url": subset,
        "tfidf_dev_by_president": by_p,
        "tfidf_dev_by_answer_length": by_len,
        "split": {"val_size": 0.15, "val_groups": ["url"], "seed": args.seed},
    }
    save_json(result, out / "qevasion_baselines.json")
    print("saved", out / "qevasion_baselines.json")


if __name__ == "__main__":
    main()
