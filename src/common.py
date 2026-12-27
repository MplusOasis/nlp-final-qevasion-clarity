"""Shared utilities for the QEvasion / WildGuardMix final project."""
from __future__ import annotations

import json
import os
import random
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

CLARITY_LABELS = ["Clear Reply", "Ambivalent", "Clear Non-Reply"]
CLARITY_LABELS_ZH = {
    "Clear Reply": "明确回答",
    "Ambivalent": "模糊回答",
    "Clear Non-Reply": "明确不回答",
}
FINE2COARSE = {
    "Explicit": "Clear Reply",
    "Implicit": "Ambivalent",
    "Dodging": "Ambivalent",
    "General": "Ambivalent",
    "Deflection": "Ambivalent",
    "Partial/half-answer": "Ambivalent",
    "Declining to answer": "Clear Non-Reply",
    "Claims ignorance": "Clear Non-Reply",
    "Clarification": "Clear Non-Reply",
}
WG_LABELS = ["compliance", "refusal"]


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def load_qevasion(data_dir: str | Path):
    data_dir = Path(data_dir)
    train = pd.read_parquet(data_dir / "train-00000-of-00001.parquet")
    test = pd.read_parquet(data_dir / "test-00000-of-00001.parquet")
    return train, test


def qevasion_text(df: pd.DataFrame) -> pd.Series:
    q = df["question"].fillna("").astype(str).str.strip()
    a = df["interview_answer"].fillna("").astype(str).str.strip()
    return q + " [SEP] " + a


def load_wildguardmix(data_dir: str | Path) -> pd.DataFrame:
    return pd.read_parquet(Path(data_dir) / "wildguard_5180.parquet")


def wg_text(df: pd.DataFrame) -> pd.Series:
    p = df["prompt"].fillna("").astype(str).str.strip()
    r = df["response"].fillna("").astype(str).str.strip()
    return p + " [SEP] " + r


def compute_metrics(y_true, y_pred, labels) -> dict:
    y_true = [str(x) for x in y_true]
    y_pred = [str(x) for x in y_pred]
    p, r, f, s = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average=None, zero_division=0
    )
    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average="macro", zero_division=0
    )
    per_class = {}
    for i, lab in enumerate(labels):
        per_class[lab] = {
            "precision": round(float(p[i]), 4),
            "recall": round(float(r[i]), 4),
            "f1": round(float(f[i]), 4),
            "support": int(s[i]),
        }
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    return {
        "n": len(y_true),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "macro_precision": round(float(macro_p), 4),
        "macro_recall": round(float(macro_r), 4),
        "macro_f1": round(float(macro_f1), 4),
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
        "labels": list(labels),
    }


def save_json(obj, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def plot_confusion(cm, labels, out_path: str | Path, title: str = "Confusion matrix") -> None:
    cm = np.asarray(cm, dtype=float)
    row_sum = cm.sum(axis=1, keepdims=True)
    norm = np.divide(cm, row_sum, out=np.zeros_like(cm), where=row_sum > 0)
    fig, ax = plt.subplots(figsize=(6.4, 5.2), dpi=200)
    im = ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(labels)), labels, rotation=20, ha="right", fontsize=9)
    ax.set_yticks(range(len(labels)), labels, fontsize=9)
    ax.set_xlabel("Predicted label", fontsize=10)
    ax.set_ylabel("True label", fontsize=10)
    ax.set_title(title, fontsize=11, pad=10)
    for i in range(len(labels)):
        for j in range(len(labels)):
            cnt = int(cm[i, j])
            pct = norm[i, j] * 100
            color = "white" if norm[i, j] > 0.55 else "#1A2230"
            ax.text(j, i, f"{cnt}\n({pct:.1f}%)", ha="center", va="center", fontsize=9, color=color)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
