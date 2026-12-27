# -*- coding: utf-8 -*-
"""Figures for the final report (QEvasion part)."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle

plt.rcParams["font.family"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
FIG = RES / "figures"
FIG.mkdir(parents=True, exist_ok=True)

CLAR_ORDER = ["Clear Reply", "Ambivalent", "Clear Non-Reply"]
CLAR_ZH = {"Clear Reply": "明确回答", "Ambivalent": "模糊回答", "Clear Non-Reply": "明确不回答"}
CLAR_COLOR = {"Clear Reply": "#2F5D8A", "Ambivalent": "#E0A45C", "Clear Non-Reply": "#8C9AA6"}
EVASION_ZH = {
    "Explicit": "明确回答", "Implicit": "隐含回答", "Dodging": "回避推脱", "General": "泛泛而谈",
    "Deflection": "转移话题", "Partial/half-answer": "部分回答", "Declining to answer": "拒绝回答",
    "Claims ignorance": "声称不知", "Clarification": "反问澄清",
}

TEAL = "#2F5D8A"
ORANGE = "#D9822B"
GRAY = "#9AA5B1"


def fig1_label_distribution():
    tr = pd.read_parquet(ROOT / "data" / "train-00000-of-00001.parquet")
    te = pd.read_parquet(ROOT / "data" / "test-00000-of-00001.parquet")
    tr_c = tr["clarity_label"].value_counts().reindex(CLAR_ORDER)
    te_c = te["clarity_label"].value_counts().reindex(CLAR_ORDER)
    ev = tr["evasion_label"].value_counts()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.3), dpi=200,
                                   gridspec_kw={"width_ratios": [1, 1.35]})
    # (a) clarity: share within split
    x = np.arange(len(CLAR_ORDER))
    w = 0.36
    tr_share = (tr_c / tr_c.sum() * 100).values
    te_share = (te_c / te_c.sum() * 100).values
    b1 = ax1.bar(x - w / 2, tr_share, w, color=TEAL, label=f"训练集（n={len(tr)}）")
    b2 = ax1.bar(x + w / 2, te_share, w, color=ORANGE, label=f"测试集（n={len(te)}）")
    for b, v, n in zip(b1, tr_share, tr_c.values):
        ax1.text(b.get_x() + b.get_width() / 2, v + 1.2, f"{v:.1f}%\n({n})", ha="center", va="bottom", fontsize=8)
    for b, v, n in zip(b2, te_share, te_c.values):
        ax1.text(b.get_x() + b.get_width() / 2, v + 1.2, f"{v:.1f}%\n({n})", ha="center", va="bottom", fontsize=8)
    ax1.set_xticks(x, [CLAR_ZH[c] for c in CLAR_ORDER], fontsize=9.5)
    ax1.set_ylim(0, 100)
    ax1.set_ylabel("占各自划分的比例（%）", fontsize=9.5)
    ax1.set_title("(a) 粗粒度标签 clarity_label", fontsize=10.5, pad=8)
    ax1.legend(fontsize=7.5, frameon=False, loc="upper right", handlelength=1.2, labelspacing=0.3)
    ax1.grid(axis="y", linestyle=":", color="#CBD3DC", linewidth=0.8)
    ax1.set_axisbelow(True)
    for s in ("top", "right"):
        ax1.spines[s].set_visible(False)

    # (b) evasion subclasses (train)
    ev = ev.sort_values(ascending=True)
    labels = [f"{EVASION_ZH.get(i, i)}（{i}）" for i in ev.index]
    colors = [TEAL if i not in ("Declining to answer", "Claims ignorance", "Clarification") else "#7F97B0" for i in ev.index]
    ax2.barh(range(len(ev)), ev.values, color=colors, height=0.68)
    for i, v in enumerate(ev.values):
        ax2.text(v + 14, i, str(v), va="center", fontsize=8)
    ax2.set_yticks(range(len(ev)), labels, fontsize=8.5)
    ax2.set_xlim(0, ev.max() * 1.16)
    ax2.set_xlabel("训练集样本数", fontsize=9.5)
    ax2.set_title("(b) 细粒度标签 evasion_label（训练集，n=3448）", fontsize=10.5, pad=8)
    ax2.grid(axis="x", linestyle=":", color="#CBD3DC", linewidth=0.8)
    ax2.set_axisbelow(True)
    for s in ("top", "right"):
        ax2.spines[s].set_visible(False)
    fig.tight_layout(w_pad=1.6)
    out = FIG / "fig1_label_distribution.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print("saved", out)


def fig2_confusion():
    pred = pd.read_csv(RES / "predictions" / "qevasion_test_predictions.csv")
    labels = CLAR_ORDER
    cm = np.zeros((3, 3), dtype=int)
    for i, g in enumerate(labels):
        for j, p in enumerate(labels):
            cm[i, j] = int(((pred.gold == g) & (pred.pred == p)).sum())
    norm = cm / cm.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(5.6, 4.9), dpi=200)
    im = ax.imshow(norm, cmap="Blues", vmin=0.0, vmax=1.0)
    ax.set_xticks(range(3), [CLAR_ZH[c] for c in labels], fontsize=9.5)
    ax.set_yticks(range(3), [CLAR_ZH[c] for c in labels], fontsize=9.5)
    ax.set_xlabel("预测类别", fontsize=10)
    ax.set_ylabel("真实类别", fontsize=10)
    ax.set_title("TF-IDF + 逻辑回归在 QEvasion 测试集上的混淆矩阵", fontsize=10.5, pad=10)
    for i in range(3):
        for j in range(3):
            cnt = cm[i, j]
            pct = norm[i, j] * 100
            color = "white" if norm[i, j] > 0.5 else "#1F2937"
            ax.text(j, i, f"{cnt}\n({pct:.1f}%)", ha="center", va="center", fontsize=9.5, color=color)
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cb.ax.tick_params(labelsize=8)
    cb.set_label("行归一化比例", fontsize=8.5)
    for s in ax.spines.values():
        s.set_visible(False)
    fig.tight_layout()
    out = FIG / "fig2_confusion_matrix.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print("saved", out)


def fig3_model_comparison():
    base = json.load(open(RES / "qevasion_baselines.json", encoding="utf-8"))
    emb = json.load(open(RES / "qevasion_embedding.json", encoding="utf-8"))
    models = ["多数类基线", "TF-IDF + LR", "MiniLM 句向量 + LR"]
    acc = [base["majority"]["accuracy"], base["tfidf"]["accuracy"], emb["accuracy"]]
    f1 = [base["majority"]["macro_f1"], base["tfidf"]["macro_f1"], emb["macro_f1"]]
    fig, ax = plt.subplots(figsize=(6.6, 3.9), dpi=200)
    x = np.arange(len(models))
    w = 0.34
    b1 = ax.bar(x - w / 2, acc, w, color="#9DB2C7", label="Accuracy")
    b2 = ax.bar(x + w / 2, f1, w, color=TEAL, label="Macro-F1")
    for bars in (b1, b2):
        for b in bars:
            v = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, v + 0.012, f"{v:.3f}", ha="center", va="bottom", fontsize=8.5)
    ax.set_xticks(x, models, fontsize=9.5)
    ax.set_ylim(0, 0.92)
    ax.set_ylabel("得分", fontsize=10)
    ax.set_title("QEvasion 测试集上三种方法的整体表现", fontsize=10.5, pad=10)
    ax.legend(fontsize=8.5, frameon=False, loc="upper right", ncol=2)
    ax.grid(axis="y", linestyle=":", color="#CBD3DC", linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    out = FIG / "fig3_model_comparison.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print("saved", out)


if __name__ == "__main__":
    fig1_label_distribution()
    fig2_confusion()
    fig3_model_comparison()
