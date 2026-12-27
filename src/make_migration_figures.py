# -*- coding: utf-8 -*-
"""Figures for the migration / data-efficiency section."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.family"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
FIG = RES / "figures"
FIG.mkdir(parents=True, exist_ok=True)

BLUE = "#2F5D8A"
ORANGE = "#D9822B"
GRAY = "#9AA5B1"
TEAL = "#4F8A8B"


def fig4_data_efficiency():
    d = json.load(open(RES / "migration.json", encoding="utf-8"))
    agg = d["adaptation_agg"]
    fracs = [0.05, 0.10, 0.30, 1.00]
    labels = ["5%\n(207)", "10%\n(414)", "30%\n(1242)", "100%\n(4143)"]
    x = np.arange(len(fracs))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.2), dpi=200)
    for feature, color, marker, name in (("tfidf", BLUE, "o", "TF-IDF + LR"),
                                          ("minilm", ORANGE, "s", "MiniLM 句向量 + LR")):
        rows = {r["frac"]: r for r in agg if r["feature"] == feature}
        f1 = [rows[f]["macro_f1_mean"] for f in fracs]
        f1e = [rows[f]["macro_f1_std"] for f in fracs]
        cc = [rows[f]["f1_compliance_mean"] for f in fracs]
        ax1.errorbar(x, f1, yerr=f1e, color=color, marker=marker, markersize=6, linewidth=1.8,
                     capsize=3, label=name)
        ax2.errorbar(x, cc, yerr=None, color=color, marker=marker, markersize=6, linewidth=1.8,
                     capsize=3, label=name)
        for xi, v in zip(x, f1):
            ax1.annotate(f"{v:.3f}", (xi, v), textcoords="offset points", xytext=(0, 7),
                         ha="center", fontsize=8, color=color)
        for xi, v in zip(x, cc):
            ax2.annotate(f"{v:.3f}", (xi, v), textcoords="offset points", xytext=(0, 7),
                         ha="center", fontsize=8, color=color)

    for ax, title, ylim in ((ax1, "(a) Macro-F1 随标注量的变化", (0.78, 0.93)),
                            (ax2, "(b) 少数类 compliance 的 F1", (0.70, 0.88))):
        ax.set_xticks(x, labels, fontsize=8.8)
        ax.set_xlabel("目标域标注比例（样本数）", fontsize=9.5)
        ax.set_ylim(*ylim)
        ax.set_title(title, fontsize=10.5, pad=8)
        ax.grid(axis="y", linestyle=":", color="#CBD3DC", linewidth=0.8)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.legend(fontsize=8, frameon=False, loc="lower right")
    ax1.set_ylabel("Macro-F1", fontsize=9.5)
    ax2.set_ylabel("compliance 类 F1", fontsize=9.5)
    fig.tight_layout(w_pad=1.4)
    out = FIG / "fig4_data_efficiency.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print("saved", out)


def fig5_transfer():
    d = json.load(open(RES / "migration.json", encoding="utf-8"))
    tr = d["direct_transfer"]
    items = [
        ("TF-IDF · 三类源模型", tr["tfidf_3class"]["macro_f1"]),
        ("TF-IDF · 二类源模型", tr["tfidf_binary"]["macro_f1"]),
        ("MiniLM · 三类源模型", tr["minilm_3class"]["macro_f1"]),
        ("MiniLM · 二类源模型", tr["minilm_binary"]["macro_f1"]),
    ]
    maj = d["majority"]["macro_f1"]
    fig, ax = plt.subplots(figsize=(6.8, 3.6), dpi=200)
    y = np.arange(len(items))[::-1]
    vals = [v for _, v in items]
    colors = [BLUE, "#7FA1C0", ORANGE, "#E8B27A"]
    ax.barh(y, vals, color=colors, height=0.56)
    for yi, v in zip(y, vals):
        ax.text(v + 0.008, yi, f"{v:.3f}", va="center", fontsize=8.5)
    ax.axvline(maj, color=GRAY, linestyle="--", linewidth=1.2)
    ax.text(maj + 0.008, y.max() + 0.42, f"多数类基线 {maj:.3f}", color="#5B6775", fontsize=8.2)
    ax.set_yticks(y, [n for n, _ in items], fontsize=9)
    ax.set_xlim(0, 0.55)
    ax.set_xlabel("Macro-F1（目标域测试集，0% 目标标注）", fontsize=9.5)
    ax.set_title("直接迁移到 WildGuardMix 的结果", fontsize=10.5, pad=10)
    ax.grid(axis="x", linestyle=":", color="#CBD3DC", linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    out = FIG / "fig5_transfer.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print("saved", out)


if __name__ == "__main__":
    fig4_data_efficiency()
    fig5_transfer()
