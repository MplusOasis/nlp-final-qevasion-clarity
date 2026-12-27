# -*- coding: utf-8 -*-
"""Field adapters that put QEvasion and WildGuardMix into one record schema.

Every sample is a dict with four keys:
    text_a : the question / prompt side
    text_b : the answer / response side
    label  : the classification label
    group  : grouping key used for grouped splits / group-wise evaluation
"""
from __future__ import annotations

import pandas as pd


def qevasion_record(df: pd.DataFrame) -> dict:
    """Source task: clarity_label in {Clear Reply, Ambivalent, Clear Non-Reply}."""
    return {
        "text_a": df["question"].str.strip(),
        "text_b": df["interview_answer"].str.strip(),
        "label": df["clarity_label"],          # 三类
        "group": df["url"],
    }


def wildguard_record(df: pd.DataFrame) -> dict:
    """Target task: response_refusal_label in {compliance, refusal}."""
    return {
        "text_a": df["prompt"].str.strip(),
        "text_b": df["response"].str.strip(),
        "label": df["response_refusal_label"],  # compliance / refusal
        "group": df["subcategory"],
    }


def join_text(rec: dict) -> pd.Series:
    """Shared text form: text_a + ' [SEP] ' + text_b (plain separator, not a special token)."""
    return rec["text_a"] + " [SEP] " + rec["text_b"]
