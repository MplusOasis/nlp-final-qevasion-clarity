# -*- coding: utf-8 -*-
"""Export the five curated error cases discussed in the report."""
from __future__ import annotations

import pandas as pd

from common import save_json

# (test index, error type, short comment)
CASES = [
    (260, "明确回答→明确不回答", "回答先给出肯定答复，再拒绝透露细节；模型只抓住“not telling”"),
    (150, "明确回答→模糊回答", "开头反问“是不是多选题”，随后给出强硬立场；模型被开场白带偏"),
    (119, "模糊回答→明确回答", "用“Condi 在负责”转移问题，末尾一个“Yes.”误导模型"),
    (254, "模糊回答→明确不回答", "用玩笑把问题岔开，没有明确拒绝，却因答非所问被判为不回答"),
    (240, "明确不回答→模糊回答", "先说“不评论”，再转去评论伯南克；大段后续发言稀释了拒答信号"),
]

TRANSFER_NOTES = {
    "Ambivalent->Clear Reply": "模糊回答→明确回答",
    "Clear Reply->Ambivalent": "明确回答→模糊回答",
    "Ambivalent->Clear Non-Reply": "模糊回答→明确不回答",
    "Clear Non-Reply->Clear Reply": "明确不回答→明确回答",
    "Clear Reply->Clear Non-Reply": "明确回答→明确不回答",
    "Clear Non-Reply->Ambivalent": "明确不回答→模糊回答",
}


def main():
    te = pd.read_parquet("data/test-00000-of-00001.parquet")
    pr = pd.read_csv("results/predictions/qevasion_test_predictions.csv")
    rows = []
    for idx, etype, note in CASES:
        r, p = te.loc[idx], pr.loc[idx]
        prob = {
            "Clear Reply": float(p["p_Clear_Reply"]),
            "Ambivalent": float(p["p_Ambivalent"]),
            "Clear Non-Reply": float(p["p_Clear_Non-Reply"]),
        }
        rows.append({
            "case_id": f"C{len(rows) + 1}",
            "test_index": idx,
            "question": r["question"].strip(),
            "answer": r["interview_answer"].strip(),
            "answer_words": len(str(r["interview_answer"]).split()),
            "gold": r["clarity_label"],
            "pred": p["pred"],
            "p_pred": round(prob[p["pred"]], 4),
            "p_gold": round(prob[r["clarity_label"]], 4),
            "error_type": etype,
            "note": note,
        })
    df = pd.DataFrame(rows)
    df.to_csv("results/tables/error_cases.csv", index=False, encoding="utf-8-sig")
    print(df[["case_id", "test_index", "gold", "pred", "p_pred", "answer_words"]].to_string(index=False))
    save_json({"cases": rows}, "results/error_cases.json")


if __name__ == "__main__":
    main()
