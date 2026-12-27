# -*- coding: utf-8 -*-
"""Download the two public datasets used in this project.

QEvasion:
    https://huggingface.co/datasets/ailsntua/QEvasion
    (official release of Thomas et al., Findings of EMNLP 2024)
WildGuardMix subset (public mirror, 5180 examples):
    https://huggingface.co/datasets/vsahil/subsampled_wildguardmix_5180
    (subsampled from allenai/wildguardmix, Han et al., NeurIPS 2024 D&B)

Usage:
    python src/download_data.py --out data
    HF_ENDPOINT=https://hf-mirror.com python src/download_data.py
"""
from __future__ import annotations

import argparse
import os
import shutil
import sys
import urllib.request
from pathlib import Path

FILES = {
    "train-00000-of-00001.parquet": (
        "https://huggingface.co/datasets/ailsntua/QEvasion/resolve/main/data/train-00000-of-00001.parquet"),
    "test-00000-of-00001.parquet": (
        "https://huggingface.co/datasets/ailsntua/QEvasion/resolve/main/data/test-00000-of-00001.parquet"),
    "wildguard_5180.parquet": (
        "https://huggingface.co/datasets/vsahil/subsampled_wildguardmix_5180/resolve/main/data/train-00000-of-00001.parquet"),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    endpoint = os.environ.get("HF_ENDPOINT", "").rstrip("/")
    for name, url in FILES.items():
        if endpoint:
            url = endpoint + url[len("https://huggingface.co"):]
        dst = out / name
        if dst.exists() and dst.stat().st_size > 1000 and not args.force:
            print(f"[skip] {dst} ({dst.stat().st_size} bytes)")
            continue
        print(f"[get ] {url}")
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=300) as r, open(dst, "wb") as f:
            shutil.copyfileobj(r, f)
        print(f"[ok  ] {dst} ({dst.stat().st_size} bytes)")


if __name__ == "__main__":
    sys.exit(main())
