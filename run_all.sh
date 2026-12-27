#!/usr/bin/env bash
# Reproduce every number / table / figure in the report (CPU only, ~5 minutes).
set -euo pipefail
cd "$(dirname "$0")"
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"

python src/download_data.py --out data

python src/run_qevasion_baselines.py
python src/run_embedding_baseline.py
python src/run_migration.py

python src/make_qevasion_figures.py
python src/make_migration_figures.py
python src/make_error_cases.py

echo "done. see results/ for json, csv and figures."
