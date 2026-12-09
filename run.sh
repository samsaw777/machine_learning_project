#!/usr/bin/env bash
# Usage: ./run.sh smoke | full          (checkpoint experiments)
#        ./run.sh final_smoke | final   (final-project ablation + encoder variants)
set -euo pipefail
cd "$(dirname "$0")"
MODE="${1:-smoke}"
PY="${PY:-.venv/bin/python}"
mkdir -p "results/$MODE"
"$PY" -m pytest -q | tee "results/$MODE/pytest_log.txt"
case "$MODE" in
  final|final_smoke)
    "$PY" scripts/run_catboost_ablation.py --config "configs/$MODE.yaml" --out "results/$MODE" | tee "results/$MODE/ablation_log.txt"
    "$PY" scripts/run_encoder_variants.py --config "configs/$MODE.yaml" --out "results/$MODE" | tee "results/$MODE/encoder_variants_log.txt"
    "$PY" scripts/run_catboost_ablation.py --config "configs/$MODE.yaml" --out "results/$MODE" --datasets amazon | tee "results/$MODE/ablation_amazon_log.txt"
    "$PY" scripts/run_encoder_variants.py --config "configs/$MODE.yaml" --out "results/$MODE" --datasets amazon | tee "results/$MODE/encoder_variants_amazon_log.txt"
    "$PY" scripts/summarize_final.py --results "results/$MODE"
    ;;
  *)
    "$PY" scripts/run_adult.py --config "configs/$MODE.yaml" --out "results/$MODE" | tee "results/$MODE/adult_log.txt"
    "$PY" scripts/run_synthetic.py --config "configs/$MODE.yaml" --out "results/$MODE" | tee "results/$MODE/synthetic_log.txt"
    "$PY" scripts/make_plots.py --results "results/$MODE"
    ;;
esac
