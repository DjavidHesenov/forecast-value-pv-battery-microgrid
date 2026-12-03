#!/bin/bash
# Reproduces every result, table and figure of the paper from the raw PVGIS data.
# Usage: ./run_all.sh [python]   (default: python3). Takes about 15-20 minutes on 8 cores.
set -e
PY=${1:-python3}
cd "$(dirname "$0")/src"
echo "[1/5] simulations E1-E5";   $PY experiments.py
echo "[2/5] statistics";          $PY analysis.py > ../results/analysis_log.txt
echo "[3/5] trained forecasters"; $PY ai_forecasters.py > ../results/ai/ai_log.txt
echo "[4/5] figures";             $PY figures.py
echo "[5/5] paper numbers";       $PY paper_assets.py > /dev/null
echo "done"
