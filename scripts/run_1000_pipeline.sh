#!/bin/bash
# Run the full 1000-drug pipeline via nohup.
#
# Usage:
#   nohup bash scripts/run_1000_pipeline.sh > logs/pipeline_1000_$(date +%Y%m%d_%H%M%S).log 2>&1 &
#
# Or simply:
#   bash scripts/run_1000_pipeline.sh

set -e

cd "$(dirname "$0")/.."
source venv/bin/activate

echo "Starting 1000-drug pipeline at $(date)"
echo "Working directory: $(pwd)"
echo "Python: $(which python)"
echo ""

python scripts/run_full_pipeline.py \
    --num-drugs 1000 \
    --factscore-model gpt-5-mini \
    --factscore-mode batch

echo ""
echo "Pipeline finished at $(date)"
