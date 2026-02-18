#!/bin/bash
# Run the full 1000-drug pipeline with Llama-4-Maverick via Together AI.
#
# Usage:
#   nohup bash scripts/run_llama4_1000_pipeline.sh > logs/llama4_pipeline_1000_$(date +%Y%m%d_%H%M%S).log 2>&1 &
#
# Or simply:
#   bash scripts/run_llama4_1000_pipeline.sh

set -e

cd "$(dirname "$0")/.."
source venv/bin/activate

echo "Starting Llama-4-Maverick 1000-drug pipeline at $(date)"
echo "Working directory: $(pwd)"
echo "Python: $(which python)"
echo ""

python scripts/run_llama4_pipeline.py \
    --num-drugs 1000 \
    --factscore-model gpt-5-mini \
    --factscore-mode batch

echo ""
echo "Pipeline finished at $(date)"
