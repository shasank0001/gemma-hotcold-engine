#!/bin/bash
# Run GSM8K-100 + HumanEval-164 at max 8 GB GPU budget (~7.5 GB VRAM) with MTP on every engine.
# Compares engine (lfu-4600) against both stock 8 GB baselines (ncmoe-20 and cache-4600).
set -euo pipefail
cd "$(dirname "$0")/.."

G=models/gemma-4-26B-A4B-it-Q4_0.gguf
M=models/mtp-gemma-4-26B-A4B-it-Q4_0.gguf
S=llama.cpp/build-stock/bin
B=llama.cpp-engine/build-engine/bin
H=$PWD/results/gemma/hot.txt
O=results/gemma/benchmarks
mkdir -p "$O"

SP="--spec-type draft-mtp -md $M --spec-draft-n-max 4 -ngld 99"

echo "=== 1/3: Engine (lfu-4600, ~7.5 GB VRAM, MTP) ==="
LLAMA_MOE_HOT="$H" LLAMA_MOE_LFU=1 LLAMA_MOE_LFU_WEIGHT=1 LLAMA_MOE_OVERLAP=1 \
  python3 tools/run_benchmarks.py \
  --bin "$B" --model "$G" --name engine-lfu4600 --out-dir "$O" \
  -- -ngl 99 -t 6 -lm none $SP -cmoe --moe-cache-mib 4600

echo "=== 2/3: Stock layer-split (ncmoe-20, ~7.0 GB VRAM, MTP) ==="
python3 tools/run_benchmarks.py \
  --bin "$S" --model "$G" --name stock-ncmoe20 --out-dir "$O" \
  -- -ngl 99 -t 6 -lm none $SP -ncmoe 20

echo "=== 3/3: Stock expert-cache (cache-4600, ~7.5 GB VRAM, MTP) ==="
python3 tools/run_benchmarks.py \
  --bin "$S" --model "$G" --name stock-cache4600 --out-dir "$O" \
  -- -ngl 99 -t 6 -lm none $SP -cmoe --moe-cache-mib 4600

echo "=== 8GB BENCHMARKS DONE ==="
