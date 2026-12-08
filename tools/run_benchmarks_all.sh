#!/bin/bash
# Run 4.0 GB tier (2 alternating rounds) + Round 2 (reversed order) for 5.9 GB and 7.5 GB tiers.
# Combined with the existing Round 1 runs for 5.9 GB and 7.5 GB, every tier has 2 balanced
# alternating rounds (Round 1: engine -> stock; Round 2: stock -> engine).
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

run_engine() {
  local name=$1 mb=$2
  LLAMA_MOE_HOT="$H" LLAMA_MOE_LFU=1 LLAMA_MOE_LFU_WEIGHT=1 LLAMA_MOE_OVERLAP=1 \
    python3 tools/run_benchmarks.py \
    --bin "$B" --model "$G" --name "$name" --out-dir "$O" \
    -- -ngl 99 -t 6 -lm none $SP -cmoe --moe-cache-mib "$mb"
}

run_stock() {
  local name=$1; shift
  python3 tools/run_benchmarks.py \
    --bin "$S" --model "$G" --name "$name" --out-dir "$O" \
    -- -ngl 99 -t 6 -lm none $SP "$@"
}

echo "=== [1/9] 4.0 GB Round 1: Engine (lfu-1100, ~4.0 GB) ==="
run_engine engine-lfu1100-r1 1100

echo "=== [2/9] 4.0 GB Round 1: Stock (ncmoe-28, ~3.7 GB, best stock <=4.0 GB) ==="
run_stock stock-ncmoe28-r1 -ncmoe 28

echo "=== [3/9] 4.0 GB Round 2: Stock (ncmoe-28, ~3.7 GB) ==="
run_stock stock-ncmoe28-r2 -ncmoe 28

echo "=== [4/9] 4.0 GB Round 2: Engine (lfu-1100, ~4.0 GB) ==="
run_engine engine-lfu1100-r2 1100

echo "=== [5/9] 5.9 GB Round 2: Stock (ncmoe-24, ~5.35 GB) ==="
run_stock stock-ncmoe24-r2 -ncmoe 24

echo "=== [6/9] 5.9 GB Round 2: Engine (lfu-3000, ~5.9 GB) ==="
run_engine engine-lfu3000-r2 3000

echo "=== [7/9] 7.5 GB Round 2: Stock cache (cache-4600, ~7.5 GB) ==="
run_stock stock-cache4600-r2 -cmoe --moe-cache-mib 4600

echo "=== [8/9] 7.5 GB Round 2: Stock layer-split (ncmoe-20, ~7.0 GB) ==="
run_stock stock-ncmoe20-r2 -ncmoe 20

echo "=== [9/9] 7.5 GB Round 2: Engine (lfu-4600, ~7.5 GB) ==="
run_engine engine-lfu4600-r2 4600

echo "=== ALL BENCHMARK ROUNDS DONE ==="
