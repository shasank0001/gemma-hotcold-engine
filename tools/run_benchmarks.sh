#!/bin/bash
# Run GSM8K-100 + HumanEval-164 comparing stock (ncmoe-24, <=5.9 GB) vs engine (lfu-3000, 5.9 GB).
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
LIMIT_ARGS=()
if [ "${LIMIT:-0}" -gt 0 ]; then
  LIMIT_ARGS=(--limit "$LIMIT")
fi

echo "=== 1/2: Engine (lfu-3000, 5.9 GB VRAM, MTP) ==="
LLAMA_MOE_HOT="$H" LLAMA_MOE_LFU=1 LLAMA_MOE_LFU_WEIGHT=1 LLAMA_MOE_OVERLAP=1 \
  python3 tools/run_benchmarks.py \
  --bin "$B" --model "$G" --name engine-lfu3000 --out-dir "$O" "${LIMIT_ARGS[@]}" \
  -- -ngl 99 -t 6 -lm none $SP -cmoe --moe-cache-mib 3000

echo "=== 2/2: Stock (ncmoe-24, best stock <=5.9 GB VRAM, MTP) ==="
python3 tools/run_benchmarks.py \
  --bin "$S" --model "$G" --name stock-ncmoe24 --out-dir "$O" "${LIMIT_ARGS[@]}" \
  -- -ngl 99 -t 6 -lm none $SP -ncmoe 24

echo "=== BENCHMARKS DONE ==="
