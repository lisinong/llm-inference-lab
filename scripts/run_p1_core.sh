#!/usr/bin/env bash
# Sequential P1-core runs, with separate Conda environments.
set -euo pipefail
cd "$(dirname "$0")/.."
export LAB_ENV_ROOT="${LAB_ENV_ROOT:-/hy-tmp/lab-envs}"
export LAB_VLLM_BIN="${LAB_VLLM_BIN:-$LAB_ENV_ROOT/vllm/bin}"
export LAB_SGLANG_BIN="${LAB_SGLANG_BIN:-$LAB_ENV_ROOT/sglang/bin}"
export LAB_HF_BIN="${LAB_HF_BIN:-$LAB_VLLM_BIN}"
PY="${PY:-$LAB_VLLM_BIN/python}"
MODEL="${MODEL:-/hy-tmp/models/qwen3-1.7b/70d244cc86ccca08cf5af4e1e306ecf908b1ad5e}"
WL="${WL:-workloads/qwen3-1.7b}"
REQUESTS="${REQUESTS:-200}"
REPEATS="${REPEATS:-3}"
engines=(hf vllm sglang)
for i in "${!engines[@]}"; do
    engine="${engines[$i]}"
    printf '\n[Framework %d/%d] %s START\n' "$((i+1))" "${#engines[@]}" "$engine"
    if "$PY" scripts/run_experiments.py p1-core \
        --engine "$engine" --model "$MODEL" --workloads "$WL" \
        --requests "$REQUESTS" --repeats "$REPEATS" "$@"; then
        printf '[Framework %d/%d] %s DONE\n' "$((i+1))" "${#engines[@]}" "$engine"
    else
        printf '[Framework %d/%d] %s FAILED; stopping.\n' "$((i+1))" "${#engines[@]}" "$engine" >&2
        exit 1
    fi
done
