#!/usr/bin/env bash
# 通用实验套件执行脚本：支持项目一（hf/vllm/sglang 顺序对比）与项目二（vllm 调优）。
#
# 用法示例：
#   bash scripts/run_suite.sh p1-core
#   ENGINES="vllm sglang" bash scripts/run_suite.sh p1-core
#   bash scripts/run_suite.sh p1-length
#   bash scripts/run_suite.sh p1-mixed
#   bash scripts/run_suite.sh p1-rate --rps 1 2 4
#   bash scripts/run_suite.sh p1-cache
#   bash scripts/run_suite.sh p2-scheduler --continue-on-failure
#   bash scripts/run_suite.sh p1-core --dry-run
set -euo pipefail
cd "$(dirname "$0")/.."

if [[ $# -lt 1 || "$1" == "-h" || "$1" == "--help" ]]; then
    cat <<'EOF'
Usage: bash scripts/run_suite.sh <suite> [extra run_experiments.py args...]

Supported suites:
  Project 1 : p1-core, p1-length, p1-mixed, p1-rate (needs --rps), p1-4b, p1-cache
  Project 2 : p2-saturation, p2-rate (needs --rps), p2-kv, p2-prefix,
              p2-scheduler, p2-execution, p2-profile, p2-quant, p2-validate (needs --tuned)
  Utility   : smoke, quality

Optional environment overrides:
  ENGINES      Space-separated engine list (auto-selected by suite if unset)
  MODEL        Model snapshot directory (auto-resolved from asset.json if unset)
  WL           Workload directory (default: workloads/qwen3-1.7b, or qwen3-4b for p1-4b)
  REQUESTS     Requests per run (default: 200; 4 for smoke; 100 for p2-saturation)
  REPEATS      Repeats per case (default: 3; 1 for smoke/quality/p2-profile/p2-saturation)
  RUN_TIMEOUT  Per-run timeout in seconds (default: 3600 for p1-length, 1800 otherwise)
  PY           Python interpreter to invoke run_experiments.py
  LAB_ENV_ROOT Root directory containing vllm/bin and sglang/bin (auto-detects /hy-tmp/lab-envs)
  LOG_DIR      Directory for saved logs (default: logs)
  SAVE_LOG     1 to tee output to LOG_DIR/<suite>-<timestamp>.log (default: 1; disabled on --dry-run)
EOF
    exit 0
fi

SUITE="$1"
shift

# 自动探测环境路径：
# 优先级：1) 显式设置的 LAB_VLLM_BIN / LAB_ENV_ROOT
#         2) 有名 conda 环境 lab-vllm（CONDA_PREFIX / conda base / /usr/local/miniconda3）
#         3) 旧路径模式 /hy-tmp/lab-envs
#         4) 当前 PATH 中的 python
if [[ -n "${LAB_ENV_ROOT:-}" ]]; then
    export LAB_VLLM_BIN="${LAB_VLLM_BIN:-$LAB_ENV_ROOT/vllm/bin}"
    export LAB_SGLANG_BIN="${LAB_SGLANG_BIN:-$LAB_ENV_ROOT/sglang/bin}"
    export LAB_HF_BIN="${LAB_HF_BIN:-$LAB_VLLM_BIN}"
fi

if [[ -z "${PY:-}" ]]; then
    if [[ -n "${LAB_VLLM_BIN:-}" && -x "$LAB_VLLM_BIN/python" ]]; then
        PY="$LAB_VLLM_BIN/python"
    elif [[ -n "${CONDA_PREFIX:-}" && "$(basename "$CONDA_PREFIX")" == "lab-vllm" && -x "$CONDA_PREFIX/bin/python" ]]; then
        PY="$CONDA_PREFIX/bin/python"
    elif [[ -x "/usr/local/miniconda3/envs/lab-vllm/bin/python" ]]; then
        PY="/usr/local/miniconda3/envs/lab-vllm/bin/python"
    elif [[ -x "/hy-tmp/lab-envs/vllm/bin/python" ]]; then
        export LAB_ENV_ROOT="/hy-tmp/lab-envs"
        export LAB_VLLM_BIN="$LAB_ENV_ROOT/vllm/bin"
        export LAB_SGLANG_BIN="$LAB_ENV_ROOT/sglang/bin"
        export LAB_HF_BIN="$LAB_VLLM_BIN"
        PY="$LAB_VLLM_BIN/python"
    else
        PY="python"
    fi
fi

resolve_model() {
    local name="$1"
    local fallback="$2"
    local dir
    for dir in "models/$name" "/hy-tmp/models/$name"; do
        if [[ -f "$dir/asset.json" ]]; then
            "$PY" -c 'from pathlib import Path; import json, sys
p = Path(sys.argv[1])
print((p / json.loads((p / "asset.json").read_text())["directory"]).resolve())' "$dir"
            return 0
        fi
    done
    printf '%s\n' "$fallback"
}

if [[ "$SUITE" == "p1-4b" ]]; then
    MODEL="${MODEL:-$(resolve_model qwen3-4b /hy-tmp/models/qwen3-4b)}"
    WL="${WL:-workloads/qwen3-4b}"
elif [[ "$SUITE" == "smoke" ]]; then
    MODEL="${MODEL:-$(resolve_model qwen3-0.6b /hy-tmp/models/qwen3-0.6b)}"
    WL="${WL:-workloads/qwen3-0.6b}"
else
    MODEL="${MODEL:-$(resolve_model qwen3-1.7b /hy-tmp/models/qwen3-1.7b/70d244cc86ccca08cf5af4e1e306ecf908b1ad5e)}"
    WL="${WL:-workloads/qwen3-1.7b}"
fi

# 按套件设置默认引擎列表
if [[ -z "${ENGINES:-}" ]]; then
    case "$SUITE" in
        p2-*)     ENGINES="vllm" ;;
        p1-cache) ENGINES="vllm sglang" ;;
        *)        ENGINES="hf vllm sglang" ;;
    esac
fi

# 按套件设置默认请求数、重复次数与超时
case "$SUITE" in
    smoke)
        REQUESTS="${REQUESTS:-4}"
        REPEATS="${REPEATS:-1}"
        ;;
    quality|p2-profile)
        REQUESTS="${REQUESTS:-200}"
        REPEATS="${REPEATS:-1}"
        ;;
    p2-saturation)
        REQUESTS="${REQUESTS:-100}"
        REPEATS="${REPEATS:-1}"
        ;;
    *)
        REQUESTS="${REQUESTS:-200}"
        REPEATS="${REPEATS:-3}"
        ;;
esac

if [[ -z "${RUN_TIMEOUT:-}" ]]; then
    if [[ "$SUITE" == "p1-length" ]]; then
        # p1-length 包含 i128-o512，HF 串行 200 请求需 ~2900s，默认放宽至 3600s
        RUN_TIMEOUT=3600
    else
        RUN_TIMEOUT=1800
    fi
fi

# 判断是否为 --dry-run（dry-run 不落盘日志）
IS_DRY_RUN=0
for arg in "$@"; do
    if [[ "$arg" == "--dry-run" ]]; then
        IS_DRY_RUN=1
        break
    fi
done

SAVE_LOG="${SAVE_LOG:-1}"
LOG_DIR="${LOG_DIR:-logs}"

read -r -a engines <<< "$ENGINES"

run_all() {
    printf '[Suite] %s | engines=(%s) | requests=%s | repeats=%s | timeout=%ss\n' \
        "$SUITE" "${engines[*]}" "$REQUESTS" "$REPEATS" "$RUN_TIMEOUT"
    printf '[Suite] model=%s | workloads=%s\n' "$MODEL" "$WL"
    for i in "${!engines[@]}"; do
        engine="${engines[$i]}"
        printf '\n[Framework %d/%d] %s START (%s)\n' "$((i+1))" "${#engines[@]}" "$engine" "$SUITE"
        if "$PY" scripts/run_experiments.py "$SUITE" \
            --engine "$engine" --model "$MODEL" --workloads "$WL" \
            --requests "$REQUESTS" --repeats "$REPEATS" \
            --run-timeout "$RUN_TIMEOUT" "$@"; then
            printf '[Framework %d/%d] %s DONE (%s)\n' "$((i+1))" "${#engines[@]}" "$engine" "$SUITE"
        else
            printf '[Framework %d/%d] %s FAILED (%s); stopping.\n' "$((i+1))" "${#engines[@]}" "$engine" "$SUITE" >&2
            return 1
        fi
    done
}

if [[ "$SAVE_LOG" == "1" && "$IS_DRY_RUN" == "0" ]]; then
    mkdir -p "$LOG_DIR"
    LOG_FILE="$LOG_DIR/${SUITE}-$(date +%Y%m%d-%H%M%S).log"
    printf '[Log] Writing output to %s\n' "$LOG_FILE"
    run_all "$@" 2>&1 | tee "$LOG_FILE"
else
    run_all "$@"
fi
