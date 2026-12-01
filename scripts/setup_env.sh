#!/usr/bin/env bash
# ==============================================================================
# 环境安装脚本（仅限 Linux x86_64）
# 作用：为 hf（Transformers）、vllm、sglang 分别创建独立虚拟环境，
#       并按 env/<engine>.txt 安装锁定版本依赖，避免三套框架依赖冲突。
#       完成后自动调用 snapshot_env.sh 记录环境快照。
# 用法：bash scripts/setup_env.sh [hf] [vllm] [sglang]   （不传参数默认全装）
# 可选环境变量：
#   PYTHON=/path/to/python3.12   指定 Python 解释器（用 conda 时指向 conda 环境内的 python）
#   TORCH_INDEX=https://download.pytorch.org/whl/cu128   PyTorch wheel 源（可换国内镜像）
# ==============================================================================
set -euo pipefail
cd "$(dirname "$0")/.."

[[ $(uname -s) == Linux && $(uname -m) == x86_64 ]] || { echo 'Use Linux x86_64.' >&2; exit 1; }
PYTHON=${PYTHON:-python3.12}
TORCH_INDEX=${TORCH_INDEX:-https://download.pytorch.org/whl/cu128}
# 禁止在已激活的 venv 内再套 venv，避免继承错误解释器
[[ -z "${VIRTUAL_ENV:-}" ]] || { echo "请先 deactivate 当前 venv: $VIRTUAL_ENV" >&2; exit 1; }
"$PYTHON" -c 'import sys; assert sys.version_info[:2] == (3, 12), sys.version' \
  || { echo '需要 Python 3.12' >&2; exit 1; }
[[ $# -gt 0 ]] || set -- hf vllm sglang

for engine in "$@"; do
  case "$engine" in hf|vllm|sglang) ;; *) echo "Unknown environment: $engine" >&2; exit 2;; esac
  "$PYTHON" -m venv ".venv/$engine"
  py=".venv/$engine/bin/python"
  "$py" -m pip install 'pip==25.3'
  case "$engine" in
    hf)
      # torch 与 vLLM 对齐为 2.9.0（cu128）；其余依赖见 env/hf.txt
      "$py" -m pip install 'torch==2.9.0' --index-url "$TORCH_INDEX"
      "$py" -m pip install -r env/hf.txt ;;
    vllm|sglang)
      # torch 版本由引擎自身依赖决定；额外索引仅用于确保拿到 cu128 构建
      "$py" -m pip install -r "env/$engine.txt" --extra-index-url "$TORCH_INDEX" ;;
  esac
  "$py" -m pip check
  bash scripts/snapshot_env.sh "$engine"
done
