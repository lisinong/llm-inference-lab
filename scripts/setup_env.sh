#!/usr/bin/env bash
# ==============================================================================
# 环境安装脚本（仅限 Linux x86_64）
# 作用：默认创建 2 套独立环境（vllm + sglang）：
#       - vllm：同时承担 vLLM、HF 基线、工作负载生成、压测客户端与绘图分析（省去一份 PyTorch+CUDA）
#       - sglang：独立隔离环境（其 torch 补丁版本与 vLLM 不同，不能合并）
#       - hf：可选独立环境（仅在显式传参 `hf` 时创建）
#       默认禁用 pip 缓存并将临时解压目录放在 ENV_ROOT/.tmp，避免撑爆 30G 系统盘。
#       完成后自动调用 snapshot_env.sh 记录环境快照。
# 用法：bash scripts/setup_env.sh [vllm] [sglang] [hf]   （不传参数默认装 vllm sglang）
# 可选环境变量：
#   ENV_ROOT=.venv               环境根目录（建议指向数据盘，如 /root/autodl-tmp/lab-envs）
#   ENV_BACKEND=venv             环境类型：venv（默认）或 conda（使用 conda create -p）
#   PYTHON=/path/to/python3.12   venv 模式下指定 Python 3.12 解释器
#   TORCH_INDEX=https://download.pytorch.org/whl/cu128   PyTorch wheel 源（可换国内镜像）
#   PIP_NO_CACHE_DIR=1           默认禁用 pip 缓存以节省磁盘（设为 0 可重新启用）
# ==============================================================================
set -euo pipefail
cd "$(dirname "$0")/.."

[[ $(uname -s) == Linux && $(uname -m) == x86_64 ]] || { echo 'Use Linux x86_64.' >&2; exit 1; }
ENV_ROOT=${ENV_ROOT:-.venv}
ENV_BACKEND=${ENV_BACKEND:-venv}
PYTHON=${PYTHON:-python3.12}
TORCH_INDEX=${TORCH_INDEX:-https://download.pytorch.org/whl/cu128}
export PIP_NO_CACHE_DIR=${PIP_NO_CACHE_DIR:-1}

case "$ENV_BACKEND" in
  venv)
    # 禁止在已激活的 venv 内再套 venv，避免继承错误解释器
    [[ -z "${VIRTUAL_ENV:-}" ]] || { echo "请先 deactivate 当前 venv: $VIRTUAL_ENV" >&2; exit 1; }
    "$PYTHON" -c 'import sys; assert sys.version_info[:2] == (3, 12), sys.version' \
      || { echo '需要 Python 3.12' >&2; exit 1; } ;;
  conda)
    command -v conda >/dev/null 2>&1 || { echo '未找到 conda 命令' >&2; exit 1; } ;;
  *)
    echo "Unknown ENV_BACKEND: $ENV_BACKEND (use venv or conda)" >&2; exit 2 ;;
esac

# 将 pip 临时解压目录放到 ENV_ROOT/.tmp，防止大 wheel 解压撑爆系统盘 /tmp
mkdir -p "$ENV_ROOT/.tmp"
export TMPDIR="${TMPDIR:-$(cd "$ENV_ROOT/.tmp" && pwd)}"
trap 'rm -rf "$ENV_ROOT/.tmp"' EXIT

[[ $# -gt 0 ]] || set -- vllm sglang

for engine in "$@"; do
  case "$engine" in hf|vllm|sglang) ;; *) echo "Unknown environment: $engine" >&2; exit 2;; esac
  env_dir="$ENV_ROOT/$engine"
  if [[ "$ENV_BACKEND" == "conda" ]]; then
    if [[ ! -x "$env_dir/bin/python" ]]; then
      conda create -p "$env_dir" python=3.12 -y
    fi
  else
    "$PYTHON" -m venv "$env_dir"
  fi
  py="$env_dir/bin/python"
  "$py" -m pip install 'pip==25.3'
  case "$engine" in
    hf)
      # 独立 hf 环境：torch 与 vLLM 对齐为 2.9.0（cu128）；其余依赖见 env/hf.txt
      "$py" -m pip install 'torch==2.9.0' --index-url "$TORCH_INDEX"
      "$py" -m pip install -r env/hf.txt ;;
    vllm|sglang)
      # torch 版本由引擎自身依赖决定；额外索引仅用于确保拿到 cu128 构建
      "$py" -m pip install -r "env/$engine.txt" --extra-index-url "$TORCH_INDEX" ;;
  esac
  "$py" -m pip check
  ENV_ROOT="$ENV_ROOT" bash scripts/snapshot_env.sh "$engine"
done
