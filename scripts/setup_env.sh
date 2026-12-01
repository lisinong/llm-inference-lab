#!/usr/bin/env bash
# ==============================================================================
# 环境安装脚本（仅限 Linux x86_64）
# 作用：默认创建 2 个独立的 conda 环境（lab-vllm + lab-sglang），再安装各自依赖：
#       - lab-vllm：同时承担 vLLM、HF 基线、工作负载生成、压测客户端与绘图分析（省去一份 PyTorch+CUDA）
#       - lab-sglang：独立隔离环境（其 torch 补丁版本与 vLLM 不同，不能合并）
#       - lab-hf：可选独立环境（仅在显式传参 `hf` 时创建）
#       默认禁用 pip 缓存、将 pip 临时解压目录放到环境所在磁盘、并在创建后清理 conda 压缩包缓存，
#       避免撑爆 30G 系统盘。完成后自动调用 snapshot_env.sh 记录环境快照。
# 用法：bash scripts/setup_env.sh [vllm] [sglang] [hf]   （不传参数默认装 vllm sglang）
# 可选环境变量：
#   ENV_BACKEND=conda            默认 conda（设为 venv 可回退到本地 .venv 模式）
#   ENV_ROOT=""                  若指定路径（如 /root/autodl-tmp/lab-envs），则用 conda create -p "$ENV_ROOT/<engine>"；
#                                留空则按名称创建 conda 环境（默认 lab-vllm / lab-sglang）
#   CONDA_ENV_PREFIX=lab-        按名称创建 conda 环境时的名称前缀（默认 lab-vllm / lab-sglang）
#   TORCH_INDEX=https://download.pytorch.org/whl/cu128   PyTorch wheel 源（可换国内镜像）
#   PIP_NO_CACHE_DIR=1           默认禁用 pip 缓存以节省磁盘（设为 0 可重新启用）
# ==============================================================================
set -euo pipefail
cd "$(dirname "$0")/.."

[[ $(uname -s) == Linux && $(uname -m) == x86_64 ]] || { echo 'Use Linux x86_64.' >&2; exit 1; }
ENV_BACKEND=${ENV_BACKEND:-conda}
ENV_ROOT=${ENV_ROOT:-}
CONDA_ENV_PREFIX=${CONDA_ENV_PREFIX:-lab-}
PYTHON=${PYTHON:-python3.12}
TORCH_INDEX=${TORCH_INDEX:-https://download.pytorch.org/whl/cu128}
export PIP_NO_CACHE_DIR=${PIP_NO_CACHE_DIR:-1}

case "$ENV_BACKEND" in
  conda)
    command -v conda >/dev/null 2>&1 || { echo '未找到 conda 命令，请先安装或初始化 conda' >&2; exit 1; } ;;
  venv)
    ENV_ROOT=${ENV_ROOT:-.venv}
    [[ -z "${VIRTUAL_ENV:-}" ]] || { echo "请先 deactivate 当前 venv: $VIRTUAL_ENV" >&2; exit 1; }
    "$PYTHON" -c 'import sys; assert sys.version_info[:2] == (3, 12), sys.version' \
      || { echo '需要 Python 3.12' >&2; exit 1; } ;;
  *)
    echo "Unknown ENV_BACKEND: $ENV_BACKEND (use conda or venv)" >&2; exit 2 ;;
esac

[[ $# -gt 0 ]] || set -- vllm sglang

resolve_conda_prefix() {
  local name=$1
  conda run -n "$name" python -c 'import sys; print(sys.prefix)' 2>/dev/null || true
}

for engine in "$@"; do
  case "$engine" in hf|vllm|sglang) ;; *) echo "Unknown environment: $engine" >&2; exit 2;; esac

  if [[ "$ENV_BACKEND" == "conda" ]]; then
    if [[ -n "$ENV_ROOT" ]]; then
      env_dir="$ENV_ROOT/$engine"
      if [[ ! -x "$env_dir/bin/python" ]]; then
        conda create -p "$env_dir" python=3.12 -y
      fi
    else
      env_name="${CONDA_ENV_PREFIX}${engine}"
      env_dir=$(resolve_conda_prefix "$env_name")
      if [[ -z "$env_dir" || ! -x "$env_dir/bin/python" ]]; then
        conda create -n "$env_name" python=3.12 -y
        env_dir=$(resolve_conda_prefix "$env_name")
      fi
    fi
    # 清理 conda 下载缓存包，避免占满系统盘
    conda clean -t -y >/dev/null 2>&1 || true
  else
    env_dir="$ENV_ROOT/$engine"
    "$PYTHON" -m venv "$env_dir"
  fi

  py="$env_dir/bin/python"
  # 将 pip 临时解压目录放到环境所在磁盘，防止大 wheel 解压撑爆系统盘 /tmp
  pip_tmp="$env_dir/.tmp-pip"
  mkdir -p "$pip_tmp"
  trap 'rm -rf "$pip_tmp"' EXIT

  TMPDIR="${TMPDIR:-$pip_tmp}" "$py" -m pip install 'pip==25.3'
  case "$engine" in
    hf)
      # 独立 hf 环境：torch 与 vLLM 对齐为 2.9.0（cu128）；其余依赖见 env/hf.txt
      TMPDIR="${TMPDIR:-$pip_tmp}" "$py" -m pip install 'torch==2.9.0' --index-url "$TORCH_INDEX"
      TMPDIR="${TMPDIR:-$pip_tmp}" "$py" -m pip install -r env/hf.txt ;;
    vllm|sglang)
      # torch 版本由引擎自身依赖决定；额外索引仅用于确保拿到 cu128 构建
      TMPDIR="${TMPDIR:-$pip_tmp}" "$py" -m pip install -r "env/$engine.txt" --extra-index-url "$TORCH_INDEX" ;;
  esac
  rm -rf "$pip_tmp"
  "$py" -m pip check

  env_var="LAB_${engine^^}_BIN"
  env "$env_var=$env_dir/bin" bash scripts/snapshot_env.sh "$engine"
done
