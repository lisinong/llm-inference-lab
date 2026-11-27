#!/usr/bin/env bash
# ==============================================================================
# 环境安装脚本（仅限 Linux x86_64）
# 作用：为 hf（Transformers）、vllm、sglang 分别创建独立的 Python 3.12 虚拟环境
#       并安装锁定版本的依赖，避免三套推理框架之间产生依赖冲突。
#       安装完成后会自动调用 snapshot_env.sh 记录环境快照。
# 用法：bash scripts/setup_env.sh [hf] [vllm] [sglang]  （不传参数默认全装）
# ==============================================================================
set -euo pipefail
cd "$(dirname "$0")/.."

# 仅支持在目标 Linux x86_64 服务器上执行
[[ $(uname -s) == Linux && $(uname -m) == x86_64 ]] || { echo 'Use Linux x86_64.' >&2; exit 1; }
PYTHON=${PYTHON:-python3.12}
[[ $# -gt 0 ]] || set -- hf vllm sglang

for engine in "$@"; do
  case "$engine" in hf|vllm|sglang) ;; *) echo "Unknown environment: $engine" >&2; exit 2;; esac
  # 创建独立虚拟环境 .venv/<engine>
  "$PYTHON" -m venv ".venv/$engine"
  py=".venv/$engine/bin/python"
  "$py" -m pip install 'pip==25.3'
  case "$engine" in
    hf)
      # HF 基线环境：安装 CUDA 12.8 版 PyTorch 及 env/hf.txt 中的依赖（Transformers/FastAPI/httpx/matplotlib等）
      "$py" -m pip install 'torch==2.9.0' --index-url https://download.pytorch.org/whl/cu128
      "$py" -m pip install -r env/hf.txt ;;
    vllm) "$py" -m pip install 'vllm==0.11.2' ;;
    sglang) "$py" -m pip install 'sglang==0.5.6.post2' ;;
  esac
  # 检查依赖完整性，并导出当前软硬件环境快照到 env/snapshots/
  "$py" -m pip check
  bash scripts/snapshot_env.sh "$engine"
done
