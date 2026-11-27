#!/usr/bin/env bash
# ==============================================================================
# 环境快照脚本
# 作用：采集指定虚拟环境（hf / vllm / sglang）的硬件信息、系统状态、
#       pip freeze 依赖清单、PyTorch/CUDA/BF16 支持情况及引擎 CLI 帮助文档，
#       输出到 env/snapshots/<UTC时间>-<engine>/，确保实验可复现、可审计。
# 用法：bash scripts/snapshot_env.sh <hf|vllm|sglang>
# ==============================================================================
set -euo pipefail
cd "$(dirname "$0")/.."

engine=${1:?Use hf, vllm or sglang}
case "$engine" in hf|vllm|sglang) ;; *) exit 2;; esac

out="env/snapshots/$(date -u +%Y%m%dT%H%M%S%NZ)-$engine"
mkdir -p "$out"
py=".venv/$engine/bin/python"

# 采集 GPU、CPU、内存、磁盘及内核信息
for cmd in nvidia-smi lscpu free df uname; do
  case "$cmd" in nvidia-smi) args=(-q);; free|df) args=(-h);; uname) args=(-a);; *) args=();; esac
  "$cmd" "${args[@]}" > "$out/$cmd.txt" 2>&1 || echo "$cmd failed; see $out/$cmd.txt" >&2
done

# 采集 Python 版本、完整依赖锁清单以及 PyTorch CUDA / BF16 能力
"$py" --version > "$out/python.txt"
"$py" -m pip freeze > "$out/requirements.txt"
"$py" -c 'import torch; print(torch.__version__, torch.version.cuda); print([(torch.cuda.get_device_name(i), torch.cuda.get_device_capability(i)) for i in range(torch.cuda.device_count())]); print("BF16:", torch.cuda.is_bf16_supported() if torch.cuda.is_available() else False)' > "$out/torch.txt" 2>&1

# 导出 vLLM / SGLang 实际版本的 CLI 参数帮助，方便排查参数兼容问题
case "$engine" in
  vllm)
    .venv/vllm/bin/vllm --version > "$out/version.txt" 2>&1
    .venv/vllm/bin/vllm serve --help=all > "$out/serve-help.txt" 2>&1
    .venv/vllm/bin/vllm bench serve --help > "$out/bench-serve-help.txt" 2>&1 ;;
  sglang) "$py" -m sglang.launch_server --help > "$out/serve-help.txt" 2>&1 ;;
esac

printf '%s\n' "$out"
