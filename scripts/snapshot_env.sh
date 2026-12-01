#!/usr/bin/env bash
# ==============================================================================
# 环境快照脚本
# 作用：采集指定虚拟环境（hf / vllm / sglang）的硬件信息、系统状态、
#       pip freeze 依赖清单、PyTorch/CUDA/BF16 支持情况及引擎 CLI 帮助文档，
#       输出到 env/snapshots/<UTC时间>-<engine>/，确保实验可复现、可审计。
# 用法：bash scripts/snapshot_env.sh <hf|vllm|sglang>
# 可选环境变量：
#   ENV_ROOT=.venv               环境根目录（默认 .venv；也可设 LAB_ENV_ROOT）
#   LAB_HF_BIN / LAB_VLLM_BIN / LAB_SGLANG_BIN  显式指定对应环境的 bin 目录
# ==============================================================================
set -euo pipefail
cd "$(dirname "$0")/.."

engine=${1:?Use hf, vllm or sglang}
case "$engine" in hf|vllm|sglang) ;; *) exit 2;; esac

ENV_ROOT=${ENV_ROOT:-${LAB_ENV_ROOT:-.venv}}
resolve_bin() {
  local target=$1
  local var="LAB_${target^^}_BIN"
  if [[ -n "${!var:-}" ]]; then
    printf '%s\n' "${!var}"
  elif [[ "$target" == "hf" && ! -x "$ENV_ROOT/hf/bin/python" ]]; then
    resolve_bin vllm
  else
    printf '%s\n' "$ENV_ROOT/$target/bin"
  fi
}

bin_dir=$(resolve_bin "$engine")
py="$bin_dir/python"
out="env/snapshots/$(date -u +%Y%m%dT%H%M%S%NZ)-$engine"
mkdir -p "$out"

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
    "$bin_dir/vllm" --version > "$out/version.txt" 2>&1
    "$bin_dir/vllm" serve --help=all > "$out/serve-help.txt" 2>&1
    "$bin_dir/vllm" bench serve --help > "$out/bench-serve-help.txt" 2>&1 ;;
  sglang) "$py" -m sglang.launch_server --help > "$out/serve-help.txt" 2>&1 ;;
esac

printf '%s\n' "$out"
