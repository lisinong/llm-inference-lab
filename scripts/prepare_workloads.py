"""批量工作负载准备脚本：一次性为指定模型生成项目一和项目二所需的全部标准 JSONL 工作负载。

内部循环调用 make_workload.py，生成以下几类文件：
- warmup.jsonl：服务预热用的极短请求（96:24，固定 4 条）
- i{N}-o{M}.jsonl：固定输入/输出长度组合（用于并发扫描、长度扫描与离线测试）
- mixed-validation.jsonl / mixed-test.jsonl：多长度混合 + 泊松到达 trace（调参用 validation，终验用 test）
- prefix-*.jsonl：不同共享比例（0/50/90%）与不同前缀长度（512/1024/1536）的缓存测试集
"""
import argparse
import subprocess
import sys
from pathlib import Path

from common import ROOT


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True, type=Path, help="本地模型快照目录路径")
    p.add_argument("--dataset", required=True, type=Path, help="本地 WikiText 快照目录路径")
    p.add_argument("--output", required=True, type=Path, help="输出目录（例如 workloads/qwen3-1.7b）")
    p.add_argument("--count", type=int, default=200, help="每个工作负载生成的请求数（warmup 恒为 4）")
    p.add_argument("--trace-rps", type=float, default=4, help="mixed 负载的泊松到达速率（req/s）")
    p.add_argument("--smoke", action="store_true", help="仅生成冒烟测试所需的 warmup 和 i128-o128")
    a = p.parse_args()

    # 基础负载：预热集 + 128/128 短请求集
    cases = [("warmup", "96:24", ["--count", "4", "--seed", "2026"]),
             ("i128-o128", "128:128", [])]
    if not a.smoke:
        # 1) 固定长度扫描集（涵盖输入长度 128/512/2048 与输出长度 64/128/256/512）
        cases += [(f"i{n}-o{m}", f"{n}:{m}", []) for n, m in
                  [(512, 128), (2048, 128), (128, 64), (128, 256), (128, 512)]]
        # 2) 混合长度 + 泊松到达 trace（validation 用于调参，test 用于最终独立复验）
        cases += [(f"mixed-{split}", "128:64,512:128,2048:128,3072:256",
                   ["--split", split, "--seed", str(seed), "--trace-rps", str(a.trace_rps)])
                  for split, seed in (("validation", 42), ("test", 314159))]
        # 3) Prefix Cache / RadixAttention 测试集（项目一测共享比例 0/50/90%，项目二测前缀长度 512/1024/1536）
        cases += [(f"prefix-{tag}", "2048:128", ["--prefix", str(k), "--share", str(s)])
                  for tag, k, s in [(0, 1536, 0), (50, 1536, .5), (90, 1536, .9),
                                     (512, 512, 1), (1024, 1024, 1), (1536, 1536, 1)]]

    # 防止覆盖已有工作负载：若目标目录已存在同名文件则报错退出
    conflicts = [a.output / f"{name}.jsonl" for name, _, _ in cases if (a.output / f"{name}.jsonl").exists()]
    if conflicts:
        p.error(f"Workloads already exist in {a.output}; choose a new output directory")

    for name, pairs, extra in cases:
        dest = a.output / f"{name}.jsonl"
        subprocess.run([sys.executable, str(ROOT / "scripts/make_workload.py"), "--model", str(a.model),
                        "--dataset", str(a.dataset), "--pairs", pairs, "--count", str(a.count),
                        "--output", str(dest), *extra], check=True)


if __name__ == "__main__":
    main()
