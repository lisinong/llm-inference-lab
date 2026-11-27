"""Triton 自定义算子小练习：实现 GPU 向量加法（z = x + y），校验数值正确性并测算延迟与有效显存带宽。

用途：作为项目二性能剖析的补充算子实验，帮助理解 GPU 访存带宽瓶颈（Memory-bound）与 block size 调优。
需在已安装 Triton 的虚拟环境（如 `.venv/vllm/bin/python`）中运行。
"""
import argparse
import json


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sizes", nargs="+", type=int, default=[2**18, 2**22, 2**24 + 13],
                   help="测试的向量元素个数列表（默认包含非 2 的幂次以验证边界 mask）")
    a = p.parse_args()
    if min(a.sizes) < 1:
        p.error("Sizes must be positive")
    import torch
    import triton
    from triton.testing import do_bench

    for size in a.sizes:
        torch.manual_seed(42)
        x, y = [torch.rand(size, device="cuda", dtype=torch.float32) for _ in range(2)]
        z = torch.empty_like(x)
        reference = x + y
        for block in (256, 1024, 4096):
            def launch():
                # 1D grid 向上取整分块启动 Triton kernel
                vector_add[(triton.cdiv(size, block),)](x, y, z, size, block)
            launch()
            # 与 PyTorch 原生加法逐元素比对正确性
            torch.testing.assert_close(z, reference)
            milliseconds = do_bench(launch)
            # 有效带宽 = (读 x 4B + 读 y 4B + 写 z 4B = 12B/元素) / 耗时
            print(json.dumps({"elements": size, "block": block, "dtype": "float32",
                              "latency_ms": milliseconds, "effective_gb_s": (size * 12) / (milliseconds * 1e6)}))


if __name__ == "__main__":
    # Triton JIT 编译需要读取源码文件；仅在非 --help 模式下按需导入 triton，方便无 GPU 环境查看帮助
    import sys
    if not {"-h", "--help"}.intersection(sys.argv):
        import triton
        import triton.language as tl

        @triton.jit
        def vector_add(x, y, z, n, BLOCK: tl.constexpr):
            """Triton 向量加法核函数：按 program_id 计算全局索引，并用 mask 防止越界读写。"""
            idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
            valid = idx < n
            tl.store(z + idx, tl.load(x + idx, mask=valid, other=0) +
                     tl.load(y + idx, mask=valid, other=0), mask=valid)

    main()
