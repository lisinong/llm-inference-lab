"""实验矩阵定义模块：将项目一（三框架对比）和项目二（vLLM 调优）的各个套件名展开为具体的 Case 列表。

每个 Case 对应一次独立拉起推理服务并完成测量的运行（run），由 run_experiments.py 负责调度执行。
"""
from dataclasses import dataclass, field, replace


@dataclass
class Case:
    """单次隔离实验运行的配置项。"""
    name: str                                    # 子实验名称（写入 run_id 与汇总 CSV）
    workload: str = "i512-o128"                  # 使用的工作负载文件名（不含 .jsonl 后缀）
    concurrency: int = 8                         # 客户端最大并发数
    flags: tuple = field(default_factory=tuple)  # 附加给推理服务的额外启动参数
    env: dict = field(default_factory=dict)      # 附加给推理服务的环境变量（如 VLLM_ATTENTION_BACKEND）
    rate: float | None = None                    # 固定泊松到达速率（req/s），仅 rate 模式使用
    trace: bool = False                          # 是否按 workload 内置 arrival_s 回放请求
    hot: bool = False                            # 是否在正式压测前额外预热 1 条共享前缀请求（热缓存对照）
    official: bool = False                       # 是否使用 vLLM 官方 `vllm bench serve` 压测
    profile: bool = False                        # 是否使用 Nsight Systems (`nsys`) 采集性能 trace
    quality: bool = False                        # 是否运行固定题集质量校验（quality.py）
    memory: float = .85                          # vLLM 的 --gpu-memory-utilization 默认显存占比


def matrix(suite, engine, rps, backends=(), tuned=(), quant_flags=()):
    """根据套件名（suite）和引擎返回对应的 Case 列表。"""
    cs = [1, 2, 4, 8, 16, 32, 64]

    # --- 通用套件 ---
    if suite == "smoke":
        # 冒烟验证：128/128 单并发性能跑通 + 6 道题质量校验
        return [Case("smoke", "i128-o128", 1), Case("quality", quality=True)]
    if suite == "quality":
        # 单独运行固定题集质量测试
        return [Case("quality", quality=True, flags=tuple(quant_flags))]

    # --- 项目一：Transformers / vLLM / SGLang 三框架对比 ---
    if suite == "p1-core":
        # P1-02 A/B：128/128 低负载基线 + 512/128 并发 1~64 扫描
        return [Case("low", "i128-o128", 1)] + [Case("concurrency", concurrency=c) for c in cs]
    if suite == "p1-length":
        # P1-02 C/D：输入长度（128/512/2048）与输出长度（64/256/512）单变量扫描（并发 1 与 8）
        lengths = [(n, 128) for n in (128, 512, 2048)] + [(128, m) for m in (64, 256, 512)]
        return [Case("input-length" if m == 128 else "output-length", f"i{n}-o{m}", c)
                for n, m in lengths for c in (1, 8)]
    if suite == "p1-mixed":
        # P1-02 E：多长度混合负载，按固定 trace 到达时刻回放
        return [Case("mixed-trace", "mixed-validation", 64, trace=True)]
    if suite in ("p1-rate", "p2-rate"):
        # P1-02 F / P2-01：按指定 RPS 泊松到达压测；p2-rate 会额外跑一份官方 vllm bench serve 对照
        if not rps:
            raise ValueError("Specify measured-capacity-based --rps values")
        return [Case("rate", concurrency=64, rate=rate) for rate in rps] + (
            [Case("official-rate", concurrency=64, rate=rate, official=True) for rate in rps]
            if suite == "p2-rate" else [])
    if suite == "p1-4b":
        # P1-02 G：4B 更大模型迁移复验（并发 1 / 8 / 16）
        return [Case("transfer-4b", concurrency=c) for c in (1, 8, 16)]

    # --- 缓存对比（项目一 P1-03 与项目二 P2-03 共用逻辑） ---
    if suite in ("p1-cache", "p2-prefix"):
        if engine == "hf":
            raise ValueError("HF baseline does not cache prefixes across requests")
        enable = ("--enable-prefix-caching",) if engine == "vllm" else ()
        disable = ("--no-enable-prefix-caching",) if engine == "vllm" else ("--disable-radix-cache",)
        # p1-cache 测共享请求比例 0/50/90%；p2-prefix 测共享前缀长度 0/512/1024/1536
        profiles = ("prefix-0", "prefix-50", "prefix-90") if suite == "p1-cache" else (
            "prefix-0", "prefix-512", "prefix-1024", "prefix-1536")
        return [Case("cache-off", w, flags=disable) for w in profiles] + [
            Case("cache-hot" if hot else "cache-cold", w, flags=enable, hot=hot)
            for w in profiles for hot in ((False,) if w == "prefix-0" else (False, True))]

    # --- 项目二：vLLM 单卡专项调优 ---
    if suite == "p2-saturation":
        # P2-01：使用官方 vllm bench serve 扫描并发 1~64 寻找饱和点
        return [Case("official-saturation", concurrency=c, official=True) for c in cs]
    if suite == "p2-kv":
        # P2-02：显存预算（0.75/0.85/0.90）× 并发（8/32/64）× 输入长度（512/2048）网格扫描
        return [Case("kv-memory", f"i{n}-o128", c, memory=mem)
                for n in (512, 2048) for c in (8, 32, 64) for mem in (.75, .85, .90)]
    if suite == "p2-scheduler":
        # P2-04：调度参数扫描（分别扫描 max-num-seqs 和 max-num-batched-tokens）
        return [Case("max-seqs", "mixed-validation", 32, ("--max-num-seqs", str(n), "--max-num-batched-tokens", "2048"))
                for n in (16, 32, 64)] + [
            Case("token-budget", "mixed-validation", 32, ("--max-num-batched-tokens", str(n)))
            for n in (512, 1024, 2048, 4096)]
    if suite in ("p2-execution", "p2-profile"):
        # P2-05：默认图模式 vs --enforce-eager，以及可选的自定义 Attention Backend 对照（p2-profile 套 nsys）
        base = Case("execution-default", "mixed-validation", profile=suite == "p2-profile")
        return [base, replace(base, name="execution-eager", flags=("--enforce-eager",))] + [
            replace(base, name=f"attention-{backend}", env={"VLLM_ATTENTION_BACKEND": backend})
            for backend in backends]
    if suite == "p2-validate":
        # P2-07：在独立 held-out test 集上对比默认基线与调优配置（同时测 trace 模式与闭环并发模式）
        if not tuned:
            raise ValueError("Supply selected vLLM options via repeated --tuned=VALUE")
        cases = [Case("heldout-baseline", "mixed-test", 32),
                 Case("heldout-tuned", "mixed-test", 32, tuple(tuned))]
        return [replace(c, concurrency=64, trace=True, name=c.name + "-trace") for c in cases] + cases
    if suite == "p2-quant":
        # P2-06：量化扩展（同一模型同时跑性能与固定题集质量）
        return [Case("quant-perf", flags=tuple(quant_flags)), Case("quant-quality", quality=True,
                                                                   flags=tuple(quant_flags))]
    raise ValueError(f"Unknown suite: {suite}")
