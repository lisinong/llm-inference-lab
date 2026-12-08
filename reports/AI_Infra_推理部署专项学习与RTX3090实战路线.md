# AI Infra｜LLM 推理部署专项学习与求职理论路线

> **当前进度与文档定位**：两项单卡 RTX 3090 核心实战项目已完成实测与数据归档，详见同目录实验报告：
> - 项目一实测报告：[framework_comparison.md](./framework_comparison.md)（Transformers / vLLM / SGLang 离线与在线全维度基准对比，232 条在线记录 + 138 条离线批次记录）
> - 项目二实测报告：[vllm_tuning.md](./vllm_tuning.md)（vLLM 单卡容量探测、KV 显存预算、Prefix Caching、调度器与图模式消融及独立 Held-out 复验，121 条有效运行记录）
> - 简历模板、面试讲述与自测清单：[简历项目总结与求职自测清单.md](./简历项目总结与求职自测清单.md)
> - 进阶补充实验规划与可行性评估：[后续补充实验规划与可行性分析.md](./后续补充实验规划与可行性分析.md)
>
> **本文档用途**：作为项目实测后的**核心指标手册、8 周纯知识点学习时间表与国内中文优质学习资源索引（知乎 / 博客园 / B站 / 中文技术博客）**，服务于日常理论查漏补缺与求职面试突击。

## 目录

- [1. 推理部署必须掌握的性能指标（结合实测完善）](#metrics)
  - [1.1 一次请求的全链路时间线与实测打点口径](#timeline)
  - [1.2 发压模式（Closed / Rate / Trace）、客户端并发与服务端调度预算](#concurrency-modes)
  - [1.3 显存计算：理论公式、离线探针与在线静态 KV 池核算](#vram-calc)
  - [1.4 指标采集口径与实测故障诊断速查表](#diagnostics)
- [2. 求职掌握度分级与知识依赖图谱](#priority)
- [3. 8 周纯知识点学习与复习时间安排](#roadmap)
  - [3.1 8 周知识专题总览](#weekly-overview)
  - [3.2 每日知识点学习进度表](#daily-schedule)
- [4. 核心理论与系统架构知识点详解（A–H 共 40 单元）](#theory)
  - [A. 算法与模型原理（A01–A04）](#a)
  - [B. 架构：请求入口与训练/推理框架（B01–B07）](#b)
  - [C. 架构：KV Cache 管理（C01–C04）](#c)
  - [D. 架构：Server 请求调度（D01–D03）](#d)
  - [E. 架构：Engine 优化（E01–E05）](#e)
  - [F. 架构：并行策略（F01–F05）](#f)
  - [G. 底层原理：GPU、算子、显存与精度（G01–G08）](#g)
  - [H. 底层原理：通信与互联（H01–H04）](#h)
- [5. 推理部署实战、生产工程与求职高频补充知识点（X01–X15）](#extra)

---

<a id="metrics"></a>

## 1. 推理部署必须掌握的性能指标（结合实测完善）

推理系统优化的目标绝不是无条件追求极限 `Output Tokens/s`，而是在**预设延迟 SLO、零错误率/零截断、确定显存预算与输出质量一致**的多重约束下，最大化有效吞吐（**Goodput**）并平衡流式交互体验。以下指标体系已结合本项目一、项目二在单卡 RTX 3090（`Qwen3-1.7B`，BF16）上的 353 组在线实测与 138 组离线实测完成校准。

<a id="timeline"></a>

### 1.1 一次请求的全链路时间线与实测打点口径

```mermaid
flowchart LR
    A["计划到达 t_sched"] --> B["客户端并发槽位等待 (client_queue_ms)"]
    B --> C["实际发包 t0 (sent_s)"]
    C --> D["服务端等待队列 (num_requests_waiting)"]
    D --> E["Prefill 计算 / Prefix 命中"]
    E --> F["首可见文本事件 t1 (TTFT)"]
    F --> G["逐轮 Decode (event_itl_ms)"]
    G --> H["末可见文本事件 tN (E2E / TPOT proxy)"]
    H --> I["SSE 结束标记 [DONE] & Usage 校验 t_end"]
```

在统一异步压测客户端（`scripts/bench_client.py`）中，所有时间戳统一采用单调时钟（`time.perf_counter()`）采集，严格区分以下边界以消除跨框架统计偏差：

1. **客户端计划、提交与发包边界**：
   - `t_sched`（`scheduled_s`）：开环模式（泊松 `rate` 或 `trace` 回放）下该请求的理论到达时刻；闭环模式下恒为 `0`。
   - `t_sub`（`submitted_s`）：协程唤醒、准备申请客户端 `asyncio.Semaphore(concurrency)` 槽位的时刻。
   - `t0`（`sent_s`）：成功拿到在途并发槽位、实际发起 HTTP `POST /v1/completions` 流式请求的时刻。由此拆出 **`client_queue_ms = t0 - t_sub`**（客户端并发限流排队）与 **`arrival_lag_ms = t0 - t_sched`**（实际发包相对计划到达的滞后），绝不把客户端自身限流等待混入服务端 `TTFT`。
2. **SSE 可见文本事件与 Token 级计数的边界**：
   - 服务端流式返回时常夹杂空 `delta` 心跳块、末尾 `usage` 统计块及 `[DONE]` 结束帧。客户端**仅在 `choice.text` 非空时记录可见事件时间戳** `events = [t1, t2, ..., tN]`。
   - 由于网络缓冲、服务端 detokenization 或多字符合并，**一个 SSE 事件可能包含多个 token（或半个多字节字符），绝不能把“SSE 事件个数”当作“输出 token 数”**。精确输出长度 $N$ 必须开启 `stream_options={"include_usage": True}` 从服务端最终返回的 `usage.completion_tokens` 读取，并强制校验 `usage.prompt_tokens == input_tokens`。

| 指标 | 精确定义 / 单位 | 实测工程意义与踩坑经验（源自项目一 & 项目二） |
| --- | --- | --- |
| **TTFT** | `t1 - t0`，ms | 首字等待延迟，综合反映网络传输、分词预处理、**服务端队列等待**与 Prefill 耗时。例如项目一修复 `hf_server.py` 循环内重复调 `len(tokenizer)` 后，单并发 P95 TTFT 从 `5646.2 ms` 降至 `117.8 ms`；高并发下串行 `hf` 因服务端排队积压至 `225 s`，而 `vllm` 凭 Chunked Prefill 在 `i2048 c=8` 将 P95 TTFT 压在 `493.4 ms`（显著低于 `sglang` 的 `917.6 ms`）。 |
| **TPOT (proxy)** | `(tN - t1) / (N - 1)`，ms/token（$N>1$） | 单条请求后续每个生成 token 的**平均耗时**。由于 SSE 事件块可能合并多个 token，客户端层测量值严格记为 `tpot_proxy_ms`。反映引擎稳态批量 Decode 效率（如 `c=1..16` 下 `sglang` 约 `5.3–9.9 ms/tok` 略快于 `vllm` 的 `5.8–11.1 ms/tok`）。 |
| **Event ITL** | 相邻可见流式事件间隔 `events[i] - events[i-1]`，ms | **衡量流式“打字机防卡顿体验”的核心指标，绝不可用平均 TPOT 替代！** 项目二 `p2-scheduler` 实测证明：当 `max_num_batched_tokens=4096` 时，`P95 TPOT` 仅 `38.48 ms` 看似极快，但单步插入整条 3072 长 Prefill 会瞬时冻结同期流式请求，使短请求 **`P95 ITL` 飙升至 `187.1 ms`**（明显肉眼卡顿）；下调预算至 `1024` 后，`P95 ITL` 被压回 `76.6 ms`（独立测试集重压下降低 **38.4%**）。 |
| **E2E** | `tN - t0`，ms（流关闭全耗时记为 `completion_ms = t_end - t0`） | 单请求端到端生成延迟，满足近似恒等式 $\text{E2E} \approx \text{TTFT} + (N - 1) \times \text{TPOT}$。项目一 `p1-length` 验证：固定短输入 `128` 时 TTFT 占比极小，输出从 `64 → 128 → 256 → 512` 每次翻倍，`P99 E2E` 严格线性翻倍（`vllm`：`497.8 → 918.8 → 1799.2 → 3614.4 ms`）。 |
| **Output throughput** | 成功请求输出 token 总数 / 测量总窗口秒数，tok/s | 衡量引擎有效文本产出能力的核心吞吐指标。注意 Prefill 计算虽然沉重但只产出第 1 个输出 token：输入从 `128` 增至 `2048`（16×）时，`vllm/sglang` 的 `output tok/s` 均直接折半（`~1100 → ~510 tok/s`）。 |
| **Total token throughput** | `(成功输入 token + 成功输出 token) / 窗口秒数`，tok/s | 反映系统承载的真实总 token 吞吐负载（Prefill + Decode），必须与 `Output throughput` 分列报告，避免长输入短输出场景下误判算力效率。 |
| **Request throughput** | 成功完成请求数 / 窗口秒数，req/s | 服务整体请求消化速率。定长输出下严格满足 $\text{req/s} = \frac{\text{output tok/s}}{N}$（如 `c=8` 输出长度翻倍时，`vllm` 完成率按 `15.85 → 8.51 → 4.33 → 2.15 req/s` 精确减半）。 |
| **Goodput（有效吞吐）** | **无报错、无长度不符且同时满足全部冻结 SLO** 的请求数 / 窗口秒数，req/s | **生产容量规划的第一黄金指标**。项目二 `p2-saturation` 实测：`c=32` 时 `vllm` 触及 Goodput 峰值 **`10.92 req/s`**；继续加压至 `c=64` 虽然原始 `Output throughput` 涨到 `2095.2 tok/s`，但因排队导致 `P95 TTFT` 飙至 `1776.9 ms`（越过 `1000 ms` SLO），Goodput 不升反降至 `10.80 req/s`。 |
| **短/长请求拆分 P95** | 按 `input_tokens ≤ 512` 拆分统计 `P95 Short/Long TTFT` 与 `ITL` | **混合负载下诊断队头阻塞（Head-of-Line Blocking）的利器**。项目一 `p1-mixed`（`4 rps`）中，串行 `hf` 的短请求被前序 `3072:256` 长请求死死堵住，短请求 `P95 TTFT`（`250.2 s`）甚至反超长请求；而 `vllm/sglang` 凭迭代级调度将短/长 `P95 TTFT` 成功解耦为 `~191–204 ms` vs `~333–349 ms`。 |
| **Client Queue / Arrival Lag** | `sent_s - submitted_s` / `sent_s - scheduled_s`，ms | 闭环模式下反映固定批次排空等待；**开环模式下是服务端过载反压的报警器**——如 `p1-rate` `16 rps` 下 `sglang` 因回退 Eager 导致消化速率（`9.89 req/s`）跌破到达率，在途数撞满 `c=64` 保护上限，引发 `1545.2 ms` 客户端排队并将实测发包率反向压低至 `13.63 rps`。 |
| **Server Waiting Queue** | 采样期内 `vllm:num_requests_waiting` 或 `sglang:num_queue_reqs` 峰值 | 服务端内部尚未拿到 KV 块或序列槽位的排队请求数，直接解释高并发下 `TTFT` 为何非线性陡增（如 `p2-saturation` `c=32→64` 时 `waiting_peak` 从 `6` 跃升至 `33`）。 |
| **Error & Length Mismatch** | 报错超时率 + 定长模式下 `output_tokens != target_tokens` 比例 | 定长性能压测必须开启 `ignore_eos=True` 防止请求随机提前遇到 EOS 结束（否则提前结束的一方会伪造出极低的 `E2E` 和虚假的高 `req/s`）；自然停止模式仅用于 `quality` 质量一致性校验。 |
| **Peak GPU Memory** | `nvidia-smi` 高频采样（如 200ms）驱动层显存峰值，MiB | 区分全周期峰值与测量窗口峰值。反映权重 + 预分配静态 KV 池 + CUDA Graph 内存池 + 运行时激活 Workspace 总和。 |
| **KV Cache Usage (%)** | `vllm:kv_cache_usage_perc` / `sglang:token_usage` 采样峰值 | **绝对不等同于 `nvidia-smi` 显存占用！** 现代引擎启动即预占 80%–90% 显存（`20.3–22.3 GiB`），但在 `i512-o128 c=64` 下实际活跃 KV 块使用率仅 `25.2%`；唯有该指标逼近 `100%` 才代表真正撞上 KV 容量墙。 |
| **Prefix Cache Hit Rate** | 运行前后计数器增量之比 `Δhit_tokens / Δquery_tokens` | 必须取压测窗口前后差值计算，且区分**请求共享比例**与**Token 命中率**（如 `100` 条 `2048` 输入请求 100% 共享 `1536` 前缀时，冷启动首条未命中、后 99 条命中，理论与实测 Token 命中率精确等于 $\frac{99 \times 1536}{100 \times 2048} = 74.25\%$）。 |
| **Preemptions（抢占次数）** | 运行前后 `Δvllm:num_preemptions_total` | KV 物理块耗尽时被迫踢出在途请求、稍后重跑 Prefill（Recompute）或换出（Swap）的次数，是长上下文尾延迟爆炸的直接铁证（如 `p2-kv` `mem=0.75, i2048 c=64` 触发 `4` 次抢占，直接拉长 `P99 E2E +1467.5 ms`）。 |

> **统计与复验规范**：单次 `REQUESTS=100` 适合快速扫参，关键对比配置严格执行 `repeats=3` 并同时报告均值/中位数与 `[min..max]` 波动区间（切勿把多次运行的 P95 简单算术平均冒充全量混合样本 P99）；自建压测客户端须与官方工具（如 `vllm bench serve`）做双口径交叉校验（本项目实测偏差仅 `3.4%–5.7%`）；所有调优参数最终必须在**完全未参与调参的独立 Held-out 测试集（如 `mixed-test`）**上复验，杜绝把采样涨落误判为真实收益。

<a id="concurrency-modes"></a>

### 1.2 发压模式（Closed / Rate / Trace）、客户端并发与服务端调度预算

初学者与面试候选人最易混淆三组概念：**客户端发压模型**、**客户端在途并发上限 `c`** 与 **服务端内部调度预算**。

1. **三种标准发压模式的本质区别**：
   - **闭环固定并发（`Closed-loop`，对应 `request-rate=inf` + `--max-concurrency c`）**：客户端始终维持 `c` 条请求在途，“完成一条、立刻补发下一条”。适合探测系统的**吞吐天花板与饱和拐点**，但不代表真实用户流量。
     - *实测陷阱警示（闭环低吞吐下的 TTFT 假象）*：在项目二 `p2-execution` 闭环 `c=8` 对比中，开启 `--enforce-eager` 使吞吐暴跌至默认图模式的 `44%`（`246.3 vs 558.5 tok/s`），但表面 `P95 TTFT` 反而从 `519.7 ms` 降到了 `390.7 ms`！根因是 Eager 模式 Decode 慢了一倍多，单条请求霸占并发槽位的时间从 `3.9s` 拉长到 `8.1s`，新请求替换进场的频率减半，多个新请求同时撞车争抢 Prefill 的概率变小。**因此绝不能脱离吞吐或开环到达率孤立解读闭环 TTFT！**
   - **开环泊松到达（`Open-loop Rate`，相邻请求间隔服从指数分布 $\text{Exp}(\lambda)$）**：外部请求按平均速率 `RPS` 随机独立涌入，自带贴近真实线上流量的**突发波峰与波谷**。
     - *实测陷阱警示（突发波峰触发的队列正反馈雪崩）*：项目一 `p1-rate` 中，`4 / 8 rps` 下 SGLang 与 vLLM 均零排队 100% 达标；但升至 `12 rps` 时，泊松突发波峰导致 SGLang 瞬时在途 batch 冲破默认的 `cuda_graph_max_bs=24` 回退 Eager 模式，`P95 TPOT` 从 `10.83 ms` 骤增近 **4 倍**至 `42.24 ms`，实际消化能力跌至 `9.45 req/s < 12 rps`，引发“进大于出 → 队列越积越多 → 持续卡在 Eager 慢速区 → 撞满客户端 `c=64` 触发反压”的正反馈恶化。
   - **开环确定性轨迹回放（`Open-loop Trace`）**：将多长度混合请求（如 `128:64 / 512:128 / 2048:128 / 3072:256`）与预生成的到达时间戳固化在 JSONL 文件中，确保不同引擎或调优前后的每次实验在**分毫不差的同一时刻收到同一条请求**，是检验生产级 SLO 与防队头阻塞最公平的标尺。

2. **客户端并发 `c` vs 服务端两大调度旋钮**：
   - **客户端 `--concurrency c`**：客户端最多允许同时发出的未完成 HTTP 连接数，不等同于 GPU 一个迭代 Batch 内一定有 `c` 条序列。
   - **服务端 `--max-num-seqs`（序列准入槽位预算）**：单轮推理迭代最多允许同时驻留 Running 态的序列数。项目二 `p2-scheduler` 实测证明：**若 `--max-num-seqs` 小于外部常态并发**（如外部 `c=32` 却设 `seqs=16`），虽然场内 16 条序列解码极快（`P95 TPOT 23.08 ms`），但场外 16 条请求被硬挡在等待队列门外，导致短/长请求 `P95 TTFT` 双双恶化至 `~4.2 s`，**Goodput 暴跌 88.8%**（`4.27 → 0.48 req/s`）。
   - **服务端 `--max-num-batched-tokens`（Chunked Prefill 单步 Token 预算）**：限制单次迭代内所有 Prefill 分块与 Decode token 的总和，**直接主导“流式平滑度（ITL）”与“总吞吐 / 长请求 TTFT”的帕累托权衡**：
     - 设太小（如 `512`）：长输入被切得过碎，算术强度下降且需跨多轮凑齐首字，吞吐与长尾 TTFT 双降，仅 `ITL` 极低（`~51.8 ms`）；
     - 设太大（如 `4096`）：单步吞下整条 3072 长 Prefill，总吞吐最高（`814.1 tok/s`），但单步耗时过长把同期流式请求的 `P95 ITL` 拖卡至 `187.1 ms`；
     - 甜点区间（单卡 3090 + `Qwen3-1.7B` 下为 `1024 ~ 2048`）：`1024` 侧重交互式流式防卡顿（`P95 ITL < 79 ms`），`2048` 侧重最大吞吐与更低长尾 TTFT。

<a id="vram-calc"></a>

### 1.3 显存计算：理论公式、离线探针与在线静态 KV 池核算

标准自回归 Transformer（未压缩、无块间共享）的 KV Cache 理论显存公式为：

$$\text{KV Bytes} = 2 \times L \times H_{kv} \times D_{\text{head}} \times S \times B$$

其中 $2$ 代表 Key 与 Value，$L$ 为层数，$H_{kv}$ 为 **KV 头数**（MHA 中等于注意力头数 $H_q$；**GQA 中必须代入 $H_{kv}$ 而非 $H_q$**；DeepSeek MLA 架构则按压缩后的潜在向量维度 $d_c + d_R$ 重算），$D_{\text{head}}$ 为单头维度，$S$ 为当前已缓存总 token 数（输入 + 已生成），$B$ 为精度字节数（FP16/BF16 取 `2`，FP8/INT8 取 `1`）。

- **计算示例 1（传统 MHA 7B 级模型）**：$L=32, H_{kv}=32, D_{\text{head}}=128$，FP16（`2 Bytes`），单序列长 $S=4096$：
  - 单 token 全层 KV：$2 \times 32 \times 32 \times 128 \times 2 = 524{,}288\ \text{Bytes} = 512\ \text{KiB/token}$；
  - 单条 4096 序列 KV：$4096 \times 512\ \text{KiB} = \mathbf{2\ \text{GiB}}$（并发 16 条即高达 `32 GiB`，单卡 24G 直接爆显存）。
- **计算示例 2（本项目主力模型 `Qwen3-1.7B` GQA 实测探针核验）**：官方配置 $L=28, H_q=16, H_{kv}=8, D_{\text{head}}=128$，BF16（`2 Bytes`）：
  - **单 token 理论 KV 体积**：$2 \times 28 \times 8 \times 128 \times 2 = 114{,}688\ \text{Bytes} = \mathbf{112\ \text{KiB/token}}$（GQA 直接将 KV 显存压缩了一半；理想纯权重约 $1.7 \times 10^9 \times 2 \approx 3.4\ \text{GB} \approx 3.17\ \text{GiB}$）。
  - **离线动态分配核验（项目一 `P1-01`，`256 tokens/seq`）**：单序列理论 KV 为 `28.00 MiB`。实测 `bs=1` 基础峰值显存为 `3319.73 MiB`；当扩至 `bs=16`（多出 15 条序列）时，理论 KV 增量为 $+420.00\ \text{MiB}$，PyTorch 实测 `peak_allocated_mib` 增量为 **`+440.74 MiB`**（多出的 `20.74 MiB` 为前向中间激活与临时计算 buffer）。即便关闭缓存（`use_cache=False`），`bs=16` 也会因每步重算全序列产生 `+205.53 MiB` 的瞬时激活显存增长。
  - **在线引擎“静态圈地预分配”核验（项目二 `P2-02`，RTX 3090 物理总显存 `24,576 MiB`）**：vLLM 与 SGLang 为避免线上频繁 `cudaMalloc` 引发碎片与抖动，在启动阶段扣除模型权重（`~3.4 GiB`）、CUDA Graph 内存池与激活 Workspace 后，会将预算内的剩余显存**一次性全部划为静态 KV Block Pool**：

| vLLM `--gpu-memory-utilization` | `nvidia-smi` 实测峰值 (MiB) | `server.log` 实测 KV 池显存 | 实测最大可容纳 Token 数 | 按 `112 KiB/tok` 理论反推校验 | `i2048-o128, c=64`（需 `139,264 tok`）实测表现 |
| ---: | ---: | ---: | ---: | ---: | --- |
| **`0.75`** | `18,752` | `13.95 GiB` | `130,624 tokens` | $130624 \times 112\ \text{KiB} = 13.952\ \text{GiB}$ | **硬缺口 `8,640 tok`** → KV 打满 **`98.8%`**，触发 **4 次抢占**，`P99 E2E` 拖慢 `+1467.5 ms` |
| **`0.85`** | `21,160–21,166` | `16.31 GiB` | `152,688 tokens` | $152688 \times 112\ \text{KiB} = 16.309\ \text{GiB}$ | KV 峰值 **`89.5%`**，`0` 抢占，`P99 E2E 16,795.3 ms` |
| **`0.90`** | `22,336–22,342` | `17.49 GiB` | `163,712 tokens` | $163712 \times 112\ \text{KiB} = 17.486\ \text{GiB}$ | KV 峰值 **`83.7%`**，`0` 抢占，`0` OOM（余 `~2.2 GiB` 安全边际），`P99 E2E 16,637.6 ms` |

> **关键结论**：① 理论公式与引擎实际分配 **100% 严丝合缝**；② 在 KV 未吃紧时（如 `i512-o128`），调大显存预算不会加速矩阵乘法；③ 开启 Prefix Caching 后，PagedAttention 允许并发请求的页表指针共享同一物理 KV 块（实测 `prefix-1536` 下活跃 KV 峰值从 `11.4%` 骤降至 `4.3%`，节省 **62%**），等效于成倍扩容长系统提示词场景的并发上限。

<a id="diagnostics"></a>

### 1.4 指标采集口径与实测故障诊断速查表

在自动化实验中，通过压测前后抓取 `/metrics` 快照（计算 Counter 增量）+ 压测期间周期性轮询 `/metrics`（记录 Gauge 峰值）+ `nvidia-smi` 高频采样构建完整证据链：

```bash
# 1) 压测前后分别抓取 Prometheus 原始快照，用于计算命中率与抢占次数增量 (after - before)
curl -s http://127.0.0.1:8000/metrics > metrics-before.prom
# ... 执行正式压测（按本地时间戳标记 measurement_start 与 measurement_end）...
curl -s http://127.0.0.1:8000/metrics > metrics-after.prom

# 2) 高频采集 GPU 显存、利用率、温度、功耗与频率时间序列（200ms 粒度）
nvidia-smi --query-gpu=timestamp,index,utilization.gpu,utilization.memory,memory.used,memory.total,temperature.gpu,power.draw,clocks.sm \
  --format=csv,noheader,nounits -lms 200 > gpu.csv
```

- **跨引擎核心 Prometheus 指标对照（实测锁定 `vLLM 0.11.2` / `SGLang 0.5.6.post2`）**：
  - **活跃 KV 池使用率（Gauge）**：`vllm:kv_cache_usage_perc`（旧版为 `vllm:gpu_cache_usage_perc`）｜`sglang:token_usage`
  - **服务端排队请求数（Gauge）**：`vllm:num_requests_waiting`｜`sglang:num_queue_reqs`
  - **前缀缓存命中 / 查询 Token 数（Counter 增量）**：`vllm:prefix_cache_hits_total` / `vllm:prefix_cache_queries_total`｜`sglang:cache_hit_tokens_total` / `sglang:cache_query_tokens_total`
  - **KV 显存不足抢占累计次数（Counter 增量）**：`vllm:num_preemptions_total`

| 线上/压测异常现象 | 第一优先排查指标 | 本项目实测验证过的真实根因与解决手段 |
| --- | --- | --- |
| **单并发下 TTFT 就高达数秒，GPU 利用率极低** | 服务端 Python 主循环耗时、Tokenizer 调用栈 | **CPU 侧冗余同步阻塞**：如项目一初版 `hf_server.py` 在逐 token 循环内重复调用 `len(tokenizer)`，导致 128 输入耗时 `5.6s`；改为启动时缓存词表大小后立即恢复至 `117.8 ms`。 |
| **中低并发极快，某并发档位（如 `c=32`）TPOT 突然翻倍、吞吐倒退** | 引擎启动日志的 `cuda_graph_bs` 捕获上限 | **冲破 CUDA Graph 最大 Batch 回退 Eager 模式**：如 SGLang 默认 `cuda_graph_max_bs=24`，在 `c=32` 或 `12 rps` 突发波峰时跌回 PyTorch 动态发射，`TPOT` 翻 2–4 倍；需显式调大 `--cuda-graph-max-bs 64`。 |
| **开启 `--enforce-eager` 后稳态吞吐腰斩（慢 `2×` 以上）** | CPU 单核占用率、Nsight Systems timeline | **中小模型 CPU Kernel-launch Bound**：1.7B 单层 GPU 计算仅微秒级，逐算子 Python 发射使 GPU 大量空转等待 CPU；生产环境严禁开启 `--enforce-eager`，必须保持 CUDA Graph 常开。 |
| **吞吐尚未打满，但高并发下所有请求 TTFT 齐刷刷暴涨至数秒** | `num_requests_waiting` 与 `--max-num-seqs` | **序列准入预算卡死**：如 `c=32` 设 `--max-num-seqs 16`，半数请求在场外干等使 Goodput 暴跌 `88.8%`；应保证 `max-num-seqs` 不低于常态峰值并发。 |
| **长短混合负载下平均 TPOT 正常，但流式输出出现明显周期性卡顿** | `P95 Event ITL`（拆分短/长请求）与 `--max-num-batched-tokens` | **单步 Prefill Chunk 过大阻塞并发 Decode**：如 `batched_tokens=4096` 单步吞入整条 3072 输入，短请求 `P95 ITL` 飙至 `187 ms`；下调至 `1024~2048` 强制切块穿插即可压回 `<80 ms`。 |
| **长上下文高并发下 P99 E2E 突然跳涨数秒，且吞吐抖动** | `kv_cache_usage_perc` 是否触顶、`Δnum_preemptions_total > 0` | **静态 KV 池耗尽触发抢占重算**：如 `i2048 c=64, mem=0.75` 因 `8640 tok` 缺口触发 4 次抢占；上调 `--gpu-memory-utilization 0.90`、开启 Prefix Caching 或启用 KV 量化/卸载。 |
| **共享长前缀场景下冷启动比热启动少命中且 P95 TTFT 偏高** | 首批并发请求到达时序与 `Δcache_hit_tokens` | **并发冷启动竞态未命中**：首批 `c=8` 并发请求同时进入 Prefill 时，首条尚未写完缓存树，同批其余共享请求查表为空被迫重复计算；上线前对高频 System Prompt 做 Warmup 预热即可消除。 |

---

<a id="priority"></a>

## 2. 求职掌握度分级与知识依赖图谱

在完成两项单卡实测项目后，后续理论学习与面试复习按**岗位考察深度**划分为三个梯度（与第 4、5 节每个知识点的 `P0 / P1 / P2` 标签一一对应）：

- **P0（面试生死线 · 必须讲透原理、算清账目、结合项目实测作答）**：Transformer/GQA/RoPE 与显存核算、Prefill/Decode 访存与算力瓶颈、核心性能指标与 SLO/Goodput、KV Cache / PagedAttention / RadixAttention / Prefix Cache、Static / Continuous Batching / Chunked Prefill、vLLM 与 SGLang 架构差异、CUDA Graph 机制、BF16 数值特性与流式压测方法论。
- **P1（高频进阶加分项 · 理解底层机制与权衡，能手画架构图或读懂核心源码）**：CUDA C++ 与 GPU 硬件存储层次、FlashAttention / FlashInfer / Triton 算子与 Roofline 分析、Nano-vLLM / Mini-SGLang / vLLM V1 多进程与 Overlap Scheduling 源码、GPTQ / AWQ / Marlin 量化、推理引擎生态选型（TRT-LLM / LMDeploy）、投机解码（EAGLE/MTP）与结构化解码（FSM/XGrammar）、分布式并行（TP/DP/PP/EP）与通信（NCCL/RDMA/IB）、PD 分离与 Mooncake 缓存池化、容器监控与生产级推理网关（Prefix-aware 路由、限流熔断、Multi-LoRA）。
- **P2（技术视野拓展项 · 掌握核心概念、适用场景与硬件边界，不强求单卡实测）**：FP8 / FP4 原生低精度硬件约束、MoE 专家并行动态负载均衡（EPLB）、后训练与强化学习系统（verl / TRL / Megatron-Core 训练栈）。

```mermaid
flowchart LR
    A["模型结构与显存/指标核算 (A01-A04, G04, X09)"] --> B["KV 缓存与请求调度核心 (C01-C04, D01-D03, E01)"]
    B --> C["主流引擎架构与源码剖析 (B01-B04, X05, X11, X12)"]
    C --> D["GPU 硬件、算子与量化加速 (G01-G08, X04, X10, X13)"]
    D --> E["分布式并行、高速互联与 PD 分离 (E02, F01-F05, H01-H04, X14)"]
    E --> F["云原生容器、监控网关与生产高可用 (X06-X08, X15)"]
```

---

<a id="roadmap"></a>

## 3. 8 周纯知识点学习与复习时间安排

本时间表剥离了具体的服务器租用与压测执行步骤，**纯粹围绕 AI Infra 推理部署全栈知识点的理论推进、数学推导与源码/架构消化**编排，涵盖第 4 节全部 40 个基础单元（`A01–H04`）与第 5 节全部 15 个实战及求职补充单元（`X01–X15`）。

<a id="weekly-overview"></a>

### 3.1 8 周知识专题总览

| 周次 | 核心知识专题模块 | 涵盖知识点编号 | 本周核心掌握目标 |
| --- | --- | --- | --- |
| **W1** | 模型架构、显存计算、性能指标与推理服务基础 | 第1节、`A01`、`A02`、`A04`、`B01`、`B04`、`C01`、`E01`、`E03`、`G02`、`G04`、`X01`、`X02`、`X09` | 吃透 GQA/MLA、Prefill/Decode、KV 显存公式、BF16 批处理数值特性、SSE 协议与核心延迟/Goodput 指标体系 |
| **W2** | 现代推理引擎架构、连续批处理与前缀缓存体系 | `B02`、`B03`、`C03`、`C04`、`D01`、`D02`、`X03`、`X12` | 掌握 Static vs Continuous Batching、RadixAttention vs Block-Hash Prefix Cache、闭环/开环压测统计学及主流推理框架生态对比 |
| **W3** | 分页显存管理、分块预填充调度与引擎异步流水 | `C02`、`D03`、`X11` | 深入 PagedAttention 页表映射与写时复制、抢占机制、Chunked Prefill 预算权衡、CUDA Graph 捕获边界与 CPU/GPU Overlap 调度 |
| **W4** | 模型量化原理、低精度格式与注意力算子后端 | `A03`、`G05`、`G06`、`G07`、`G08`、`X10` | 厘清 PTQ 量化数学本质，对比 GPTQ / AWQ / SmoothQuant / Marlin 内核及 FP8/FP4 硬件边界，掌握 FlashAttention 1-3 与 FlashInfer 原理 |
| **W5** | GPU 编程模型、高性能算子、Roofline 与轻量引擎源码 | `G01`、`G03`、`X04`、`X05`、`X13` | 掌握 CUDA 线程与存储层次、Tiling/Shared Memory、Triton 算子与 Roofline 模型，精读 Nano-vLLM / Mini-SGLang / vLLM V1 源码，掌握投机解码与结构化输出 |
| **W6** | 大模型分布式并行策略与集合通信底层 | `F01`、`F02`、`F03`、`F04`、`F05`、`H01`、`H02` | 精通 TP 行列切分、推理 DP、PP 流水气泡、MoE EP 路由及多维混合并行，手推四大集合通信原语与 NCCL Ring/Tree 拓扑机制 |
| **W7** | 高速网络互联、PD 分离、长上下文卸载与高级引擎特性 | `E02`、`E04`、`E05`、`H03`、`H04`、`X14` | 掌握 RDMA / GPUDirect RDMA / InfiniBand / RoCE 网络栈，吃透 PD 分离（DistServe/Mooncake）、RoPE 外推、多级 KV Offloading、MTP 与 EPLB |
| **W8** | 云原生部署、可观测性、生产级推理网关与全栈串讲 | `X06`、`X07`、`X08`、`X15`、`B05`、`B06`、`B07` | 掌握 GPU 容器化、Prometheus/Grafana 指标监控、K8s 编排、Prefix-aware 亲和路由、请求取消、Multi-LoRA、高可用限流及后训练系统视野 |

<a id="daily-schedule"></a>

### 3.2 每日知识点学习进度表

| 日程 | 学习知识点编号 | 当日核心理论与机制掌握要点 |
| --- | --- | --- |
| **W1-D1** | 第1节、`A04` | 请求全链路时间线、TTFT / TPOT / Event ITL / E2E / Goodput 精确定义与分位数统计陷阱 |
| **W1-D2** | `A01`、`X01` | 自回归语言模型前向推理链路、PyTorch Tensor 内存布局与 CUDA 异步执行机制 |
| **W1-D3** | `A02` | Decoder-only 结构（RMSNorm、SwiGLU、RoPE），MHA → MQA → GQA → MLA 演进与张量维度推导 |
| **W1-D4** | `E01`、`C01`、`G04` | Prefill（计算密集）与 Decode（访存密集）阶段特征，全量 KV Cache 与模型显存组成核算 |
| **W1-D5** | `E03`、`X09` | 解码采样策略（Greedy / Top-k / Top-p / Temperature），FP16 vs BF16 数值结构与 Batch Invariance 非确定性根因 |
| **W1-D6** | `G02`、`B04` | NVIDIA GPU 硬件架构（SM、Warp、Tensor Core、GDDR6X vs HBM），Transformers `generate` 与 Cache 对象抽象 |
| **W1-D7** | `B01`、`X02` | LLM 在线服务请求生命周期、HTTP 长连接、OpenAI 兼容接口协议与 SSE 异步流式传输机制 |
| **W2-D1** | `D01`、`D02` | Static Batching 的 Padding/木桶等待缺陷，Continuous Batching（Orca 迭代级动态增删序列）核心原理 |
| **W2-D2** | `B02` | vLLM 整体架构演进（V0 到 V1 架构解耦）、核心模块职责划分与静态显存池预分配机制 |
| **W2-D3** | `B03` | SGLang 运行时架构设计、轻量化调度器与面向复杂 Agent / 结构化提示词的系统定位 |
| **W2-D4** | `C04`、`C03` | Prefix Cache 跨请求复用原理，vLLM 16-token Block Hash 与 SGLang 单 token Radix Tree（基数树）机制对比 |
| **W2-D5** | `X03` | 推理基准测试方法论：Closed-loop、Poisson Rate、Trace 回放的排队论差异及独立 Held-out 测试集防过拟合思想 |
| **W2-D6** | `X12` | 主流推理框架生态全景：vLLM / SGLang vs TensorRT-LLM / LMDeploy（TurboMind）vs llama.cpp 架构优劣与选型 |
| **W2-D7** | W1–W2 知识串联 | 串联“请求到达 → 分词 → 批调度 → 前缀匹配 → 显存池分配 → 流式输出”完整理论闭环 |
| **W3-D1** | `C02`（上） | PagedAttention 设计动机：传统连续 KV 显存的内外部碎片与过度预留痛点，OS 虚拟内存分页映射思想 |
| **W3-D2** | `C02`（下） | PagedAttention 块表（Block Table）、引用计数、写时复制（Copy-on-Write）与显存耗尽时的抢占（Swap vs Recompute） |
| **W3-D3** | `D03`（上） | Chunked Prefill 核心机理：长 Prompt 分块预填充如何消除 Prefill 对并发 Decode 的算力独占与队头阻塞 |
| **W3-D4** | `D03`（下） | 调度器双预算（`max_num_seqs` 准入控制与 `max_num_batched_tokens` 分块粒度）对 TTFT / ITL / Goodput 的帕累托权衡 |
| **W3-D5** | `X11`（上） | CUDA Graph 底层捕获与回放原理、动态 Shape 分档 Padding 策略、显存开销及超限回退 Eager 的性能悬崖机理 |
| **W3-D6** | `X11`（下） | 推理引擎 CPU 开销掩盖：Python GIL 瓶颈、ZMQ 多进程解耦以及 CPU 调度与 GPU 执行异步重叠（Overlap Scheduling） |
| **W3-D7** | W3 知识串联 | 复盘“KV 容量墙 vs 计算/调度带宽墙 vs CPU 发射墙”三类核心瓶颈的理论判据 |
| **W4-D1** | `A03` | 模型量化数学总论：对称/非对称量化、Scale/Zero-point、Per-tensor / Per-channel / Per-group 粒度与 W4A16 vs W8A8 分类 |
| **W4-D2** | `G05`、`G06` | GPTQ（近似二阶 Hessian 逐列误差补偿）与 AWQ（保护 1% 显著激活通道的等价缩放）算法原理对比 |
| **W4-D3** | `X12`（量化内核）、`A03` | W4A16 为什么能加速 Decode？深入 Marlin 混合精度 GEMM 内核原理、反量化开销与 SmoothQuant 激活异常值迁移 |
| **W4-D4** | `G07`、`G08` | 低精度浮点格式：FP8（E4M3 vs E5M2）与 FP4（NVFP4 Micro-scaling）表示范围、动态缩放及 Ampere/Hopper/Blackwell 硬件边界 |
| **W4-D5** | `X10`（上） | Attention 访存瓶颈与 Online Softmax 数学推导，FlashAttention V1 → V2 → V3 的 SRAM 分块（Tiling）与硬件异步演进 |
| **W4-D6** | `X10`（下） | FlashInfer 推理专用注意力库：Ragged Tensor、Paged KV Cache 寻址、Prefill/Decode 统一 Plan-Run 架构与 JIT 编译机制 |
| **W4-D7** | W4 知识串联 | 梳理不同 GPU 代际（3090 Ampere / A100 / H100 Hopper / B200 Blackwell）在精度与 Attention 后端上的最佳技术组合 |
| **W5-D1** | `G01` | CUDA C++ 编程模型核心：Host/Device 交互、Grid/Block/Thread 三级层次、Warp SIMT 执行与 Stream/Event 同步机制 |
| **W5-D2** | `G03` | 高性能 GPU 算子优化法则：全局内存合并访存（Coalescing）、Shared Memory 分块复用、Bank Conflict 规避、向量化读写与算子融合 |
| **W5-D3** | `X04` | Roofline 性能模型（算术强度、带宽上限与算力屋顶推导）、Triton 块级编程思想以及 Nsight Systems / Nsight Compute 分析方法 |
| **W5-D4** | `X05`（上） | Nano-vLLM（~1200 行）核心架构走读：`Sequence` 状态机、`BlockManager` 哈希块复用、`Scheduler` 与 `ModelRunner` 闭环 |
| **W5-D5** | `X05`（下） | Mini-SGLang（~5000 行）与 vLLM V1 核心架构走读：多进程 IPC、RadixCache 树管理、混合 Prefill/Decode 统一调度核心 |
| **W5-D6** | `X13` | 投机解码体系（Draft-Target / Medusa / EAGLE 接受率与高低并发收益反转边界）与结构化约束解码（Compressed FSM / XGrammar） |
| **W5-D7** | W5 知识串联 | 串联从高层 Python 请求对象到底层 Triton/CUDA Kernel 发射与显存块寻址的全栈代码调用链 |
| **W6-D1** | `F01` | 张量并行（TP）：Megatron 风格 MLP 与 Attention 的列切分（Column Parallel）和行切分（Row Parallel）及每层通信次数推导 |
| **W6-D2** | `F02`、`F03` | 推理数据并行（多副本无状态/有状态负载分发）与流水线并行（PP 层间切分、1F1B/Micro-batch 调度与 Bubble 气泡占比计算） |
| **W6-D3** | `F04` | 专家并行（EP）：MoE 稀疏路由机制、Top-K Gate、Token Dispatch 与 Combine 阶段的 All-to-All 通信特征 |
| **W6-D4** | `F05` | 多维混合并行策略设计：单机多卡与多机集群下 TP × PP × DP × EP 的组合法则（为什么 TP 优先放节点内 NVLink） |
| **W6-D5** | `H01` | 分布式集合通信原语手推：Broadcast、Reduce、AllReduce、AllGather、ReduceScatter、AllToAll 的数据流与带宽复杂度 |
| **W6-D6** | `H02` | NCCL 底层原理：Ring 算法（高带宽利用）与 Tree 算法（低延迟扩展）切换机制、通信与计算重叠（Overlap） |
| **W6-D7** | W6 知识串联 | 针对 70B Dense 模型与 671B MoE 模型，分别推演多机 8 卡 GPU 节点的并行切分与显存/通信账单 |
| **W7-D1** | `H03`、`H04` | 高性能网络互联：PCIe / NVLink / NVSwitch 节点内拓扑，RDMA 零拷贝内核旁路、GPUDirect RDMA 及 InfiniBand vs RoCE v2 对比 |
| **W7-D2** | `E02` | PD 分离（Prefill-Decode Disaggregation）核心架构：解决 P/D 干扰的动机、P/D 实例配比、KV Connector（Mooncake/NIXL）传输开销边界与 PP 的本质区别 |
| **W7-D3** | `X14` | 长上下文推理与多级 KV 存储工程：RoPE/YaRN 外推、Ring Attention / Ulysses 序列并行、GPU↔CPU↔SSD/Mooncake 分布式 KV 池化与卸载 |
| **W7-D4** | `E05`、`E04` | DeepSeek MTP（多 Token 预测模块推理验证）与 MoE EPLB（专家热点动态副本迁移与负载均衡）系统原理 |
| **W7-D5** | `X06` | AI 推理容器化工程：Docker 分层镜像构建、NVIDIA Container Toolkit 驱动透传原理、模型权重挂载与容器健康探针 |
| **W7-D6** | `X07` | 推理服务可观测性体系：Prometheus 数据模型（Counter/Gauge/Histogram 分桶聚合）、Grafana 监控大盘设计与线上排障链路 |
| **W7-D7** | W7 知识串联 | 串联跨节点分布式推理集群中“流量进入 → 网关调度 → P 节点计算 → RDMA 传 KV → D 节点流式解码”全链路架构 |
| **W8-D1** | `X08` | Kubernetes 大模型服务编排：Device Plugin GPU 调度、冷启动探针保护、滚动发布以及基于队列/KV 指标而非单纯 GPU 利用率的 HPA 扩缩容 |
| **W8-D2** | `X15`（上） | 生产级推理网关设计：Prefix-aware Routing（前缀缓存亲和路由）、客户端断连取消（Abort 回收 KV 块）与并发准入限流熔断 |
| **W8-D3** | `X15`（下） | 企业多租户高级特性：Multi-LoRA 动态加载与批量混合推理（Punica / S-LoRA 原理）、模型热预热与优雅停机（Graceful Drain） |
| **W8-D4** | `B05`、`B06`、`B07` | 训推一体视野选修：TRL 后训练范式（SFT/DPO/GRPO）、Megatron-Core 训练并行以及 verl（RLHF Rollout 推理引擎协同与权重同步） |
| **W8-D5** | 模块 A–D 总复盘 | 闭卷默写核心公式、架构框图与常见反直觉现象（如闭环 TTFT 假象、BF16 批次分叉、中等前缀共享 P95 抖动） |
| **W8-D6** | 模块 E–H & X 总复盘 | 模拟系统设计面试题（如“日均亿级 Token 的 RAG 长文档问答推理平台如何选型、调优与容灾”） |
| **W8-D7** | 求职冲刺总检 | 对照《简历项目总结与求职自测清单》逐项勾选验收，打磨 3 分钟项目陈述与 10 分钟底层深挖问答 |

---

<a id="theory"></a>

## 4. 核心理论与系统架构知识点详解（A–H 共 40 单元）

本节涵盖 AI Infra 知识体系的 40 个核心单元。所有参考资料均精选自**国内高质量中文技术总结（知乎高赞专栏、博客园深度连载、B站硬核技术 UP 主视频及中文开源讲义）**，不堆砌英文原版论文与官方英文文档，适合高效建立系统直觉与准备中文技术面试。

<a id="a"></a>

### A. 算法与模型原理

<a id="a01"></a>

#### A01 LLM 大语言模型
- **学习优先级：** P0 ｜ **对应周次：** W1
- **知识点介绍：** 自回归（Autoregressive）大语言模型将输入文本切分为 Token ID，经 Embedding 层、多层堆叠的 Decoder-only Transformer 层及 LM Head 投影得到词表维度的 Logits，循环采样生成下一个 Token。AI Infra 视角重点关注其参数规模、计算量（FLOPs）与显存带宽需求。
- **国内精选学习资源：**
  - [《动手学深度学习》中文版（注意力机制与 Transformer 章节）](https://zh-v2.d2l.ai/)：李沐团队编写的经典中文教材，配合代码快速建立自回归生成与矩阵维度直觉。
  - [ZOMI酱《AI Infra 开源中文讲义：大模型推理技术栈全景》](https://infrasys-ai.github.io/aiinfra-docs/00Summary/05InferStack.html)：从算力、存储、调度与服务视角俯瞰整个大模型推理工程栈。
  - [B站视频检索：李沐 Transformer 论文逐段精读与大模型基础](https://search.bilibili.com/all?keyword=%E6%9D%8E%E6%B2%90+Transformer+%E8%AE%BA%E6%96%87%E7%B2%BE%E8%AF%BB)：国内最经典的 Transformer 中文视频精讲，理清自注意力与自回归推理的数据流。
- **核心掌握与自测：** 手画出 `Token IDs → Embedding → N × Transformer Block → RMSNorm → LM Head → Logits → Next Token` 的完整张量形状变化，说清训练（并行算全序列 Loss）与推理（两阶段逐 Token 生成）的核心差异。

<a id="a02"></a>

#### A02 常见模型结构与 Attention 演进（MHA / GQA / MLA / MoE）
- **学习优先级：** P0 ｜ **对应周次：** W1
- **知识点介绍：** 现代主流开源大模型（Qwen3、Llama 3、DeepSeek）普遍采用 Pre-RMSNorm、SwiGLU FFN、RoPE 旋转位置编码；为缓解长文本与高并发下的 KV Cache 显存瓶颈，注意力层经历了 **MHA（多头）→ MQA（多查询共用 1 组 KV）→ GQA（分组共享 KV，如 Qwen3-1.7B 的 16Q/8KV）→ MLA（DeepSeek 低秩潜在向量压缩与矩阵吸收）** 的关键演进；FFN 层则发展出稀疏激活的 **MoE（混合专家）** 架构。
- **国内精选学习资源：**
  - [苏剑林（科学空间）：《缓存与效果的极限拉扯：从 MHA、MQA、GQA 到 MLA》](https://spaces.ac.cn/archives/10091)：国内公认最透彻的中文数学与直觉推导博客，一文彻底讲透四代 Attention 与 KV 压缩本质。
  - [知乎高赞专栏检索：DeepSeek-V3 / R1 架构拆解（MLA 矩阵吸收与 MoE 路由详解）](https://www.zhihu.com/search?type=content&q=DeepSeek+MLA+%E7%9F%A9%E9%98%B5%E5%90%B8%E6%94%B6+MoE+%E5%8E%9F%E7%90%86)：重点看国内算法工程师对 MLA 推理阶段如何把投影矩阵吸收进 Q/O 从而无需解压完整 KV 的图解。
  - [B站视频检索：一文看懂 MHA MQA GQA MLA 注意力机制演进](https://search.bilibili.com/all?keyword=MHA+MQA+GQA+MLA+%E6%B3%A8%E6%84%8F%E5%8A%9B%E6%9C%BA%E5%88%B6)：通过动画直观对比键值头共享方式及显存压缩比。
- **核心掌握与自测：** 根据 `config.json` 现场算出 GQA 模型的单 Token KV 字节数（如本项目核验 `Qwen3-1.7B` 为 `112 KiB/token`）；能口述 GQA 相比 MHA 省了什么、MLA 为什么能在省 KV Cache 的同时保持甚至超越 MHA 效果。

<a id="a03"></a>

#### A03 模型量化总论
- **学习优先级：** P1 ｜ **对应周次：** W4
- **知识点介绍：** 将高精度浮点（FP16/BF16）的权重、激活或 KV Cache 映射到低比特（INT8/FP8/INT4），以降低显存占用并缓解 Decode 阶段的显存带宽瓶颈。核心分类包括 **Weight-Only 量化（W4A16，如 GPTQ/AWQ，省权重带宽、计算时反量化回 FP16/BF16，最契合低中并发 Decode）** 与 **Weight-Activation 双量化（W8A8，如 SmoothQuant / FP8，可调用硬件 INT8/FP8 Tensor Core 加速大 Batch / 长 Prefill 计算）**。
- **国内精选学习资源：**
  - [博客园深度总结检索：《大模型量化技术全景解析：从 INT8/FP8 到 GPTQ/AWQ/SmoothQuant》](https://zzk.cnblogs.com/s?w=%E5%A4%A7%E6%A8%A1%E5%9E%8B%E9%87%8F%E5%8C%96+GPTQ+AWQ+SmoothQuant)：系统梳理对称/非对称量化公式、分组（Group-wise）缩放以及不同量化路线的适用工况。
  - [知乎高赞专栏检索：大模型推理量化综述 W4A16 与 W8A8 怎么选](https://www.zhihu.com/search?type=content&q=%E5%A4%A7%E6%A8%A1%E5%9E%8B%E9%87%8F%E5%8C%96+W4A16+W8A8+%E5%8E%9F%E7%90%86)：重点阅读工业界部署视角下为什么小 Batch 选 W4A16、大吞吐 Prefill 选 W8A8/FP8。
  - [B站视频检索：ZOMI酱 AIInfra 大模型量化原理与低比特推理](https://search.bilibili.com/all?keyword=ZOMI%E9%85%B1+%E5%A4%A7%E6%A8%A1%E5%9E%8B%E9%87%8F%E5%8C%96)：图文并茂讲解量化误差来源、异常值（Outlier）现象与硬件算子支持。
- **核心掌握与自测：** 估算 7B/8B 模型在 BF16 与 `INT4 (group_size=128)` 下的权重与 Scale/Zero-point 额外开销大小；解释为什么 W4A16 算力没变快甚至多了反量化指令，却依然能显著加速单卡 Decode。

<a id="a04"></a>

#### A04 推理性能指标与 SLO 优化方法论
- **学习优先级：** P0 ｜ **对应周次：** W1–W4
- **知识点介绍：** 围绕 `TTFT`、`TPOT`、`Event ITL`、`E2E`、`Output/Total Throughput` 与 `Goodput` 建立量化评估闭环。核心工程思想是识别不同负载（短对话、长文档 RAG、多轮共享前缀、突发到达流）下的主导瓶颈，并在吞吐与尾延迟（P95/P99）之间寻找满足业务 SLO 的最优工作点。
- **国内精选学习资源：**
  - [知乎高赞文章检索：大模型推理性能指标 TTFT TPOT ITL Goodput 与压测方法论](https://www.zhihu.com/search?type=content&q=%E5%A4%A7%E6%A8%A1%E5%9E%8B%E6%8E%A8%E7%90%86+TTFT+TPOT+ITL+Goodput)：结合国内云厂商压测实践，理解各项指标边界与常见统计误区。
  - [B站视频检索：AGITECH / 比尔森一撇 深入理解大模型推理性能优化与架构瓶颈](https://search.bilibili.com/all?keyword=%E5%A4%A7%E6%A8%A1%E5%9E%8B%E6%8E%A8%E7%90%86%E6%80%A7%E8%83%BD%E4%BC%98%E5%8C%96+TTFT+TPOT)：从宏观架构剖析计算墙、显存墙与调度延迟的成因。
- **核心掌握与自测：** 结合本文第 1 节与项目二 `p2-saturation` / `p2-scheduler` 实测曲线，口述为什么并发过高时 `Output tok/s` 还在涨而 `Goodput` 却开始下跌，以及为什么 `TPOT` 达标不代表 `ITL` 不卡顿。

---

<a id="b"></a>

### B. 架构：请求入口与训练/推理框架

<a id="b01"></a>

#### B01 LLM Serving / Server / Request 全生命周期
- **学习优先级：** P0 ｜ **对应周次：** W1
- **知识点介绍：** 在线推理服务并非简单套一层 Web 框架调 `model.generate()`，而是由 **API Server（HTTP/SSE 接入、鉴权、Chat Template 渲染与异步分词）→ 进程间队列（如 ZMQ）→ Engine Core（Waiting/Running 队列调度、块分配）→ GPU Worker（前向计算与采样）→ Detokenizer 流式增量回传** 组成的高并发流水线。
- **国内精选学习资源：**
  - [知乎专栏检索：图解大模型推理服务请求生命周期（从 HTTP 请求到 Token 流式输出）](https://www.zhihu.com/search?type=content&q=vLLM+%E8%AF%B7%E6%B1%82%E7%94%9F%E5%91%BD%E5%91%A8%E6%9C%9F+API+Server+Scheduler+Worker)：梳理请求进入推理引擎后的状态流转与多进程协作。
  - [博客园技术文章检索：大模型在线推理服务架构拆解与流式增量解码](https://zzk.cnblogs.com/s?w=vLLM+%E6%95%B4%E4%BD%93%E6%9E%B6%E6%9E%84+LLMEngine+%E8%AF%B7%E6%B1%82)：适合厘清前端协议层与后端 GPU 执行层的解耦设计。
- **核心掌握与自测：** 画出一条请求从客户端 `POST /v1/completions` 到收到 `[DONE]` 经历的所有组件，指出客户端排队、服务端 Waiting 队列与 GPU Batch 执行分别发生在哪一段。

<a id="b02"></a>

#### B02 vLLM 推理引擎架构
- **学习优先级：** P0 ｜ **对应周次：** W1–W4
- **知识点介绍：** 当前工业界最主流的通用高吞吐开源推理引擎。核心支柱包括 PagedAttention 分页缓存、Continuous Batching、默认开启的 Chunked Prefill 与 Automatic Prefix Caching；演进至 **vLLM V1 架构**后，彻底将 API/分词前端与 `EngineCore` 多进程隔离，统一了 Prefill 与 Decode 调度表示（不再硬拆两套调度分支），并大幅简化了 CPU 开销与分段 CUDA Graph 捕获。
- **国内精选学习资源：**
  - [B站视频检索：比尔森一撇 vLLM 推理优化从入门到精通（内部原理、KV Cache、PagedAttention）](https://search.bilibili.com/all?keyword=vLLM+%E6%8E%A8%E7%90%86%E4%BC%98%E5%8C%96+%E5%86%85%E9%83%A8%E5%8E%9F%E7%90%86+PagedAttention)：通过动画与代码走读直观拆解 vLLM 内存与调度核心。
  - [知乎高赞专栏检索：vLLM V1 架构深度解析（对比 V0 做了哪些核心重构）](https://www.zhihu.com/search?type=content&q=vLLM+V1+%E6%9E%B6%E6%9E%84+%E6%BA%90%E7%A0%81%E8%A7%A3%E6%9E%90)：必读！面试常问 vLLM V1 相比早期 V0 架构解决了什么 CPU 瓶颈（多进程 ZMQ、统一 Token 预算调度、零开销前缀缓存）。
- **核心掌握与自测：** 结合项目二 `vllm==0.11.2`（V1 Engine）实测体验，讲清 `--gpu-memory-utilization`、`--max-num-seqs`、`--max-num-batched-tokens`、`--enable-prefix-caching`、`--enforce-eager` 五个核心参数在引擎内部具体控制哪一个模块。

<a id="b03"></a>

#### B03 SGLang 推理运行时架构
- **学习优先级：** P0 ｜ **对应周次：** W1–W2
- **知识点介绍：** LMSYS 团队推出的新一代高性能推理引擎，以 **RadixAttention（基于基数树的自动动态 KV 缓存复用）**、**Zero-overhead Overlap Scheduling（CPU 调度与 GPU 计算高度重叠）** 以及 **基于压缩有限状态机 / XGrammar 的极速结构化输出** 著称，在多轮对话、复杂 Agent 工作流及中低并发低延迟解码上表现极为突出。
- **国内精选学习资源：**
  - [知乎专栏原文：《SGLang：LLM 推理引擎发展新方向》](https://zhuanlan.zhihu.com/p/711378550)：系统剖析 SGLang 的诞生背景、RadixAttention 缓存树以及相比早期 vLLM 的架构演进亮点。
  - [博客园技术专栏检索：vLLM 与 SGLang 架构对比及压测性能深度剖析](https://zzk.cnblogs.com/s?w=SGLang+vLLM+RadixAttention+%E5%AF%B9%E6%AF%94)：对照阅读国内开发者的跨框架实测分析，印证本项目一的实验发现。
- **核心掌握与自测：** 结合项目一实测数据，客观对比 SGLang 与 vLLM 的各自优势区间（为何 `c≤16` 及 `89%` 共享长前缀下 SGLang 吞吐更高，而默认配置在 `c=32` / `12 rps` 及无缓存长输入下 vLLM 尾延迟与稳态扩展性更稳）。

<a id="b04"></a>

#### B04 Hugging Face Transformers（推理生成链路与 Trainer 边界）
- **学习优先级：** P0 ｜ **对应周次：** W1–W2
- **知识点介绍：** 模型生态的事实标准库，提供 `AutoTokenizer`、`AutoModelForCausalLM` 与 `model.generate()` 同步批量推理能力（含 `DynamicCache` / `StaticCache`）。适合算法原型验证、离线小批量评估与统一权重/分词标准，但原生缺乏跨请求的 Continuous Batching 与分页 KV 内存池管理，不宜直接裸跑高并发在线服务。
- **国内精选学习资源：**
  - [知乎专栏检索：HuggingFace Transformers `model.generate` 源码逐行解析与 KV Cache 实现](https://www.zhihu.com/search?type=content&q=Transformers+model.generate+%E6%BA%90%E7%A0%81%E8%A7%A3%E6%9E%90+past_key_values)：搞清 `prepare_inputs_for_generation`、`past_key_values` 追加以及 Padding Mask 在离线 Batch 推理中的运作细节。
  - [博客园文章检索：从原生 Transformers 推理痛点看为什么需要 vLLM](https://zzk.cnblogs.com/s?w=Transformers+generate+KV+Cache+%E6%8E%A8%E7%90%86)：理解项目一中 `hf` 离线固定 Batch（`538 tok/s`）与在线串行服务（`35.6 tok/s`）为何与现代推理引擎相差 60 倍。
- **核心掌握与自测：** 能解释离线 `model.generate` 做 Left-Padding 批处理的必要性（Causal LM 自回归续写必须右对齐最后一个有效输入 Token），并说明其在生产在线场景的三大局限。

<a id="b05"></a>

#### B05 verl（RLHF / 后训练训推协同框架）
- **学习优先级：** P2 ｜ **对应周次：** W8（选修视野）
- **知识点介绍：** 字节跳动开源的大模型强化学习（RLHF / PPO / GRPO）后训练系统（HybridFlow 实现）。对推理部署工程师而言，核心看点在于 **RL 训练中的 Rollout 采样阶段本质上就是高吞吐离线批量推理**——`verl` 底层直接集成 vLLM 或 SGLang 作为采样引擎，并在每步策略更新后把训练侧（FSDP/Megatron）的新权重高速重分片同步（Weight Resharding）给推理引擎。
- **国内精选学习资源：**
  - [知乎高赞专栏检索：verl（HybridFlow）架构深度解读——RLHF 中的训推混合部署与权重同步](https://www.zhihu.com/search?type=content&q=verl+HybridFlow+vLLM+Rollout+%E6%9E%B6%E6%9E%84)：重点看推理引擎在后训练系统中如何与训练引擎共享或分离 GPU 资源。
  - [B站视频检索：大模型强化学习框架 verl 原理与架构精讲](https://search.bilibili.com/all?keyword=verl+%E5%BC%BA%E5%8C%96%E5%AD%A6%E4%B9%A0+%E6%9E%B6%E6%9E%84)：快速建立“训推一体”工程视野，应对大厂 AI Infra 面试官关于 RL 推理加速的拓展提问。
- **核心掌握与自测：** 画出 `Actor Rollout (vLLM/SGLang 推理生成) → Reward/Advantage 计算 → Policy Update (训练更新) → 显存释放/权重重分片同步` 的闭环流程。

<a id="b06"></a>

#### B06 TRL（后训练算法工具库）
- **学习优先级：** P2 ｜ **对应周次：** W8（选修视野）
- **知识点介绍：** 基于 Transformers 生态封装的轻量级对齐与微调库，包含 `SFTTrainer`、`DPOTrainer`、`GRPOTrainer`。它属于单机或常规数据并行层面的算法训练封装，不同于 `verl` / `Megatron` 等大规模分布式系统引擎。
- **国内精选学习资源：**
  - [知乎专栏检索：一文讲清大模型后训练 SFT、DPO 与 GRPO 的区别与工程开销](https://www.zhihu.com/search?type=content&q=SFT+DPO+GRPO+%E5%8C%BA%E5%88%AB+%E6%98%BE%E5%AD%98)：站在 Infra 角度搞懂不同后训练算法场上同时驻留几个模型（Actor/Ref/Critic/Reward）及其显存账单。
- **核心掌握与自测：** 能用三句话区分 SFT（监督微调）、DPO（离线偏好对齐，无需在线 Rollout）与 GRPO（在线采样组内相对优势，极度依赖 vLLM 加速采样）的计算特征。

<a id="b07"></a>

#### B07 Megatron-LM / Megatron-Core
- **学习优先级：** P2 ｜ **对应周次：** W8（选修视野，其 TP/PP 思想见 F 组）
- **知识点介绍：** NVIDIA 主导的超大规模 Transformer 分布式训练核心库，开创了工业界标准的 1D 张量并行（Column/Row Parallel Linear）、流水线并行（1F1B Interleaved Schedule）、序列并行（SP/CP）与 MoE 专家并行范式。vLLM 与 SGLang 中的多卡 TP 切分逻辑均直接继承自 Megatron 范式。
- **国内精选学习资源：**
  - [知乎高赞专栏检索：猛猿《前面de算法》——图解 Megatron-LM 模型并行与源码解读系列](https://www.zhihu.com/search?type=content&q=%E7%8C%9B%E7%8C%BF+%E5%9B%BE%E8%A7%A3%E5%BC%A0%E9%87%8F%E6%A8%A1%E5%9E%8B%E5%B9%B6%E8%A1%8C+Megatron)：国内公认最清晰、配图最硬核的中文 Megatron 并行系列专栏。
  - [ZOMI酱《AI Infra 开源中文讲义：大模型分布式训练技术栈》](https://infrasys-ai.github.io/aiinfra-docs/)：快速建立大规模分布式训练与推理并行同源性的宏观认知。
- **核心掌握与自测：** 理解为什么推理部署工程师无需深究 Megatron 的反向传播梯度归约细节，但必须完全吃透其前向传播中的权重行列切分与 AllReduce 同步位置。

---

<a id="c"></a>

### C. 架构：KV Cache 管理

<a id="c01"></a>

#### C01 KV Cache 核心机制
- **学习优先级：** P0 ｜ **对应周次：** W1、W3
- **知识点介绍：** 自回归生成第 $t$ 个 Token 时，由于因果掩码（Causal Mask）存在，前 $t-1$ 个历史 Token 的 Key 和 Value 向量完全不会改变。将其缓存在显存中，可把每步 Decode 的 Attention 计算量从 $O(t^2)$ 降至 $O(t)$（矩阵-向量乘 GEMV / 窄矩阵乘），代价是计算形态从算力受限转为**显存带宽受限（Memory-bound）**，且 KV 显存随并发与序列长度线性膨胀。
- **国内精选学习资源：**
  - [知乎高赞文章检索：大模型推理加速核心——一文彻底搞懂 KV Cache 原理与显存计算](https://www.zhihu.com/search?type=content&q=%E5%A4%A7%E6%A8%A1%E5%9E%8B%E6%8E%A8%E7%90%86+KV+Cache+%E5%8E%9F%E7%90%86+%E6%98%BE%E5%AD%98%E8%AE%A1%E7%AE%97)：图文拆解有/无 KV Cache 时每步 Q/K/V 矩阵乘法的维度变化。
  - [B站视频检索：ZOMI酱 大模型推理 KV Cache 原理与显存瓶颈分析](https://search.bilibili.com/all?keyword=ZOMI%E9%85%B1+KV+Cache+%E5%A4%A7%E6%A8%A1%E5%9E%8B%E6%8E%A8%E7%90%86)：配合动画彻底理清以空间换时间的底层逻辑。
- **核心掌握与自测：** 结合项目一 `P1-01` 离线实测（`bs=16` 开启 KV Cache 加速 **6.24×**，而 `bs=1` 极短序列关闭缓存反而快 `0.12s`），在面试中讲出这一边界现象背后的算力冗余与张量拼接开销机理。

<a id="c02"></a>

#### C02 PagedAttention（分页注意力与块级显存管理）
- **学习优先级：** P0 ｜ **对应周次：** W3、W5
- **知识点介绍：** 借鉴操作系统虚拟内存分页机制，将物理显存池划分为固定大小的 **Physical KV Block**（如每块存 16 个 Token），为每条请求维护一张 **Block Table（逻辑块 → 物理块映射表）**。按需动态分配物理块，将传统连续预分配高达 60%–80% 的显存浪费压缩至 `<4%`（仅最后一个未满块存在微小内部碎片），并天然支持基于引用计数与写时复制（Copy-on-Write）的物理块共享。**注意：PagedAttention 解决的是显存利用率与高并发容量问题，并没有减少单序列 Attention 的浮点计算复杂度。**
- **国内精选学习资源：**
  - [知乎高赞专栏检索：vLLM 核心技术 PagedAttention 原理与源码深度拆解](https://www.zhihu.com/search?type=content&q=PagedAttention+vLLM+%E5%8E%9F%E7%90%86+%E6%BA%90%E7%A0%81%E8%A7%A3%E6%9E%90)：精读逻辑块、物理块池、Block Table 寻址以及 Swap / Recompute 两种抢占恢复策略的优劣对比。
  - [博客园系列文章检索：从操作系统虚拟内存到 vLLM PagedAttention 内存管理](https://zzk.cnblogs.com/s?w=PagedAttention+BlockManager+%E5%8E%9F%E7%90%86)：配合数据结构图理解 Free Block Queue 与引用计数的生命周期。
  - [B站视频检索：动画图解 vLLM PagedAttention 是如何消灭显存碎片的](https://search.bilibili.com/all?keyword=PagedAttention+%E5%8E%9F%E7%90%86+%E5%8A%A8%E7%94%BB)：直观掌握非连续物理块在 Attention Kernel 中如何按表读取。
- **核心掌握与自测：** 手画两条共享前 32 个 Token（2 个 16-token Block）随后各自续写不同内容的请求，画出它们的 Block Table 指针、引用计数变化以及触发新块分配的过程；解释 vLLM V1 为什么默认更倾向 Recompute 而非 PCIe Swap。

<a id="c03"></a>

#### C03 RadixAttention（基数树动态缓存管理）
- **学习优先级：** P0 ｜ **对应周次：** W2、W3
- **知识点介绍：** SGLang 的标志性缓存架构。不同于仅在请求运行期保留 KV 块，RadixAttention 在 GPU 显存中维护一棵 **Radix Tree（压缩前缀树，边上可承载一整段连续 Token 序列）**，请求结束后其 KV 缓存并不立即销毁，而是留在树中按 **LRU（最近最少使用）** 策略动态保留与叶子驱逐，支持多轮对话、Few-shot、树状思维链（Tree-of-Thought）等复杂前缀拓扑的细粒度自动匹配。
- **国内精选学习资源：**
  - [知乎高赞文章检索：SGLang RadixAttention 原理与 RadixCache 源码逐行解读](https://www.zhihu.com/search?type=content&q=SGLang+RadixAttention+RadixCache+%E6%BA%90%E7%A0%81)：重点看树节点的分裂（Split）、前缀匹配（Match Prefix）、引用加锁保护（Lock Ref）与 LRU 叶子节点递归淘汰逻辑。
  - [博客园文章检索：Mini-SGLang / SGLang 中的 RadixKV Cache 设计剖析](https://zzk.cnblogs.com/s?w=RadixAttention+RadixCache+SGLang)：通过精简代码实现彻底掌握树结构如何映射到 GPU Token 槽位池。
- **核心掌握与自测：** 手画插入三条请求 `[A,B,C,D]`、`[A,B,E,F]`、`[A,B,C,G]` 后 Radix Tree 的节点分裂形态，并结合项目一 `p1-cache` 解释为何 SGLang 在 `prefix-0` 也能顺手零散命中 `31` 个开头相同 Token。

<a id="c04"></a>

#### C04 Prefix Cache（自动前缀缓存复用）
- **学习优先级：** P0 ｜ **对应周次：** W2、W3
- **知识点介绍：** 在系统提示词（System Prompt）、Agent 工具说明书、长文档多问及多轮对话场景中，跨请求复用完全一致的前缀 Token KV 状态，**直接跳过命中部分的 Prefill 矩阵计算并共享同一份物理 KV 显存**。在 vLLM 中通过 **级联 Block Hash**（`hash(前序块 hash, 当前 16 个 token IDs)`）实现 $O(1)$ 块查表复用。
- **国内精选学习资源：**
  - [知乎高赞文章检索：vLLM Automatic Prefix Caching（APC）块哈希实现原理与 RadixAttention 对比](https://www.zhihu.com/search?type=content&q=vLLM+Automatic+Prefix+Caching+Block+Hash+%E5%8E%9F%E7%90%86)：厘清级联哈希如何保证“只有从第 0 个 Token 起完全连续一致的前缀才会被命中”（防止句中局部片段位置编码 RoPE 错位）。
  - [博客园技术总结检索：大模型推理 Prefix Caching 性能优化与生产最佳实践](https://zzk.cnblogs.com/s?w=vLLM+Prefix+Caching+%E5%91%BD%E4%B8%AD%E7%8E%87)：学习提示词结构设计（固定内容置顶、动态时间戳后置）对线上命中率的决定性影响。
- **核心掌握与自测：** 面试必考题：“如果两段 Prompt 中间有一段 1000 字完全相同，但开头第 1 个词不同，Prefix Cache 能直接复用中间那 1000 字的 KV Cache 吗？为什么？”（答：不能直接复用，因为 Causal Attention 依赖前序上下文，且 RoPE 旋转位置编码与绝对位置索引绑定）。

---

<a id="d"></a>

### D. 架构：Server 请求调度

<a id="d01"></a>

#### D01 Static Batching（静态批处理）
- **学习优先级：** P0 ｜ **对应周次：** W2
- **知识点介绍：** 传统深度学习推理采用请求级组批（Request-level Batching）：凑齐一个固定 Batch 的请求同时送入 GPU，所有请求必须一起等批次内**输入最长**的做 Padding、等**输出最长**的生成到最后一个 Token 后，整批才统一释放并接纳新请求，造成严重的 Padding 无效计算与尾部“木桶空转”。
- **国内精选学习资源：**
  - [知乎专栏原文：《从 continuous batching 到 vLLM 中的 batching》](https://zhuanlan.zhihu.com/p/688551989)：用极其清晰的时序对比图剖析静态批处理的计算气泡与动态批处理的演进路径。
- **核心掌握与自测：** 假设一个静态 Batch 内有 3 条请求，输出长度分别为 `32`、`64`、`512`，算出 GPU 解码槽位的有效利用率（仅 $\frac{32+64+512}{3 \times 512} = 39.6\%$，超过 60% 算力槽位被浪费）。

<a id="d02"></a>

#### D02 Continuous Batching（连续批处理 / 迭代级调度）
- **学习优先级：** P0 ｜ **对应周次：** W2–W3
- **知识点介绍：** 源自经典系统 Orca 的 **Iteration-level Scheduling（迭代级调度）**。以每生成一个 Token 的单次前向迭代为调度周期：每步结束后，立即将刚生成 `EOS` 或达到 `max_tokens` 的请求移出 Batch 释放 KV 块，并从 Waiting 队列动态吸纳新请求加入下一轮迭代，配合 Ragged Tensor（无 Padding 拼接）彻底消灭尾部等待空闲。
- **国内精选学习资源：**
  - [知乎专栏原文：《从 continuous batching 到 vLLM 中的 batching》](https://zhuanlan.zhihu.com/p/688551989)：深入理解 Orca 选择性批处理（Selective Batching，即 Attention 按序列独立寻址、Linear 层把所有序列 Token 拍平拼接成二维矩阵统一做 GEMM）的关键技巧。
  - [B站视频检索：大模型推理核心技术 Continuous Batching 连续批处理动画详解](https://search.bilibili.com/all?keyword=Continuous+Batching+%E8%BF%9E%E7%BB%AD%E6%89%B9%E5%A4%84%E7%90%86+%E5%8E%9F%E7%90%86)：直观理解为什么不同长度序列不需要 Padding 就能合并跑 Linear 层矩阵乘法。
- **核心掌握与自测：** 解释“不同请求当前历史长度各不相同，Continuous Batching 是怎么把它们合在同一个 GPU Forward 里计算的？”（答：MLP / QKV Linear 层是逐 Token 独立映射，直接将所有活跃 Token 沿第 0 维拼接为 `[Total_Tokens, Hidden]` 做一次大 GEMM；唯独 Attention 层依赖各自历史上下文，交由 FlashAttention Varlen / FlashInfer Ragged Paged Kernel 通过 `cu_seqlens` 偏移数组和 `block_table` 分序列计算）。

<a id="d03"></a>

#### D03 Chunked Prefill（分块预填充与混合批调度）
- **学习优先级：** P0 ｜ **对应周次：** W3
- **知识点介绍：** 早期引擎采用“Prefill 优先”或“Decode 优先”互斥调度：每当插入一条几千字长请求做全量 Prefill 时，单步耗时高达数百毫秒，导致所有正在 Decode 的流式请求集体冻结卡顿（`ITL` 尖刺）。Chunked Prefill（源自 Sarathi-Serve 思想，vLLM V1 默认核心）将长 Prompt 切分为固定 Token 预算的若干小块，在**同一个迭代步内将“1 块 Prefill Chunk + 若干在途请求的 1-token Decode”拼接成统一 Hybrid Batch** 执行——既让计算密集的 Prefill 顺路搭上访存密集 Decode 搬运权重的便车（Piggybacking 提升算力利用率），又严格封顶了单步流式卡顿上限。
- **国内精选学习资源：**
  - [知乎高赞专栏检索：Sarathi-Serve 与 vLLM Chunked Prefill 原理及源码剖析](https://www.zhihu.com/search?type=content&q=Chunked+Prefill+vLLM+Sarathi+%E5%8E%9F%E7%90%86)：必读！透彻理解 Decode-maximal Piggybacking（搭便车提吞吐）与 ITL 尾延迟封顶的双重价值。
  - [博客园技术文章检索：vLLM 调度器 `max_num_batched_tokens` 与 Chunked Prefill 调优详解](https://zzk.cnblogs.com/s?w=Chunked+Prefill+max_num_batched_tokens+vLLM)：与本项目二 `p2-scheduler` 实测结论相互印证。
- **核心掌握与自测：** 结合项目二 `p2-scheduler`（`512 / 1024 / 2048 / 4096` 扫描）与 `p2-validate`（重压 `P95 ITL` 降 **38.4%**）实测数据，完整阐述 Chunked Prefill 块大小的折中规律，并说明它在什么极端场景下仍无法彻底消除干扰（引出 E02 的 PD 分离）。

---

<a id="e"></a>

### E. 架构：Engine 优化

<a id="e01"></a>

#### E01 Prefill 与 Decode 两阶段计算/访存特征
- **学习优先级：** P0 ｜ **对应周次：** W1
- **知识点介绍：**
  - **Prefill（预填充阶段）**：一次性并行输入全部 Prompt（设长 $S$），权重矩阵与形状为 $[B\cdot S, H]$ 的宽激活矩阵做 **GEMM（矩阵-矩阵乘）**，每搬运一次权重可复用 $B\cdot S$ 次乘加运算，算术强度极高，属于 **计算受限（Compute-bound）**，直接决定 `TTFT`。
  - **Decode（自回归解码阶段）**：每条序列每步仅输入 1 个新 Token，激活形状退化为 $[B, H]$，在低中并发（小 $B$）下退化为 **GEMV / 窄矩阵乘**，每次生成 1 个 Token 都必须将数 GB 模型权重与全量历史 KV Cache 从显存完整读入计算核心一次，算术强度极低，属于典型的 **显存带宽受限（Memory-bound）**，直接决定 `TPOT`（唯有当并发 $B$ 增大到越过 GPU 嵴点算术强度，如 RTX 3090 BF16 约 `~35–80+` 有效批大小时，才会逐渐转向 Compute-bound）。
- **国内精选学习资源：**
  - [B站视频检索：ZOMI酱 大模型推理 Prefill 和 Decoder 阶段详解与 Roofline 瓶颈分析](https://search.bilibili.com/all?keyword=ZOMI%E9%85%B1+Prefill+Decode+%E5%A4%A7%E6%A8%A1%E5%9E%8B%E6%8E%A8%E7%90%86)：中文讲解最透彻的两阶段硬件特征视频。
  - [知乎高赞专栏检索：大模型推理算力与带宽定量计算（为什么 Decode 是 Memory-bound）](https://www.zhihu.com/search?type=content&q=%E5%A4%A7%E6%A8%A1%E5%9E%8B%E6%8E%A8%E7%90%86+Prefill+Decode+Memory+bound+%E7%AE%97%E6%9C%AF%E5%BC%BA%E5%BA%A6)：手把手推导线性层 `2*M*N*K` FLOPs 与访存字节比值。
- **核心掌握与自测：** 现场手算 RTX 3090（BF16 Tensor Core 理论算力约 `71–142 TFLOPS` 视累加精度而定，显存带宽 `936 GB/s`）跑 `Qwen3-1.7B`（纯权重 `3.4 GB`）在 `bs=1` 下的理论极限解码速度上限（纯读权重理论极限约 $\frac{936\ \text{GB/s}}{3.4\ \text{GB}} \approx 275\ \text{tok/s}$，扣除 KV 读取、非矩阵算子与带宽效率后，实测 `vllm/sglang c=1` 达 `172–184 tok/s`，带宽利用率已达约 `63%–67%`！面试讲出这组核算直接拿满分）。

<a id="e02"></a>

#### E02 PD 分离（Prefill–Decode Disaggregation）
- **学习优先级：** P1 ｜ **对应周次：** W7
- **知识点介绍：** 尽管 Chunked Prefill 缓解了混部卡顿，但在超长上下文与严苛低延迟 SLO 下，同卡混部仍面临两个根本矛盾：① 长 Prefill 切块会拉长自身 TTFT，不切块又恶化 Decode ITL；② Prefill 需要**高算力密度 GPU / 低 TP**，而 Decode 需要**大显存高带宽 GPU / 大 Batch EP/DP**，合设无法独立按需扩缩容。**PD 分离（代表架构：DistServe、Mooncake）** 将集群拆为独立的 **Prefill 实例池** 与 **Decode 实例池**：请求先在 P 节点算完首字并生成 KV Cache，随后通过高速互联（NVLink / GPUDirect RDMA，由 Mooncake Transfer Engine 或 vLLM NIXL 驱动）将 KV 块零拷贝传输给 D 节点接管后续流式解码。**切忌将 PD 分离（按推理阶段解耦两个完整模型池，传 KV Cache）与 PP 流水线并行（按层切分同一个模型，传层间隐状态 Activation）混淆！**
- **国内精选学习资源：**
  - [知乎高赞专栏检索：从 DistServe 到 Kimi Mooncake——万字长文拆解大模型推理 PD 分离架构](https://www.zhihu.com/search?type=content&q=PD%E5%88%86%E7%A6%BB+DistServe+Mooncake+%E6%9E%B6%E6%9E%84%E8%A7%A3%E6%9E%90)：深入理解 P/D 资源配比、KV Cache 跨节点传输带宽账单及以 KVCache 为中心的调度思想。
  - [博客园技术长文检索：大模型推理加速 PD 分离痛点、KV 传输方案与架构选型](https://zzk.cnblogs.com/s?w=PD%E5%88%86%E7%A6%BB+Prefill+Decode+Mooncake)：了解工业界实际落地中常见的租约（Lease）死锁、异构 TP 重排与无 RDMA 网络退化问题。
  - [B站视频检索：Kimi Mooncake 与 DistServe 论文精读——大模型 PD 分离是如何炼成的](https://search.bilibili.com/all?keyword=PD%E5%88%86%E7%A6%BB+Mooncake+DistServe)：快速掌握面试必画的 P-Pool / Router / KV Store / D-Pool 架构图。
- **核心掌握与自测：** 算一笔 KV 传输账：对于 `Qwen3-1.7B`（`112 KiB/token`）或 `70B GQA`（`320 KiB/token`），一条 `4096` 输入请求的 KV Cache 有多大（分别为 `448 MiB` 与 `1.25 GiB`）？在 `10 Gbps` 普通万兆以太网（`~1.1 GB/s`）与 `200 Gbps` InfiniBand RDMA（`~23 GB/s`）上传输分别耗时多久（前者 `0.4s ~ 1.1s` 直接把 TTFT 拖垮，后者仅 `20 ~ 55 ms` 几乎无感）——以此证明为什么跨机 PD 分离强依赖高速 RDMA！

<a id="e03"></a>

#### E03 解码与采样策略（Sampling Strategies）
- **学习优先级：** P0 ｜ **对应周次：** W1
- **知识点介绍：** 模型输出词表维度 Logits 向量（如 Qwen3 为 `151,936` 维）后，通过 `Repetition/Frequency Penalty → Temperature 缩放 → Top-K 截断 → Top-P (Nucleus) 累加概率截断 → Softmax 多项式采样（或 Greedy Argmax）` 选出下一个 Token。在大 Batch 与大词表下，若在 PyTorch 原生层对 `[Batch, 151936]` 反复排序（`torch.sort`），采样本身就会成为不可忽视的 GPU 瓶颈（现代引擎如 FlashInfer 使用无需全排的双枢轴拒绝采样 Kernel 优化）。
- **国内精选学习资源：**
  - [知乎高赞文章检索：大模型生成采样参数全解析（Temperature、Top-K、Top-P、Min-P 与高性能采样算子）](https://www.zhihu.com/search?type=content&q=%E5%A4%A7%E6%A8%A1%E5%9E%8B+Temperature+Top-K+Top-P+%E9%87%87%E6%A0%B7%E5%8E%9F%E7%90%86)：既讲清各参数对概率分布锐度/多样性的数学影响，也了解工程实现中的词表排序开销。
- **核心掌握与自测：** 手写 15 行 PyTorch 代码实现 `Temperature + Top-K + Top-P` 过滤逻辑；解释为什么压测引擎极限系统性能时必须固定 `temperature=0` + `ignore_eos=True`。

<a id="e04"></a>

#### E04 EPLB（Expert Parallel Load Balancing 专家并行负载均衡）
- **学习优先级：** P2 ｜ **对应周次：** W7（选修视野）
- **知识点介绍：** 在 DeepSeek-V3 等大规模 MoE 模型采用专家并行（EP，不同卡放不同专家）部署时，线上真实流量往往呈现强烈的领域偏斜，导致少数“热门专家”所在 GPU 计算与 All-to-All 通信被打爆，其余 GPU 空等（木桶效应拉垮整批 TPOT）。**EPLB** 通过统计滑动窗口内的专家激活热度，为高热专家动态创建**冗余副本（Redundant Experts）**并重排各卡专家拓扑，将热点流量均摊到多张卡上。
- **国内精选学习资源：**
  - [知乎高赞专栏检索：DeepSeek 开源 EPLB 专家并行负载均衡算法与源码深度解读](https://www.zhihu.com/search?type=content&q=DeepSeek+EPLB+%E4%B8%93%E5%AE%B6%E5%B9%B6%E8%A1%8C+%E8%B4%9F%E8%BD%BD%E5%9D%87%E8%A1%A1)：DeepSeek 开源周核心项目中文拆解，看懂分层装箱（Hierarchical Load Balancing）与热迁移代价。
- **核心掌握与自测：** 说明为什么单卡或纯 TP 推理不存在跨卡专家负载不均问题，只有在多卡 EP（Expert Parallelism）大规模集群中才需要 EPLB，以及冗余专家付出的额外显存代价是什么。

<a id="e05"></a>

#### E05 MTP（Multi-Token Prediction 多 Token 预测与原生投机验证）
- **学习优先级：** P1 ｜ **对应周次：** W7（与 X13 投机解码联动）
- **知识点介绍：** 传统自回归模型每次仅预测 $t+1$ 一个位置；DeepSeek-V3 等模型在训练阶段引入轻量级 **MTP 模块**（串联附加单层 Transformer Head），利用主模型隐状态额外预测 $t+2$（甚至 $t+3$）位置的 Token。训练完成后，该 MTP 头既可丢弃做常规推理，也可直接留在推理引擎中充当**同源高接受率的原生草稿头（Native Draft Head）**，一次 Decode 验证 2–3 个 Token，保证与原模型输出分布严格数学等价（Lossless）。
- **国内精选学习资源：**
  - [知乎高赞专栏检索：DeepSeek-V3 Multi-Token Prediction（MTP）训练结构与推理投机加速详解](https://www.zhihu.com/search?type=content&q=DeepSeek+MTP+Multi-Token+Prediction+%E6%8E%A8%E7%90%86%E5%8A%A0%E9%80%9F)：看清因果链式 MTP 结构如何与 EAGLE 思想殊途同归，以及在 vLLM/SGLang 中的实际加速比。
- **核心掌握与自测：** 解释为什么 MTP 投机验证“不会降低生成质量”（目标主模型单步并行算出候选位置的真实分布并执行拒绝采样校验，最差情况退化为每步至少保底生成 1 个正确 Token）。

---

<a id="f"></a>

### F. 架构：并行策略

<a id="f01"></a>

#### F01 TP（Tensor Parallelism 张量并行）
- **学习优先级：** P1 ｜ **对应周次：** W6
- **知识点介绍：** 将**同一层内部**的权重矩阵切分到 $N$ 张 GPU 上协同计算单次前向：MLP 层第一层线性变换按**列切分**（`ColumnParallelLinear`，激活免通信直接过激活函数），第二层按**行切分**（`RowParallelLinear`，输出做一次 **AllReduce** 求和）；Attention 层按 Head 维度切分 Q/K/V（列切分，注意 GQA 下需满足 $H_{kv} \ge \text{TP}$ 或复制 KV 头），输出投影 `O_proj` 按行切分再做一次 **AllReduce**。每过一层 Transformer Block 需执行 **2 次同步 AllReduce**，不仅分摊了权重与 KV 显存，更聚合了多卡显存总带宽，**直接降低单请求 TPOT**，但极度依赖节点内高带宽低延迟互联（NVLink）。
- **国内精选学习资源：**
  - [知乎高赞专栏检索：猛猿《图解张量模型并行（Megatron-LM）》](https://www.zhihu.com/search?type=content&q=%E7%8C%9B%E7%8C%BF+%E5%9B%BE%E8%A7%A3%E5%BC%A0%E9%87%8F%E6%A8%A1%E5%9E%8B%E5%B9%B6%E8%A1%8C)：必读经典！为什么是“先列切再行切”而不是反过来（省去中间激活函数前的同步通信），一张图彻底记住。
  - [B站视频检索：ZOMI酱 分布式并行系列——张量并行 TP 原理与通信量计算](https://search.bilibili.com/all?keyword=ZOMI%E9%85%B1+%E5%BC%A0%E9%87%8F%E5%B9%B6%E8%A1%8C+TP)：手把手推导单层通信字节数与硬件拓扑约束。
- **核心掌握与自测：** 画出 MLP `先列切后行切` 的矩阵分块乘法图，证明为什么中间经过 GeLU/SwiGLU 非线性激活无需通信，算出 28 层模型跑一次单步 Decode 共触发多少次 AllReduce（$28 \times 2 = 56$ 次），并解释为什么通常不跨机器走以太网开大 TP。

<a id="f02"></a>

#### F02 DP（Data Parallelism 推理数据并行）
- **学习优先级：** P1 ｜ **对应周次：** W6
- **知识点介绍：** 与训练 DP 每步都要同步梯度完全不同，**推理侧的数据并行（Replica / Instance Parallelism）** 是在多张卡（或多组 TP 实例）上各自加载一份完整模型副本，彼此**零推理期梯度通信**，由上层负载均衡网关将不同用户的请求分发到不同副本，使**系统总吞吐（QPS/Goodput）随副本数近线性水平扩展**，但无法缩短单条请求的 `TPOT`，也装不下单卡放不下的超大模型（注：在 DeepSeek MoE 部署中，常采用 **Attention 层走 DP（避免跨卡 KV 切分与高频 AllReduce）、MoE 层走 EP** 的混合 Attention-DP 架构）。
- **国内精选学习资源：**
  - [知乎高赞文章检索：大模型推理中的 TP 与 DP 怎么选？吞吐与延迟权衡以及 DeepSeek Attention DP 解析](https://www.zhihu.com/search?type=content&q=%E5%A4%A7%E6%A8%A1%E5%9E%8B%E6%8E%A8%E7%90%86+TP+DP+%E9%80%89%E5%9E%8B+Attention+DP)：面试极高频考点——“我有 4 张卡跑一个单卡能装下的 7B 模型，该开 `4×DP` 还是 `1×TP4`？”
- **核心掌握与自测：** 清晰作答上述高频面试题：单卡装得下时，若目标是**最大化集群总吞吐 QPS** 选 `4×DP`（无每层 2 次 AllReduce 通信损耗与小矩阵切碎效率损失）；若目标是**极限压低单用户低并发下的首字 TTFT 与单字 TPOT**（聚合 4 卡算力与 4 倍显存带宽）或单卡 KV 池容量不够支撑超长上下文，则选 `TP2 / TP4`。

<a id="f03"></a>

#### F03 PP（Pipeline Parallelism 流水线并行）
- **学习优先级：** P1 ｜ **对应周次：** W6
- **知识点介绍：** 将模型的 $L$ 层沿深度方向切分到 $P$ 个设备 Stage 上（如 32 层切 4 卡，每卡负责连续 8 层），卡间只需点对点（P2P Send/Recv）传递层间单个隐状态张量（通信量远小于 TP 的每层两次 AllReduce），非常适合**跨节点无 NVLink / 低带宽 PCIe 环境下装载超大模型**。缺点是单请求串行流经各卡不能降低单请求延迟，且若并发 Micro-batch 不足会产生严重的**流水线空闲气泡（Pipeline Bubble）**。
- **国内精选学习资源：**
  - [知乎高赞专栏检索：猛猿《图解流水线并行（Pipeline Parallelism）》与推理 PP 适用场景](https://www.zhihu.com/search?type=content&q=%E7%8C%9B%E7%8C%BF+%E5%9B%BE%E8%A7%A3%E6%B5%81%E6%B0%B4%E7%BA%BF%E5%B9%B6%E8%A1%8C)：掌握 Stage 切分与 Micro-batch 流水排布图。
  - [博客园技术文章检索：vLLM 多机分布式推理中的 TP 与 PP 配置原理](https://zzk.cnblogs.com/s?w=vLLM+%E6%B5%81%E6%B0%B4%E7%BA%BF%E5%B9%B6%E8%A1%8C+PP+TP)：理解“机内走 TP（吃 NVLink）、跨机走 PP（省跨机带宽）”的黄金部署铁律。
- **核心掌握与自测：** 画出 4 Stage、4 Micro-batch 的推理前向流水时空图，标出首尾空闲气泡位置，并再次对比 **PP（按层切同一个请求，传 Activation）** 与 **PD 分离（按阶段拆两套完整权重，传全层 KV Cache）** 的本质区别。

<a id="f04"></a>

#### F04 EP（Expert Parallelism 专家并行）
- **学习优先级：** P1 ｜ **对应周次：** W6–W7
- **知识点介绍：** 针对 MoE 稀疏大模型（如 Qwen3-MoE、DeepSeek-V3 含 256 个路由专家，单总参数数百 GB 单机装不下，但每 Token 仅激活 8 个专家），将不同专家权重分散放置在不同 GPU 上。推理执行到 MoE 层时，通过一次 **All-to-All Dispatch** 将各卡 Token 发往目标专家所在 GPU 计算，算完后再通过一次 **All-to-All Combine** 发回原卡加权合并。
- **国内精选学习资源：**
  - [知乎高赞专栏检索：MoE 大模型推理并行策略详解（EP vs TP、All-to-All 通信瓶颈与 DeepEP）](https://www.zhihu.com/search?type=content&q=MoE+%E4%B8%93%E5%AE%B6%E5%B9%B6%E8%A1%8C+EP+All-to-All+%E6%8E%A8%E7%90%86)：理解为什么大专家数下对 MoE 层做 EP 比硬做 TP 切碎小矩阵高效得多，以及 All-to-All 低延迟通信为何成为核心瓶颈。
- **核心掌握与自测：** 手画 2 张卡、共 4 个专家、4 个输入 Token 经过 Router 门控后的 `Dispatch (All-to-All) → Expert FFN → Combine (All-to-All)` 完整数据搬移路径。

<a id="f05"></a>

#### F05 多维混合并行策略设计
- **学习优先级：** P1 ｜ **对应周次：** W6–W7
- **知识点介绍：** 真实集群部署是计算、显存与互联拓扑的联合约束优化：常见组合包括 **Dense 大模型跨机 `机内 TP8 × 跨机 PP2 × 多副本 DP`**，以及 **MoE 超大模型 `Attention DP × MoE EP（或节点内小 TP + 跨节点大 EP）`**。
- **国内精选学习资源：**
  - [B站视频检索：ZOMI酱 分布式并行系列——大模型多维混合并行策略与集群拓扑映射](https://search.bilibili.com/all?keyword=ZOMI%E9%85%B1+%E6%B7%B7%E5%90%88%E5%B9%B6%E8%A1%8C+%E5%A4%A7%E6%A8%A1%E5%9E%8B)：系统建立“通信频次最高、数据量最大的并行维度绑定最快物理链路”的设计直觉。
  - [知乎高赞文章检索：大模型并行技术全景图（DP、TP、PP、EP、SP 的通信量与显存对比表）](https://www.zhihu.com/search?type=content&q=%E5%A4%A7%E6%A8%A1%E5%9E%8B%E5%B9%B6%E8%A1%8C%E6%8A%80%E6%9C%AF%E5%85%A8%E6%99%AF%E5%9B%BE+DP+TP+PP+EP)：背诵面试常考的各并行维度通信原语与优缺点速查表。
- **核心掌握与自测：** 给定 2 台 8×A100（机内 NVLink，机间普通 RoCE/以太网）共 16 卡服务器部署一个 BF16 权重达 `140 GB` 的 70B Dense 模型，给出最优推理并行方案（如每机 `TP=8` 独立跑一个完整 70B 副本，两机组成 `DP=2` 无跨机推理通信；若模型为 `260 GB` 单机装不下，则 `机内 TP=8 × 跨机 PP=2`）。

---

<a id="g"></a>

### G. 底层原理：GPU、算子、显存与精度

<a id="g01"></a>

#### G01 CUDA C++ 编程模型基础
- **学习优先级：** P1 ｜ **对应周次：** W5
- **知识点介绍：** 掌握 NVIDIA GPU 异构编程的核心抽象：`Host (CPU)` 与 `Device (GPU)` 内存隔离、`__global__` Kernel 启动语法 `<<<Grid, Block, SharedMem, Stream>>>`、三级线程组织（`Thread → Warp (32 线程锁步 SIMT) → Thread Block → Grid`）、块内同步 `__syncthreads()` 以及异步 `cudaStream_t` 与精确计时 `cudaEvent_t`。
- **国内精选学习资源：**
  - [B站双语精讲课程：CUDA MODE 中英双语系统课程](https://www.bilibili.com/video/BV1bc6tBoE8q/)：社区公认最贴近现代 PyTorch 与大模型算子开发的实战 GPU 编程课。
  - [知乎高赞专栏检索：谭升 / BBuf CUDA 编程入门与性能优化系列笔记](https://www.zhihu.com/search?type=content&q=CUDA%E7%BC%96%E7%A8%8B+%E7%BA%BF%E7%A8%8B%E6%A8%A1%E5%9E%8B+Warp+Shared+Memory)：国内极受欢迎的中文 CUDA 体系化图文笔记。
- **核心掌握与自测：** 手写 CUDA Vector Add 与块内规约（Warp Shuffle / Shared Memory Reduction）核心代码，解释为什么不能直接用 Python `time.time()` 测单次异步 CUDA Kernel 耗时（必须 `cudaEventRecord` 或 `torch.cuda.synchronize()`）。

<a id="g02"></a>

#### G02 GPU 硬件架构与存储金字塔
- **学习优先级：** P0 ｜ **对应周次：** W1、W5
- **知识点介绍：** 理解 GPU 芯片内部计算单元与多级存储带宽差距：流多处理器 **SM** 内含 Warp Scheduler、FP32/INT32 **CUDA Core**（标量通用算术）与 **Tensor Core**（专司矩阵乘累加 MMA，大模型推理主力算力）；存储层次从快到慢依次为 **Register（寄存器，线程私有，最快但超用会 Spill 到慢速 Local Memory）→ Shared Memory / L1 Cache（片上 SRAM，TB/s 级超高带宽，Block 内共享，约百 KB 级）→ L2 Cache（全芯片共享，数 MB~数十 MB）→ Global Memory（片外显存，消费卡 RTX 3090 为 `24GB GDDR6X @ 936 GB/s`，数据中心卡 A100/H100 为 `HBM2e/HBM3 @ 2~3.35 TB/s`）**。
- **国内精选学习资源：**
  - [B站视频检索：ZOMI酱 AI芯片与 GPU 硬件架构深度剖析（SM、Tensor Core 与内存层次）](https://search.bilibili.com/all?keyword=ZOMI%E9%85%B1+GPU%E6%9E%B6%E6%9E%84+Tensor+Core)：把枯燥的硬件白皮书转化为直观中文架构图。
  - [知乎高赞文章检索：一文读懂 NVIDIA GPU 架构演进（Ampere / Ada / Hopper / Blackwell 核心差异）](https://www.zhihu.com/search?type=content&q=NVIDIA+GPU%E6%9E%B6%E6%9E%84+Ampere+Hopper+SM+SRAM+HBM)：重点掌握本项目使用的 RTX 3090（Ampere `sm_86`）与数据中心 A100（`sm_80`）、H100（Hopper `sm_90`）在显存带宽、NVLink 与 Tensor Core 精度上的硬边界。
- **核心掌握与自测：** 画出 GPU 五级存储金字塔（标注所属范围、容量量级与带宽量级），说清 Warp Divergence（分支发散）和 Occupancy（占用率）的含义。

<a id="g03"></a>

#### G03 高性能算子优化原理（GEMM / Fusion / Coalescing）
- **学习优先级：** P1 ｜ **对应周次：** W5
- **知识点介绍：** 大模型推理本质是由 GEMM/GEMV、Attention、RMSNorm、RoPE、SwiGLU 组成的算子流。核心优化手法包括：① **合并访存（Memory Coalescing）与 `float4` 向量化加载**（让同一 Warp 32 线程一次事务对齐读取连续 128 字节显存）；② **Shared Memory 分块（Tiling）与双缓冲流水（Double Buffering）**（把数据搬上片上 SRAM 反复复用，减少慢速 HBM 往返）；③ **算子融合（Kernel Fusion，如 Fused Add + RMSNorm、Fused SiLU + Mul）**（省去逐元素算子中间结果写回再读出 HBM 的冤枉带宽，并减少 Kernel Launch 次数）。
- **国内精选学习资源：**
  - [知乎高赞专栏检索：深入浅出 GPU GEMM 矩阵乘法优化（从朴素实现到 Shared Memory Tiling 与 Tensor Core）](https://www.zhihu.com/search?type=content&q=CUDA+GEMM+%E4%BC%98%E5%8C%96+Shared+Memory+Tiling+Bank+Conflict)：国内高性能算子岗必刷的经典练手路线。
  - [博客园硬核长文检索：CUDA 算子优化实战——合并访存、向量化、Warp 规约与算子融合](https://zzk.cnblogs.com/s?w=CUDA+%E5%90%88%E5%B9%B6%E8%AE%BF%E5%AD%98+Shared+Memory+%E7%AE%97%E5%AD%90%E4%BC%98%E5%8C%96)：适合掌握面试常考的 Shared Memory Bank Conflict 产生原因与 Padding 错位解法。
- **核心掌握与自测：** 能口述“为什么把 `Residual Add` 和 `RMSNorm` 融合成一个 Triton/CUDA Kernel 能提速？”（Memory-bound 逐元素算子，不融合需 2 读 1 写 + 1 读 1 写共 5 次显存流转，融合在寄存器/SRAM 内一次完成仅需 2 读 1 写，直接省掉 40% 显存带宽与 1 次 Kernel 发射）。

<a id="g04"></a>

#### G04 VRAM（GPU 显存组成与生命周期治理）
- **学习优先级：** P0 ｜ **对应周次：** W1、W3
- **知识点介绍：** 在线推理引擎的显存账单由五部分构成：`① 模型权重（静态常驻）+ ② CUDA Context / cuBLAS / FlashInfer 运行时上下文（约 0.5~1 GiB）+ ③ 峰值前向中间激活张量（与 max_num_batched_tokens 成正比）+ ④ CUDA Graph 私有内存池（随捕获的 Batch 档位数增长）+ ⑤ 预分配静态 KV Cache 显存池`。vLLM 启动阶段会先跑一次最大 Token 预算的 Dummy Profile Run 实测出 `①+②+③` 峰值，再把 `总显存 × gpu_memory_utilization - 实测峰值` 全部划给 `⑤` 并最后捕获 `④`。
- **国内精选学习资源：**
  - [知乎高赞文章检索：vLLM 启动显存分配全流程源码剖析（`determine_num_available_blocks` 是怎么算的）](https://www.zhihu.com/search?type=content&q=vLLM+%E6%98%BE%E5%AD%98%E5%88%86%E9%85%8D+profile_run+gpu_memory_utilization)：看完立懂为什么 vLLM 启动要先跑几秒 Profile，以及什么时候会报启动 OOM。
- **核心掌握与自测：** 结合项目二 `P2-02` 实测（`0.75 → 0.85 → 0.90` 精确对应 `130,624 → 152,688 → 163,712 tokens`），在面试中完整复述 vLLM 启动“探针测激活峰值 → 划拨静态 KV 块池 → 捕获 CUDA Graph”的三步显存规划逻辑。

<a id="g05"></a>

#### G05 GPTQ 权重量化
- **学习优先级：** P1 ｜ **对应周次：** W4
- **知识点介绍：** 经典的后训练 W4A16 权重量化算法（OBQ 的高效改进）。利用少量校准集样本统计每一层输入的近似二阶海森矩阵（$H = 2XX^T$），在按列（分块 Lazy Batch）将权重四舍五入量化为 INT4 的同时，利用逆海森矩阵把当前列产生的量化误差**动态补偿更新到尚未量化的剩余权重列上**，从而在 4-bit 下保持极低困惑度损失。
- **国内精选学习资源：**
  - [知乎高赞专栏检索：一文彻底看懂 GPTQ 量化数学推导与逐列误差补偿机制](https://www.zhihu.com/search?type=content&q=GPTQ+%E9%87%8F%E5%8C%96%E5%8E%9F%E7%90%86+Hessian+%E8%AF%AF%E5%B7%AE%E8%A1%A5%E5%81%BF)：略过繁琐矩阵求逆细节，重点抓住“量化一列、把误差摊给后面未量化列”的核心思想及 `desc_act`（按激活大小重排通道）对推理 Kernel 访存的影响。
- **核心掌握与自测：** 能说清 GPTQ 的校准过程在做什么，以及为什么开启 `desc_act=True` 虽然精度略好，但在部分推理算子中会因非连续通道索引导致推理速度略慢于标准顺序。

<a id="g06"></a>

#### G06 AWQ（Activation-aware Weight Quantization）
- **学习优先级：** P1 ｜ **对应周次：** W4
- **知识点介绍：** MIT 韩松团队提出的激活感知 W4A16 权重量化（MLSys 最佳论文）。核心洞察是：**权重并非同等重要，对应输入激活值幅值最大的那 0.1%~1% 显著通道（Salient Channels）一旦量化受损会毁掉模型精度**。AWQ 不做混合精度（避免硬件分支低效），而是对显著权重通道乘以放大系数 $s > 1$ 后再统一做 INT4 量化（同时将等价逆缩放 $1/s$ 融合吸收进前一层 RMSNorm/Linear 权重中），既大幅降低了关键通道的相对舍入误差，又不依赖反向传播与海森求逆，校准更快、泛化性更强，且硬件内存布局极度规整（配合 Marlin 内核速度极快）。
- **国内精选学习资源：**
  - [知乎高赞专栏检索：AWQ 量化原理深度解析——为什么保护 1% 激活异常通道就能无损 4-bit 量化](https://www.zhihu.com/search?type=content&q=AWQ+%E9%87%8F%E5%8C%96%E5%8E%9F%E7%90%86+GPTQ+%E5%AF%B9%E6%AF%94)：面试极高频对比题“GPTQ 和 AWQ 的核心原理区别是什么？生产上更推荐哪个？”的标准答案来源。
  - [B站视频检索：AWQ 论文精读与大模型 4-bit 推理加速原理](https://search.bilibili.com/all?keyword=AWQ+%E9%87%8F%E5%8C%96+%E8%AE%BA%E6%96%87%E7%B2%BE%E8%AF%BB)：15 分钟看懂等价通道缩放如何实现零运行时额外开销。
- **核心掌握与自测：** 对比回答 GPTQ（改未量化权重做海森误差补偿，易受校准集分布过拟合影响）与 AWQ（按激活幅值做等价通道缩放，不改权重语义、泛化好、完美契合 Marlin 高速 Kernel）的三点核心差异。

<a id="g07"></a>

#### G07 FP8 低精度计算与 KV Cache FP8
- **学习优先级：** P2 ｜ **对应周次：** W4
- **知识点介绍：** 8 位浮点格式，主用 **E4M3**（4 指数 3 尾数，精度更高，广泛用于前向推理权重、激活与 KV Cache）和 **E5M2**（5 指数 2 尾数，动态范围更大，多用于反向梯度）。相比 INT8，浮点指数位能天然更好地适应大模型长尾离群值分布。**硬件红线必须拎清**：原生 **FP8 Tensor Core（W8A8 FP8 GEMM 算力翻倍）仅在 Ada Lovelace（RTX 4090 / L40S，`sm_89`）、Hopper（H100/H800/H20，`sm_90`）及更新架构上支持**；本项目的 **RTX 3090（Ampere `sm_86`）不支持原生 FP8 Tensor Core**（在 3090 上只能跑 Weight-only 反量化或纯粹为了省一半显存容量的 KV Cache 存储压缩）。
- **国内精选学习资源：**
  - [博客园深度总结检索：FP8（E4M3 / E5M2）在大模型训练与推理中的数值原理与工程落地](https://zzk.cnblogs.com/s?w=FP8+E4M3+E5M2+%E5%A4%A7%E6%A8%A1%E5%9E%8B%E6%8E%A8%E7%90%86)：讲清 Per-tensor Static Scaling、Per-token/Per-channel Dynamic Scaling 与 DeepSeek 细粒度 Block/Tile-wise FP8 缩放。
  - [知乎高赞专栏检索：vLLM / SGLang FP8 W8A8 与 FP8 KV Cache 推理实战与硬件支持矩阵](https://www.zhihu.com/search?type=content&q=FP8+W8A8+KV+Cache+vLLM+Hopper+Ampere)：明确不同显卡架构上 FP8 的真实加速边界。
- **核心掌握与自测：** 比较 BF16、FP8 E4M3（最大值 `±448`）、INT8（`-128~127`）的数值表示差异，解释为什么需要 Scaling Factor，以及为什么在简历里写 RTX 3090 实验时绝不能宣称跑了“原生 FP8 Tensor Core 计算加速”。

<a id="g08"></a>

#### G08 FP4 / NVFP4 超低比特前沿
- **学习优先级：** P2 ｜ **对应周次：** W4（选修视野）
- **知识点介绍：** 4 位浮点数（如 E2M1，仅 16 个离散值），单靠全局缩放误差极大，必须配合硬件级 **Micro-scaling（微缩放块，如 NVIDIA Blackwell B200 原生支持的 NVFP4 / MXFP4，每 16 或 32 个元素配一个 FP8 缩放因子）** 才能在保持大模型精度的同时实现较 FP8 再翻倍的算力与带宽收益。
- **国内精选学习资源：**
  - [知乎高赞文章检索：Blackwell 架构 NVFP4 / MXFP4 微缩放低精度计算原理详解](https://www.zhihu.com/search?type=content&q=NVFP4+MXFP4+Blackwell+%E5%A4%A7%E6%A8%A1%E5%9E%8B%E6%8E%A8%E7%90%86)：作为前沿硬件视野储备，应对面试官关于下一代推理硬件趋势的探讨。
- **核心掌握与自测：** 说清传统软件 W4A16（INT4 存权重 + FP16 算矩阵乘，Ampere 3090 即可通过 Marlin 加速）与 Blackwell 原生硬件 W4A4 NVFP4 Tensor Core 的本质区别。

---

<a id="h"></a>

### H. 底层原理：通信与互联

<a id="h01"></a>

#### H01 常见集合通信原语（Collective Communication）
- **学习优先级：** P1 ｜ **对应周次：** W6
- **知识点介绍：** 分布式多卡推理的通信基石。必须彻底分清点对点（`Send / Recv`，用于 PP 层间传激活与 PD 分离传 KV）与四大核心集合通信原语：**`AllReduce`**（各卡数据规约求和后每卡都拿一份完整结果，用于 TP 行切分输出合并；数学上等价于 **`ReduceScatter + AllGather`** 两阶段组合）、**`AllGather`**（收集各卡分片拼成全量）、**`ReduceScatter`**（规约求和后各卡只拿属于自己的 $1/N$ 分片）、**`AllToAll`**（每张卡给其他每张卡发送各不相同的专属数据块，用于 MoE EP 的 Token 分发与回收）。
- **国内精选学习资源：**
  - [知乎高赞专栏检索：一文图解分布式集合通信原语（AllReduce / ReduceScatter / AllGather / AllToAll 带宽成本推导）](https://www.zhihu.com/search?type=content&q=%E5%9B%BE%E8%A7%A3+%E9%9B%86%E5%90%88%E9%80%9A%E4%BF%A1+AllReduce+ReduceScatter+AllGather+AllToAll)：看图即懂，务必记住 Ring-AllReduce 的通信量公式 $2\frac{N-1}{N}M$。
  - [B站视频检索：ZOMI酱 AI集群通信原语与 Ring-AllReduce 算法动画拆解](https://search.bilibili.com/all?keyword=ZOMI%E9%85%B1+%E9%9B%86%E5%90%88%E9%80%9A%E4%BF%A1+AllReduce)：配合分步动画手推 4 张卡经过 `N-1` 步 ReduceScatter + `N-1` 步 AllGather 完成总和同步的过程。
- **核心掌握与自测：** 拿一张纸画 4 张 GPU（每卡有 `[a0,a1,a2,a3]` 四个数），手推 `ReduceScatter`、`AllGather`、`AllReduce` 和 `AllToAll` 执行后的精确结果矩阵，并解释为什么推理 Decode 小数据包 AllReduce 受限于**通信延迟（Latency-bound）**，而大 Prefill AllReduce 受限于**链路带宽（Bandwidth-bound）**。

<a id="h02"></a>

#### H02 NCCL（NVIDIA 集合通信库）
- **学习优先级：** P1 ｜ **对应周次：** W6
- **知识点介绍：** NVIDIA 官方多卡多机通信运行时库，自动探测服务器物理拓扑（NVLink /NVSwitch / PCIe / P2P SHM / RDMA 网卡），构建最优的 **Ring（环状，大消息带宽利用率极高）** 或 **Tree（双二叉树，大卡数/小消息延迟 $O(\log N)$ 更低）** 通信通道，并通过 GPU SM 启动专用通信 Kernel 完成数据搬运与规约（注意：NCCL 通信 Kernel 本身也会占用少量 GPU SM，这也是极致的推理引擎追求计算-通信 Overlap 甚至 RDMA IBGDA 绕开 SM 占用的原因）。
- **国内精选学习资源：**
  - [博客园深度长文检索：深入浅出 NCCL 底层通信原理、拓扑探测、Ring/Tree 算法与环境变量调优](https://zzk.cnblogs.com/s?w=NCCL+%E9%80%9A%E4%BF%A1%E5%8E%9F%E7%90%86+Ring+Tree+%E6%8B%93%E6%89%91)：了解 `NCCL_DEBUG=INFO`、`NCCL_P2P_DISABLE`、`NCCL_IB_DISABLE` 等实际多卡排障必用环境变量。
  - [知乎高赞专栏检索：NCCL 源码与通信机制剖析（机内 NVLink/PCIe P2P 与机间网络协同）](https://www.zhihu.com/search?type=content&q=NCCL+%E5%BA%95%E5%B1%82%E5%8E%9F%E7%90%86+Ring+Tree+NVLink+PCIe)：应对面试多卡卡死/超时排障题。
- **核心掌握与自测：** 说清两张消费级 RTX 3090/4090 插在同一台主板上（无 NVLink 桥接器）跑 `TP=2` 时，NCCL 走的是什么物理通道（PCIe P2P 或通过主机共享内存 SHM 中转），带宽大概是多少（PCIe 4.0 x16 单向理论 `~32 GB/s`、实测 `~22–26 GB/s`，远低于 A100/H100 数百 GB/s 的 NVLink）。

<a id="h03"></a>

#### H03 RDMA 与 GPUDirect RDMA（GDR）
- **学习优先级：** P1 ｜ **对应周次：** W7
- **知识点介绍：** 传统 TCP/IP 跨机通信需经过操作系统的内核协议栈与多次 CPU 内存拷贝（`GPU 显存 → Host Pinned Memory → 内核 Socket Buffer → 网卡 NIC`），延迟高达数十至数百微秒且吃满 CPU。**RDMA（远程直接内存访问）** 实现内核旁路（Kernel Bypass）与硬件零拷贝；在此基础上，**GPUDirect RDMA（GDR）** 允许支持 RDMA 的智能网卡通过 PCIe Switch **直接读写本机 GPU 显存并直传远端 GPU 显存**（`GPU0 VRAM → PCIe Switch → RNIC ====== RNIC → PCIe Switch → GPU1 VRAM`），彻底免去主机内存绕行与 CPU 参与，是跨机 EP All-to-All 与跨机 PD 分离（Mooncake / NIXL）的生命线。
- **国内精选学习资源：**
  - [知乎高赞科普专栏检索：轩辕之风 / 硬核图解 RDMA 与 GPUDirect RDMA 数据路径全过程](https://www.zhihu.com/search?type=content&q=%E5%9B%BE%E8%A7%A3+RDMA+GPUDirect+RDMA+%E9%9B%B6%E6%8B%B7%E8%B4%9D)：国内写网络底层最通俗透彻的图文解析，一眼看懂传统 TCP 与 GDR 路径差了哪几次拷贝。
  - [博客园技术文章检索：GPUDirect P2P 与 GPUDirect RDMA 实现条件及 PCIe 拓扑要求](https://zzk.cnblogs.com/s?w=GPUDirect+RDMA+PCIe+Switch+nvidia-peermem)：理解为什么 GPU 和 RDMA 网卡挂在同一个 PCIe Switch 下性能最好（跨 NUMA / CPU Root Complex 会严重掉速！）。
- **核心掌握与自测：** 画出传统 TCP 跨机 GPU 通信路径 vs 开启 `nvidia-peermem` + 同 PCIe Switch 下的 GPUDirect RDMA 零拷贝路径，并指出 `nvidia-smi topo -m` 中 `PIX / PXB / PHB / NODE / SYS` 的优劣顺序。

<a id="h04"></a>

#### H04 InfiniBand（IB）与 RoCE v2 高速集群网络
- **学习优先级：** P1 ｜ **对应周次：** W7
- **知识点介绍：** **重要概念辨析：RDMA 是一种直接内存访问能力/编程语义（Verbs），而 InfiniBand 和 RoCE v2 是承载 RDMA 的两种底层网络技术栈！**
  - **InfiniBand（IB）**：专为超算与 AI 集群原生设计的无损高速网络（独立链路层/网络层，硬件级基于信用的流控 Credit-based Flow Control 天然不丢包，微秒级极低延迟，需专用 IB 网卡与 IB 交换机，造价高昂）。
  - **RoCE v2（RDMA over Converged Ethernet）**：把 RDMA 数据包封装在标准 **UDP/IP 以太网帧**上传输，复用数据中心以太网生态（成本更低），但需要交换机配置 **PFC（优先流量控制）+ ECN（显式拥塞通知）** 构造无损以太网，否则一旦丢包重传会导致集群性能雪崩。
- **国内精选学习资源：**
  - [知乎高赞专栏检索：大模型 GPU 集群网络——一文讲清 InfiniBand、RoCE v2、NVLink 与 PCIe 的区别与定位](https://www.zhihu.com/search?type=content&q=InfiniBand+RoCE+v2+RDMA+NVLink+%E5%8C%BA%E5%88%AB)：面试被问到集群网络时的终极对比指南。
  - [B站视频检索：ZOMI酱 AI集群网络——Scale-Up（NVLink）与 Scale-Out（InfiniBand/RoCE）组网架构](https://search.bilibili.com/all?keyword=ZOMI%E9%85%B1+InfiniBand+RoCE+NVLink)：搞懂大模型集群中“机内 Scale-Up 超节点网络”与“机间 Scale-Out 参数面/存储面网络”的双层设计。
- **核心掌握与自测：** 用一张四行对比表清晰区分 `NVLink`、`PCIe`、`InfiniBand`、`RoCE v2` 的作用层级（机内 vs 机间）、典型带宽量级、硬件依赖与在推理集群中的分工。

---

<a id="extra"></a>

## 5. 推理部署实战、生产工程与求职高频补充知识点（X01–X15）

本节在原工程基础之上，紧密结合**本次两项 RTX 3090 实测暴露的关键底层现象**、**国内 AI Infra 岗位面试高频追问盲区**以及**企业真实大规模推理服务上线痛点**，系统扩充为 **15 个工程实战知识单元（`X01–X15`）**，所有参考学习资源同样全部采用国内中文技术博客、知乎专栏、博客园长文与 B站视频。

<a id="x01"></a>

### X01 Linux 系统排障、Python 异步并发与 PyTorch 推理运行时｜P0 · W1
- **核心要点：** 熟练运用 Linux 进程/端口/IO/显存排障三板斧（`nvidia-smi`、`ps/htop`、`ss -tulpn`、`lsof`、`dmesg` 查 OOM Killer、SSH 本地端口转发）；掌握 Python `asyncio` 事件循环（严禁在 `async def` 协程内直接跑阻塞式 CPU 分词或同步 GPU 推理，必须走线程池 `run_in_executor` 或独立 Worker 进程）；掌握 PyTorch `torch.inference_mode()`（比 `no_grad` 更彻底禁用视图追踪与版本计数）、Pinned Memory 异步拷贝与依赖环境隔离（如本项目 `lab-vllm` 与 `lab-sglang` 因钉定不同 PyTorch 补丁版本必须隔离）。
- **国内精选学习资源：**
  - [知乎高赞文章检索：PyTorch `inference_mode` 与 `no_grad` 底层区别及 CUDA 异步执行排坑指南](https://www.zhihu.com/search?type=content&q=PyTorch+inference_mode+no_grad+%E5%BC%82%E6%AD%A5+CUDA)
  - [博客园实战总结检索：Python `asyncio` 高并发网络编程与事件循环阻塞排查](https://zzk.cnblogs.com/s?w=Python+asyncio+%E4%BA%8B%E4%BB%B6%E5%BE%AA%E7%8E%AF+%E9%98%BB%E5%A1%9E+Semaphore)
- **自测验收：** 能解释为什么在 FastAPI `async def` 路由里直接同步调用 `model.generate()` 会把整个服务所有并发连接包括 `/health` 健康检查全部卡死。

<a id="x02"></a>

### X02 HTTP 长连接、OpenAI 兼容 API 与 SSE 流式传输协议｜P0 · W1–W2
- **核心要点：** 掌握 OpenAI 标准 `/v1/completions` 与 `/v1/chat/completions` 协议差异（Chat Template 渲染与 Qwen3 `enable_thinking` 思考标签开关对齐）；深入 **SSE（Server-Sent Events，`text/event-stream`）** 单向流式帧格式（`data: {...}\n\n` 与 `data: [DONE]\n\n`）、UTF-8 多字节字符流式增量解码防乱码（Incremental Detokenization）、HTTP 连接池复用（Keep-Alive）、代理缓冲关闭（Nginx `X-Accel-Buffering: no` 防止流式变整包返回导致 TTFT 失真）与异常断流识别。
- **国内精选学习资源：**
  - [博客园技术文章检索：大模型流式输出核心协议 SSE（Server-Sent Events）原理与 FastAPI 实战避坑](https://zzk.cnblogs.com/s?w=FastAPI+SSE+StreamingResponse+%E5%A4%A7%E6%A8%A1%E5%9E%8B%E6%B5%81%E5%BC%8F)
  - [知乎专栏检索：大模型推理服务 Nginx 反向代理流式卡顿与增量 Detokenization UTF-8 乱码原理解析](https://www.zhihu.com/search?type=content&q=%E5%A4%A7%E6%A8%A1%E5%9E%8B+SSE+Nginx+%E7%BC%93%E5%86%B2+%E5%A2%9E%E9%87%8F%E8%A7%A3%E7%A0%81)
- **自测验收：** 说清一个中文汉字在 BPE Tokenizer 中被拆成 2 个 Token ID 分两次迭代生成时，推理服务端为什么第一轮先发空文本块、等第二轮凑齐合法 UTF-8 字节后再一起发出（这也直接解释了本项目客户端为什么必须过滤空文本块并区分 `Event ITL` 与 `TPOT`！）。

<a id="x03"></a>

### X03 科学压测方法论、负载建模与防过拟合复验｜P0 · W1–W4
- **核心要点：** 工业级推理 Benchmark 的五大铁律：① **输入输出 Token 长度精确锁定**（用目标模型 Tokenizer 预编码 Token ID 直传或严格复核，禁用字符数粗略估算，压测吞吐时开启 `ignore_eos=True`）；② **热身隔离（Warmup）**（剔除首次 JIT 编译、权重分页加载与 CUDA Graph 捕获冷延迟）；③ **开闭环分离建模**（`Closed-loop` 探容量极限，`Poisson Rate` 测突发排队，`Trace` 测长短混部）；④ **双工具交叉核验**（排除自写客户端异步调度开销）；⑤ **调参集（Validation）与独立测试集（Held-out Test）物理隔离**。
- **国内精选学习资源：**
  - [知乎高赞专栏检索：如何科学地对大模型推理服务（vLLM / SGLang）进行压测与容量规划](https://www.zhihu.com/search?type=content&q=vLLM+%E5%8E%8B%E6%B5%8B+benchmark+%E5%AE%B9%E9%87%8F%E8%A7%84%E5%88%92+Goodput)
  - [博客园技术文章检索：大模型在线服务压测工具对比与常见失真陷阱剖析](https://zzk.cnblogs.com/s?w=%E5%A4%A7%E6%A8%A1%E5%9E%8B+%E6%8E%A8%E7%90%86%E5%8E%8B%E6%B5%8B+TTFT+TPOT+%E5%8F%A3%E5%BE%84)
- **自测验收：** 能够结合项目二第 6 节独立 `mixed-test` 复验结果，清晰回答“你是如何保证自己的性能调优报告客观可信、没有挑选数据或过拟合的？”

<a id="x04"></a>

### X04 Roofline 性能模型、Triton 算子开发与 Nsight Profiling｜P1 · W4–W5
- **核心要点：**
  - **Roofline 模型**：计算算子的**算术强度** $I = \frac{\text{FLOPs}}{\text{Bytes}}$，与硬件**嵴点** $I_{\text{ridge}} = \frac{\text{峰值算力 }\pi}{\text{峰值显存带宽 }\beta}$ 比较（$I < I_{\text{ridge}}$ 位于斜坡带宽受限区，优化方向是量化/融合减少访存；$I > I_{\text{ridge}}$ 位于平顶算力受限区，优化方向是 Tensor Core 低精度计算）。
  - **OpenAI Triton**：以 Block（`tl.arange` 张量块）而非单个 Thread 为编程粒度的 Python GPU DSL，自动处理 Shared Memory 搬运、合并访存与 Tensor Core 调度，是 vLLM / SGLang 编写自定义融合算子的主力语言。
  - **两级 Profiling 工具分工**：**Nsight Systems（`nsys`）** 看宏观系统级时间线（抓 CPU Kernel Launch Gap、Python 阻塞、H2D/D2H 拷贝与多卡通信空泡）；**Nsight Compute（`ncu`）** 看微观单个 CUDA Kernel 内部瓶颈（SM 利用率、DRAM 带宽达成率、Roofline 落点、Warp Stall 原因）。
- **国内精选学习资源：**
  - [知乎高赞专栏检索：BBuf 的 OpenAI Triton 入门与大模型融合算子实战笔记系列](https://www.zhihu.com/search?type=content&q=BBuf+OpenAI+Triton+%E5%85%A5%E9%97%A8%E7%AC%94%E8%AE%B0)
  - [B站视频检索：Nsight Systems 与 Nsight Compute 性能分析实战教程（Roofline 模型解读）](https://search.bilibili.com/all?keyword=Nsight+Systems+Nsight+Compute+Roofline+%E6%95%99%E7%A8%8B)
- **自测验收：** 分清什么时候该用 `nsys`、什么时候该用 `ncu`；解释为什么 `nvidia-smi` 显示 `GPU-Util 99%` **完全不能证明** GPU 算力已吃满（只要 GPU 上有哪怕 1 个 Warp 在慢吞吞等显存带宽，`GPU-Util` 也是 100%！）。

<a id="x05"></a>

### X05 Nano-vLLM、Mini-SGLang 与 vLLM V1 源码架构精读｜P1 · W5
- **核心要点：** 直接啃几十万行的正式版 vLLM / SGLang 极易迷失在兼容层中，最佳路径是“**先读千行级教学引擎抓主干，再映射回工业引擎 V1 架构**”：
  - **`Nano-vLLM`（约 1,200 行纯 Python）**：用最凝练的代码走通 `LLMEngine → Scheduler（Waiting/Running 双队列 + 抢占）→ BlockManager（xxhash 块级前缀复用与引用计数）→ ModelRunner（TP + Decode CUDA Graph 捕获回放）` 全闭环。
  - **`Mini-SGLang`（约 5,000 行）**：进阶掌握现代生产级推理引擎的三大杀手锏——**ZMQ 多进程解耦**、**`RadixCache` 前缀树管理** 与 **Overlap Scheduling 异步重叠调度**。
  - **`vLLM V1` 正式架构映射**：理解 V1 如何砍掉 V0 繁琐的 `SequenceGroup` 开销，采用统一的 `{req_id: num_scheduled_tokens}` 极简调度字典，同时天然涵盖 Prefill、Chunked Prefill、Decode 与 Prefix Cache。
- **国内精选学习资源：**
  - [博客园高赞连载检索：Nano-vLLM 源码逐行解读系列（Sequence、BlockManager、Scheduler 与 CUDA Graph）](https://zzk.cnblogs.com/s?w=nano-vllm+%E6%BA%90%E7%A0%81%E8%A7%A3%E8%AF%BB)
  - [知乎高赞专栏检索：Mini-SGLang 5000 行源码深度拆解（RadixCache 与 Overlap Scheduling 实现）](https://www.zhihu.com/search?type=content&q=mini-sglang+%E6%BA%90%E7%A0%81+Overlap+Scheduling+RadixCache)
- **自测验收：** 不看资料，白板画出推理引擎内部一次 `step()` 从 `Scheduler.schedule()` 输出元数据、构造 `slot_mapping / block_tables / cu_seqlens` 输入张量、执行 `ModelRunner` 到回填采样 Token 并回收已完成物理块的完整调用图。

<a id="x06"></a>

### X06 Docker 容器化构建与 GPU 运行时隔离｜P1 · W7
- **核心要点：** 掌握推理服务生产交付规范——基础镜像锁定（CUDA Runtime 版本与宿主机 NVIDIA Driver 向下兼容边界：宿主机只需装高版本驱动，容器内自带 CUDA Runtime / cuBLAS / NCCL）、通过 **NVIDIA Container Toolkit（`--gpus '"device=0"'`）** 挂载 GPU 设备节点与驱动动态库、**模型权重目录宿主机只读挂载（`-v /data/models:/models:ro`，严禁把几十 GB 权重打进 Docker 镜像层！）**、共享内存调大（`--shm-size=16g` 防止多卡 NCCL / PyTorch 多进程爆 `/dev/shm`）以及容器级 `/health` 健康检查。
- **国内精选学习资源：**
  - [博客园实战指南检索：Docker + NVIDIA Container Toolkit 部署 vLLM / SGLang 生产容器最佳实践](https://zzk.cnblogs.com/s?w=Docker+NVIDIA+Container+Toolkit+vLLM+shm-size)
- **自测验收：** 说清 `nvidia-smi` 右上角显示的 CUDA Version（宿主机驱动最高支持的 CUDA 版本）与容器内 `nvcc -V` / `torch.version.cuda`（实际运行工具链版本）的区别与兼容关系，以及为什么多卡推理容器忘了加 `--shm-size` 或 `--ipc=host` 会直接崩溃。

<a id="x07"></a>

### X07 Prometheus + Grafana 可观测性体系与线上监控告警｜P1 · W7
- **核心要点：** 生产推理服务不是跑完 Benchmark 就结束，必须实时监控四大黄金信号：① **延迟分布（Histogram）**：基于 `vllm:time_to_first_token_seconds_bucket` 与 `inter_token_latency_seconds_bucket` 用 PromQL `histogram_quantile(0.95, sum(rate(...[1m])) by (le))` 正确聚合跨实例 P95/P99（**严禁对各实例算好的 P95 再求平均！**）；② **流量与饱和度（Gauge/Counter）**：`num_requests_waiting`（排队告警红线）、`kv_cache_usage_perc`（显存池水位）；③ **异常与退化**：`num_preemptions_total` 速率突增、HTTP 5xx/客户端超时断连率；④ **DCGM GPU 硬件指标**：SM Active、Tensor Active、DRAM Bandwidth Active、ECC 显存错误与降频告警。
- **国内精选学习资源：**
  - [知乎专栏检索：基于 Prometheus + Grafana + DCGM 构建大模型推理（vLLM）生产级监控告警大盘](https://www.zhihu.com/search?type=content&q=Prometheus+Grafana+vLLM+%E7%9B%91%E6%8A%A7+histogram_quantile)
  - [博客园文章检索：Prometheus Histogram 分位数原理与 `histogram_quantile` 聚合避坑详解](https://zzk.cnblogs.com/s?w=Prometheus+Histogram+histogram_quantile+%E5%8E%9F%E7%90%86)
- **自测验收：** 能手写出计算最近 5 分钟 P95 TTFT 的核心 PromQL 表达式结构，并制定三条线上推理服务分级告警规则（如 `waiting > 16 持续 30s`、`rate(preemptions[1m]) > 0`、`KV usage > 92%`）。

<a id="x08"></a>

### X08 Kubernetes 大模型服务编排与弹性扩缩容特殊性｜P1 · W7–W8
- **核心要点：** 理解 K8s 上的 GPU 资源调度（NVIDIA GPU Operator / Device Plugin 声明 `nvidia.com/gpu: 1`），以及 **LLM Serving 与传统无状态微服务在 K8s 编排上的三大根本差异**：
  1. **超长冷启动探针保护**：加载数十 GB 模型 + Dummy Profile + 捕获数十档 CUDA Graph 动辄耗时 `1~5 分钟`（如本项目 1.7B 捕获图也需 `55.9s`），必须配置高容忍度的 **`startupProbe`** 保护启动期，否则 `livenessProbe` 会在模型刚捕获完图前把 Pod 无限重启杀死！
  2. **扩缩容（HPA/KEDA）指标不能只看 GPU 利用率**：Decode 访存受限时 GPU 利用率长期虚高 95%+，应基于 **自定义 Prometheus 指标（平均 `num_requests_waiting` 队列深度 + `kv_cache_usage_perc` 水位 + 网关侧并发度）** 借助 KEDA 触发扩缩容，并考虑镜像/权重本地缓存（P2P 分发 / HostPath / 高速 NAS）加速新副本拉起。
  3. **有状态 KV 缓存亲和性**：普通 K8s `Service` 四层/七层随机转发会打散同一会话的前缀缓存（需衔接 `X15` 的智能推理网关）。
- **国内精选学习资源：**
  - [知乎高赞专栏检索：Kubernetes 部署大模型推理服务实战（K8s GPU 调度、探针配置、KEDA 弹性伸缩与 vLLM Production Stack）](https://www.zhihu.com/search?type=content&q=Kubernetes+%E9%83%A8%E7%BD%B2+vLLM+KEDA+%E6%89%A9%E7%BC%A9%E5%AE%B9+startupProbe)
- **自测验收：** 解释为什么大模型推理 Pod 必须拆分配置 `startupProbe`、`readinessProbe`（未就绪前摘除流量）和 `livenessProbe` 三种探针，各自探测什么路径、超时阈值怎么设。

<a id="x09"></a>

### X09 【实验深化补充】低精度浮点数值结构（FP16 vs BF16）与批处理非确定性（Batch Invariance）｜P0 · W1/W4
- **补充背景（源自项目一 `P1-01` 实测）**：项目一离线实验中，明明锁死了 `seed`、`temperature=0`（贪心解码）和完全相同的输入，仅将 `Batch Size` 从 `1` 改为 `4 / 8 / 16`，输出与 `bs=1` 逐 Token 完全一致率就降到了 `18.8%–25.0%`！这是求职面试极高区分度的底层追问点。
- **核心要点：**
  - **FP16 vs BF16 位宽结构**：两者均为 16 bit（2 Bytes）。**FP16** 为 `1 符号 + 5 指数 + 10 尾数`（精度较高，但最大表示仅 `65504`，计算 Attention Score 或残差累加极易上溢 `NaN/Inf`）；**BF16**（Ampere 3090 及更新卡原生支持）为 `1 符号 + 8 指数 + 7 尾数`（指数位与 FP32 完全相同，动态范围巨大绝不轻易溢出，但 **7 位尾数有效十进制精度仅 ~2–3 位**，数值台阶较粗）。
  - **为什么改变 Batch Size 会导致 Greedy 输出分叉（非 Bug）？** 计算机浮点数加法**不满足结合律** $(a+b)+c \neq a+(b+c)$。当 Batch 维度变化（或在 Continuous Batching 中每一轮与其他不同请求动态拼批）时，底层 cuBLAS GEMM 与 FlashAttention 会根据输入矩阵形状自动切换不同的 **分块大小（Tile Size）、Split-K 拆分策略与并行树状归约累加顺序**，导致最终 Logits 产生 $10^{-3} \sim 10^{-2}$ 级的微小舍入差异。在 BF16 较粗的尾数分辨率下，只要长句生成中某一步 Top-1 与 Top-2 候选词真实概率非常接近，微小扰动就会翻转 `argmax` 结果，随后自回归因果依赖将这一个 Token 的差异“蝴蝶效应”式放大。若业务评测极端要求跨 Batch 严格逐位一致，需牺牲一定吞吐采用固定 Split/Tile 归约顺序的 **Batch-Invariant Kernels** 或提高累加/存储精度。
- **国内精选学习资源：**
  - [知乎高赞文章检索：为什么大模型推理 `temperature=0` 结果还是不确定？（Batch Invariance 与浮点数非结合律深度解析）](https://www.zhihu.com/search?type=content&q=%E5%A4%A7%E6%A8%A1%E5%9E%8B+temperature%3D0+%E4%B8%8D%E7%A1%AE%E5%AE%9A+Batch+Invariance+%E6%B5%AE%E7%82%B9)
  - [博客园技术文章检索：一文讲透 FP32、TF32、FP16、BF16 数值格式差异与大模型精度选型](https://zzk.cnblogs.com/s?w=FP16+BF16+TF32+%E6%8C%87%E6%95%B0+%E5%B0%BE%E6%95%B0+%E5%A4%A7%E6%A8%A1%E5%9E%8B)
- **自测验收：** 默写 FP32 / TF32 / FP16 / BF16 / FP8(E4M3) 的 `符号-指数-尾数` 位数分配表，并用 1 分钟向面试官条理清晰地解释项目一中 `bs=16` 输出分叉的底层硬件归约根因。

<a id="x10"></a>

### X10 【实验与面试核心补充】Attention 算子后端演进（Online Softmax / FlashAttention 1-3 / FlashInfer）｜P1 · W4–W5
- **补充背景（源自项目环境 `flashinfer-python` 依赖与面试必考题）**：本项目 vLLM 与 SGLang 环境均核心依赖 `FlashInfer` 与 `FlashAttention`，面试几乎 100% 考察其减少显存读写的底层逻辑。
- **核心要点：**
  - **传统 Attention 的显存墙**：标准 $\text{Softmax}(QK^T/\sqrt{d})V$ 必须先把形状为 $[N, N]$ 的完整注意力分数矩阵写回慢速 HBM 再读出做 Softmax，显存占用与 HBM 读写量高达 $O(N^2)$。
  - **Online Softmax 与 FlashAttention（V1 → V2 → V3）**：利用 **Online Softmax（分块递推更新局部最大值 $m$ 与归一化分母 $l$ 并动态修正前序块累加输出）**，配合片上高速 **SRAM（Shared Memory）Tiling**，在外层循环 Q/KV 块的过程中**全程不落地 $N \times N$ 中间矩阵**，将 HBM 访存降至 $O(N)$ 级！其中 **FA2** 调换内外循环为外层遍历 Q 块减少非矩阵乘与原子写开销并支持沿着 Sequence 维度并行切分（加速小 Batch 长序列）；**FA3** 针对 Hopper（H100）专属硬件特性引入 **TMA 异步张量内存搬运 + Warp Group 乒乓流水重叠 Softmax 与 GEMM + 原生 FP8 低精度注意力**。
  - **为什么现代推理引擎（SGLang / vLLM V1）重度拥抱 `FlashInfer`？** FlashAttention 最初主要面向规整的训练与连续张量设计；而在线推理面临 **高度碎片化的 Paged KV Cache、长短不一的 Ragged Tensor（Chunked Prefill 混排）、GQA 小 Batch Decode 负载均衡（需沿 KV 序列维度做 Split-KV 并行防 SM 闲置）以及级联公共前缀加速（Cascade Attention）**。FlashInfer 采用 **CPU 侧 `Plan`（预计算各长度分块任务负载均衡映射）+ GPU 侧 `Run`（JIT 按需编译最优模板内核）** 架构，专治各种不规则推理负载（这也解释了为什么本项目首次启动 SGLang 会触发 `nvcc` 对 FlashInfer 算子的 JIT 编译缓存）。
- **国内精选学习资源：**
  - [知乎高赞专栏检索：《图解大模型计算加速系列：FlashAttention V1 / V2 / V3 从硬件到 Online Softmax 计算逻辑》](https://www.zhihu.com/search?type=content&q=%E5%9B%BE%E8%A7%A3%E5%A4%A7%E6%A8%A1%E5%9E%8B%E8%AE%A1%E7%AE%97%E5%8A%A0%E9%80%9F+FlashAttention+Online+Softmax)
  - [知乎高赞专栏检索：FlashInfer 核心设计解析——为什么它是 vLLM 和 SGLang 的首选推理注意力后端](https://www.zhihu.com/search?type=content&q=FlashInfer+%E5%8E%9F%E7%90%86+Paged+KV+Cache+Plan+Run+SGLang)
  - [B站视频检索：手推 Online Softmax 与 FlashAttention 核心原理动画精讲](https://search.bilibili.com/all?keyword=Online+Softmax+FlashAttention+%E5%8E%9F%E7%90%86)
- **自测验收：** 在纸上手推出两块向量 $[x_1, x_2]$ 合并更新最大值 $m_{\text{new}} = \max(m_1, m_2)$ 与缩放因子 $e^{m_1 - m_{\text{new}}}$ 的 Online Softmax 递推式；说出 `Decode bs=1` 但历史上下文 `seq_len=32K` 时，传统按 Batch/Head 划分线程块为什么只有一个 SM 干活、而 **FlashDecoding / FlashInfer Split-KV** 是如何把 32K 历史 KV 切给所有 SM 并行计算再规约的！

<a id="x11"></a>

### X11 【实验核心发现深化】CUDA Graph 推理捕获机制与引擎 CPU 调度开销掩盖（Overlap Scheduling）｜P0 · W3/W5
- **补充背景（源自项目一 `sglang c=32` 性能悬崖与项目二 `p2-execution 2.27×` 加速实测）**：这两组实验直接触及了现代推理引擎除 GPU 算子之外的第二大核心战场——**消灭 CPU 控制面开销（Control Overhead）**。
- **核心要点：**
  - **CUDA Graph 在动态推理中的工程落地技巧**：CUDA Graph 要求被录制图内所有张量的**显存虚拟地址、形状（Shape）及控制流完全静态固定**，而推理时每轮实际在途序列数是动态变化的！引擎的解法是：**预分配静态最大输入/输出 Buffer 地址，并在启动时按离散档位（如 `[1, 2, 4, 8, 16, 24, 32, 48, 64...]`）分别录制多张 CUDA Graph**。运行时若实际 Batch 为 `19`，自动向上 Padding 到 `24` 档位：把 19 条有效数据拷入固定输入 Buffer，一行指令重放 `bs=24` 的图。一旦实际并发超过预设的最大捕获档位（如 SGLang 默认 `cuda_graph_max_bs=24` 遇到 `c=32`），或当前步包含未被分段图覆盖的动态 Prefill（Piecewise CUDA Graph 在 vLLM V1 中进一步支持对非 Attention 的固定 Token 档位分段捕图，仅动态 Attention 退回算子调用），就会发生回退 Eager 的延迟跳变。
  - **多进程 ZMQ 解耦与 Overlap Scheduling（异步重叠调度）**：即便有了 CUDA Graph，每步迭代仍有“Python 调度器算块表 → 准备输入元数据 → GPU 执行 → 传回采样 Token ID 到 CPU `synchronize` 判断是否生成 EOS → 增量 Detokenize → 发 HTTP SSE”的串行链路。**多进程解耦**把 HTTP/分词搬出引擎主进程绕开 Python GIL；**SGLang 的 Zero-overhead Overlap Scheduling** 更进一步：不等当前第 $k$ 步 GPU 算完并传回采样结果，CPU 提前在一个独立流中根据预测状态**并行把第 $k+1$ 步的调度和输入元数据全部准备好塞进 GPU 队列**，彻底把毫秒级的 Python 调度开销 100% 藏在 GPU 计算时间阴影之下！
- **国内精选学习资源：**
  - [知乎高赞专栏检索：大模型推理中的 CUDA Graph 原理、Padding 捕获机制与 vLLM V1 Piecewise CUDA Graph 详解](https://www.zhihu.com/search?type=content&q=vLLM+CUDA+Graph+Piecewise+%E5%8E%9F%E7%90%86+Padding)
  - [知乎高赞专栏检索：SGLang Zero-Overhead Overlap Scheduling 零开销重叠调度原理解析](https://www.zhihu.com/search?type=content&q=SGLang+Zero-Overhead+Overlap+Scheduling+%E8%B0%83%E5%BA%A6)
- **自测验收：** 结合项目一 `sglang c=32` 吞吐倒退与项目二 `--enforce-eager` 慢 `2.27×` 的一手数据，向面试官完整剖析 CUDA Graph 的静态地址约束、分档 Padding 代价、超限回退表现以及 Piecewise CUDA Graph / Overlap Scheduling 的演进思路。

<a id="x12"></a>

### X12 【求职高频必考补充】推理引擎生态全景选型（TRT-LLM / LMDeploy / llama.cpp）与 Marlin 量化内核｜P1 · W2/W4
- **补充背景（源自简历项目一横向追问）**：简历写了 Transformers / vLLM / SGLang 三框架横评，面试官极大概率追问其他工业界主流引擎及 Ampere 显卡上的最佳量化内核。
- **核心要点：**
  - **五大主流推理框架定位矩阵**：
    1. **`vLLM`**：Python 生态最完善、支持新模型最快、Chunked Prefill 与高并发稳态扩展极佳、云原生生产周边（K8s/监控/LoRA）最成熟的通用首选。
    2. **`SGLang`**：RadixAttention 前缀树缓存、Overlap 极低调度开销与 XGrammar 结构化输出顶尖，极其契合多轮 Agent、复杂 Prompt 编排与大规模 MoE（DeepSeek 官方推荐主力引擎之一）。
    3. **`TensorRT-LLM`（NVIDIA 官方）**：基于 C++ Runtime 与编译期深度图融合（需要先将 HF 权重编译构建为硬件绑定的 `.engine` 文件），在特定 NVIDIA 显卡与低延迟场景能压榨出略高于通用 Python 框架的极限硬件性能，代价是编译耗时长、版本耦合重、二次魔改与新模型适配门槛高。
    4. **`LMDeploy`（商汤 InternLM 团队开源）**：内置纯 C++/CUDA 编写的 **TurboMind** 高性能推理引擎，针对国内主流开源模型及 **W4A16（AWQ）+ KV Cache INT8/INT4 量化** 做了极致算子打磨，在单卡/多卡高吞吐量化部署上国内企业落地极广。
    5. **`llama.cpp`（及上层封装 `Ollama`）**：纯 C/C++ 无重度第三方依赖，开创 `GGUF` 单文件量化生态，主打 **端侧本地部署（Mac Apple Silicon Metal、PC CPU+GPU 混合卸载推理、边缘嵌入式设备）**，不面向数据中心高并发云端 API。
  - **Ampere（RTX 3090）上的 W4A16 王牌算子——`Marlin` 内核**：早期 AWQ/GPTQ 默认反量化算子在大 Batch 时反量化指令开销大、掉速严重；**Marlin** 通过离线重排 INT4 权重内存布局、异步流水加载（`cp.async` Global→Shared、Shared→Register）、寄存器内极速位运算无分支反量化与 Tensor Core MMA 完美重叠，在 RTX 3090 / A100 上能跑出接近理论带宽与算力上限的 `~3–3.8×` 权重压缩加速比（vLLM/SGLang 加载 AWQ/GPTQ 时均优先自动匹配 `awq_marlin` / `gptq_marlin` 后端）。
- **国内精选学习资源：**
  - [博客园深度横评检索：《LLM 推理引擎全面对比：vLLM、SGLang、LMDeploy、TensorRT-LLM、llama.cpp 选型指南》](https://zzk.cnblogs.com/s?w=vLLM+SGLang+LMDeploy+TensorRT-LLM+llama.cpp)
  - [知乎高赞专栏检索：深入浅出 Marlin 内核——如何将 W4A16 量化大模型推理压榨到 GPU 硬件极限](https://www.zhihu.com/search?type=content&q=Marlin+W4A16+AWQ+CUDA+Kernel+%E5%8E%9F%E7%90%86)
- **自测验收：** 面试官给出三个业务场景（① 笔记本 Mac M3 本地跑 8B 助手；② 云端快速上线最新开源模型 API 并支持多业务共享 System Prompt；③ 固定型号 NVIDIA 卡封闭环境压榨单卡 4-bit 极致性价比），能迅速给出框架选型与技术依据。

<a id="x13"></a>

### X13 【求职与落地补充】投机解码体系（Speculative Decoding / EAGLE）与结构化约束解码（XGrammar / FSM）｜P1 · W5
- **补充背景**：单请求/低并发下 Decode 卡死在显存带宽（每步只出一个词却要搬一遍完整大奖模型权重），如何不损失精度突破单序列 `TPOT` 物理上限？以及 Agent 调用工具要求 100% 合法 JSON 时如何消除正则校验延迟？
- **核心要点：**
  - **投机解码完整谱系与高并发反转边界**：核心思想是“**快速猜 $K$ 个草稿词 + 大模型一次前向并行验证 $K+1$ 个位置**”（利用大模型小 Batch 下算 1 个词和同时算 5 个词搬运权重耗时几乎一样的特点！）：
    1. *独立小模型草稿（Draft-Target，如 0.6B 猜、8B/70B 验）*：需同时部署两个模型、维护两套 KV Cache，词表必须严格一致；
    2. *无模型检索草稿（Prompt Lookup / N-gram / PLD）*：直接从输入上下文匹配重复片段当草稿，零额外显存，在代码修改、文档摘录改写与 RAG 引用场景极快；
    3. *特征层自回归轻量头（**EAGLE / EAGLE-2 / EAGLE-3 & DeepSeek MTP**，当前工业界绝对主流）*：只挂载一层极轻量的特征预测层接收主模型倒数第二层特征向量做树状动态草稿猜测，显存开销极小且平均接受长度（Acceptance Length $\tau$）高达 `3~4+ tokens/step`。
    - **面试必答陷阱**：投机解码**并非万金油**！当线上并发 Batch 已经很大（如 `c ≥ 32`）使 GPU 已经接近 Compute-bound 时，每步塞入额外 $K$ 倍候选 Token 会导致总验证算力暴增，其中被拒绝的草稿白白浪费 Tensor Core 算力，**高并发下吞吐与延迟反而可能劣化（负优化）**！因此生产引擎常配置动态并发阈值（高并发自动关闭或缩减投机步长）。
  - **零开销结构化解码（Outlines / SGLang Compressed FSM / XGrammar）**：强制模型严格按 JSON Schema 或正则表达式输出时，需在每步采样前把不符合当前语法状态的非法 Token Logits 置为 $-\infty$。若每步在 CPU 跑正则遍历 15 万词表耗时高达数十毫秒；**Compressed FSM（压缩有限状态机）与 XGrammar** 在预处理期将确定性单路径字符串跳跃直接合并，并利用下推自动机缓存上下文无关文法掩码，将每步词表 Mask 开销压至微秒级且可与 GPU 前向并行重叠，甚至在确定性语法片段（如 JSON 固定键名 `"result": "`）直接一次跳步填充多个 Token！
- **国内精选学习资源：**
  - [知乎高赞专栏检索：大模型投机解码（Speculative Decoding）演进综述：从 Draft-Target、Medusa 到 EAGLE-1/2/3](https://www.zhihu.com/search?type=content&q=%E6%8A%95%E6%9C%BA%E8%A7%A3%E7%A0%81+Speculative+Decoding+Medusa+EAGLE+%E5%8E%9F%E7%90%86)
  - [知乎高赞文章检索：大模型结构化输出加速原理——从 Outlines 有限状态机到 SGLang XGrammar](https://www.zhihu.com/search?type=content&q=XGrammar+SGLang+%E7%BB%93%E6%9E%84%E5%8C%96%E8%BE%93%E5%87%BA+FSM+%E5%8E%9F%E7%90%86)
- **自测验收：** 定量讲清投机解码加速比取决于哪两个核心变量（草稿开销系数 $c = T_{\text{draft}}/T_{\text{target}}$ 与平均接受率 $\alpha$），并解释为什么高并发满载时要自动降级投机解码。

<a id="x14"></a>

### X14 【实际项目补充】长上下文推理扩展与多级分布式 KV Cache 卸载（LMCache / Mooncake Store）｜P1 · W6–W7
- **补充背景**：本项目基准锁定 `4096` 上下文，但实际企业 RAG、代码库分析、长多轮 Agent 动辄 `32K ~ 128K` 上下文，显存与首字延迟挑战呈指数级上升。
- **核心要点：**
  - **长序列位置编码与分布式注意力**：了解 **RoPE 旋转位置编码** 与 **NTK-aware / YaRN** 频率分段插值外推思想；当单条超长序列（如 `128K~1M`）连单卡甚至单机激活/KV 都放不下时，采用 **序列并行（Context Parallelism：DeepSpeed Ulysses 按注意力头 All-to-All 切分 vs Ring Attention 按序列分块在环形拓扑上一边算局部块一边异步传递 KV 块隐藏通信）**。
  - **多级异构 KV Cache 池化与卸载（Tiered KV Offloading）**：单卡 GPU 显存池（如本项目 3090 仅 `~17 GiB` 可存约 16 万 Token）在真实多用户长多轮对话中很快会被挤满淘汰（导致用户隔两分钟追问第 2 轮时，刚才几千字的 KV 已被 LRU 踢掉，被迫重算长 Prefill！）。工业界通过 **LMCache / vLLM KV Connector / Mooncake Store** 构建 **`GPU HBM（热块）↔ Host CPU Pinned DRAM（百 GB 级温块，经 PCIe 异步预取回显存比重新算几万字 Prefill 快一个数量级！）↔ 本地 NVMe SSD / 跨节点 RDMA 分布式内存池`** 多级缓存体系，将缓存命中率从单卡几分钟延长至跨实例全集群共享。
- **国内精选学习资源：**
  - [知乎高赞专栏检索：方佳瑞《大模型序列并行双雄：DeepSpeed Ulysses 和 Ring-Attention 原理详解》](https://www.zhihu.com/search?type=content&q=%E6%96%B9%E4%BD%B3%E7%91%9E+DeepSpeed+Ulysses+Ring-Attention)
  - [知乎高赞文章检索：大模型 KV Cache 多级缓存卸载（LMCache / Mooncake Store CPU Offloading）架构解析](https://www.zhihu.com/search?type=content&q=LMCache+Mooncake+KV+Cache+Offloading+CPU+%E5%8D%B8%E8%BD%BD)
- **自测验收：** 算一笔“算力重算 vs PCIe 搬运”账：一条 `16K` 上下文请求在 70B 模型上的 KV Cache 约 `5 GiB`，从 CPU 内存通过 PCIe 4.0 x16（`~25 GB/s`）拷回 GPU 仅需 `~200 ms`，而让 GPU 重新做一次 70B 模型的 16K 全量 Prefill 则需要数秒——以此说明为什么长文本下 CPU KV Offloading 收益极其显著！

<a id="x15"></a>

### X15 【生产部署压轴补充】生产级推理网关（Prefix-Aware 路由）、流式取消、限流熔断与 Multi-LoRA｜P1 · W7–W8
- **补充背景**：从“单机跑通压测”迈向“企业生产级推理平台”，面试系统设计环节点名率最高的四大生产工程机制。
- **核心要点：**
  1. **缓存感知智能路由（Prefix-Aware / KV-Affinity Routing，如 `sglang-router` / `vLLM Production Stack Router` / `AIBrix`）**：当后端部署了 8 个 DP 推理副本时，若网关用传统 Nginx 轮询（Round-Robin），同一用户的第 1、2、3 轮追问或同一知识库文档的连续提问会被随机撒到 8 台不同实例上，每台都重复算一遍 Prefill、浪费 8 份物理 KV 显存！生产推理网关在内存维护一棵轻量近似前缀树（或一致性前缀哈希 + 实例负载综合打分）：**在实例未过载的前提下优先把请求路由给已缓存最长匹配前缀的副本，当某热点前缀副本队列超过阈值时自动溢出分流以防单点打爆**。
  2. **客户端断连传播与即时资源回收（Request Abort / Cancellation）**：线上用户看流式输出前两句不满意频繁点击“停止生成”或客户端超时断开 TCP 连接。生产网关与 API Server 必须监听连接断开事件（`request.is_disconnected()`）并立即向 `EngineCore` 发送 `abort(request_id)`，在**下一轮迭代（毫秒级）立即将该请求移出 Running 队列、释放其占用的物理 KV Block**，绝不允许后台继续傻算几百个没人看的输出 Token 浪费 GPU！
  3. **基于 Goodput 拐点的准入限流熔断与优雅停机（Graceful Shutdown）**：结合本项目二实测“单卡并发越过 `c=32` 后 Goodput 反降、尾延迟恶化”，生产架构必须在网关/实例入口配置最大在途并发与排队超时快速失败（Fast-fail / 429 Too Many Requests 或降级溢出）；发版滚动更新收到 `SIGTERM` 时，先将 `/ready` 探针置为失败摘除新流量，等待场内正在流式输出的数十秒长连接全部生成 `[DONE]` 排空（Connection Draining）后再销毁进程，实现用户零断流发版。
  4. **单底座多业务适配器混部（Multi-LoRA Serving / Punica / S-LoRA）**：企业内有 20 个垂直业务各自微调了同一个 7B/14B 基座的 LoRA 权重（每个仅几十~上百 MB）。无需起 20 张卡部署 20 个独立服务，vLLM/SGLang 支持 **单底座常驻 + CPU/GPU LRU 动态热插拔数百个 LoRA 适配器**，在同一个 Continuous Batch 内所有请求共享一次巨大的基座矩阵乘 $XW_0$，再通过定制分段异构矩阵乘算子（**BGMV / SGMV**）并行叠加各自不同的低秩旁路 $\sum X_i A_i B_i$，实现极高的多租户 GPU 复用率。
- **国内精选学习资源：**
  - [知乎高赞专栏检索：大模型推理网关与负载均衡设计——SGLang Router / AIBrix 前缀缓存感知路由原理解析](https://www.zhihu.com/search?type=content&q=SGLang+Router+AIBrix+Prefix+Aware+Routing+%E8%B7%AF%E7%94%B1)
  - [知乎高赞文章检索：S-LoRA 与 Punica 论文及 vLLM Multi-LoRA 并发混合推理源码详解](https://www.zhihu.com/search?type=content&q=S-LoRA+Punica+vLLM+Multi-LoRA+%E5%8E%9F%E7%90%86)
  - [博客园工程实践检索：生产环境大模型流式服务高可用设计（优雅停机、断连回收、限流熔断）](https://zzk.cnblogs.com/s?w=%E5%A4%A7%E6%A8%A1%E5%9E%8B+%E6%8E%A8%E7%90%86%E6%9C%8D%E5%8A%A1+%E9%99%90%E6%B5%81+%E8%B4%9F%E8%BD%BD%E5%9D%87%E8%A1%A1+%E9%AB%98%E5%8F%AF%E7%94%A8)
- **自测验收：** 面试系统设计题演练——“假设给你 8 张 GPU 部署企业内部 10 个部门共用的智能客服与长文档问答平台，请从网关路由、底座共享、参数配置、监控扩缩容与无损发版五个层面画出你的生产架构方案。”
