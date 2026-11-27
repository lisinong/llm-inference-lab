# 项目二 · vLLM 单卡调优

基线使用和项目一相同的模型 revision 与 vLLM 版本。附基线和候选配置的 run_id、命令、工作负载哈希和冻结的 SLO。

| Run ID | 自变量 | 请求数 / 并发 / RPS | 失败率 | 输出 tok/s | P95 TTFT | P95 TPOT | P99 E2E | Goodput req/s | 峰值 MiB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |

- 记录并发饱和点、缓存容量和使用率、抢占或 OOM 证据。
- 附缓存消融和 token budget 图，报告短请求与长请求受到的影响。
- 附 profiler trace 或截图，关联具体时间段及运行条件。
- 在 held-out 混合负载报告 baseline 与 tuned 的重复结果，列出收益、失败率、SLO 达标情况及代价。
- 量化扩展记录同源权重、校准信息、实际后端和固定题集分数。
