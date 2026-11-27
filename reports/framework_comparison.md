# 项目一 · Transformers / vLLM / SGLang 对比

填写 `results/summaries/runs.csv` 和 `offline.csv` 对应的实测行。记录 GPU、驱动、框架版本、模型与数据 revision、workload SHA、请求数和重复数。附上 run_id、原始文件和启动命令。

| Run ID | 模型 / 引擎 | 负载 / 并发 | 成功 / 失败 / 长度不符 | 输出 tok/s | P95 TTFT | P95 TPOT proxy | P99 E2E | 峰值 MiB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |

- 离线固定 batch 和 KV 开关的结果、输出一致性、估计 KV 字节与实际峰值。
- 在线并发吞吐、TTFT、TPOT、输入长度和显存图。注明错误率、客户端排队和输出长度。
- 缓存冷/热运行的共享请求比例、实际缓存命中、延迟差异。
- 用至少三条有 run_id 和重复数据支持的发现结束，写明使用范围。
