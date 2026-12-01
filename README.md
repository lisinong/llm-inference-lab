# 单卡 LLM 推理部署实验（llm-inference-lab）

本仓库用于完成《AI Infra｜LLM 推理部署专项学习与求职实战路线》第 3、4、5 节的两项单卡推理实验，重点围绕**可复现资产管理、统一口径压测、自动化编排与全链路可追溯分析**构建。

- **目标硬件与系统**：Linux x86_64、单张 RTX 3090（24GB）、Python 3.12
- **统一实验基线**：Qwen3 系列模型（0.6B 冒烟 / 1.7B 主力 / 4B 扩展）、BF16、最大上下文 `4096`、贪婪解码（`temperature=0`）
- **统一数据与口径**：性能测试使用 WikiText-103 预分词的精确 token ID；质量测试使用关闭思考模式（`enable_thinking=False`）的统一 chat template

---

## 一、两项实验总览

| 实验项目 | 核心目标 | 覆盖引擎 | 对应报告模板 |
| --- | --- | --- | --- |
| **项目一 · 三框架对比** | 对比原生 Transformers（离线批处理 & 在线串行基线）、vLLM、SGLang 在并发吞吐、长短输入输出、混合负载、前缀缓存与 4B 模型上的表现 | `hf` / `vllm` / `sglang` | [framework_comparison.md](reports/framework_comparison.md) |
| **项目二 · vLLM 单卡调优** | 针对单卡 vLLM 开展饱和点探测、KV 显存预算、Prefix Caching、调度器参数、图模式/Profiler、可选量化（AWQ/GPTQ）与独立测试集复验 | `vllm` | [vllm_tuning.md](reports/vllm_tuning.md) |

---

## 二、目录结构与脚本速查

### 1. 仓库目录结构

```text
llm-inference-lab/
├── README.md                  # 本文档：实验指南与命令手册
├── env/
│   ├── hf.txt                 # HF 基线/客户端环境依赖清单
│   ├── vllm.txt               # vLLM 环境依赖清单
│   └── sglang.txt             # SGLang 环境依赖清单
├── workloads/
│   └── quality_tasks.json     # 固定质量校验题集（6 道精确匹配题）
├── scripts/                   # 全部自动化脚本（均含中文注释）
├── reports/                   # 两个项目的实验结论报告模板
│   ├── framework_comparison.md
│   └── vllm_tuning.md
├── notes/
│   └── README.md              # 实验排错与调参决策记录说明
└── tests/
    └── test_lab.py            # CPU 单元测试（无需 GPU，Windows/Linux 均可跑）
```

> **运行时自动生成的目录**（已加入 `.gitignore`，无需手动创建）：
> - `.venv/{vllm,sglang}/`（或自定义 `ENV_ROOT`）：两套隔离环境（默认 `vllm` 合并承担 `hf` 基线与客户端/分析工具）
> - `env/snapshots/`：各环境的硬件信息、`pip freeze` 与引擎 CLI 帮助快照
> - `models/`、`data/`：锁定 commit SHA 的模型权重与 WikiText-103 数据集快照
> - `workloads/<model>/`：按模型 tokenizer 生成的确定性 JSONL 工作负载与 `.meta.json`
> - `results/project{1,2}/raw/<run_id>/`：每次独立运行的原始证据（`manifest.json`、`server.log`、`gpu.csv`、`requests.jsonl`、Prometheus 采样等）
> - `results/summaries/`、`figures/`：汇总表（`runs.csv`、`offline.csv`）与自动绘制的 PNG 曲线图

### 2. `scripts/` 脚本速查

| 阶段 | 脚本 | 用途说明 |
| --- | --- | --- |
| **环境与资产** | `setup_env.sh` | 在 Linux 上默认创建 `vllm`（含 `hf` 与客户端工具）和 `sglang` 两套隔离环境（支持 venv/conda 及数据盘路径） |
| | `snapshot_env.sh` | 采集 GPU/CPU、依赖锁（`pip freeze`）、CUDA/BF16 能力与引擎 `--help` 到 `env/snapshots/` |
| | `download_assets.py` | 下载 Qwen3 模型（或量化模型）及 WikiText-103 语料，并写入 `asset.json` 锁定 commit SHA |
| **负载生成** | `make_workload.py` | 基于目标模型 tokenizer 生成单份精确 token 长度的 JSONL 请求集（支持共享前缀与泊松到达） |
| | `prepare_workloads.py` | 批量调用 `make_workload.py`，一次性生成两项实验所需的全套标准工作负载 |
| **实验执行** | `run_experiments.py` | **核心编排入口**：自动完成「起服务 → 预热 → 监控 GPU/Prometheus → 压测 → 停服务 → 存证」 |
| | `matrix.py` | 实验矩阵定义：将各个套件名（如 `p1-core`、`p2-scheduler`）展开为具体运行配置（`Case`） |
| | `bench_client.py` | 统一 OpenAI `/v1/completions` SSE 压测客户端（支持 `closed` / `rate` / `trace` 三种模式） |
| | `hf_server.py` | Transformers 单卡 FIFO 串行在线服务（FastAPI + SSE），作为项目一在线对照组 |
| | `hf_offline.py` | 项目一 `P1-01` 离线固定批处理（batch 1/4/8/16）与 KV Cache 开关/显存探针 |
| | `quality.py` | 固定题集质量校验脚本（关闭思考模式、自然停止、精确匹配判分） |
| **分析与基础** | `analyze.py` | 汇总 `results/*/raw/*` 生成 `runs.csv`、`offline.csv` 及 `figures/*.png` 对比曲线 |
| | `triton_vector_add.py` | Triton 向量加法小练习：校验正确性并测算 GPU 有效显存带宽 |
| | `common.py` | 公共常量（`CONTEXT=4096`、`ALIAS="lab-model"`）与 JSON/SHA-256/工作负载校验工具 |

---

## 三、快速开始：环境安装与冒烟验证

在目标 **Linux 服务器** 的本仓库根目录执行以下步骤。开始前请先确认：
1. 运行 `nvidia-smi` 确认驱动正常且目标 GPU 空闲；
2. 已安装 Python 3.12（含 `venv` 模块）并预留充足磁盘空间；
3. 如需访问代理或 HF 镜像，提前配置好环境变量（注意：所有推理服务仅监听 `127.0.0.1`，如需本机调试可用 `ssh -L 8000:127.0.0.1:8000 SERVER` 转发）。

### Step 1：安装两套独立环境（`vllm` 合并 `hf` + `sglang`）

为节省磁盘空间（避免 30G 系统盘爆满），**默认将 `hf` 与 `vllm` 合并为 1 套环境**（两者均使用 `torch==2.9.0+cu128`），仅保留 `vllm` 与 `sglang` 两套环境；且 `setup_env.sh` 默认关闭 pip 缓存（`PIP_NO_CACHE_DIR=1`）并将临时解压目录放在 `ENV_ROOT/.tmp`，不占用系统盘 `/tmp`。

**版本规划**（依赖清单见 `env/` 目录）：

| 环境 | 依赖文件 | 关键版本 | PyTorch 来源 |
| --- | --- | --- | --- |
| `vllm`（含 `hf` 基线 + 客户端/分析工具） | `env/vllm.txt` | vLLM 0.11.2 + Transformers / FastAPI / Matplotlib | 由 vLLM 依赖钉定（2.9.0） |
| `sglang` | `env/sglang.txt` | SGLang 0.5.6.post2 | 由 SGLang 依赖钉定（目前 2.9.1） |

- **统一项**：Python 3.12、CUDA 12.8（`cu128` wheel，自带 CUDA runtime，服务器只需驱动支持 CUDA 12.8，约 570 及以上，无需安装 CUDA Toolkit）。
- **不能统一项**：vLLM（`2.9.0`）与 SGLang（`2.9.1`）钉定的 torch 补丁版本不同，因此仍需保持两套隔离环境。请勿手动指定它们的 torch。
- 运行 `run_experiments.py`、`prepare_workloads.py`、`analyze.py` 以及 `--engine hf` 时，默认均使用 `vllm` 环境的 Python（若单独安装了 `.venv/hf` 或设置了 `LAB_HF_BIN`，仍会自动优先使用）。

**推荐（服务器系统盘仅 30G、有数据盘如 `/root/autodl-tmp` 时）**：将仓库、环境与缓存全部放到数据盘：

```bash
# 1) 将缓存与环境根目录指向数据盘（按服务器实际数据盘路径修改）
export LAB_ENV_ROOT=/root/autodl-tmp/lab-envs
export ENV_ROOT="$LAB_ENV_ROOT"
export HF_HOME=/root/autodl-tmp/hf-cache

# 2) 使用 conda 在数据盘创建两套隔离环境（也可去掉 ENV_BACKEND=conda 改用 venv）
ENV_BACKEND=conda bash scripts/setup_env.sh vllm sglang
```

**若仓库本身已在数据盘且使用系统 Python 3.12（venv 方式）**：

```bash
bash scripts/setup_env.sh vllm sglang
```

**复用已有 conda 环境（不重新安装）**：若你已在服务器上用 conda 建好了 `vllm` / `sglang` 环境，只需指定它们的 `bin` 目录即可运行所有实验脚本：

```bash
export LAB_VLLM_BIN=/path/to/conda/envs/vllm/bin
export LAB_SGLANG_BIN=/path/to/conda/envs/sglang/bin
# hf 默认自动复用 LAB_VLLM_BIN；如有独立 hf 环境可额外设 LAB_HF_BIN
```

**可选环境变量**：`ENV_ROOT` / `LAB_ENV_ROOT`（环境根目录，默认 `.venv`）、`ENV_BACKEND`（`venv` 或 `conda`）、`PYTHON`（venv 模式下指定 Python 3.12 解释器）、`TORCH_INDEX`（PyTorch wheel 源，默认 `https://download.pytorch.org/whl/cu128`，可换国内镜像）。

**安装后检查 GPU 版 PyTorch**：

```bash
ENV_ROOT=${LAB_ENV_ROOT:-.venv}
for e in vllm sglang; do
  "$ENV_ROOT/$e/bin/python" -c "import torch; print('$e', torch.__version__, torch.version.cuda, torch.cuda.is_available())"
done
# 期望输出形如：vllm 2.9.0+cu128 12.8 True
```

- 锁定直接版本：**vLLM `0.11.2`**（合并承担 `hf` 基线与客户端工具）、**SGLang `0.5.6.post2`**。
- 安装完成后会自动将 `pip freeze`、CUDA runtime 与 CLI 帮助写入 `env/snapshots/`；如需重装，请保留对应机器成功安装后的 freeze 快照。
- SGLang 首次启动可能触发后端算子（flashinfer）编译，如遇超时可通过 `--startup-timeout` 调大；若报找不到 `nvcc`，需安装 CUDA Toolkit 12.8（或 `conda install cuda-nvcc`）。

### Step 2：下载冒烟模型（0.6B）与 WikiText-103 语料

```bash
PY=${LAB_VLLM_BIN:-${LAB_ENV_ROOT:-.venv}/vllm/bin}/python
$PY scripts/download_assets.py --model 0.6B --dataset

# 辅助函数：根据 asset.json 解析资产的实际快照绝对路径
asset() { "$PY" -c 'from pathlib import Path
import json, sys
p=Path(sys.argv[1]); print((p/json.loads((p/"asset.json").read_text())["directory"]).resolve())' "$1"; }

DATA=$(asset data/wikitext)
SMALL=$(asset models/qwen3-0.6b)
```

> 默认下载 `Salesforce/wikitext`（`wikitext-103-raw-v1`）的 `validation`（调参压测用）和 `test`（最终复验用）Parquet 分片。重运行会自动复用 `asset.json` 中锁定的 commit SHA；跨机器复现时可显式传 `--revision SHA --dataset-revision SHA`。

### Step 3：生成冒烟负载并跑通三框架自检

```bash
$PY scripts/prepare_workloads.py --model "$SMALL" --dataset "$DATA" \
  --output workloads/qwen3-0.6b --count 4 --smoke

for engine in hf vllm sglang; do
  $PY scripts/run_experiments.py smoke --engine "$engine" --model "$SMALL" \
    --workloads workloads/qwen3-0.6b || break
done
```

三个引擎的 `smoke` 与 `quality` 均输出 `ok:` 后，即可进入正式实验。

---

## 四、正式实验数据准备（Qwen3-1.7B）

```bash
$PY scripts/download_assets.py --model 1.7B
MODEL=$(asset models/qwen3-1.7b)
WL=workloads/qwen3-1.7b

$PY scripts/prepare_workloads.py --model "$MODEL" --dataset "$DATA" \
  --output "$WL" --count 200 --trace-rps 4
```

**注意事项**：
- 工作负载采用**独占写入保护**（防止误覆盖）；若修改 `seed`、请求数或到达率，请指定新的 `--output` 目录。
- 上述 `--trace-rps 4` 为示例值；正式 SLO 复验前，应先测出基础容量再冻结到达率。
- 所有对照组必须共享同一份负载目录，脚本会在运行前自动校验文件 SHA-256 与模型 revision。

---

## 五、项目一 · 三框架对比实验

### 1. 实验套件一览

| 路线编号 | 套件名 / 脚本 | 实验内容 | 适用引擎 |
| --- | --- | --- | --- |
| **P1-01** | `scripts/hf_offline.py` | 静态 batch（1/4/8/16）、KV Cache 开关、Prefill/Decode 形状探针、理论 KV 显存估算与生成一致性检查 | `hf`（离线） |
| **P1-02 A/B** | `p1-core` | 128/128 单并发基线 + 512/128 并发 1~64 扫描 | `hf` / `vllm` / `sglang` |
| **P1-02 C/D** | `p1-length` | 输入长度（128/512/2048）与输出长度（64/256/512）单变量扫描（并发 1 与 8） | `hf` / `vllm` / `sglang` |
| **P1-02 E** | `p1-mixed` | 固定多长度混合 trace 回放（`mixed-validation`） | `hf` / `vllm` / `sglang` |
| **P1-02 F** | `p1-rate` | 按指定 `--rps`（如 `1 2 4`）泊松到达压测，记录计划与实际发送时刻 | `hf` / `vllm` / `sglang` |
| **P1-02 G** | `p1-4b` | Qwen3-4B 模型迁移复验（并发 1/8/16，需单独下载 4B 并生成配套负载） | `hf` / `vllm` / `sglang` |
| **P1-03** | `p1-cache` | 缓存开关 × 共享请求比例（0/50/90%）× 冷/热缓存对照 | `vllm` / `sglang` |
| **P1-04** | `scripts/analyze.py` | 生成汇总 CSV 与曲线图，并按实测数据填写 [framework_comparison.md](reports/framework_comparison.md) | 全部 |

### 2. 常用执行命令

```bash
# 1) P1-01：HF 离线固定 batch 与 KV Cache 探针
CUDA_VISIBLE_DEVICES=0 $PY scripts/hf_offline.py --model "$MODEL" \
  --workload "$WL/i128-o128.jsonl" \
  --output "results/project1/raw/offline-$(date -u +%Y%m%dT%H%M%S%N)"

# 2) P1-02 核心并发对比（将 p1-core 替换为 p1-length / p1-mixed / p1-cache 等即可运行其他套件）
for engine in hf vllm sglang; do
  $PY scripts/run_experiments.py p1-core --engine "$engine" --model "$MODEL" \
    --workloads "$WL" --requests 200 --repeats 3 || break
done

# 3) P1-02 F：按到达率压测（需加 --rps）
for engine in hf vllm sglang; do
  $PY scripts/run_experiments.py p1-rate --engine "$engine" --model "$MODEL" \
    --workloads "$WL" --requests 200 --repeats 3 --rps 1 2 4 || break
done

# 4) P1-03：前缀缓存对比（仅 vllm 与 sglang）
for engine in vllm sglang; do
  $PY scripts/run_experiments.py p1-cache --engine "$engine" --model "$MODEL" \
    --workloads "$WL" --requests 200 --repeats 3 || break
done
```

> **说明**：
> - `hf` 在线基线（`hf_server.py`）仅含 1 个 GPU worker，串行执行 `generate()`，用于凸显现代引擎 Continuous Batching 的收益。
> - `p1-4b` 复验时，需先执行 `$PY scripts/download_assets.py --model 4B` 并重新调用 `prepare_workloads.py` 生成匹配 4B tokenizer 的负载。
> - `quality` 套件可随时对任意已安装引擎单独执行；功能通过与题目答对率分别记录。

---

## 六、项目二 · vLLM 单卡调优实验

项目二所有套件均使用 `--engine vllm`。运行复杂扫描前建议先加 `--dry-run` 预览完整命令；对于允许个别参数组合被引擎拒绝的扫描（如显存/调度边界），可附加 `--continue-on-failure`。

### 1. 实验套件一览

| 路线编号 | 套件名 | 实验内容 |
| --- | --- | --- |
| **P2-01** | `p2-saturation` / `p2-rate` | 官方 `vllm bench serve` 并发（1~64）与到达率扫描；`p2-rate` 同时运行统一 SSE 客户端用于核验实际发送率 |
| **P2-02** | `p2-kv` | `--gpu-memory-utilization`（0.75/0.85/0.90）× 并发（8/32/64）× 输入长度（512/2048） |
| **P2-03** | `p2-prefix` | 共享前缀长度（0/512/1024/1536，总输入 2048）× 缓存开关 × 冷/热缓存消融 |
| **P2-04** | `p2-scheduler` | 扫描 `--max-num-seqs`（16/32/64）与 `--max-num-batched-tokens`（512~4096），对比短/长请求尾延迟与 Goodput |
| **P2-05** | `p2-execution` / `p2-profile` | 默认 CUDA Graph vs `--enforce-eager`（可加 `--backend` 对比 Attention Backend）；`p2-profile` 依赖 `nsys` 导出 `.nsys-rep` |
| **P2-06** | `p2-quant` | **可选**：同源基座 BF16 vs AWQ/GPTQ 量化模型性能与固定题集质量对比 |
| **P2-07/08** | `p2-validate` / `analyze.py` | 在独立 `mixed-test` 负载上对比默认基线与最终调优配置，生成图表并填写 [vllm_tuning.md](reports/vllm_tuning.md) |

### 2. 常用执行命令

```bash
# 1) P2-01：饱和点扫描（官方 vllm bench serve）
$PY scripts/run_experiments.py p2-saturation --engine vllm --model "$MODEL" \
  --workloads "$WL" --requests 100 --repeats 1

# 2) P2-04：调度器参数扫描（允许个别组合失败后继续）
$PY scripts/run_experiments.py p2-scheduler --engine vllm --model "$MODEL" \
  --workloads "$WL" --requests 200 --repeats 3 --continue-on-failure

# 3) P2-07：独立 test 集复验（--tuned 参数按实际调优结果填写，此处仅为示例）
$PY scripts/run_experiments.py p2-validate --engine vllm --model "$MODEL" \
  --workloads "$WL" --requests 200 --repeats 3 \
  --ttft-slo 1000 --tpot-slo 80 \
  --tuned=--max-num-seqs=32 \
  --tuned=--max-num-batched-tokens=2048

# 4) Triton 向量加法算子与带宽小练习（需使用带 Triton 的 vllm 环境）
$PY scripts/triton_vector_add.py
```

### 3. 补充说明（Profiler 与可选量化）

- **Nsight Systems（`p2-profile`）**：运行后在对应 `raw/<run_id>/` 下生成 `trace.nsys-rep`，可用 Nsight Systems GUI 打开核对 CPU launch gap、H2D/D2H 拷贝、同步与 GPU kernel 区间。
- **量化扩展（`p2-quant`）**：
  1. 先确认目标 AWQ/GPTQ checkpoint 与基座模型同源，且支持 Ampere（RTX 3090）后端；
  2. 使用 `$PY scripts/download_assets.py --model-id ORG/REPO --revision SHA` 下载量化模型；
  3. 先对基座 BF16 运行 `p2-quant`，再用同一份 WikiText 负载、量化模型路径，并加上 `--quant awq`（或 `gptq`）与 `--allow-base-tokenizer` 再运行（脚本会自动校验 `tokenizer.json` 与 `tokenizer_config.json` 哈希一致）。

---

## 七、结果汇总、绘图与指标口径

全部或阶段性实验完成后，执行汇总脚本自动生成 CSV 与 PNG 图表：

```bash
$PY scripts/analyze.py
```

- **产物路径**：
  - `results/summaries/runs.csv`：全部在线实验汇总（含 `run_id`、吞吐、分位延迟、Goodput、显存峰值、KV/缓存命中率、抢占次数）
  - `results/summaries/offline.csv`：项目一 `P1-01` 离线批处理汇总
  - `figures/*.png`：自动生成的对比曲线（仅纳入 `status == "ok"` 的有效运行）
- **核心统计口径**：
  - **TTFT / E2E**：统一客户端以首个可见文本 SSE 事件计 TTFT，以最后可见文本事件计 E2E（同时独立记录流结束时间、客户端排队 `client_queue_ms` 与到达滞后 `arrival_lag_ms`）。
  - **TPOT proxy & ITL**：`tpot_proxy_ms = (末文本事件 - 首文本事件) / (输出 token 数 - 1)`；`event_itl_ms` 为相邻可见文本事件间隔。官方 `vllm bench serve` 沿用其自身统计口径。
  - **Goodput**：在无错误且输出长度完全匹配的请求中，同时满足 `--ttft-slo` 与 `--tpot-slo` 的吞吐（req/s）。
  - **显存与 KV**：显存峰值为 `nvidia-smi` 每 200ms 采样最大值；KV 使用率与前缀命中率来自服务端 `/metrics` 采样，缺失字段在 CSV 中留空。

---

## 八、本地 CPU 单元测试与预检（Windows / Linux 通用）

在无目标 GPU 的机器（如本机 Windows）上，可随时运行单元测试验证脚本逻辑，或使用 `--dry-run` 预检实验矩阵与启动命令：

```bash
# 运行全部 CPU 单元测试（含工作负载契约、实验矩阵、指标汇总、模拟 SSE 与绘图测试）
python -m unittest discover -s tests -v

# 预检实验矩阵命令（不实际拉起服务）
python scripts/run_experiments.py p2-scheduler --engine vllm --model . --workloads . --dry-run
```
