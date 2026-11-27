"""结果汇总与自动绘图脚本：遍历 results/*/raw/* 中的原始实验产物，重建 CSV 汇总表与对比曲线图。

主要输出：
- results/summaries/runs.csv：全部在线运行记录（整合吞吐、P50/P95/P99 延迟、Goodput、显存峰值、Prometheus 缓存命中率与抢占次数等）；
- results/summaries/offline.csv：项目一 P1-01 离线固定批处理实验汇总；
- figures/*.png：自动绘制并发吞吐/延迟、输入长度-TTFT、显存对比、前缀缓存消融及调度器 Goodput 曲线（仅使用 status=='ok' 的有效运行）。
"""
import argparse
import csv
import json
import math
import re
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from statistics import median

from common import ROOT, read


def quantile(values, p):
    """线性插值计算分位数（自动过滤非数值与 NaN/Inf）。"""
    data = sorted(v for v in values if isinstance(v, (int, float)) and math.isfinite(v))
    if not data:
        return None
    index = (len(data) - 1) * p
    lower = int(index)
    return data[lower] + (index - lower) * (data[math.ceil(index)] - data[lower])


def summarize(rows, ttft_slo, tpot_slo):
    """聚合单次运行的所有请求明细（requests.jsonl），计算吞吐、错误率、Goodput 与多维度分位延迟。"""
    good = [r for r in rows if not r["error"]]
    seconds = max(r["end_s"] for r in rows) if rows else 0
    output = sum(r["output_tokens"] for r in good)
    # Goodput 仅计入无错误、长度完全匹配且同时满足 TTFT 与 TPOT SLO 的请求
    slo = [r for r in good if not r["length_mismatch"] and r["ttft_ms"] <= ttft_slo and
           ((r["tpot_proxy_ms"] is not None and r["tpot_proxy_ms"] <= tpot_slo) or r["output_tokens"] == 1)]
    result = {"input_lengths": sorted({r["input_tokens"] for r in rows}), "successful": len(good),
              "failed": len(rows) - len(good), "mismatched": sum(r["length_mismatch"] for r in good),
              "error_rate": (len(rows) - len(good)) / len(rows) if rows else None,
              "output_tok_s": output / seconds if seconds else None,
              "total_tok_s": (output + sum(r["input_tokens"] for r in good)) / seconds if seconds else None,
              "req_s": len(good) / seconds if seconds else None, "goodput_req_s": len(slo) / seconds if seconds else None}
    cache_rows = [r for r in good if r.get("cached_input_tokens") is not None]
    result["response_cached_tokens"] = sum(r["cached_input_tokens"] for r in cache_rows) if cache_rows else None
    result["response_cache_sample_count"] = len(cache_rows)
    sent = [r["sent_s"] for r in rows]
    result["actual_send_rps"] = (len(sent) - 1) / (max(sent) - min(sent)) if len(sent) > 1 and max(sent) > min(sent) else None
    for p in (50, 95, 99):
        for name, field in (("ttft", "ttft_ms"), ("tpot", "tpot_proxy_ms"), ("e2e", "e2e_ms"),
                            ("queue", "client_queue_ms"), ("arrival_lag", "arrival_lag_ms"),
                            ("output_length", "output_tokens")):
            result[f"p{p}_{name}"] = quantile((r[field] for r in good), p / 100)
        result[f"p{p}_event_itl"] = quantile((x for r in good for x in r["event_itl_ms"]), p / 100)
    # 针对混合负载单独拆分短请求（<=512）与长请求（>512）的尾延迟，便于观察调度策略对短请求的保护效果
    for name, subset in (("short", [r for r in good if r["input_tokens"] <= 512]),
                         ("long", [r for r in good if r["input_tokens"] > 512])):
        result[f"p95_{name}_ttft"] = quantile((r["ttft_ms"] for r in subset), .95)
        result[f"p95_{name}_event_itl"] = quantile((x for r in subset for x in r["event_itl_ms"]), .95)
    return result


def read_prom(path):
    """解析 Prometheus 文本格式指标为 {(指标名, 标签字符串): 浮点值} 字典。"""
    data = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            match = re.match(r'^([\w:]+)(\{.*\})?\s+(\S+)', line)
            if match:
                name, labels, value = match.groups()
                try:
                    data[(name, labels or "")] = float(value)
                except ValueError:
                    continue
    return data


def counters(run):
    """计算压测前后 Prometheus 指标增量（前缀缓存命中率、抢占次数）及压测期间采样的 KV/队列峰值。"""
    before, after = (read_prom(run / f"metrics-{tag}.prom") for tag in ("before", "after"))
    def delta(*names):
        pairs = [after[k] - before[k] for k in after.keys() & before.keys() if k[0] in names]
        return sum(pairs) if pairs and all(math.isfinite(p) and p >= 0 for p in pairs) else None
    hit = delta("vllm:prefix_cache_hits_total", "sglang:cache_hit_tokens_total")
    query = delta("vllm:prefix_cache_queries_total", "sglang:cache_query_tokens_total")
    usage = [v for (n, _), v in after.items() if n in ("vllm:kv_cache_usage_perc", "vllm:gpu_cache_usage_perc",
                                                       "sglang:token_usage") and math.isfinite(v)]
    sample_file = run / "metrics-samples.jsonl"
    sample_values = defaultdict(list)
    if sample_file.is_file():
        for line in sample_file.read_text(encoding="utf-8").splitlines():
            for gauge in json.loads(line)["gauges"]:
                try:
                    name, value = gauge.rsplit(None, 1)
                    parsed = float(value)
                    if math.isfinite(parsed):
                        sample_values[name.split("{")[0]].append(parsed)
                except ValueError:
                    continue
    return {"kv_usage_peak_sampled": max((v for n in ("vllm:kv_cache_usage_perc", "vllm:gpu_cache_usage_perc",
                          "sglang:token_usage") for v in sample_values[n]), default=None),
            "server_waiting_peak_sampled": max((v for n in ("vllm:num_requests_waiting", "sglang:num_queue_reqs")
                                                for v in sample_values[n]), default=None),
            "prefix_hit_delta": hit, "prefix_query_delta": query,
            "prefix_hit_rate": hit / query if hit is not None and query and hit <= query else None,
            "preemptions_delta": delta("vllm:num_preemptions_total"), "kv_usage_after": max(usage, default=None)}


def gpu_peak(run, meta):
    """解析 nvidia-smi 记录的 gpu.csv，分别返回全周期峰值显存与正式测量窗口内的峰值显存（MiB）。"""
    path = run / "gpu.csv"
    if not path.exists():
        return None, None
    all_samples, measured = [], []
    with path.open(encoding="utf-8", newline="") as log:
        for row in csv.reader(log):
            try:
                date = datetime.strptime(row[0].strip(), "%Y/%m/%d %H:%M:%S.%f").isoformat(timespec="milliseconds")
                memory = float(row[4])
                all_samples.append(memory)
                if meta.get("measurement_start_local", "~") <= date <= meta.get("measurement_end_local", ""):
                    measured.append(memory)
            except (IndexError, ValueError):
                continue
    return max(all_samples, default=None), max(measured, default=None)


def row_for(run):
    """将单个在线运行目录（run）解析为一行汇总记录，兼容统一 SSE 客户端、vLLM 官方 CLI 和质量测试。"""
    meta = read(run / "manifest.json")
    if "case" not in meta:
        return None
    case = meta["case"]
    raw = run / "requests.jsonl"
    peak, measured = gpu_peak(run, meta)
    workload = meta.get("workload_metadata", {})
    row = {"run_id": meta["run_id"], "suite": meta["suite"], "engine": meta["engine"],
           "case": case["name"], "mode": "official_cli" if case["official"] else "client_sse",
           "model": meta["model"]["repo"], "revision": meta["model"]["revision"], "dtype": meta["dtype"],
           "workload": case["workload"] if not case["official"] else "official-random-512-128",
           "workload_sha256": meta.get("workload_sha256"), "seed": 42 if case["official"] else workload.get("seed"),
           "concurrency": case["concurrency"], "rps": case["rate"], "repeat": meta["rep"],
           "config": json.dumps(case), "status": meta["status"], "error": meta.get("error"),
           "ttft_slo_ms": meta["ttft_slo_ms"], "tpot_slo_ms": meta["tpot_slo_ms"],
           "startup_s": meta.get("startup_s"), "peak_gpu_mib": peak, "measured_peak_gpu_mib": measured, "planned_requests": meta.get("requests"),
           "raw_dir": str(run), **counters(run)}
    if raw.exists():
        rows = [json.loads(line) for line in raw.read_text(encoding="utf-8").splitlines()]
        row.update(summarize(rows, row["ttft_slo_ms"], row["tpot_slo_ms"]))
        row["samples_recorded"] = len(rows)
        row["input_length"] = rows[0]["input_tokens"] if rows and len(row["input_lengths"]) == 1 else None
    if (run / "official.json").exists():
        out = read(run / "official.json")
        completed, total = out.get("completed", 0), meta["requests"]
        row.update(successful=completed, failed=total-completed, error_rate=(total-completed)/total,
                   mismatched=meta.get("mismatches"), output_tok_s=out.get("output_throughput"),
                   total_tok_s=out.get("total_token_throughput"), req_s=out.get("request_throughput"),
                   goodput_req_s=out.get("request_goodput"), actual_send_rps=None, input_length=512)
        for p in (50, 95, 99):
            for key, field in (("ttft", "ttft"), ("tpot", "tpot"), ("e2e", "e2el"), ("event_itl", "itl")):
                row[f"p{p}_{key}"] = out.get(f"p{p}_{field}_ms")
            row[f"p{p}_output_length"] = quantile((v for v in out.get("output_lens", []) if v > 0), p / 100)
    if (run / "quality/quality.json").exists():
        q = read(run / "quality/quality.json")
        row.update(quality_passed=q["passed"], quality_total=len(q["cases"]))
    return row


def figures(rows, directory):
    """根据有效运行记录（status=='ok'）按重复次数的中位数自动绘制核心对比图并保存为 PNG。"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def chart(items, filename, x, xlabel, y, ylabel, group):
        series = defaultdict(lambda: defaultdict(list))
        for row in items:
            xv = x(row)
            if row.get(y) is not None and xv is not None:
                model = f'{row["model"].split("/")[-1]}@{row["revision"][:8]}'
                series[(group(row), model, row.get("planned_requests") or 0)][xv].append(row[y])
        if not series:
            return
        directory.mkdir(parents=True, exist_ok=True)
        fig, ax = plt.subplots(figsize=(9, 5), layout="constrained")
        for (series_label, model, requests), values in sorted(series.items()):
            xs = sorted(values)
            ax.plot(xs, [median(values[v]) for v in xs], "o-", label=f"{series_label} / {model}" + (f" / n={requests}" if requests else ""))
        ax.set(xlabel=xlabel, ylabel=ylabel, title=f"{ylabel} vs {xlabel}")
        ax.grid(alpha=.25)
        ax.legend(fontsize="small")
        fig.savefig(directory / f"{filename}.png", dpi=160)
        plt.close(fig)

    group = lambda row: row["engine"]
    rows = [r for r in rows if r["status"] == "ok"]
    # 1) 并发扫描曲线（项目一三框架对比 & 项目二 vLLM 官方饱和曲线）
    for suite in ("p1-core", "p2-saturation"):
        subset = [r for r in rows if r["suite"] == suite and r["workload"] in ("i512-o128", "official-random-512-128")]
        for key, label in [("output_tok_s", "Output Tokens/s"), ("p95_ttft", "P95 TTFT (ms)"),
                           ("p95_tpot", "P95 TPOT proxy (ms/token)" if suite == "p1-core" else "P95 TPOT (ms/token)")]:
            chart(subset, f"{suite}-{key}", lambda r: r["concurrency"], "Concurrency", key, label, group)
    # 2) 输入长度对 P95 TTFT 的影响
    chart([r for r in rows if r["case"] == "input-length"], "input-length-ttft", lambda r: r["input_length"],
          "Input Tokens", "p95_ttft", "P95 TTFT (ms)", lambda r: f'{r["engine"]}/c{r["concurrency"]}')
    # 3) 三框架在并发 8 下的峰值显存对比
    chart([r for r in rows if r["suite"] == "p1-core" and r["concurrency"] == 8], "framework-peak-gpu-memory",
          group, "Framework", "peak_gpu_mib", "Peak GPU Memory (MiB)", lambda r: "c8 / 512:128")
    # 4) 前缀缓存消融（共享比例 / 前缀长度 vs P95 TTFT）
    for suite in ("p1-cache", "p2-prefix"):
        chart([r for r in rows if r["suite"] == suite], f"{suite}-ttft", lambda r: int(r["workload"].split("-")[-1]),
              "Shared Prompt Share (%)" if suite == "p1-cache" else "Shared Prefix Length (tokens)",
              "p95_ttft", "P95 TTFT (ms)", lambda r: f'{r["engine"]}/{r["case"]}')
    # 5) 项目二调度器 token budget（max-num-batched-tokens）对 Goodput 的影响
    chart([r for r in rows if r["case"] == "token-budget"], "scheduler-goodput",
          lambda r: int(json.loads(r["config"])["flags"][-1]), "Max Batched Tokens", "goodput_req_s",
          "Goodput (req/s)", lambda r: f'{r["engine"]} / SLO {r["ttft_slo_ms"]:g}+{r["tpot_slo_ms"]:g} ms')


def write_csv(path, rows):
    """将字典列表按字段出现顺序写入 UTF-8 CSV。"""
    columns = list(dict.fromkeys(key for row in rows for key in row)) or ["run_id", "status"]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as out:
        writer = csv.DictWriter(out, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def offline_rows(results):
    """扫描项目一离线批处理结果（batches.jsonl），剔除冗长文本与 token ID 列表后生成汇总行。"""
    for path in sorted((results / "project1" / "raw").glob("*/batches.jsonl")):
        meta = read(path.parent / "manifest.json")
        with path.open(encoding="utf-8") as raw:
            for line in raw:
                record = json.loads(line)
                yield {"run_id": path.parent.name, "model": meta["model"]["repo"],
                       "revision": meta["model"]["revision"], "workload_sha256": meta["workload_sha256"],
                       "raw_file": str(path), **{k: v for k, v in record.items()
                                                 if k not in ("texts", "output_token_ids")}}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", type=Path, default=ROOT / "results", help="原始结果根目录")
    p.add_argument("--csv", type=Path, default=ROOT / "results/summaries/runs.csv", help="在线汇总 CSV 输出路径")
    p.add_argument("--figures", type=Path, default=ROOT / "figures", help="图表 PNG 输出目录")
    p.add_argument("--no-plots", action="store_true", help="仅生成 CSV，不绘制 PNG 图表")
    a = p.parse_args()
    rows = [r for path in sorted(a.results.glob("*/raw/*/manifest.json")) if (r := row_for(path.parent))]
    write_csv(a.csv, rows)
    write_csv(a.csv.with_name("offline.csv"), list(offline_rows(a.results)))
    if not a.no_plots:
        figures(rows, a.figures)
    print(f"{len(rows)} runs -> {a.csv}")


if __name__ == "__main__":
    main()
