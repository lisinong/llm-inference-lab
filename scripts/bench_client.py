"""统一 OpenAI `/v1/completions` SSE 流式压测客户端。

作用：以完全一致的请求协议和计时口径压测 HF / vLLM / SGLang 三个引擎，消除不同框架自带压测工具的口径差异。
支持三种发压模式：
- closed：闭环固定并发（通过 asyncio.Semaphore 控制同时在途请求数）；
- rate：按指定 RPS 生成泊松到达时间发送请求；
- trace：严格按照工作负载 JSONL 中的 arrival_s 时间戳回放请求。
每条请求的 TTFT、TPOT proxy、E2E、事件间隔（ITL）、排队延迟与完整文本均实时写入输出 JSONL。
"""
import argparse
import asyncio
import json
import math
import random
import time
from pathlib import Path

from common import ALIAS, load_workload


def ms(seconds):
    """秒转毫秒。"""
    return seconds * 1000


async def request(client, url, row, slot, epoch, scheduled, fixed):
    """发送单条流式补全请求，记录精确时间点并校验 SSE 协议与输出 token 长度。"""
    clock = time.perf_counter
    # 等待到计划到达时刻（trace / rate 模式有效；closed 模式 scheduled=0）
    await asyncio.sleep(max(0, epoch + scheduled - clock()))
    submitted = clock() - epoch
    async with slot:
        # 直接发送预编码好的 token IDs，开启流式与 usage 统计；性能测试时 ignore_eos=True 保证定长输出
        payload = {"model": ALIAS, "prompt": row["ids"], "max_tokens": row["max_tokens"],
                   "temperature": 0, "stream": True,
                   "stream_options": {"include_usage": True}, "ignore_eos": fixed}
        events, parts = [], []
        usage, finish, error = {}, None, None
        done = False
        status = None
        sent = clock() - epoch
        try:
            async with client.stream("POST", url + "/v1/completions", json=payload) as response:
                status = response.status_code
                if not response.is_success:
                    detail = (await response.aread()).decode(errors="replace")[:500]
                    raise ValueError(f"HTTP {status}: {detail}")
                async for line in response.aiter_lines():
                    if not line.startswith("data:"):
                        continue
                    chunk = line[5:].strip()
                    if chunk == "[DONE]":
                        done = True
                        break
                    data = json.loads(chunk)
                    if data.get("error"):
                        raise ValueError(str(data["error"]))
                    usage = data.get("usage") or usage
                    for choice in data.get("choices", []):
                        delta = choice.get("text") or ""
                        if delta:
                            # 仅记录包含可见文本的事件到达时刻，忽略空文本心跳块
                            events.append(clock() - epoch)
                            parts.append(delta)
                        finish = choice.get("finish_reason") or finish
            # 严格校验 SSE 流完整性及服务端返回的 token 计数
            if not done or not finish or not events or not isinstance(usage.get("completion_tokens"), int):
                raise ValueError("Incomplete SSE: expected output, finish_reason, usage and [DONE]")
            if usage.get("prompt_tokens") != row["input_tokens"] or usage["completion_tokens"] <= 0:
                raise ValueError(f"Unexpected server token counts: {usage}")
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"[:1000]
        end = clock() - epoch
    tokens = usage.get("completion_tokens")
    # 注意：单个 SSE 文本块可能包含多个 token，此处用 (末事件 - 首事件)/(输出token数 - 1) 作为 TPOT 近似值（proxy）
    tpot = ms(events[-1] - events[0]) / (tokens - 1) if not error and tokens > 1 and len(events) > 1 else None
    return {"id": row["id"], "seed": row["seed"], "shared_prefix": row.get("shared_prefix", False),
            "input_tokens": row["input_tokens"], "target_tokens": row["max_tokens"],
            "output_tokens": tokens, "length_mismatch": fixed and error is None and tokens != row["max_tokens"],
            "scheduled_s": scheduled, "submitted_s": submitted, "sent_s": sent, "end_s": end,
            "client_queue_ms": ms(sent - submitted), "arrival_lag_ms": ms(sent - scheduled),
            "ttft_ms": ms(events[0] - sent) if events else None,
            "tpot_proxy_ms": tpot, "e2e_ms": ms(events[-1] - sent) if events else None,
            "completion_ms": ms(end - sent), "event_times_s": events,
            "event_itl_ms": [ms(b - a) for a, b in zip(events, events[1:])],
            "status": status, "error": error, "done": done, "finish_reason": finish,
            "usage": usage, "cached_input_tokens": (usage.get("prompt_tokens_details") or {}).get("cached_tokens"),
            "text": "".join(parts)}


async def benchmark(rows, output, url, concurrency, mode, rps=None, timeout=600, fixed=True):
    """并发调度整批工作负载请求，并将每条结果逐行追加写入 output（JSONL）。"""
    import httpx

    if mode == "trace":
        times = [row["arrival_s"] for row in rows]
        if min(times) < 0 or any(not math.isfinite(t) for t in times) or (len(times) > 1 and max(times) == 0):
            raise ValueError("Trace mode needs a workload generated with --trace-rps")
    elif mode == "rate":
        if not rps or not 0 < rps < math.inf:
            raise ValueError("Rate mode requires a finite positive RPS")
        rng = random.Random(rows[0]["seed"])
        times = [0.0]
        for _ in rows[1:]:
            times.append(times[-1] + rng.expovariate(rps))
    else:
        times = [0.0] * len(rows)
    slot = asyncio.Semaphore(concurrency)
    limits = httpx.Limits(max_connections=concurrency, max_keepalive_connections=concurrency)
    errors = mismatches = 0
    # trust_env=False 忽略系统代理环境变量，确保直连本机回环服务
    async with httpx.AsyncClient(timeout=timeout, limits=limits, trust_env=False) as client:
        with output.open("x", encoding="utf-8", buffering=1) as out:
            epoch = time.perf_counter()
            jobs = [asyncio.create_task(
                request(client, url, row, slot, epoch, arrival, fixed)) for row, arrival in zip(rows, times)]
            try:
                for job in asyncio.as_completed(jobs):
                    result = await job
                    out.write(json.dumps(result, ensure_ascii=False) + "\n")
                    errors += result["error"] is not None
                    mismatches += result["length_mismatch"]
            finally:
                for job in jobs:
                    job.cancel()
                await asyncio.gather(*jobs, return_exceptions=True)
    return {"requests": len(rows), "errors": errors, "mismatches": mismatches}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workload", type=Path, required=True, help="工作负载 JSONL 文件路径")
    p.add_argument("--output", type=Path, required=True, help="输出请求明细 JSONL 路径（独占新建）")
    p.add_argument("--port", type=int, default=8000, help="推理服务端口")
    p.add_argument("--concurrency", type=int, default=1, help="最大并发请求数")
    p.add_argument("--mode", choices=["closed", "rate", "trace"], default="closed", help="发压模式")
    p.add_argument("--rps", type=float, help="rate 模式下的泊松到达速率（req/s）")
    p.add_argument("--timeout", type=float, default=600, help="单请求 HTTP 超时时间（秒）")
    p.add_argument("--natural", action="store_true", help="允许遇到 EOS 自然停止（默认强制生成满 max_tokens）")
    a = p.parse_args()
    if a.concurrency < 1 or not 0 < a.port <= 65535 or not 0 < a.timeout < math.inf:
        p.error("Invalid concurrency, port or timeout")
    result = asyncio.run(benchmark(load_workload(a.workload), a.output, f"http://127.0.0.1:{a.port}",
                                   a.concurrency, a.mode, a.rps, a.timeout, not a.natural))
    print(result)
    raise SystemExit(1 if result["errors"] or result["mismatches"] else 0)


if __name__ == "__main__":
    main()
