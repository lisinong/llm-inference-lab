"""Hugging Face Transformers 在线推理基线服务（FastAPI + SSE）。

作用：作为项目一中与 vLLM / SGLang 对比的朴素在线服务对照组。
实现特点：
- 提供与 vLLM/SGLang 兼容的 `/v1/models` 和 `/v1/completions`（SSE 流式）接口；
- 仅使用单个 GPU worker 线程 + asyncio FIFO 锁串行执行 `model.generate()`（无 Continuous Batching、无 PagedAttention、无跨请求 Prefix Cache），用于直观对比现代推理引擎在高并发下的吞吐与延迟优势。
"""
import argparse
import asyncio
import json
import os
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from queue import Queue
from pathlib import Path

from common import ALIAS, CONTEXT


def create_app(path):
    """加载 BF16 模型并构建仅支持单路串行贪婪解码的 FastAPI 应用。"""
    import torch
    from fastapi import FastAPI, HTTPException
    from fastapi.responses import StreamingResponse
    from transformers import AutoModelForCausalLM, AutoTokenizer, TextIteratorStreamer

    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    vocab_size = len(tokenizer)
    model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16, local_files_only=True).to("cuda").eval()
    app = FastAPI()
    diagnostic = os.environ.get("LAB_HF_DIAG") == "1"
    if diagnostic:
        print("[HF-DIAG] " + json.dumps({
            "torch_threads": torch.get_num_threads(),
            "torch_interop_threads": torch.get_num_interop_threads(),
            "cpu_affinity_count": len(os.sched_getaffinity(0)),
            "generation_use_cache": getattr(model.generation_config, "use_cache", None),
        }), flush=True)
    fifo = asyncio.Lock()  # FIFO 串行锁：同一时间仅允许一个请求进入 GPU 推理
    gpu_worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="gpu-generate")

    class Streamer(TextIteratorStreamer):
        """自定义流式输出器：统计生成 token 总数，并将增量文本推送到线程安全队列供异步 SSE 消费。"""
        def __init__(self):
            super().__init__(tokenizer, skip_prompt=True, skip_special_tokens=True,
                             clean_up_tokenization_spaces=False)
            self.generated = 0
            self.text_queue = Queue()
            self.stamps = {}

        def mark(self, name):
            if diagnostic and name not in self.stamps:
                self.stamps[name] = time.perf_counter()

        def put(self, value):
            self.mark("prompt_callback" if self.next_tokens_are_prompt else "first_token_callback")
            if not self.next_tokens_are_prompt:
                self.generated += value.numel()
            super().put(value)

        def on_finalized_text(self, text, stream_end=False):
            if text:
                self.mark("first_text_ready")
                self.text_queue.put(("text", text))

    @app.get("/v1/models")
    async def models():
        return {"data": [{"id": ALIAS}]}

    @app.post("/v1/completions")
    async def completions(body: dict):
        request_received = time.perf_counter() if diagnostic else 0.0
        request_id = uuid.uuid4().hex[:8] if diagnostic else ""
        ids = body.get("prompt")
        limit = body.get("max_tokens", 16)
        fixed = body.get("ignore_eos", False)
        if body.get("model") != ALIAS or body.get("temperature", 0) != 0 or not body.get("stream"):
            raise HTTPException(400, "Use the lab model, greedy decoding and streaming")
        if isinstance(ids, str):
            ids = tokenizer.encode(ids, add_special_tokens=False)
        if (not isinstance(ids, list) or not ids or
                any(type(i) is not int or not 0 <= i < vocab_size for i in ids) or
                type(limit) is not int or not 0 < limit <= CONTEXT - len(ids)):
            raise HTTPException(400, "Invalid token IDs or context length")

        def generate(streamer):
            """在独立工作线程中同步执行模型生成。"""
            try:
                streamer.mark("worker_start")
                with torch.inference_mode():
                    streamer.mark("tensor_start")
                    x = torch.tensor([ids], device="cuda")
                    streamer.mark("tensor_return")
                    kwargs = {"eos_token_id": None} if fixed else {}
                    streamer.mark("generate_start")
                    model.generate(x, attention_mask=torch.ones_like(x), do_sample=False,
                                   max_new_tokens=limit, pad_token_id=tokenizer.pad_token_id,
                                   streamer=streamer, **kwargs)
                streamer.mark("generate_end")
                streamer.text_queue.put(("end", streamer.generated))
            except Exception as exc:
                streamer.text_queue.put(("error", str(exc)))

        def event(data):
            return f"data: {json.dumps(data, ensure_ascii=False)}\n\n"

        async def stream():
            async with fifo:
                streamer = Streamer()
                if diagnostic:
                    streamer.stamps["received"] = request_received
                streamer.mark("lock_acquired")
                job = asyncio.get_running_loop().run_in_executor(gpu_worker, generate, streamer)
                try:
                    while True:
                        kind, value = await asyncio.to_thread(streamer.text_queue.get)
                        if kind == "text":
                            streamer.mark("first_sse_yield")
                            yield event({"choices": [{"text": value, "finish_reason": None}]})
                        elif kind == "error":
                            yield event({"error": value})
                            break
                        else:
                            # 生成结束：依次发送 finish_reason、usage 统计与 [DONE] 标记
                            yield event({"choices": [{"text": "", "finish_reason":
                                         "length" if value == limit else "stop"}]})
                            yield event({"choices": [], "usage": {"prompt_tokens": len(ids),
                                         "completion_tokens": value, "total_tokens": len(ids) + value}})
                            yield "data: [DONE]\n\n"
                            break
                finally:
                    # 即使客户端提前断开，也等待 GPU 推理线程安全结束再释放锁
                    await asyncio.shield(job)
                    if diagnostic:
                        streamer.mark("stream_end")
                        stamps = streamer.stamps
                        base = stamps["received"]
                        print("[HF-DIAG] " + json.dumps({
                            "request_id": request_id,
                            "input_tokens": len(ids),
                            "generated_tokens": streamer.generated,
                            "relative_ms": {k: round((v - base) * 1000, 3)
                                            for k, v in stamps.items()},
                        }), flush=True)

        return StreamingResponse(stream(), media_type="text/event-stream")

    return app


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True, help="本地模型快照目录")
    p.add_argument("--port", type=int, default=8000, help="监听端口（仅绑定 127.0.0.1）")
    a = p.parse_args()
    import uvicorn
    uvicorn.run(create_app(a.model), host="127.0.0.1", port=a.port, workers=1)


if __name__ == "__main__":
    main()
