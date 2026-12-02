"""项目一 P1-01 离线基线脚本：测试 Transformers 静态批处理（Fixed Batching）与 KV Cache 开关影响。

主要功能：
1. 探测单步 Prefill 与 Decode 的 logits / past_key_values 张量形状，并估算单 token KV Cache 理论显存占用（写入 kv_probe.json）；
2. 在 use_cache=True / False 及不同 batch size（默认 1/4/8/16）下执行贪婪解码，测量真实吞吐（output_tok_s）与峰值显存（peak_allocated_mib）；
3. 校验不同 batch size / KV 开关下的生成 token IDs 是否完全一致（matches_reference），结果写入 batches.jsonl。
"""
import argparse
import json
import math
import time
from pathlib import Path

from common import dump, load_workload, read, sha256


def kv_estimate(config, tokens, batch, bytes_per_element=2):
    """按模型结构估算 KV Cache 理论字节数：2(K/V) × 层数 × KV头数 × 头维度 × 精度字节数 × token数 × batch。"""
    head_dim = getattr(config, "head_dim", None) or config.hidden_size // config.num_attention_heads
    return 2 * config.num_hidden_layers * config.num_key_value_heads * head_dim * bytes_per_element * tokens * batch


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True, help="本地模型快照目录")
    p.add_argument("--workload", type=Path, required=True, help="等长输出的工作负载 JSONL（如 i128-o128.jsonl）")
    p.add_argument("--output", type=Path, required=True, help="结果输出目录（独占新建）")
    p.add_argument("--batches", type=int, nargs="+", default=[1, 4, 8, 16], help="要测试的静态 batch size 列表")
    p.add_argument("--repeats", type=int, default=3, help="每个配置的重复测试次数")
    p.add_argument("--samples", type=int, default=16, help="从工作负载中取前多少条样本参与测试")
    p.add_argument("--no-progress", action="store_true", help="关闭终端进度展示")
    a = p.parse_args()
    if min(*a.batches, a.repeats, a.samples) < 1:
        p.error("Batch, sample and repeat counts must be positive")
    rows = load_workload(a.workload)[:a.samples]
    outputs = {row["max_tokens"] for row in rows}
    if len(outputs) != 1:
        p.error("Offline benchmark requires one output length")
    limit = outputs.pop()
    import torch
    from tqdm.auto import tqdm

    def log(message):
        if not a.no_progress:
            tqdm.write(message)

    total_batches = 2 * a.repeats * sum(
        math.ceil(len(rows) / size) for size in a.batches
    )
    log(f"[P1-01] samples={len(rows)}, repeats={a.repeats}, "
        f"configs={2 * len(a.batches)}, measured batches={total_batches}")
    log("[1/3] Loading tokenizer and model...")
    from transformers import AutoModelForCausalLM, AutoTokenizer

    # Decoder-only 模型批量生成必须左填充（left padding）
    tok = AutoTokenizer.from_pretrained(a.model, local_files_only=True)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16,
                                               local_files_only=True).to("cuda").eval()
    a.output.mkdir(parents=True, exist_ok=False)
    dump(a.output / "manifest.json", {"model": read(a.model / "asset.json"), "workload": str(a.workload),
        "workload_sha256": sha256(a.workload), "torch": torch.__version__, "dtype": "bfloat16",
        "gpu": torch.cuda.get_device_name(), "batches": a.batches, "repeats": a.repeats,
        "clock_scope": "model.generate with GPU synchronization"})

    with torch.inference_mode():
        # 第一部分：单步 Prefill -> Decode 探针，直观记录 KV Cache 形状与理论大小
        log("[2/3] Running Prefill / Decode KV probe...")
        x = torch.tensor([rows[0]["ids"]], device="cuda")
        prefill = model(x, use_cache=True)
        next_id = prefill.logits[:, -1].argmax(-1, keepdim=True)
        decode = model(next_id, past_key_values=prefill.past_key_values, use_cache=True)
        dump(a.output / "kv_probe.json", {"prefill_logits": list(prefill.logits.shape),
             "decode_logits": list(decode.logits.shape), "first_token_id": next_id.item(),
             "estimated_kv_bytes_per_token": kv_estimate(model.config, 1, 1),
             "first_layer_key_shape": list(decode.past_key_values.layers[0].keys.shape)})
        del prefill, decode

        # 第二部分：遍历 KV Cache 开关 × batch size × repeat，记录吞吐、峰值显存与输出一致性
        reference = {}
        log("[3/3] Running offline benchmark (warmups excluded from timing)...")
        with (a.output / "batches.jsonl").open("x", buffering=1, encoding="utf-8") as out, \
                tqdm(total=total_batches, desc="Overall batches", unit="batch",
                     position=0, dynamic_ncols=True, disable=a.no_progress) as overall:
            for cache in (True, False):
                for size in a.batches:
                    label = f"KV={'ON' if cache else 'OFF'} B={size}"
                    config_batches = a.repeats * math.ceil(len(rows) / size)
                    successful = errors = tokens = 0
                    measured_s = peak_mib = 0.0
                    with tqdm(total=config_batches, desc=label, unit="batch",
                              position=1, leave=False, dynamic_ncols=True,
                              disable=a.no_progress) as progress:
                        for repeat in range(a.repeats):
                            for start in range(0, len(rows), size):
                                batch = rows[start:start + size]
                                record = {"batch_size": len(batch), "configured_batch": size, "use_cache": cache,
                                          "repeat": repeat + 1, "ids": [r["id"] for r in batch]}
                                try:
                                    x = tok.pad({"input_ids": [r["ids"] for r in batch]}, padding=True,
                                                return_tensors="pt").to("cuda")
                                    kwargs = {**x, "do_sample": False, "eos_token_id": None, "max_new_tokens": limit,
                                              "use_cache": cache, "pad_token_id": tok.pad_token_id}
                                    # 每个 (cache, size) 组合的首次执行前先做 1 次预热，排除首次 kernel 初始化开销
                                    if repeat == start == 0:
                                        progress.set_postfix_str("warmup", refresh=True)
                                        model.generate(**kwargs)
                                        progress.set_postfix_str("measuring", refresh=True)
                                    torch.cuda.synchronize()
                                    torch.cuda.reset_peak_memory_stats()
                                    begin = time.perf_counter()
                                    y = model.generate(**kwargs)
                                    torch.cuda.synchronize()
                                    elapsed = time.perf_counter() - begin
                                    ids = y[:, x.input_ids.shape[1]:].tolist()
                                    count = sum(map(len, ids))
                                    record.update(elapsed_s=elapsed, output_tokens=count, output_tok_s=count / elapsed,
                                                  peak_allocated_mib=torch.cuda.max_memory_allocated() / 2**20,
                                                  kv_estimate_bytes=kv_estimate(model.config, y.shape[1], len(batch)) if cache else 0,
                                                  lengths=list(map(len, ids)), texts=tok.batch_decode(ids, skip_special_tokens=True),
                                                  output_token_ids=ids)
                                    # 以首次跑出的输出序列作为参考，校验后续不同 batch/KV 设置下贪婪结果是否一致
                                    record["matches_reference"] = [reference.setdefault(r["id"], seq) == seq
                                                                   for r, seq in zip(batch, ids)]
                                except torch.cuda.OutOfMemoryError as exc:
                                    record["error"] = str(exc)
                                out.write(json.dumps(record, ensure_ascii=False) + "\n")
                                if "error" in record:
                                    errors += 1
                                    log(f"[OOM] {label}, repeat={repeat + 1}, start={start}")
                                else:
                                    successful += 1
                                    tokens += record["output_tokens"]
                                    measured_s += record["elapsed_s"]
                                    peak_mib = max(peak_mib, record["peak_allocated_mib"])
                                progress.set_postfix(rep=f"{repeat + 1}/{a.repeats}",
                                                     errors=errors, refresh=False)
                                progress.update(1)
                                overall.update(1)
                    throughput = f"{tokens / measured_s:.2f} tok/s" if measured_s else "N/A"
                    peak = f"{peak_mib:.1f} MiB" if successful else "N/A"
                    log(f"[DONE] {label}: success={successful}/{config_batches}, "
                        f"errors={errors}, throughput={throughput}, peak={peak}")
        log(f"[FINISHED] Results: {a.output}")


if __name__ == "__main__":
    main()
