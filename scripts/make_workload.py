"""单个工作负载生成脚本：基于目标模型的 tokenizer 和 WikiText 语料构造精确 token 长度的请求集（JSONL）。

核心特点：
- 使用目标模型 tokenizer 预先切分出精确长度的 token ID，避免各引擎因文本分词差异导致长度不一致；
- 支持共享前缀（用于 Prefix Cache / RadixAttention 实验）和泊松到达时间（用于 RPS/trace 压测）；
- 使用独占写模式（"x"）防止覆盖已有实验数据，并同步生成 .meta.json 记录模型/语料版本与 SHA-256。
"""
import argparse
import json
import random
from pathlib import Path

from common import CONTEXT, dump, read, sha256


def corpus(dataset, split, tokenizer):
    """读取 WikiText 指定分片（validation 或 test）的文本，并用目标 tokenizer 编码为连续 token ID 流。"""
    import pyarrow.parquet as pq

    paths = sorted(dataset.glob(f"wikitext-103-raw-v1/{split}-*.parquet"))
    if not paths:
        raise ValueError(f"No {split} shards in {dataset}")
    texts = [line for path in paths for line in pq.read_table(path, columns=["text"])["text"].to_pylist()
             if line and line.strip()]
    return tokenizer.encode("\n".join(texts), add_special_tokens=False)


def make_rows(tokens, decode, count, pairs, seed, prefix, proportion, rps):
    """从 token 流中按固定随机种子采样构造 count 条去重请求，支持共享前缀比例和泊松到达时刻。"""
    rng = random.Random(seed)
    longest = max(n for n, _ in pairs)
    if len(tokens) < longest + prefix:
        raise ValueError("Corpus is too short")
    # 均匀分配各类 (input_len, output_len) 组合并打乱顺序
    lengths = [pairs[i % len(pairs)] for i in range(count)]
    rng.shuffle(lengths)
    # 按 proportion 比例选出共享同一前缀的请求索引
    shared = set(rng.sample(range(count), round(count * proportion))) if prefix else set()
    common = tokens[:prefix]
    seen = set()
    rows = []
    arrival = 0.0
    for i, (n, output) in enumerate(lengths):
        head = common if i in shared else []
        width = n - len(head)
        # 最多尝试 1000 次，确保每条请求的后缀片段不重复且非共享请求不会意外撞到公共前缀
        for _ in range(1000):
            start = rng.randint(prefix, len(tokens) - width)
            ids = head + tokens[start:start + width]
            key = (bool(head), tuple(ids[len(head):len(head) + 16]))
            if key not in seen and (not prefix or i in shared or ids[:prefix] != common):
                seen.add(key)
                break
        else:
            raise ValueError("Unable to produce enough distinct prompts")
        rows.append({"id": i, "prompt": decode(ids), "ids": ids, "input_tokens": n,
                     "max_tokens": output, "seed": seed, "arrival_s": arrival,
                     "shared_prefix": i in shared})
        if rps:
            # 若指定 trace-rps，则按指数分布累加泊松到达时刻（秒）
            arrival += rng.expovariate(rps)
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True, help="本地模型快照目录路径")
    p.add_argument("--dataset", type=Path, required=True, help="本地 WikiText 快照目录路径")
    p.add_argument("--split", choices=["validation", "test"], default="validation", help="语料分片：调参用 validation，终验用 test")
    p.add_argument("--pairs", default="512:128", help="逗号分隔的 输入长度:输出长度 列表，例如 128:64,512:128")
    p.add_argument("--count", type=int, default=200, help="生成的请求条数")
    p.add_argument("--seed", type=int, default=42, help="随机种子，保证可复现")
    p.add_argument("--prefix", type=int, default=0, help="共享前缀的 token 长度")
    p.add_argument("--share", type=float, default=0, help="使用共享前缀的请求比例（0~1）")
    p.add_argument("--trace-rps", type=float, default=0, help="泊松到达速率（req/s），0 表示不生成到达时间戳")
    p.add_argument("--output", type=Path, required=True, help="输出 JSONL 文件路径")
    a = p.parse_args()
    try:
        pairs = [tuple(map(int, pair.split(":"))) for pair in a.pairs.split(",")]
        valid = all(0 < n and 0 < m and n + m <= CONTEXT and 0 <= a.prefix < n for n, m in pairs)
    except ValueError:
        valid = False
    if not valid or a.count < 1 or not 0 <= a.share <= 1 or not 0 <= a.trace_rps < float("inf"):
        p.error("Invalid lengths, prefix, count or arrivals")
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(a.model, local_files_only=True)
    tokens = corpus(a.dataset, a.split, tokenizer)
    rows = make_rows(tokens, tokenizer.decode, a.count, pairs, a.seed, a.prefix, a.share, a.trace_rps)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    # 使用 "x" 模式独占创建，防止误覆盖已有工作负载
    with a.output.open("x", encoding="utf-8") as out:
        for row in rows:
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
    # 写入对应的元数据与 SHA-256 校验文件，供 run_experiments.py 运行前核验
    dump(a.output.with_suffix(".meta.json"), {**vars(a), "model": str(a.model.resolve()),
         "dataset": str(a.dataset.resolve()), "output": str(a.output),
         "model_asset": read(a.model / "asset.json"), "dataset_asset": read(a.dataset / "asset.json"),
         "sha256": sha256(a.output)})


if __name__ == "__main__":
    main()
