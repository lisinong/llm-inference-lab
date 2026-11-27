"""推理质量校验脚本：使用固定题集（workloads/quality_tasks.json）检验服务输出正确性。

特点：
- 使用目标模型自带的 chat template，并显式关闭思考模式（enable_thinking=False）；
- 允许自然遇到 EOS 停止（fixed=False），通过精确匹配检验答案（若含 </think> 标签则取其后正文）；
- 可用于 smoke 冒烟、三框架对齐检查以及项目二量化模型（AWQ/GPTQ）掉点验证，结果写入 quality.json。
"""
import argparse
import asyncio
import json
import re
from pathlib import Path

from bench_client import benchmark
from common import dump, read


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True, help="本地模型快照目录（用于加载 tokenizer 与 chat template）")
    p.add_argument("--output", type=Path, required=True, help="质量测试结果输出目录（独占新建）")
    p.add_argument("--port", type=int, default=8000, help="目标推理服务端口")
    a = p.parse_args()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.model, local_files_only=True)
    tasks = read(Path(__file__).resolve().parents[1] / "workloads" / "quality_tasks.json")
    rows = []
    for i, task in enumerate(tasks):
        # 统一关闭思考模式并应用 chat template，转成精确 token IDs
        ids = tok.apply_chat_template([{"role": "user", "content": task[0]}], tokenize=True,
                                      add_generation_prompt=True, enable_thinking=False)
        rows.append({"id": i, "ids": ids, "input_tokens": len(ids), "max_tokens": 64, "seed": 42})
    a.output.mkdir(parents=True, exist_ok=False)
    raw = a.output / "requests.jsonl"
    # 单并发、自然停止模式发送全部题目
    asyncio.run(benchmark(rows, raw, f"http://127.0.0.1:{a.port}", 1, "closed", fixed=False))

    def normalize(text):
        """归一化答案文本：去空白、转小写并仅保留字母/数字/连字符。"""
        return re.sub(r"[^a-z0-9-]", "", text.strip().lower())

    def extract(text):
        """若输出中残留思考块，仅提取 </think> 之后的最终回答再做归一化。"""
        return normalize(text.rsplit("</think>", 1)[-1])

    cases = []
    for line in raw.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        prompt, target = tasks[row["id"]]
        cases.append({"prompt": prompt, "expected": target, "actual": row["text"],
                      "pass": not row["error"] and extract(row["text"]) == normalize(target)})
    dump(a.output / "quality.json", {"passed": sum(case["pass"] for case in cases), "cases": cases})


if __name__ == "__main__":
    main()
