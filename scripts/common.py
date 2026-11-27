"""公共基础模块：定义全局常量（项目根目录、上下文长度、统一模型别名）以及 JSON/SHA-256/工作负载读写契约。"""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]  # 项目根目录 llm-inference-lab
CONTEXT = 4096                              # 实验统一最大上下文长度（输入 + 输出 token 上限）
ALIAS = "lab-model"                         # 各推理引擎对外暴露的统一模型名称，便于客户端无差别调用


def dump(path, data):
    """将数据以 UTF-8、2 空格缩进的 JSON 格式写入文件。"""
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def read(path):
    """读取并解析 UTF-8 JSON 文件。"""
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path):
    """计算文件的 SHA-256 校验和，用于资产与工作负载的防篡改校验。"""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load_workload(path):
    """读取 JSONL 格式的工作负载文件，并校验请求 ID 唯一性及 token 长度是否在上下文上限内。"""
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not rows or len({row["id"] for row in rows}) != len(rows):
        raise ValueError("Workload must contain unique request IDs")
    for row in rows:
        # 确保实际 token ID 长度与声明的 input_tokens 一致，且输入+输出不超过 CONTEXT(4096)
        if not 0 < len(row["ids"]) == row["input_tokens"] or not 0 < row["max_tokens"] <= CONTEXT - row["input_tokens"]:
            raise ValueError(f"Invalid token budget for {row['id']}")
    return rows
