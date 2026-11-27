"""资产下载脚本：从 Hugging Face 下载锁定 commit SHA 的 Qwen3 模型权重（或量化模型）与 WikiText-103 评测语料。

下载内容自动落盘到 models/<tag>/<sha>/ 和 data/wikitext/<sha>/，并写入 asset.json 锁定版本，
保证重复运行或跨机器复现时使用的是完全一致的模型与数据快照。
"""
import argparse
from pathlib import Path

from common import ROOT, dump, read

WIKI = "Salesforce/wikitext"  # 默认语料仓库（仅下载 wikitext-103-raw-v1 的 validation 与 test 分片）


def download(kind, repo, tag, revision, target, patterns=None):
    """解析仓库 commit SHA，下载指定文件模式到本地，并校验完整性及写入 asset.json。"""
    from huggingface_hub import HfApi, snapshot_download

    parent = ROOT / target / tag
    lock = parent / "asset.json"
    prior = read(lock) if lock.exists() else None
    # 优先使用命令行指定的 revision；否则若本地已有 asset.json 则复用已锁定版本，避免静默漂移
    requested = revision or (prior["revision"] if prior else "main")
    info = HfApi().repo_info(repo, repo_type=kind, revision=requested)
    if not info.sha:
        raise RuntimeError(f"Could not resolve {repo}@{requested}")
    dest = parent / info.sha
    snapshot_download(repo, repo_type=kind, revision=info.sha, local_dir=dest,
                      allow_patterns=patterns)
    # 校验关键文件是否下载完整
    if kind == "dataset":
        for split in ("validation", "test"):
            if not list(dest.glob(f"wikitext-103-raw-v1/{split}-*.parquet")):
                raise RuntimeError(f"Missing WikiText {split} shards at {dest}")
    elif not (dest / "config.json").is_file() or not list(dest.glob("*.safetensors")):
        raise RuntimeError(f"Missing model configuration or weights at {dest}")
    # 同时在快照目录和父目录写入元数据，方便脚本按目录反查版本信息
    dump(dest / "asset.json", {"repo": repo, "revision": info.sha})
    dump(lock, {"repo": repo, "revision": info.sha, "directory": dest.name})
    print(dest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["0.6B", "1.7B", "4B"], help="快捷选择 Qwen3 官方模型规模")
    parser.add_argument("--model-id", help="可选：自定义 HF 模型仓库（例如同源 AWQ/GPTQ 量化模型）")
    parser.add_argument("--revision", help="模型分支或 commit SHA（会自动解析为精确 SHA）")
    parser.add_argument("--dataset", action="store_true", help="下载 WikiText-103 raw 的 validation 和 test 语料")
    parser.add_argument("--dataset-revision", help="数据集分支或 commit SHA")
    args = parser.parse_args()
    if not (args.model or args.model_id or args.dataset) or (args.model and args.model_id):
        parser.error("Specify one model selector and/or --dataset")
    if args.model or args.model_id:
        repo = args.model_id or f"Qwen/Qwen3-{args.model}"
        tag = repo.replace("/", "--").lower() if args.model_id else f"qwen3-{args.model.lower()}"
        if Path(tag).name != tag or tag in {".", ".."}:
            parser.error("Invalid model ID")
        download("model", repo, tag, args.revision, "models",
                 ["*.json", "*.jinja", "*.txt", "*.safetensors", "*.model", "README.md"])
    if args.dataset:
        download("dataset", WIKI, "wikitext", args.dataset_revision, "data",
                 ["wikitext-103-raw-v1/validation-*.parquet", "wikitext-103-raw-v1/test-*.parquet",
                  "README.md"])


if __name__ == "__main__":
    main()
