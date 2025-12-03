#!/usr/bin/env python
"""读取 processed 数据并完成 DistilBERT 分词，保存 5 折数据集。"""

from __future__ import annotations

import argparse
from pathlib import Path

from datasets import DatasetDict
from transformers import AutoTokenizer

from dataset import DataConfig, TokenizerConfig, create_tokenized_datasets, get_fold_split


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Tokenize cuisine datasets for DistilBERT.")
    parser.add_argument("--train-path", type=Path, default=Path("processed/train_processed.csv"), help="训练处理后 CSV")
    parser.add_argument("--test-path", type=Path, default=Path("processed/test_processed.csv"), help="测试处理后 CSV")
    parser.add_argument("--tokenizer-name", type=str, default="distilbert/distilbert-base-uncased", help="Tokenizer 名称或本地路径")
    parser.add_argument("--max-length", type=int, default=256, help="最大序列长度")
    parser.add_argument("--output-dir", type=Path, default=Path("processed/tokenized"), help="保存 tokenized dataset 的目录")
    parser.add_argument("--num-proc", type=int, default=None, help="datasets.map 的并行进程数")
    parser.add_argument("--overwrite", action="store_true", help="若目标目录存在则覆盖")
    return parser.parse_args()


def ensure_dir(path: Path, overwrite: bool = False) -> None:
    if path.exists() and overwrite:
        import shutil

        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)


def main() -> None:
    args = parse_args()

    data_cfg = DataConfig(train_path=args.train_path, test_path=args.test_path)
    tokenizer_cfg = TokenizerConfig(pretrained_name=args.tokenizer_name, max_length=args.max_length)

    print("Loading tokenizer and processed datasets...")
    tokenized = create_tokenized_datasets(data_cfg, tokenizer_cfg, num_proc=args.num_proc)

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_name)

    ensure_dir(args.output_dir, overwrite=args.overwrite)
    print(f"Saving full tokenized datasets to {args.output_dir} ...")
    tokenized.save_to_disk(args.output_dir / "full")

    folds = sorted(set(tokenized["train"]["fold"]))
    print(f"Detected folds: {folds}")
    for fold_id in folds:
        print(f"Preparing fold {fold_id} dataset...")
        fold_dataset = get_fold_split(tokenized["train"], fold_id=fold_id)
        fold_dir = args.output_dir / f"fold_{fold_id}"
        ensure_dir(fold_dir, overwrite=args.overwrite)
        fold_dataset.save_to_disk(fold_dir)

    # 保存 tokenizer 配置，便于训练时加载
    tokenizer.save_pretrained(args.output_dir / "tokenizer")
    print("Tokenization pipeline finished successfully.")


if __name__ == "__main__":
    main()

