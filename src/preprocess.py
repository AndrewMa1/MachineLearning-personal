#!/usr/bin/env python
"""数据预处理脚本：清洗食材、生成文本特征，并创建 5 折划分。"""

from __future__ import annotations

import argparse
import json
import re
import unicodedata
from pathlib import Path
from typing import Iterable, List, Sequence

import pandas as pd
from sklearn.model_selection import StratifiedKFold


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Preprocess cuisine dataset.")
    parser.add_argument("--train-path", type=Path, default=Path("data/train.json"), help="训练集 JSON 路径")
    parser.add_argument("--test-path", type=Path, default=Path("data/test.json"), help="测试集 JSON 路径")
    parser.add_argument("--output-dir", type=Path, default=Path("processed"), help="输出目录")
    parser.add_argument("--separator", type=str, default=" [SEP] ", help="连接清洗后食材的分隔符")
    parser.add_argument("--num-folds", type=int, default=5, help="交叉验证折数")
    parser.add_argument("--seed", type=int, default=42, help="随机种子（用于分层划分）")
    return parser.parse_args()


def normalize_text(text: str) -> str:
    """标准化单个食材文本。"""
    text = unicodedata.normalize("NFKC", text)
    text = text.strip().lower()
    # 仅保留常见字母、数字及部分符号，其余替换为空格
    text = re.sub(r"[^a-z0-9\s\-\/&'()+]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def clean_ingredients(values: Sequence[str]) -> List[str]:
    cleaned: List[str] = []
    for raw in values:
        if not isinstance(raw, str):
            continue
        normalized = normalize_text(raw)
        if normalized:
            cleaned.append(normalized)
    # 去重并排序，弱化顺序噪声
    return sorted(set(cleaned))


def join_ingredients(values: Sequence[str], separator: str) -> str:
    if not values:
        return ""
    return separator.join(values)


def load_dataframe(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")
    return pd.read_json(path)


def ensure_output_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def preprocess_dataframe(df: pd.DataFrame, separator: str, has_label: bool) -> pd.DataFrame:
    required_columns = {"id", "ingredients"}
    missing = required_columns - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns in dataframe: {missing}")

    df = df.copy()
    cleaned_lists = df["ingredients"].apply(clean_ingredients)
    df["clean_ingredients"] = cleaned_lists
    df["text"] = cleaned_lists.apply(lambda items: join_ingredients(items, separator))
    df["num_ingredients"] = cleaned_lists.apply(len)
    df["clean_ingredients_json"] = cleaned_lists.apply(lambda items: json.dumps(items, ensure_ascii=False))

    if has_label and "cuisine" not in df.columns:
        raise ValueError("Training数据缺少 cuisine 标签列")
    return df


def build_label_maps(labels: Iterable[str]) -> tuple[dict[str, int], dict[int, str]]:
    sorted_labels = sorted(set(labels))
    label2id = {label: idx for idx, label in enumerate(sorted_labels)}
    id2label = {idx: label for label, idx in label2id.items()}
    return label2id, id2label


def assign_folds(df: pd.DataFrame, num_folds: int, seed: int) -> pd.DataFrame:
    if "label" not in df.columns:
        raise ValueError("需要 label 列以执行分层划分")
    skf = StratifiedKFold(n_splits=num_folds, shuffle=True, random_state=seed)
    df = df.copy()
    df["fold"] = -1
    for fold_id, (_, val_idx) in enumerate(skf.split(df, df["label"])):
        df.loc[df.index[val_idx], "fold"] = fold_id
    return df


def save_dataframe(df: pd.DataFrame, path: Path, columns: Sequence[str]) -> None:
    subset = df.loc[:, columns]
    try:
        subset.to_parquet(path, index=False)
        return
    except ImportError as err:
        fallback = path.with_suffix(".csv")
        print(
            f"Warning: parquet保存失败（{err}）。已回退为 CSV：{fallback.name}",
        )
        subset.to_csv(fallback, index=False)


def write_json(obj, path: Path) -> None:
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def main() -> None:
    args = parse_args()
    ensure_output_dir(args.output_dir)

    print("Loading raw datasets...")
    train_df = load_dataframe(args.train_path)
    test_df = load_dataframe(args.test_path)

    print("Cleaning training data...")
    train_df = preprocess_dataframe(train_df, separator=args.separator, has_label=True)
    print("Cleaning test data...")
    test_df = preprocess_dataframe(test_df, separator=args.separator, has_label=False)

    label2id, id2label = build_label_maps(train_df["cuisine"])
    train_df["label"] = train_df["cuisine"].map(label2id)
    write_json({"label2id": label2id, "id2label": id2label}, args.output_dir / "label_mappings.json")

    print(f"Assigning {args.num_folds} stratified folds...")
    train_df = assign_folds(train_df, num_folds=args.num_folds, seed=args.seed)
    if (train_df["fold"] == -1).any():
        raise RuntimeError("Fold assignment failed: detected -1 fold values.")

    train_columns = ["id", "cuisine", "label", "fold", "text", "num_ingredients", "clean_ingredients_json"]
    test_columns = ["id", "text", "num_ingredients", "clean_ingredients_json"]

    print("Saving processed datasets...")
    save_dataframe(train_df, args.output_dir / "train_processed.parquet", train_columns)
    save_dataframe(test_df, args.output_dir / "test_processed.parquet", test_columns)

    # 额外保存便于快速查看的 CSV（可选）
    train_df.loc[:, train_columns].to_csv(args.output_dir / "train_processed.csv", index=False)
    test_df.loc[:, test_columns].to_csv(args.output_dir / "test_processed.csv", index=False)

    fold_stats = (
        train_df.groupby("fold")["cuisine"]
        .value_counts()
        .unstack(fill_value=0)
        .to_dict(orient="index")
    )
    write_json({"fold_distribution": fold_stats}, args.output_dir / "fold_stats.json")
    print("Preprocessing completed successfully.")


if __name__ == "__main__":
    main()

