"""数据管道与分词工具，便于后续训练 DistilBERT 模型。"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional, Sequence, Tuple, TYPE_CHECKING

import pandas as pd
from datasets import Dataset, DatasetDict
from transformers import AutoTokenizer, DataCollatorWithPadding, PreTrainedTokenizerBase

if TYPE_CHECKING:  # pragma: no cover
    from torch.utils.data import DataLoader


@dataclass
class DataConfig:
    train_path: Path = Path("processed/train_processed.csv")
    test_path: Path = Path("processed/test_processed.csv")
    label_column: str = "label"
    fold_column: str = "fold"
    text_column: str = "text"
    id_column: str = "id"
    keep_columns: Sequence[str] = (  # 需要在 tokenized dataset 中保留的列
        "id",
        "cuisine",
        "label",
        "fold",
        "num_ingredients",
    )


@dataclass
class TokenizerConfig:
    pretrained_name: str = "distilbert/distilbert-base-uncased"
    max_length: int = 256
    padding: str = "longest"
    truncation: bool = True
    use_fast: bool = True


def load_processed_data(config: DataConfig) -> Tuple[pd.DataFrame, pd.DataFrame]:
    train_df = pd.read_csv(config.train_path)
    test_df = pd.read_csv(config.test_path)
    expected_cols = {config.id_column, config.text_column}
    if not expected_cols.issubset(train_df.columns):
        missing = expected_cols - set(train_df.columns)
        raise ValueError(f"训练集缺少必要字段: {missing}")
    if not expected_cols.issubset(test_df.columns):
        missing = expected_cols - set(test_df.columns)
        raise ValueError(f"测试集缺少必要字段: {missing}")
    return train_df, test_df


def build_hf_datasets(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> DatasetDict:
    train_dataset = Dataset.from_pandas(train_df, preserve_index=False)
    test_dataset = Dataset.from_pandas(test_df, preserve_index=False)
    return DatasetDict({"train": train_dataset, "test": test_dataset})


def load_tokenizer(tokenizer_cfg: TokenizerConfig) -> PreTrainedTokenizerBase:
    tokenizer = AutoTokenizer.from_pretrained(
        tokenizer_cfg.pretrained_name,
        use_fast=tokenizer_cfg.use_fast,
    )
    # DistilBERT 无 token_type_ids，手动关闭更安全
    tokenizer.model_max_length = tokenizer_cfg.max_length
    return tokenizer


def tokenize_dataset(
    dataset: Dataset,
    tokenizer: PreTrainedTokenizerBase,
    text_column: str,
    max_length: int,
    remove_columns: Optional[Iterable[str]] = None,
    num_proc: Optional[int] = None,
) -> Dataset:
    if text_column not in dataset.column_names:
        raise ValueError(f"列 {text_column} 不存在，无法分词。")

    def _tokenize(batch):
        return tokenizer(
            batch[text_column],
            truncation=True,
            padding=False,
            max_length=max_length,
        )

    remove_columns = list(remove_columns or [])
    # remove pandas生成的隐藏列
    for col in dataset.column_names:
        if col.startswith("__index_level"):
            remove_columns.append(col)
    tokenized = dataset.map(
        _tokenize,
        batched=True,
        remove_columns=remove_columns,
        desc=f"Tokenizing {text_column}",
        num_proc=num_proc,
    )
    return tokenized


def create_tokenized_datasets(
    data_cfg: DataConfig,
    tokenizer_cfg: TokenizerConfig,
    num_proc: Optional[int] = None,
) -> DatasetDict:
    train_df, test_df = load_processed_data(data_cfg)
    hf_datasets = build_hf_datasets(train_df, test_df)
    tokenizer = load_tokenizer(tokenizer_cfg)
    remove_cols = [col for col in train_df.columns if col not in data_cfg.keep_columns and col != data_cfg.text_column]
    tokenized_train = tokenize_dataset(
        hf_datasets["train"],
        tokenizer,
        text_column=data_cfg.text_column,
        max_length=tokenizer_cfg.max_length,
        remove_columns=remove_cols,
        num_proc=num_proc,
    )
    test_keep_cols = [col for col in test_df.columns if col in {data_cfg.id_column, data_cfg.text_column, "num_ingredients"}]
    remove_test_cols = [col for col in test_df.columns if col not in test_keep_cols]
    tokenized_test = tokenize_dataset(
        hf_datasets["test"],
        tokenizer,
        text_column=data_cfg.text_column,
        max_length=tokenizer_cfg.max_length,
        remove_columns=remove_test_cols,
        num_proc=num_proc,
    )
    return DatasetDict({"train": tokenized_train, "test": tokenized_test})


def get_fold_split(
    tokenized_train: Dataset,
    fold_id: int,
    fold_column: str = "fold",
) -> DatasetDict:
    if fold_column not in tokenized_train.column_names:
        raise ValueError(f"Tokenized 数据中缺少 {fold_column} 列，无法按折切分。")

    def is_fold(example):
        return example[fold_column] == fold_id

    train_split = tokenized_train.filter(lambda ex: ex[fold_column] != fold_id)
    val_split = tokenized_train.filter(is_fold)
    return DatasetDict({"train": train_split, "validation": val_split})


def prepare_dataloader(
    dataset: Dataset,
    tokenizer: PreTrainedTokenizerBase,
    batch_size: int,
    label_column: Optional[str] = "label",
    shuffle: bool = False,
    num_workers: int = 0,
) -> "DataLoader":
    try:
        from torch.utils.data import DataLoader
    except ImportError as err:  # pragma: no cover
        raise ImportError("Torch 未安装，无法构建 DataLoader。请先安装 torch。") from err
    columns = ["input_ids", "attention_mask"]
    if label_column and label_column in dataset.column_names:
        columns.append(label_column)
    dataset.set_format(type="torch", columns=columns)
    collator = DataCollatorWithPadding(tokenizer=tokenizer, padding="longest")
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        collate_fn=collator,
    )


def create_fold_dataloaders(
    tokenized_train: Dataset,
    tokenizer: PreTrainedTokenizerBase,
    fold_id: int,
    batch_size: int = 16,
    num_workers: int = 0,
    fold_column: str = "fold",
) -> Tuple["DataLoader", "DataLoader"]:
    split = get_fold_split(tokenized_train, fold_id=fold_id, fold_column=fold_column)
    train_loader = prepare_dataloader(
        split["train"],
        tokenizer=tokenizer,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
    )
    val_loader = prepare_dataloader(
        split["validation"],
        tokenizer=tokenizer,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
    )
    return train_loader, val_loader

