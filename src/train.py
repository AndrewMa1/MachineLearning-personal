#!/usr/bin/env python
"""使用 DistilBERT 进行菜系分类训练，支持 5 折交叉验证。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

import numpy as np
from datasets import Dataset, DatasetDict, load_from_disk
from sklearn.metrics import accuracy_score, f1_score
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
)

from dataset import get_fold_split


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train DistilBERT cuisine classifier.")
    parser.add_argument("--tokenized-dir", type=Path, default=Path("processed/tokenized/full"), help="tokenized DatasetDict 路径")
    parser.add_argument("--tokenizer-path", type=Path, default=Path("processed/tokenized/tokenizer"), help="tokenizer 目录（若不存在则回退至模型权重）")
    parser.add_argument("--label-map-path", type=Path, default=Path("processed/label_mappings.json"), help="label2id/id2label JSON 文件")
    parser.add_argument("--model-name-or-path", type=str, default="distilbert/distilbert-base-uncased", help="预训练模型名称或本地权重路径")
    parser.add_argument("--output-dir", type=Path, default=Path("model/distilbert"), help="保存权重与日志的根目录")
    parser.add_argument("--fold-ids", type=int, nargs="+", default=[0], help="要训练的折编号，例如 0 1 2 3 4")
    parser.add_argument("--num-epochs", type=float, default=4.0, help="训练轮数")
    parser.add_argument("--learning-rate", type=float, default=2e-5, help="初始学习率")
    parser.add_argument("--weight-decay", type=float, default=0.01, help="权重衰减系数")
    parser.add_argument("--warmup-ratio", type=float, default=0.1, help="warmup 比例")
    parser.add_argument("--per-device-train-batch-size", type=int, default=16, help="单设备训练 batch size")
    parser.add_argument("--per-device-eval-batch-size", type=int, default=32, help="单设备验证 batch size")
    parser.add_argument("--gradient-accumulation-steps", type=int, default=1, help="梯度累积步数")
    parser.add_argument("--logging-steps", type=int, default=50, help="日志记录步数")
    parser.add_argument("--save-total-limit", type=int, default=2, help="最多保留的 checkpoint 数量")
    parser.add_argument("--max-steps", type=int, default=-1, help="若 >0 则限定训练步数（用于调试）")
    parser.add_argument("--seed", type=int, default=42, help="随机种子")
    parser.add_argument("--fp16", action="store_true", help="开启 fp16 训练（需 GPU 支持）")
    parser.add_argument("--bf16", action="store_true", help="开启 bf16 训练（需硬件支持）")
    parser.add_argument("--report-to", type=str, default="none", help="Trainer report_to 参数，默认关闭 wandb 等")
    parser.add_argument("--dataloader-num-workers", type=int, default=2, help="DataLoader worker 数（CPU/MPS 环境可适当调小）")
    parser.add_argument("--resume-from-checkpoint", type=str, default=None, help="继续训练的 checkpoint 路径")
    return parser.parse_args()


def load_label_maps(path: Path) -> tuple[Dict[str, int], Dict[int, str]]:
    if not path.exists():
        raise FileNotFoundError(f"标签映射文件不存在：{path}")
    data = json.loads(path.read_text())
    return data["label2id"], {int(k): v for k, v in data["id2label"].items()}


def rename_label_column(dataset: Dataset) -> Dataset:
    if "labels" in dataset.column_names:
        return dataset
    if "label" not in dataset.column_names:
        raise ValueError("数据集中缺少 label 列，无法训练。")
    return dataset.rename_column("label", "labels")


def build_trainer(
    fold_id: int,
    datasets: DatasetDict,
    tokenizer,
    label2id: Dict[str, int],
    id2label: Dict[int, str],
    args: argparse.Namespace,
) -> Trainer:
    fold_split = get_fold_split(datasets["train"], fold_id=fold_id)
    train_dataset = rename_label_column(fold_split["train"])
    eval_dataset = rename_label_column(fold_split["validation"])

    model = AutoModelForSequenceClassification.from_pretrained(
        args.model_name_or_path,
        num_labels=len(label2id),
        id2label=id2label,
        label2id=label2id,
        problem_type="single_label_classification",
    )

    output_dir = args.output_dir / f"fold_{fold_id}"
    output_dir.mkdir(parents=True, exist_ok=True)

    training_args = TrainingArguments(
        output_dir=str(output_dir),
        per_device_train_batch_size=args.per_device_train_batch_size,
        per_device_eval_batch_size=args.per_device_eval_batch_size,
        num_train_epochs=args.num_epochs,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        warmup_ratio=args.warmup_ratio,
        logging_steps=args.logging_steps,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=args.save_total_limit,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        greater_is_better=True,
        fp16=args.fp16,
        bf16=args.bf16,
        max_steps=args.max_steps,
        seed=args.seed,
        dataloader_num_workers=args.dataloader_num_workers,
        report_to=args.report_to,
    )

    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        preds = np.argmax(logits, axis=-1)
        return {
            "accuracy": accuracy_score(labels, preds),
            "macro_f1": f1_score(labels, preds, average="macro"),
        }

    return Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        tokenizer=tokenizer,
        compute_metrics=compute_metrics,
    )


def main() -> None:
    args = parse_args()

    datasets = load_from_disk(str(args.tokenized_dir))
    if not isinstance(datasets, DatasetDict) or "train" not in datasets:
        raise ValueError(f"{args.tokenized_dir} 未包含 train split，请先运行分词脚本。")

    label2id, id2label = load_label_maps(args.label_map_path)

    tokenizer_path = args.tokenizer_path if args.tokenizer_path.exists() else args.model_name_or_path
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)

    for fold_id in args.fold_ids:
        print(f"===== Training fold {fold_id} =====")
        trainer = build_trainer(fold_id, datasets, tokenizer, label2id, id2label, args)
        trainer.train(resume_from_checkpoint=args.resume_from_checkpoint)
        metrics = trainer.evaluate()
        trainer.log_metrics(f"eval_fold_{fold_id}", metrics)
        trainer.save_metrics(f"eval_fold_{fold_id}", metrics)
        trainer.save_state()
        trainer.save_model(trainer.args.output_dir)
        print(f"Fold {fold_id} finished. Metrics: {metrics}")


if __name__ == "__main__":
    main()

