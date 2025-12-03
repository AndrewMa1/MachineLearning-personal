#!/usr/bin/env python
"""对训练完成的 DistilBERT 模型进行评估与误差分析。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from datasets import Dataset, DatasetDict, load_from_disk
from sklearn.metrics import classification_report, confusion_matrix
from transformers import AutoModelForSequenceClassification, AutoTokenizer, Trainer, TrainingArguments

from dataset import get_fold_split


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate trained cuisine classifier and export analysis artifacts.")
    parser.add_argument("--tokenized-dir", type=Path, default=Path("processed/tokenized/full"), help="tokenized DatasetDict 路径")
    parser.add_argument("--tokenizer-path", type=Path, default=Path("processed/tokenized/tokenizer"), help="tokenizer 目录")
    parser.add_argument("--label-map-path", type=Path, default=Path("processed/label_mappings.json"), help="label2id/id2label JSON")
    parser.add_argument("--model-root", type=Path, default=Path("model/distilbert"), help="各折 checkpoint 的根目录，内部需包含 fold_k 子目录")
    parser.add_argument("--output-dir", type=Path, default=Path("analysis"), help="评估输出目录")
    parser.add_argument("--fold-ids", type=int, nargs="+", default=None, help="需要评估的折列表（默认检测 model_root 下所有 fold_*）")
    parser.add_argument("--per-device-eval-batch-size", type=int, default=32, help="评估 batch size")
    parser.add_argument("--topk-errors", type=int, default=20, help="保存多少条典型误差样例")
    return parser.parse_args()


def load_label_maps(path: Path) -> Tuple[Dict[str, int], Dict[int, str]]:
    if not path.exists():
        raise FileNotFoundError(f"标签映射文件不存在：{path}")
    data = json.loads(path.read_text())
    id2label = {int(k): v for k, v in data["id2label"].items()}
    return data["label2id"], id2label


def ensure_output_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def rename_label_column(dataset: Dataset) -> Dataset:
    if "labels" in dataset.column_names:
        return dataset
    if "label" not in dataset.column_names:
        raise ValueError("数据集中缺少 label 列，无法进行评估。")
    return dataset.rename_column("label", "labels")


def get_available_folds(model_root: Path) -> List[int]:
    folds = []
    for sub in model_root.glob("fold_*"):
        if sub.is_dir():
            try:
                folds.append(int(sub.name.split("_")[-1]))
            except ValueError:
                continue
    if not folds:
        raise ValueError(f"{model_root} 下未找到 fold_k 子目录，无法评估。")
    return sorted(folds)


def build_eval_trainer(
    model_dir: Path,
    tokenizer,
    eval_dataset: Dataset,
    args: argparse.Namespace,
) -> Trainer:
    model = AutoModelForSequenceClassification.from_pretrained(model_dir)
    training_args = TrainingArguments(
        output_dir=str(model_dir),
        do_train=False,
        do_eval=True,
        per_device_eval_batch_size=args.per_device_eval_batch_size,
        report_to="none",
    )
    return Trainer(
        model=model,
        args=training_args,
        tokenizer=tokenizer,
        eval_dataset=eval_dataset,
    )


def save_confusion_matrix(cm: np.ndarray, labels: List[str], path: Path) -> None:
    df = pd.DataFrame(cm, index=labels, columns=labels)
    df.to_csv(path, encoding="utf-8")


def save_classification_report(report: str, path: Path) -> None:
    path.write_text(report, encoding="utf-8")


def save_error_samples(df: pd.DataFrame, path: Path, topk: int) -> None:
    columns = ["id", "cuisine", "pred_label", "true_label", "text", "num_ingredients"]
    df.loc[:, columns].head(topk).to_csv(path, index=False, encoding="utf-8")


def main() -> None:
    args = parse_args()
    ensure_output_dir(args.output_dir)

    datasets = load_from_disk(str(args.tokenized_dir))
    if "train" not in datasets:
        raise ValueError(f"{args.tokenized_dir} 未包含 train split。")

    label2id, id2label = load_label_maps(args.label_map_path)
    id_order = [i for i in range(len(id2label))]
    label_names = [id2label[i] for i in id_order]

    tokenizer_path = args.tokenizer_path if args.tokenizer_path.exists() else args.model_root
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)

    folds = args.fold_ids or get_available_folds(args.model_root)
    all_metrics = []

    for fold_id in folds:
        print(f"Evaluating fold {fold_id} ...")
        split = get_fold_split(datasets["train"], fold_id=fold_id)
        eval_dataset = rename_label_column(split["validation"])

        model_dir = args.model_root / f"fold_{fold_id}"
        if not model_dir.exists():
            raise FileNotFoundError(f"未找到 fold {fold_id} 的模型目录：{model_dir}")

        trainer = build_eval_trainer(model_dir, tokenizer, eval_dataset, args)
        predictions = trainer.predict(eval_dataset)
        preds = np.argmax(predictions.predictions, axis=-1)
        labels = predictions.label_ids

        metrics = {
            "fold": fold_id,
            "accuracy": float((preds == labels).mean()),
            "macro_f1": float(
                classification_report(labels, preds, target_names=label_names, output_dict=True)["macro avg"]["f1-score"]
            ),
        }
        all_metrics.append(metrics)

        # Confusion matrix
        cm = confusion_matrix(labels, preds, labels=id_order)
        save_confusion_matrix(cm, label_names, args.output_dir / f"fold_{fold_id}_confusion.csv")

        # Classification report text
        report_text = classification_report(labels, preds, target_names=label_names, digits=4)
        save_classification_report(report_text, args.output_dir / f"fold_{fold_id}_classification_report.txt")

        # Error samples
        eval_df = pd.DataFrame(eval_dataset)
        eval_df["pred_label"] = preds
        eval_df["true_label"] = labels
        error_df = eval_df[eval_df["pred_label"] != eval_df["true_label"]].copy()
        error_df["pred_label"] = error_df["pred_label"].map(id2label)
        error_df["true_label"] = error_df["true_label"].map(id2label)
        error_df.sort_values(by="num_ingredients", ascending=False, inplace=True)
        save_error_samples(
            error_df,
            args.output_dir / f"fold_{fold_id}_error_samples.csv",
            topk=args.topk_errors,
        )

        # metrics JSON
        (args.output_dir / f"fold_{fold_id}_metrics.json").write_text(
            json.dumps(metrics, indent=2), encoding="utf-8"
        )

    # overall metrics
    metrics_df = pd.DataFrame(all_metrics)
    metrics_df.to_csv(args.output_dir / "fold_metrics_summary.csv", index=False, encoding="utf-8")
    summary = {
        "avg_accuracy": float(metrics_df["accuracy"].mean()),
        "avg_macro_f1": float(metrics_df["macro_f1"].mean()),
    }
    (args.output_dir / "metrics_overall.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("Evaluation completed.")


if __name__ == "__main__":
    main()

