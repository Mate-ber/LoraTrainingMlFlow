from __future__ import annotations

import os
import tempfile
from dataclasses import dataclass, field

import mlflow
import numpy as np
import torch
from datasets import load_dataset
from peft import LoraConfig, TaskType, get_peft_model
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
)
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
)

#Config
TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000")
EXPERIMENT_NAME = os.getenv("MLFLOW_EXPERIMENT_NAME", "session-10-lora-agnews")
BASE_MODEL = os.getenv("BASE_MODEL", "distilbert-base-uncased")
DATASET_ID = os.getenv("DATASET_ID", "fancyzhx/ag_news")


TRAIN_SIZE = int(os.getenv("TRAIN_SIZE", "3000"))
EVAL_SIZE = int(os.getenv("EVAL_SIZE", "1000"))
MAX_LENGTH = int(os.getenv("MAX_LENGTH", "128"))

LOG_TRANSFORMERS_FLAVOR = os.getenv("LOG_TRANSFORMERS_FLAVOR", "1") == "1"

AG_NEWS_LABELS = ["World", "Sports", "Business", "Sci/Tech"]


def pick_device() -> str:
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


@dataclass
class RunConfig:
    name: str
    notes: str
    lora_r: int = 8
    lora_alpha: int = 16
    lora_dropout: float = 0.05
    target_modules: list[str] = field(default_factory=lambda: ["q_lin", "v_lin"])
    learning_rate: float = 2e-4
    batch_size: int = 16
    epochs: int = 2


# Data
def load_tokenized(tokenizer):
    raw_train = load_dataset(DATASET_ID, split=f"train[:{TRAIN_SIZE}]")
    raw_eval = load_dataset(DATASET_ID, split=f"test[:{EVAL_SIZE}]")

    def tok(batch):
        return tokenizer(
            batch["text"],
            truncation=True,
            max_length=MAX_LENGTH,
        )

    train_ds = raw_train.map(tok, batched=True, remove_columns=["text"])
    eval_ds = raw_eval.map(tok, batched=True, remove_columns=["text"])
    return train_ds, eval_ds


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    return {
        "accuracy": accuracy_score(labels, preds),
        "f1_macro": f1_score(labels, preds, average="macro"),
        "precision_macro": precision_score(
            labels, preds, average="macro", zero_division=0
        ),
        "recall_macro": recall_score(labels, preds, average="macro", zero_division=0),
    }


# One experiment
def run_experiment(cfg: RunConfig, tokenizer, train_ds, eval_ds, device: str) -> dict:
    model = AutoModelForSequenceClassification.from_pretrained(
        BASE_MODEL,
        num_labels=len(AG_NEWS_LABELS),
        id2label={i: lbl for i, lbl in enumerate(AG_NEWS_LABELS)},
        label2id={lbl: i for i, lbl in enumerate(AG_NEWS_LABELS)},
    )

    lora_config = LoraConfig(
        task_type=TaskType.SEQ_CLS,
        r=cfg.lora_r,
        lora_alpha=cfg.lora_alpha,
        lora_dropout=cfg.lora_dropout,
        target_modules=cfg.target_modules,
        bias="none",
    )
    model = get_peft_model(model, lora_config)

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())

    with tempfile.TemporaryDirectory() as out_dir:
        args = TrainingArguments(
            output_dir=out_dir,
            num_train_epochs=cfg.epochs,
            per_device_train_batch_size=cfg.batch_size,
            per_device_eval_batch_size=32,
            learning_rate=cfg.learning_rate,
            eval_strategy="epoch",
            logging_strategy="epoch",
            save_strategy="no",
            report_to=[],
            disable_tqdm=False,
            seed=42,
            use_cpu=(device == "cpu"),
        )

        trainer = Trainer(
            model=model,
            args=args,
            train_dataset=train_ds,
            eval_dataset=eval_ds,
            processing_class=tokenizer,
            data_collator=DataCollatorWithPadding(tokenizer=tokenizer),
            compute_metrics=compute_metrics,
        )

        with mlflow.start_run(run_name=cfg.name) as run:
            mlflow.log_params(
                {
                    "base_model": BASE_MODEL,
                    "method": "LoRA",
                    "lora_r": cfg.lora_r,
                    "lora_alpha": cfg.lora_alpha,
                    "lora_dropout": cfg.lora_dropout,
                    "lora_target_modules": ",".join(cfg.target_modules),
                    "learning_rate": cfg.learning_rate,
                    "batch_size": cfg.batch_size,
                    "epochs": cfg.epochs,
                    "max_length": MAX_LENGTH,
                    "train_size": TRAIN_SIZE,
                    "eval_size": EVAL_SIZE,
                    "num_labels": len(AG_NEWS_LABELS),
                    "dataset": "ag_news",
                    "device": device,
                }
            )
            mlflow.log_metrics(
                {
                    "trainable_params": float(trainable),
                    "total_params": float(total),
                    "trainable_pct": 100.0 * trainable / total,
                }
            )
            mlflow.set_tags(
                {
                    "course": "Harbour.Space Building ML Solutions",
                    "session": "10",
                    "task": "lora-text-classification",
                    "notes": cfg.notes,
                }
            )

            trainer.train()
            eval_metrics = trainer.evaluate()

            mlflow.log_metrics(
                {
                    "val_accuracy": eval_metrics["eval_accuracy"],
                    "val_f1_macro": eval_metrics["eval_f1_macro"],
                    "val_precision_macro": eval_metrics["eval_precision_macro"],
                    "val_recall_macro": eval_metrics["eval_recall_macro"],
                    "val_loss": eval_metrics["eval_loss"],
                }
            )

            adapter_dir = os.path.join(out_dir, "lora_adapter")
            model.save_pretrained(adapter_dir)
            tokenizer.save_pretrained(adapter_dir)
            mlflow.log_artifacts(adapter_dir, artifact_path="lora_adapter")

            if LOG_TRANSFORMERS_FLAVOR:
                try:
                    import transformers as hf

                    merged = model.merge_and_unload().to("cpu")
                    pipe = hf.pipeline(
                        "text-classification",
                        model=merged,
                        tokenizer=tokenizer,
                        device="cpu",
                    )
                    mlflow.transformers.log_model(
                        transformers_model=pipe,
                        name="model",
                        task="text-classification",
                    )
                except Exception as exc:
                    mlflow.set_tag("transformers_flavor_error", str(exc)[:250])
                    print(f"[warn] transformers flavor logging failed: {exc}")

            print(
                f"[{cfg.name}] acc={eval_metrics['eval_accuracy']:.4f} "
                f"f1={eval_metrics['eval_f1_macro']:.4f} "
                f"loss={eval_metrics['eval_loss']:.4f} "
                f"trainable={trainable} ({100.0 * trainable / total:.2f}%)"
            )

            return {
                "name": cfg.name,
                "run_id": run.info.run_id,
                "val_accuracy": eval_metrics["eval_accuracy"],
                "val_f1_macro": eval_metrics["eval_f1_macro"],
            }


# Main
def build_configs() -> list[RunConfig]:
    return [
        RunConfig(
            name="baseline-r8",
            notes="Baseline LoRA: r=8, alpha=16, dropout=0.05, lr=2e-4, 2 epochs.",
        ),
        RunConfig(
            name="low-rank-r4",
            notes="Smaller rank r=4 (fewer trainable params) to test capacity vs size.",
            lora_r=4,
            lora_alpha=8,
        ),
        RunConfig(
            name="high-rank-r16",
            notes="Larger rank r=16 + higher dropout 0.1 for more capacity/regularization.",
            lora_r=16,
            lora_alpha=32,
            lora_dropout=0.1,
        ),
        RunConfig(
            name="high-lr-3ep",
            notes="Higher LR 5e-4, batch 32, 3 epochs on the baseline r=8 adapter.",
            learning_rate=5e-4,
            batch_size=32,
            epochs=3,
        ),
    ]


def main() -> None:
    device = pick_device()
    print(f"Using device: {device}")

    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    train_ds, eval_ds = load_tokenized(tokenizer)

    results = []
    for cfg in build_configs():
        print(f"\n===== Run: {cfg.name} =====")
        results.append(run_experiment(cfg, tokenizer, train_ds, eval_ds, device))

    ranked = sorted(results, key=lambda r: r["val_f1_macro"], reverse=True)
    best = ranked[0]
    print("\n================ SUMMARY (ranked by val_f1_macro) ================")
    for r in ranked:
        print(
            f"  {r['name']:<16} f1={r['val_f1_macro']:.4f} acc={r['val_accuracy']:.4f}"
        )
    print(f"\nBest run: {best['name']}  (run_id={best['run_id']})")
    print(f"Open MLflow UI: {TRACKING_URI}")


if __name__ == "__main__":
    main()
