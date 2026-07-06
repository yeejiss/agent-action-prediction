import argparse
import inspect
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_from_disk
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from transformers import (
    AutoConfig,
    AutoModel,
    AutoTokenizer,
    DataCollatorWithPadding,
    EarlyStoppingCallback,
    Trainer,
    TrainingArguments,
)
from transformers.modeling_outputs import SequenceClassifierOutput


DEFAULT_MODEL = "google/embeddinggemma-300m"


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def calculate_class_weights(
    train_labels: np.ndarray,
    num_classes: int,
    mode: str,
) -> torch.Tensor | None:
    if mode == "none":
        return None

    counts = np.bincount(train_labels, minlength=num_classes).astype(np.float64)
    if np.any(counts == 0):
        raise ValueError(f"Empty class in training split: {counts.tolist()}")

    balanced = len(train_labels) / (num_classes * counts)
    if mode == "balanced":
        weights = balanced
    elif mode == "sqrt_balanced":
        weights = np.sqrt(balanced)
    else:
        raise ValueError(f"Unknown class weight mode: {mode}")

    weights = weights / weights.mean()
    return torch.tensor(weights, dtype=torch.float32)


class EmbeddingClassifier(nn.Module):
    def __init__(
        self,
        model_name: str,
        num_labels: int,
        dropout: float = 0.2,
        pooling: str = "mean",
        classifier_type: str = "linear",
        trust_remote_code: bool = False,
        gradient_checkpointing: bool = False,
    ):
        super().__init__()
        self.num_labels = num_labels
        self.pooling = pooling
        self.classifier_type = classifier_type

        self.config = AutoConfig.from_pretrained(
            model_name,
            trust_remote_code=trust_remote_code,
        )
        self.encoder = AutoModel.from_pretrained(
            model_name,
            config=self.config,
            trust_remote_code=trust_remote_code,
        )

        if gradient_checkpointing and hasattr(self.encoder, "gradient_checkpointing_enable"):
            self.encoder.gradient_checkpointing_enable()
            if hasattr(self.encoder.config, "use_cache"):
                self.encoder.config.use_cache = False

        hidden_size = getattr(self.config, "hidden_size", None)
        if hidden_size is None:
            hidden_size = getattr(self.config, "n_embd", None)
        if hidden_size is None:
            raise ValueError("Could not infer hidden size from model config.")

        # classifer 옵션 : linear / mlp
        if classifier_type == "linear":
            self.classifier = nn.Sequential(
                nn.Dropout(dropout),
                nn.Linear(hidden_size, num_labels),
            )
        elif classifier_type == "mlp":
            mid = max(hidden_size // 2, num_labels * 4) # 중간층 크기
            self.classifier = nn.Sequential(
                nn.Linear(hidden_size, mid),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(mid, num_labels),
            )
        else:
            raise ValueError(f"Unknown classifier type: {classifier_type}")

    # pooling 옵션 : mean / last
    @staticmethod
    def mean_pooling(last_hidden_state: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        mask = attention_mask.unsqueeze(-1).to(last_hidden_state.dtype)
        summed = (last_hidden_state * mask).sum(dim=1)
        counts = mask.sum(dim=1).clamp(min=1e-9)
        return summed / counts

    @staticmethod
    def last_token_pooling(last_hidden_state: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        lengths = attention_mask.sum(dim=1).clamp(min=1) - 1
        batch_idx = torch.arange(last_hidden_state.size(0), device=last_hidden_state.device)
        return last_hidden_state[batch_idx, lengths]

    def forward(self, input_ids=None, attention_mask=None, labels=None, **kwargs):
        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask, **kwargs)
        last_hidden_state = outputs.last_hidden_state

        if self.pooling == "mean":
            pooled = self.mean_pooling(last_hidden_state, attention_mask)
        elif self.pooling == "cls":
            pooled = last_hidden_state[:, 0]
        elif self.pooling == "last":
            pooled = self.last_token_pooling(last_hidden_state, attention_mask)
        else:
            raise ValueError(f"Unknown pooling: {self.pooling}")

        pooled = pooled.float()
        logits = self.classifier(pooled)
        loss = F.cross_entropy(logits, labels) if labels is not None else None
        return SequenceClassifierOutput(loss=loss, logits=logits)


# weight cross entropy
class WeightedTrainer(Trainer):
    def __init__(self, *args, class_weights=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.class_weights = class_weights

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        labels = inputs.get("labels")
        outputs = model(**inputs)
        logits = outputs.get("logits")

        if self.class_weights is None:
            loss = outputs.get("loss")
        else:
            weights = self.class_weights.to(logits.device)
            loss = F.cross_entropy(logits, labels, weight=weights)

        return (loss, outputs) if return_outputs else loss


def make_training_arguments(args):
    use_cuda = torch.cuda.is_available()
    kwargs = dict(
        output_dir=str(args.output_dir),
        learning_rate=args.learning_rate,
        per_device_train_batch_size=args.train_batch_size,
        per_device_eval_batch_size=args.eval_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        num_train_epochs=args.epochs,
        weight_decay=args.weight_decay,
        warmup_ratio=args.warmup_ratio,
        logging_strategy="steps",
        logging_steps=args.logging_steps,
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        greater_is_better=True,
        save_total_limit=2,
        report_to="none",
        dataloader_num_workers=args.num_workers,
        seed=args.random_state,
        data_seed=args.random_state,
        remove_unused_columns=False,
    )

    if args.precision == "fp16":
        kwargs["fp16"] = use_cuda
    elif args.precision == "bf16":
        kwargs["bf16"] = use_cuda
    elif args.precision == "none":
        kwargs["fp16"] = False
        kwargs["bf16"] = False
    else:
        raise ValueError(f"Unknown precision: {args.precision}")

    signature = inspect.signature(TrainingArguments.__init__)
    if "eval_strategy" in signature.parameters:
        kwargs["eval_strategy"] = "epoch"
    else:
        kwargs["evaluation_strategy"] = "epoch"

    return TrainingArguments(**kwargs)


def save_custom_model(trainer, tokenizer, final_dir: Path, label2id: dict, id2label: dict, args, manifest: dict) -> None:
    final_dir.mkdir(parents=True, exist_ok=True)
    tokenizer.save_pretrained(final_dir)
    torch.save(trainer.model.state_dict(), final_dir / "pytorch_model.bin")

    with (final_dir / "label2id.json").open("w", encoding="utf-8") as f:
        json.dump(label2id, f, ensure_ascii=False, indent=2)
    with (final_dir / "id2label.json").open("w", encoding="utf-8") as f:
        json.dump({str(k): v for k, v in id2label.items()}, f, ensure_ascii=False, indent=2)

    run_config = {
        "model_name": args.model_name,
        "num_labels": len(label2id),
        "max_length": manifest.get("max_length"),
        "pooling": args.pooling,
        "classifier_type": args.classifier_type,
        "dropout": args.dropout,
        "trust_remote_code": args.trust_remote_code,
    }
    with (final_dir / "embedding_classifier_config.json").open("w", encoding="utf-8") as f:
        json.dump(run_config, f, ensure_ascii=False, indent=2)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepared-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model-name", type=str, default=DEFAULT_MODEL)

    parser.add_argument("--train-batch-size", type=int, default=4)
    parser.add_argument("--eval-batch-size", type=int, default=8)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=4)
    parser.add_argument("--epochs", type=float, default=5.0)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-ratio", type=float, default=0.1)
    parser.add_argument("--early-stopping-patience", type=int, default=2)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--logging-steps", type=int, default=100)
    parser.add_argument("--num-workers", type=int, default=4)

    parser.add_argument("--class-weight-mode", choices=["none", "balanced", "sqrt_balanced"], default="sqrt_balanced")
    parser.add_argument("--pooling", choices=["mean", "cls", "last"], default="mean")
    parser.add_argument("--classifier-type", choices=["linear", "mlp"], default="linear")
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--precision", choices=["fp16", "bf16", "none"], default="none")
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--gradient-checkpointing", action="store_true")
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    set_seed(args.random_state)

    with (args.prepared_dir / "manifest.json").open("r", encoding="utf-8") as f:
        manifest = json.load(f)
    with (args.prepared_dir / "label2id.json").open("r", encoding="utf-8") as f:
        label2id = json.load(f)
    with (args.prepared_dir / "id2label.json").open("r", encoding="utf-8") as f:
        id2label_raw = json.load(f)
    id2label = {int(k): v for k, v in id2label_raw.items()}
    classes = [id2label[i] for i in range(len(id2label))]

    dataset = load_from_disk(str(args.prepared_dir / "dataset"))
    train_dataset = dataset["train"]
    valid_dataset = dataset["valid"]

    train_labels = np.array(train_dataset["labels"], dtype=np.int64)
    class_weights = calculate_class_weights(train_labels, len(classes), args.class_weight_mode)

    counts = np.bincount(train_labels, minlength=len(classes))
    weight_rows = []
    for class_id, class_name in enumerate(classes):
        weight_rows.append(
            {
                "class": class_name,
                "train_count": int(counts[class_id]),
                "weight": float(class_weights[class_id]) if class_weights is not None else 1.0,
            }
        )
    pd.DataFrame(weight_rows).to_csv(args.output_dir / "class_weights.csv", index=False)

    tokenizer = AutoTokenizer.from_pretrained(args.prepared_dir / "tokenizer")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = EmbeddingClassifier(
        model_name=args.model_name,
        num_labels=len(classes),
        dropout=args.dropout,
        pooling=args.pooling,
        classifier_type=args.classifier_type,
        trust_remote_code=args.trust_remote_code,
        gradient_checkpointing=args.gradient_checkpointing,
    )
    if tokenizer.pad_token_id is not None and hasattr(model.encoder.config, "pad_token_id"):
        model.encoder.config.pad_token_id = tokenizer.pad_token_id

    print("Device:", "cuda" if torch.cuda.is_available() else "cpu")
    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0))
    print("Configuration:")
    print(f"  model_name       = {args.model_name}")
    print(f"  prepared_dir     = {args.prepared_dir}")
    print(f"  max_length       = {manifest.get('max_length')}")
    print(f"  learning_rate    = {args.learning_rate}")
    print(f"  class_weight     = {args.class_weight_mode}")
    print(f"  epochs           = {args.epochs}")
    print(f"  train_batch_size = {args.train_batch_size}")
    print(f"  grad_accum       = {args.gradient_accumulation_steps}")
    print(f"  pooling          = {args.pooling}")
    print(f"  classifier       = {args.classifier_type}")
    print(f"  dropout          = {args.dropout}")
    print(f"  precision        = {args.precision}")
    print(f"Train samples: {len(train_dataset):,}")
    print(f"Valid samples: {len(valid_dataset):,}")

    def compute_metrics(eval_pred):
        logits, label_ids = eval_pred
        pred_ids = np.argmax(logits, axis=-1)
        return {
            "accuracy": accuracy_score(label_ids, pred_ids),
            "macro_f1": f1_score(label_ids, pred_ids, average="macro", zero_division=0),
            "weighted_f1": f1_score(label_ids, pred_ids, average="weighted", zero_division=0),
        }

    trainer_kwargs = dict(
        model=model,
        args=make_training_arguments(args),
        train_dataset=train_dataset.remove_columns(["id", "true_action"]),
        eval_dataset=valid_dataset.remove_columns(["id", "true_action"]),
        data_collator=DataCollatorWithPadding(tokenizer=tokenizer),
        compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=args.early_stopping_patience)],
        class_weights=class_weights,
    )

    trainer_signature = inspect.signature(Trainer.__init__)
    if "processing_class" in trainer_signature.parameters:
        trainer_kwargs["processing_class"] = tokenizer
    else:
        trainer_kwargs["tokenizer"] = tokenizer

    trainer = WeightedTrainer(**trainer_kwargs)
    trainer.train()

    metrics = trainer.evaluate()
    prediction_output = trainer.predict(valid_dataset.remove_columns(["id", "true_action"]))
    logits = prediction_output.predictions
    pred_ids = np.argmax(logits, axis=-1)
    pred_labels = np.array([id2label[int(idx)] for idx in pred_ids])

    shifted = logits - logits.max(axis=1, keepdims=True)
    exp_logits = np.exp(shifted)
    probabilities = exp_logits / exp_logits.sum(axis=1, keepdims=True)

    valid_ids = np.array(valid_dataset["id"])
    valid_true = np.array(valid_dataset["true_action"])

    report = classification_report(
        valid_true,
        pred_labels,
        labels=classes,
        output_dict=True,
        zero_division=0,
    )
    pd.DataFrame(report).T.to_csv(args.output_dir / "classification_report_embedding.csv")

    cm = confusion_matrix(valid_true, pred_labels, labels=classes)
    pd.DataFrame(cm, index=classes, columns=classes).to_csv(args.output_dir / "confusion_matrix_embedding.csv")

    pd.DataFrame(
        {
            "id": valid_ids,
            "true_action": valid_true,
            "pred_action": pred_labels,
        }
    ).to_csv(args.output_dir / "validation_predictions_embedding.csv", index=False)

    probability_df = pd.DataFrame(probabilities, columns=classes)
    probability_df.insert(0, "id", valid_ids)
    probability_df.insert(1, "true_action", valid_true)
    probability_df.insert(2, "pred_action", pred_labels)
    probability_df.to_csv(args.output_dir / "validation_probabilities_embedding.csv", index=False)

    summary = {
        "model_name": args.model_name,
        "max_length": manifest.get("max_length"),
        "train_batch_size": args.train_batch_size,
        "eval_batch_size": args.eval_batch_size,
        "gradient_accumulation_steps": args.gradient_accumulation_steps,
        "epochs_requested": args.epochs,
        "learning_rate": args.learning_rate,
        "class_weight_mode": args.class_weight_mode,
        "pooling": args.pooling,
        "classifier_type": args.classifier_type,
        "dropout": args.dropout,
        "precision": args.precision,
        "random_state": args.random_state,
        "valid_accuracy": metrics.get("eval_accuracy"),
        "valid_macro_f1": metrics.get("eval_macro_f1"),
        "valid_weighted_f1": metrics.get("eval_weighted_f1"),
        "valid_loss": metrics.get("eval_loss"),
        "best_checkpoint": trainer.state.best_model_checkpoint,
    }
    pd.DataFrame([summary]).to_csv(args.output_dir / "embedding_summary.csv", index=False)

    save_custom_model(
        trainer=trainer,
        tokenizer=tokenizer,
        final_dir=args.output_dir / "best_model",
        label2id=label2id,
        id2label=id2label,
        args=args,
        manifest=manifest,
    )
    print(pd.DataFrame([summary]).to_string(index=False))


if __name__ == "__main__":
    main()
