import argparse
import inspect
import json
import random
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from transformers import (
    AutoConfig,
    AutoModel,
    AutoTokenizer,
    BitsAndBytesConfig,
    DataCollatorWithPadding,
    EarlyStoppingCallback,
    Trainer,
    TrainingArguments,
)
from peft import (
    LoraConfig,
    TaskType,
    get_peft_model,
    prepare_model_for_kbit_training,
)


DEFAULT_MODEL = "Qwen/Qwen2.5-Coder-7B"


class GroupHeadQwenClassifier(nn.Module):
    """Qwen backbone + coarse head + group-specific fine heads.

    Architecture:
    - coarse head: predicts the upper-level group (A_search/B_edit/C_execute/D_dialog)
    - group fine heads: each coarse group has its own classifier over only the actions in that group

    During training, the fine loss is computed only inside the true coarse group.
    During inference/evaluation, the predicted coarse group routes the sample to one group-specific head.
    """

    def __init__(
        self,
        model_name: str,
        config,
        num_fine_labels: int,
        num_coarse_labels: int,
        group_to_fine_ids: dict[int, list[int]],
        dropout: float = 0.1,
        trust_remote_code: bool = False,
        load_in_4bit: bool = False,
        compute_dtype: torch.dtype = torch.bfloat16,
        lora_r: int = 8,
        lora_alpha: int = 16,
        lora_dropout: float = 0.05,
    ):
        super().__init__()
        self.config = config
        self.num_labels = num_fine_labels
        self.num_fine_labels = num_fine_labels
        self.num_coarse_labels = num_coarse_labels
        self.group_to_fine_ids = {int(k): [int(x) for x in v] for k, v in group_to_fine_ids.items()}

        if not torch.cuda.is_available():
            raise RuntimeError("LoRA training requires a CUDA GPU.")

        quantization_config = None
        if load_in_4bit:
            quantization_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=compute_dtype,
                bnb_4bit_use_double_quant=True,
            )

        model_load_kwargs = {
            "config": config,
            "trust_remote_code": trust_remote_code,
            "torch_dtype": compute_dtype,
            "low_cpu_mem_usage": True,
        }
        if load_in_4bit:
            model_load_kwargs["quantization_config"] = quantization_config
            model_load_kwargs["device_map"] = {"": torch.cuda.current_device()}

        self.encoder = AutoModel.from_pretrained(
            model_name,
            **model_load_kwargs,
        )

        if load_in_4bit:
            self.encoder = prepare_model_for_kbit_training(
                self.encoder,
                use_gradient_checkpointing=True,
            )

        lora_config = LoraConfig(
            task_type=TaskType.FEATURE_EXTRACTION,
            inference_mode=False,
            r=lora_r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            target_modules=["q_proj", "v_proj"],
            bias="none",
        )
        self.encoder = get_peft_model(self.encoder, lora_config)

        hidden_size = getattr(config, "hidden_size", None)
        if hidden_size is None:
            raise ValueError("config.hidden_size is missing; cannot build classifier heads.")

        self.dropout = nn.Dropout(dropout)
        self.coarse_classifier = nn.Linear(hidden_size, num_coarse_labels)
        self.group_classifiers = nn.ModuleDict(
            {
                str(group_id): nn.Linear(hidden_size, len(fine_ids))
                for group_id, fine_ids in self.group_to_fine_ids.items()
            }
        )

        fine_to_group = torch.full((num_fine_labels,), -1, dtype=torch.long)
        fine_to_local = torch.full((num_fine_labels,), -1, dtype=torch.long)
        for group_id, fine_ids in self.group_to_fine_ids.items():
            for local_idx, fine_id in enumerate(fine_ids):
                fine_to_group[fine_id] = group_id
                fine_to_local[fine_id] = local_idx
        if torch.any(fine_to_group < 0):
            missing = torch.where(fine_to_group < 0)[0].tolist()
            raise ValueError(f"Some fine labels are not assigned to a coarse group: {missing}")
        self.register_buffer("fine_to_group", fine_to_group, persistent=False)
        self.register_buffer("fine_to_local", fine_to_local, persistent=False)

    def gradient_checkpointing_enable(self, **kwargs):
        if hasattr(self.encoder, "gradient_checkpointing_enable"):
            self.encoder.gradient_checkpointing_enable(**kwargs)

    def _last_token_pool(self, hidden_states: torch.Tensor, attention_mask: Optional[torch.Tensor]) -> torch.Tensor:
        if attention_mask is None:
            return hidden_states[:, -1, :]

        # right padding: use the last non-pad token for each sample
        lengths = attention_mask.sum(dim=1).clamp(min=1) - 1
        batch_indices = torch.arange(hidden_states.size(0), device=hidden_states.device)
        return hidden_states[batch_indices, lengths]

    def _route_logits(
        self,
        pooled: torch.Tensor,
        coarse_logits: torch.Tensor,
        route_coarse_labels: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, dict[int, torch.Tensor], torch.Tensor]:
        group_logits = {
            group_id: self.group_classifiers[str(group_id)](pooled)
            for group_id in self.group_to_fine_ids
        }

        if route_coarse_labels is None:
            route_ids = coarse_logits.argmax(dim=-1)
        else:
            route_ids = route_coarse_labels

        global_logits = pooled.new_full((pooled.size(0), self.num_fine_labels), -1e9)
        for group_id, fine_ids in self.group_to_fine_ids.items():
            rows = torch.where(route_ids == group_id)[0]
            if rows.numel() == 0:
                continue
            fine_id_tensor = torch.tensor(fine_ids, dtype=torch.long, device=pooled.device)
            global_logits[rows[:, None], fine_id_tensor[None, :]] = (
                group_logits[group_id][rows].to(global_logits.dtype)
            )

        return global_logits, group_logits, route_ids

    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        labels=None,
        coarse_labels=None,
        return_group_logits: bool = False,
        **kwargs,
    ):
        outputs = self.encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
            **kwargs,
        )
        pooled = self._last_token_pool(outputs.last_hidden_state, attention_mask)
        pooled = self.dropout(pooled)
        pooled = pooled.to(self.coarse_classifier.weight.dtype)

        coarse_logits = self.coarse_classifier(pooled)
        # Evaluation/inference uses predicted coarse routing. Training loss is computed separately with true coarse labels.
        routed_logits, group_logits, route_ids = self._route_logits(pooled, coarse_logits, route_coarse_labels=None)

        result = {
            "logits": routed_logits,
            "coarse_logits": coarse_logits,
            "route_ids": route_ids,
        }
        if return_group_logits:
            result["group_logits"] = group_logits
        return result

def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def calculate_class_weights(train_labels: np.ndarray, num_classes: int, mode: str):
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


class GroupHeadTrainer(Trainer):
    def __init__(self, *args, fine_class_weights=None, coarse_class_weights=None, coarse_loss_weight=0.3, **kwargs):
        super().__init__(*args, **kwargs)
        self.fine_class_weights = fine_class_weights
        self.coarse_class_weights = coarse_class_weights
        self.coarse_loss_weight = float(coarse_loss_weight)

    def _group_fine_loss(self, model, group_logits: dict[int, torch.Tensor], labels: torch.Tensor, coarse_labels: torch.Tensor):
        total_loss = labels.new_tensor(0.0, dtype=torch.float32)
        total_count = 0

        for group_id, fine_ids in model.group_to_fine_ids.items():
            rows = torch.where(coarse_labels == group_id)[0]
            if rows.numel() == 0:
                continue

            local_labels = model.fine_to_local[labels[rows]]
            logits = group_logits[group_id][rows]

            weight = None
            if self.fine_class_weights is not None:
                fine_id_tensor = torch.tensor(fine_ids, dtype=torch.long, device=logits.device)
                weight = self.fine_class_weights.to(logits.device)[fine_id_tensor]

            loss_sum = F.cross_entropy(logits, local_labels, weight=weight, reduction="sum")
            total_loss = total_loss + loss_sum
            total_count += int(rows.numel())

        if total_count == 0:
            raise ValueError("No samples were available for group-specific fine loss.")
        return total_loss / total_count

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        labels = inputs.get("labels")
        coarse_labels = inputs.get("coarse_labels")
        outputs = model(**inputs, return_group_logits=True)

        coarse_logits = outputs["coarse_logits"]
        group_logits = outputs["group_logits"]

        coarse_weight = self.coarse_class_weights.to(coarse_logits.device) if self.coarse_class_weights is not None else None

        fine_loss = self._group_fine_loss(model, group_logits, labels, coarse_labels)
        coarse_loss = F.cross_entropy(coarse_logits, coarse_labels, weight=coarse_weight)
        loss = fine_loss + self.coarse_loss_weight * coarse_loss

        clean_outputs = {
            "logits": outputs["logits"],
            "coarse_logits": outputs["coarse_logits"],
        }
        clean_outputs["loss"] = loss
        return (loss, clean_outputs) if return_outputs else loss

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
        save_total_limit=1,
        optim="adamw_torch",
        report_to="wandb",
        run_name=args.output_dir.name,
        dataloader_num_workers=args.num_workers,
        seed=args.random_state,
        data_seed=args.random_state,
        remove_unused_columns=False,
        label_names=["labels", "coarse_labels"],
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


def unpack_eval_pred(eval_pred):
    predictions, label_ids = eval_pred

    if isinstance(predictions, tuple):
        fine_logits = predictions[0]
        coarse_logits = predictions[1] if len(predictions) > 1 else None
    else:
        fine_logits = predictions
        coarse_logits = None

    if isinstance(label_ids, tuple):
        fine_label_ids = label_ids[0]
        coarse_label_ids = label_ids[1] if len(label_ids) > 1 else None
    else:
        fine_label_ids = label_ids
        coarse_label_ids = None

    return fine_logits, coarse_logits, fine_label_ids, coarse_label_ids


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepared-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model-name", type=str, default=DEFAULT_MODEL)

    parser.add_argument("--train-batch-size", type=int, default=2)
    parser.add_argument("--eval-batch-size", type=int, default=4)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=8)
    parser.add_argument("--epochs", type=float, default=8.0)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-ratio", type=float, default=0.1)
    parser.add_argument("--early-stopping-patience", type=int, default=2)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--logging-steps", type=int, default=50)
    parser.add_argument("--num-workers", type=int, default=4)

    parser.add_argument("--class-weight-mode", choices=["none", "balanced", "sqrt_balanced"], default="sqrt_balanced")
    parser.add_argument("--coarse-class-weight-mode", choices=["none", "balanced", "sqrt_balanced"], default="sqrt_balanced")
    parser.add_argument("--coarse-loss-weight", type=float, default=0.3)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--precision", choices=["fp16", "bf16", "none"], default="fp16")
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--gradient-checkpointing", action="store_true")
    parser.add_argument("--load-in-4bit", action="store_true")
    parser.add_argument("--lora-r", type=int, default=8)
    parser.add_argument("--lora-alpha", type=int, default=16)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    set_seed(args.random_state)

    with (args.prepared_dir / "manifest.json").open("r", encoding="utf-8") as f:
        manifest = json.load(f)
    with (args.prepared_dir / "label2id.json").open("r", encoding="utf-8") as f:
        label2id = json.load(f)
    with (args.prepared_dir / "id2label.json").open("r", encoding="utf-8") as f:
        id2label_raw = json.load(f)
    with (args.prepared_dir / "coarse_label2id.json").open("r", encoding="utf-8") as f:
        coarse_label2id = json.load(f)
    with (args.prepared_dir / "coarse_id2label.json").open("r", encoding="utf-8") as f:
        coarse_id2label_raw = json.load(f)

    id2label = {int(k): v for k, v in id2label_raw.items()}
    coarse_id2label = {int(k): v for k, v in coarse_id2label_raw.items()}
    classes = [id2label[i] for i in range(len(id2label))]
    coarse_classes = [coarse_id2label[i] for i in range(len(coarse_id2label))]

    from datasets import load_from_disk
    dataset = load_from_disk(str(args.prepared_dir / "dataset"))
    train_dataset = dataset["train"]
    valid_dataset = dataset["valid"]

    train_labels = np.array(train_dataset["labels"], dtype=np.int64)
    train_coarse_labels = np.array(train_dataset["coarse_labels"], dtype=np.int64)
    fine_class_weights = calculate_class_weights(train_labels, len(classes), args.class_weight_mode)
    coarse_class_weights = calculate_class_weights(train_coarse_labels, len(coarse_classes), args.coarse_class_weight_mode)

    fine_counts = np.bincount(train_labels, minlength=len(classes))
    pd.DataFrame(
        [
            {"class": c, "train_count": int(fine_counts[i]), "weight": float(fine_class_weights[i]) if fine_class_weights is not None else 1.0}
            for i, c in enumerate(classes)
        ]
    ).to_csv(args.output_dir / "class_weights.csv", index=False)

    coarse_counts = np.bincount(train_coarse_labels, minlength=len(coarse_classes))
    pd.DataFrame(
        [
            {"coarse_class": c, "train_count": int(coarse_counts[i]), "weight": float(coarse_class_weights[i]) if coarse_class_weights is not None else 1.0}
            for i, c in enumerate(coarse_classes)
        ]
    ).to_csv(args.output_dir / "coarse_class_weights.csv", index=False)

    tokenizer = AutoTokenizer.from_pretrained(args.prepared_dir / "tokenizer")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    config = AutoConfig.from_pretrained(
        args.model_name,
        num_labels=len(classes),
        label2id=label2id,
        id2label={i: label for i, label in id2label.items()},
        trust_remote_code=args.trust_remote_code,
    )
    if tokenizer.pad_token_id is not None:
        config.pad_token_id = tokenizer.pad_token_id
    config.coarse_label2id = coarse_label2id
    config.coarse_id2label = {str(i): label for i, label in coarse_id2label.items()}
    config.coarse_loss_weight = args.coarse_loss_weight

    if args.precision == "bf16":
        compute_dtype = torch.bfloat16
    elif args.precision == "fp16":
        compute_dtype = torch.float16
    else:
        compute_dtype = torch.float32

    # Build group -> fine-label-id mapping from the prepared dataset.
    # This keeps the grouping grounded in the derived coarse_labels saved by tune_qwen_v9_grouphead.py.
    group_to_fine_ids = {}
    for split_name in ["train", "valid"]:
        split_ds = dataset[split_name]
        for fine_id, coarse_id in zip(split_ds["labels"], split_ds["coarse_labels"]):
            group_to_fine_ids.setdefault(int(coarse_id), set()).add(int(fine_id))
    group_to_fine_ids = {group_id: sorted(fine_ids) for group_id, fine_ids in sorted(group_to_fine_ids.items())}

    model = GroupHeadQwenClassifier(
        model_name=args.model_name,
        config=config,
        num_fine_labels=len(classes),
        num_coarse_labels=len(coarse_classes),
        group_to_fine_ids=group_to_fine_ids,
        dropout=args.dropout,
        trust_remote_code=args.trust_remote_code,
        load_in_4bit=args.load_in_4bit,
        compute_dtype=compute_dtype,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
    )
    if getattr(model.config, "pad_token_id", None) is None:
        model.config.pad_token_id = tokenizer.pad_token_id

    if args.gradient_checkpointing and hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()
        if hasattr(model.config, "use_cache"):
            model.config.use_cache = False

    print("Device:", "cuda" if torch.cuda.is_available() else "cpu")
    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0))
        total_gib = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
        print(f"VRAM: {total_gib:.2f} GiB")
    print("Configuration:")
    print(f"  model_name              = {args.model_name}")
    print(f"  prepared_dir            = {args.prepared_dir}")
    print(f"  max_length              = {manifest.get('max_length')}")
    print(f"  prompt_version          = {manifest.get('prompt_version')}")
    print(f"  learning_rate           = {args.learning_rate}")
    print(f"  fine_class_weight       = {args.class_weight_mode}")
    print(f"  coarse_class_weight     = {args.coarse_class_weight_mode}")
    print(f"  coarse_loss_weight      = {args.coarse_loss_weight}")
    print(f"  dropout                 = {args.dropout}")
    print(f"  epochs                  = {args.epochs}")
    print(f"  train_batch_size        = {args.train_batch_size}")
    print(f"  grad_accum              = {args.gradient_accumulation_steps}")
    print(f"  precision               = {args.precision}")
    print(f"  load_in_4bit            = {args.load_in_4bit}")
    print(f"  lora_r                  = {args.lora_r}")
    print(f"  lora_alpha              = {args.lora_alpha}")
    print(f"  lora_dropout            = {args.lora_dropout}")
    if hasattr(model.encoder, "print_trainable_parameters"):
        model.encoder.print_trainable_parameters()
    print(f"Train samples: {len(train_dataset):,}")
    print(f"Valid samples: {len(valid_dataset):,}")
    print("Fine classes:", classes)
    print("Coarse classes:", coarse_classes)

    def compute_metrics(eval_pred):
        fine_logits, coarse_logits, fine_label_ids, coarse_label_ids = unpack_eval_pred(eval_pred)
        fine_pred_ids = np.argmax(fine_logits, axis=-1)
        metrics = {
            "accuracy": accuracy_score(fine_label_ids, fine_pred_ids),
            "macro_f1": f1_score(fine_label_ids, fine_pred_ids, average="macro", zero_division=0),
            "weighted_f1": f1_score(fine_label_ids, fine_pred_ids, average="weighted", zero_division=0),
        }
        if coarse_logits is not None and coarse_label_ids is not None:
            coarse_pred_ids = np.argmax(coarse_logits, axis=-1)
            metrics.update(
                {
                    "coarse_accuracy": accuracy_score(coarse_label_ids, coarse_pred_ids),
                    "coarse_macro_f1": f1_score(coarse_label_ids, coarse_pred_ids, average="macro", zero_division=0),
                    "coarse_weighted_f1": f1_score(coarse_label_ids, coarse_pred_ids, average="weighted", zero_division=0),
                }
            )
        return metrics

    remove_cols = [c for c in ["id", "true_action", "true_coarse"] if c in train_dataset.column_names]
    train_for_trainer = train_dataset.remove_columns(remove_cols)
    valid_for_trainer = valid_dataset.remove_columns([c for c in ["id", "true_action", "true_coarse"] if c in valid_dataset.column_names])

    trainer_kwargs = dict(
        model=model,
        args=make_training_arguments(args),
        train_dataset=train_for_trainer,
        eval_dataset=valid_for_trainer,
        data_collator=DataCollatorWithPadding(tokenizer=tokenizer),
        compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=args.early_stopping_patience)],
        fine_class_weights=fine_class_weights,
        coarse_class_weights=coarse_class_weights,
        coarse_loss_weight=args.coarse_loss_weight,
    )
    trainer_signature = inspect.signature(Trainer.__init__)
    if "processing_class" in trainer_signature.parameters:
        trainer_kwargs["processing_class"] = tokenizer
    else:
        trainer_kwargs["tokenizer"] = tokenizer

    trainer = GroupHeadTrainer(**trainer_kwargs)
    trainer.train()

    metrics = trainer.evaluate()
    prediction_output = trainer.predict(valid_for_trainer)
    fine_logits, coarse_logits, _, _ = unpack_eval_pred((prediction_output.predictions, prediction_output.label_ids))

    pred_ids = np.argmax(fine_logits, axis=-1)
    pred_labels = np.array([id2label[int(idx)] for idx in pred_ids])

    coarse_pred_ids = np.argmax(coarse_logits, axis=-1) if coarse_logits is not None else None
    pred_coarse_labels = np.array([coarse_id2label[int(idx)] for idx in coarse_pred_ids]) if coarse_pred_ids is not None else None

    shifted = fine_logits - fine_logits.max(axis=1, keepdims=True)
    exp_logits = np.exp(shifted)
    probabilities = exp_logits / exp_logits.sum(axis=1, keepdims=True)

    valid_ids = np.array(valid_dataset["id"])
    valid_true = np.array(valid_dataset["true_action"])
    valid_true_coarse = np.array(valid_dataset["true_coarse"])

    report = classification_report(valid_true, pred_labels, labels=classes, output_dict=True, zero_division=0)
    pd.DataFrame(report).T.to_csv(args.output_dir / "classification_report_qwen.csv")

    if pred_coarse_labels is not None:
        coarse_report = classification_report(valid_true_coarse, pred_coarse_labels, labels=coarse_classes, output_dict=True, zero_division=0)
        pd.DataFrame(coarse_report).T.to_csv(args.output_dir / "coarse_classification_report_qwen.csv")

    cm = confusion_matrix(valid_true, pred_labels, labels=classes)
    pd.DataFrame(cm, index=classes, columns=classes).to_csv(args.output_dir / "confusion_matrix_qwen.csv")

    if pred_coarse_labels is not None:
        coarse_cm = confusion_matrix(valid_true_coarse, pred_coarse_labels, labels=coarse_classes)
        pd.DataFrame(coarse_cm, index=coarse_classes, columns=coarse_classes).to_csv(args.output_dir / "coarse_confusion_matrix_qwen.csv")

    pred_df = pd.DataFrame({"id": valid_ids, "true_action": valid_true, "pred_action": pred_labels, "true_coarse": valid_true_coarse})
    if pred_coarse_labels is not None:
        pred_df["pred_coarse"] = pred_coarse_labels
        pred_df["coarse_correct"] = pred_df["true_coarse"] == pred_df["pred_coarse"]
    pred_df.to_csv(args.output_dir / "validation_predictions_qwen.csv", index=False)

    probability_df = pd.DataFrame(probabilities, columns=classes)
    probability_df.insert(0, "id", valid_ids)
    probability_df.insert(1, "true_action", valid_true)
    probability_df.insert(2, "pred_action", pred_labels)
    probability_df.insert(3, "true_coarse", valid_true_coarse)
    if pred_coarse_labels is not None:
        probability_df.insert(4, "pred_coarse", pred_coarse_labels)
    probability_df.to_csv(args.output_dir / "validation_probabilities_qwen.csv", index=False)

    summary = {
        "model_name": args.model_name,
        "architecture": "coarse_plus_group_specific_fine_heads",
        "max_length": manifest.get("max_length"),
        "prompt_version": manifest.get("prompt_version"),
        "train_batch_size": args.train_batch_size,
        "eval_batch_size": args.eval_batch_size,
        "gradient_accumulation_steps": args.gradient_accumulation_steps,
        "epochs_requested": args.epochs,
        "learning_rate": args.learning_rate,
        "class_weight_mode": args.class_weight_mode,
        "coarse_class_weight_mode": args.coarse_class_weight_mode,
        "coarse_loss_weight": args.coarse_loss_weight,
        "dropout": args.dropout,
        "precision": args.precision,
        "load_in_4bit": args.load_in_4bit,
        "lora_r": args.lora_r,
        "lora_alpha": args.lora_alpha,
        "lora_dropout": args.lora_dropout,
        "random_state": args.random_state,
        "valid_accuracy": metrics.get("eval_accuracy"),
        "valid_macro_f1": metrics.get("eval_macro_f1"),
        "valid_weighted_f1": metrics.get("eval_weighted_f1"),
        "valid_coarse_accuracy": metrics.get("eval_coarse_accuracy"),
        "valid_coarse_macro_f1": metrics.get("eval_coarse_macro_f1"),
        "valid_coarse_weighted_f1": metrics.get("eval_coarse_weighted_f1"),
        "valid_loss": metrics.get("eval_loss"),
        "best_checkpoint": trainer.state.best_model_checkpoint,
    }
    pd.DataFrame([summary]).to_csv(args.output_dir / "qwen_summary.csv", index=False)

    final_dir = args.output_dir / "best_model"
    final_dir.mkdir(parents=True, exist_ok=True)

    # Save LoRA adapter separately; the frozen 7B base model is not duplicated.
    model.encoder.save_pretrained(final_dir / "lora_adapter")
    tokenizer.save_pretrained(final_dir)
    config.save_pretrained(final_dir)

    # Save custom coarse/group heads required for teacher inference.
    torch.save(
        {
            "coarse_classifier": model.coarse_classifier.state_dict(),
            "group_classifiers": model.group_classifiers.state_dict(),
        },
        final_dir / "group_heads.pt",
    )
    with (final_dir / "label2id.json").open("w", encoding="utf-8") as f:
        json.dump(label2id, f, ensure_ascii=False, indent=2)
    with (final_dir / "id2label.json").open("w", encoding="utf-8") as f:
        json.dump({str(k): v for k, v in id2label.items()}, f, ensure_ascii=False, indent=2)
    with (final_dir / "coarse_label2id.json").open("w", encoding="utf-8") as f:
        json.dump(coarse_label2id, f, ensure_ascii=False, indent=2)
    with (final_dir / "coarse_id2label.json").open("w", encoding="utf-8") as f:
        json.dump({str(k): v for k, v in coarse_id2label.items()}, f, ensure_ascii=False, indent=2)


    group_head_metadata = {
        "group_to_fine_ids": {str(k): v for k, v in group_to_fine_ids.items()},
        "group_to_fine_labels": {
            coarse_id2label[int(k)]: [id2label[int(i)] for i in v]
            for k, v in group_to_fine_ids.items()
        },
        "routing": "predicted_coarse_group_at_inference",
        "fine_loss": "cross_entropy_within_true_coarse_group",
    }
    with (args.output_dir / "group_head_metadata.json").open("w", encoding="utf-8") as f:
        json.dump(group_head_metadata, f, ensure_ascii=False, indent=2)
    with (final_dir / "group_head_metadata.json").open("w", encoding="utf-8") as f:
        json.dump(group_head_metadata, f, ensure_ascii=False, indent=2)

    print(pd.DataFrame([summary]).to_string(index=False))


if __name__ == "__main__":
    main()
