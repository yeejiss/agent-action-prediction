import argparse
import json
import random
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from datasets import Dataset, DatasetDict
from sklearn.model_selection import GroupShuffleSplit
from transformers import AutoTokenizer


# 나중에 F2LLM / C2LLM까지 확장할 수 있게 모델 설정을 분리해둠.
# 우선 테스트는 Gemma 하나만 실행.
MODEL_CONFIGS = [
    {
        "tag": "embeddinggemma_300m",
        "model_name": "google/embeddinggemma-300m",
        "trust_remote_code": False,
    },
    # {
    #     "tag": "f2llm_v2_330m",
    #     "model_name": "codefuse-ai/F2LLM-v2-330M",
    #     "trust_remote_code": False,
    # },
    # {
    #     "tag": "c2llm_0_5b",
    #     "model_name": "codefuse-ai/C2LLM-0.5B",
    #     "trust_remote_code": True,
    # },
]


EXPERIMENTS = [
    # {
    #     "name": "lr2e-5_len256_sqrt_mean_linear",
    #     "lr": "2e-5",
    #     "max_len": 256,
    #     "class_weight_mode": "sqrt_balanced",
    #     "pooling": "mean",
    #     "classifier_type": "linear",
    #     "dropout": "0.2",
    # },
    {
        "name": "lr2e-5_len256_sqrt_last_linear_v2input",
        "lr": "2e-5",
        "max_len": 256,
        "class_weight_mode": "sqrt_balanced",
        "pooling": "last",
        "classifier_type": "linear",
        "dropout": "0.2",
    },
    # {
    #     "name": "lr2e-5_len256_sqrt_mean_mlp",
    #     "lr": "2e-5",
    #     "max_len": 256,
    #     "class_weight_mode": "sqrt_balanced",
    #     "pooling": "mean",
    #     "classifier_type": "mlp",
    #     "dropout": "0.2",
    # },
    # {
    #     "name": "lr2e-5_len256_sqrt_last_mlp",
    #     "lr": "2e-5",
    #     "max_len": 256,
    #     "class_weight_mode": "sqrt_balanced",
    #     "pooling": "last",
    #     "classifier_type": "mlp",
    #     "dropout": "0.2",
    # },
    # {
    #     "name": "lr1e-5_len256_sqrt_mean_linear",
    #     "lr": "1e-5",
    #     "max_len": 256,
    #     "class_weight_mode": "sqrt_balanced",
    #     "pooling": "mean",
    #     "classifier_type": "linear",
    #     "dropout": "0.2",
    # },
    # {
    #     "name": "lr3e-5_len256_sqrt_mean_linear",
    #     "lr": "3e-5",
    #     "max_len": 256,
    #     "class_weight_mode": "sqrt_balanced",
    #     "pooling": "mean",
    #     "classifier_type": "linear",
    #     "dropout": "0.2",
    # },
    # {
    #     "name": "lr2e-5_len512_sqrt_mean_linear",
    #     "lr": "2e-5",
    #     "max_len": 512,
    #     "class_weight_mode": "sqrt_balanced",
    #     "pooling": "mean",
    #     "classifier_type": "linear",
    #     "dropout": "0.2",
    # },
    # {
    #     "name": "lr2e-5_len256_sqrt_mean_mlp",
    #     "lr": "2e-5",
    #     "max_len": 256,
    #     "class_weight_mode": "sqrt_balanced",
    #     "pooling": "mean",
    #     "classifier_type": "mlp",
    #     "dropout": "0.2",
    # },
]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)


def load_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"JSON parse error at {path}, line {line_no}: {exc}"
                ) from exc
    return rows


def extract_session_id(sample_id: str) -> str:
    return re.sub(r"-step_\d+$", "", sample_id)


def bucket(value: int, cuts: list[int], prefix: str) -> str:
    for cut in cuts:
        if value <= cut:
            return f"{prefix}_LE_{cut}"
    return f"{prefix}_GT_{cuts[-1]}"


def build_text(sample: dict) -> str:
    history = sample.get("history") or []

    actions = [
        item
        for item in history
        if isinstance(item, dict) and item.get("role") == "assistant_action"
    ]

    last_action = actions[-1].get("name", "none") if actions else "none"
    prev_action = actions[-2].get("name", "none") if len(actions) >= 2 else "none"

    meta = sample.get("session_meta") or {}
    workspace = meta.get("workspace") or {}

    open_files = workspace.get("open_files") or []
    open_extensions = sorted(
        {
            Path(str(path)).suffix.lower().lstrip(".")
            for path in open_files
            if Path(str(path)).suffix
        }
    )

    language_mix = workspace.get("language_mix") or {}
    top_language = max(language_mix, key=language_mix.get) if language_mix else "none"

    turn_index = int(meta.get("turn_index", 0) or 0)
    history_len = len(history)
    open_count = len(open_files)
    loc = int(workspace.get("loc", 0) or 0)
    elapsed = int(meta.get("elapsed_session_sec", 0) or 0)

    ci_status = workspace.get('last_ci_status', 'none')
    git_dirty_val = workspace.get('git_dirty', False)

    #추가 피처1 : 직전 행동 + CI 결과 (run_tests 직후 분기가 특히 강함)
    test_outcome_tag = f"{last_action}_CI_{ci_status}"

    #추가 피처2 : git 상태 + 직전 행동 (탐색 vs 수정-검증 패턴)
    git_action_tag = f"GIT_{git_dirty_val}_{last_action}"

    return "task: classification | query: " + "\n".join(
        [
            f"[CURRENT] {sample.get('current_prompt', '')}",
            f"[LAST_ACTION] {last_action}",
            f"[PREV_ACTION] {prev_action}",
            f"[ACTION_TRANSITION] {prev_action}_TO_{last_action}",
            f"[TEST_OUTCOME] {test_outcome_tag}",      # 추가
            f"[GIT_ACTION] {git_action_tag}",           # 추가
            f"[HISTORY_LEN] HLEN_{history_len}",
            f"[TURN] {bucket(turn_index, [1, 2, 3, 5, 8, 12], 'TURN')}",
            f"[OPEN_COUNT] {bucket(open_count, [0, 1, 2, 4], 'OPEN')}",
            f"[OPEN_EXTENSIONS] {' '.join('EXT_' + ext for ext in open_extensions)}",
            f"[CI] CI_{ci_status}", # 삭제
            f"[GIT] GIT_{git_dirty_val}", # 삭제
            f"[TOP_LANGUAGE] LANG_{top_language}",
            f"[LOC] {bucket(loc, [100, 1000, 5000, 20000], 'LOC')}",
            f"[ELAPSED] {bucket(elapsed, [60, 180, 600, 1800], 'ELAPSED')}",
        ]
    )


def get_prepared_dir(prepared_root: Path, model_cfg: dict, max_len: int, random_state: int) -> Path:
    return prepared_root / f"{model_cfg['tag']}_v2input_len{max_len}_seed{random_state}"


def prepare_dataset_once(
    *,
    data_dir: Path,
    prepared_dir: Path,
    model_cfg: dict,
    max_len: int,
    valid_size: float,
    random_state: int,
) -> None:
    done_flag = prepared_dir / "_SUCCESS"
    if done_flag.exists():
        print(f"Reuse prepared dataset: {prepared_dir}", flush=True)
        return

    print("\n" + "-" * 90, flush=True)
    print(f"Preparing tokenized dataset: {prepared_dir}", flush=True)
    print(f"  model_name = {model_cfg['model_name']}", flush=True)
    print(f"  max_len    = {max_len}", flush=True)
    print("-" * 90, flush=True)

    if prepared_dir.exists():
        # 불완전하게 남은 cache가 있으면 새로 생성
        import shutil
        shutil.rmtree(prepared_dir)
    prepared_dir.mkdir(parents=True, exist_ok=True)

    samples = load_jsonl(data_dir / "train.jsonl")
    labels_df = pd.read_csv(data_dir / "train_labels.csv")
    label_map = dict(zip(labels_df["id"], labels_df["action"]))

    missing_labels = [sample["id"] for sample in samples if sample["id"] not in label_map]
    if missing_labels:
        raise ValueError(f"Missing labels for {len(missing_labels)} samples. Example: {missing_labels[:3]}")

    ids = np.array([sample["id"] for sample in samples])
    texts = np.array([build_text(sample) for sample in samples], dtype=object)
    labels_text = np.array([label_map[sample_id] for sample_id in ids])
    groups = np.array([extract_session_id(sample_id) for sample_id in ids])

    classes = sorted(np.unique(labels_text).tolist())
    label2id = {label: idx for idx, label in enumerate(classes)}
    id2label = {idx: label for label, idx in label2id.items()}
    labels = np.array([label2id[label] for label in labels_text], dtype=np.int64)

    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=valid_size,
        random_state=random_state,
    )
    train_idx, valid_idx = next(splitter.split(texts, labels, groups=groups))

    tokenizer = AutoTokenizer.from_pretrained(
        model_cfg["model_name"],
        trust_remote_code=model_cfg.get("trust_remote_code", False),
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    train_dataset = Dataset.from_dict(
        {
            "id": ids[train_idx].tolist(),
            "text": texts[train_idx].tolist(),
            "labels": labels[train_idx].tolist(),
            "true_action": labels_text[train_idx].tolist(),
        }
    )
    valid_dataset = Dataset.from_dict(
        {
            "id": ids[valid_idx].tolist(),
            "text": texts[valid_idx].tolist(),
            "labels": labels[valid_idx].tolist(),
            "true_action": labels_text[valid_idx].tolist(),
        }
    )

    def tokenize_batch(batch):
        return tokenizer(
            batch["text"],
            truncation=True,
            max_length=max_len,
        )

    dataset = DatasetDict(
        {
            "train": train_dataset,
            "valid": valid_dataset,
        }
    )
    tokenized = dataset.map(
        tokenize_batch,
        batched=True,
        remove_columns=["text"],
    )

    tokenized.save_to_disk(str(prepared_dir / "dataset"))
    tokenizer.save_pretrained(prepared_dir / "tokenizer")

    manifest = {
        "model_tag": model_cfg["tag"],
        "model_name": model_cfg["model_name"],
        "trust_remote_code": model_cfg.get("trust_remote_code", False),
        "max_length": max_len,
        "valid_size": valid_size,
        "random_state": random_state,
        "num_samples": len(samples),
        "num_train": int(len(train_idx)),
        "num_valid": int(len(valid_idx)),
        "num_classes": len(classes),
    }
    with (prepared_dir / "manifest.json").open("w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    with (prepared_dir / "label2id.json").open("w", encoding="utf-8") as f:
        json.dump(label2id, f, ensure_ascii=False, indent=2)
    with (prepared_dir / "id2label.json").open("w", encoding="utf-8") as f:
        json.dump({str(k): v for k, v in id2label.items()}, f, ensure_ascii=False, indent=2)

    split_manifest = pd.DataFrame(
        {
            "id": np.concatenate([ids[train_idx], ids[valid_idx]]),
            "split": ["train"] * len(train_idx) + ["valid"] * len(valid_idx),
            "session_id": np.concatenate([groups[train_idx], groups[valid_idx]]),
            "action": np.concatenate([labels_text[train_idx], labels_text[valid_idx]]),
        }
    )
    split_manifest.to_csv(prepared_dir / "split_manifest.csv", index=False)

    done_flag.write_text("ok\n", encoding="utf-8")
    print(f"Prepared dataset saved: {prepared_dir}", flush=True)
    print(f"Train samples: {len(train_idx):,} / Valid samples: {len(valid_idx):,}", flush=True)


def collect_results(result_root: Path) -> None:
    rows = []

    for model_cfg in MODEL_CONFIGS:
        for experiment in EXPERIMENTS:
            output_dir = result_root / f"{model_cfg['tag']}_{experiment['name']}"
            summary_path = output_dir / "embedding_summary.csv"

            if not summary_path.exists():
                continue

            df = pd.read_csv(summary_path)
            if len(df) != 1:
                continue

            row = df.iloc[0].to_dict()
            row["model_tag"] = model_cfg["tag"]
            row["experiment"] = experiment["name"]
            rows.append(row)

    if not rows:
        return

    summary = pd.DataFrame(rows).sort_values(
        ["valid_macro_f1", "valid_accuracy"],
        ascending=False,
    )
    summary.to_csv(result_root / "tuning_summary.csv", index=False)

    print("\nCurrent tuning ranking", flush=True)
    cols = [
        "model_tag",
        "experiment",
        "model_name",
        "learning_rate",
        "max_length",
        "class_weight_mode",
        "pooling",
        "classifier_type",
        "dropout",
        "valid_macro_f1",
        "valid_accuracy",
        "valid_weighted_f1",
    ]
    print(
        summary[[c for c in cols if c in summary.columns]].to_string(index=False),
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--result-root", type=Path, required=True)
    parser.add_argument("--prepared-root", type=Path, required=True)
    parser.add_argument("--train-script", type=Path, default=Path("./train_embedding.py"))
    parser.add_argument("--valid-size", type=float, default=0.2)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--skip-completed", action="store_true")
    args = parser.parse_args()

    set_seed(args.random_state)
    args.result_root.mkdir(parents=True, exist_ok=True)
    args.prepared_root.mkdir(parents=True, exist_ok=True)

    total = len(MODEL_CONFIGS) * len(EXPERIMENTS)
    run_index = 0

    for model_cfg in MODEL_CONFIGS:
        for experiment in EXPERIMENTS:
            run_index += 1
            output_dir = args.result_root / f"{model_cfg['tag']}_{experiment['name']}"
            summary_path = output_dir / "embedding_summary.csv"

            if args.skip_completed and summary_path.exists():
                print(
                    f"[{run_index}/{total}] Skip completed: {output_dir.name}",
                    flush=True,
                )
                continue

            prepared_dir = get_prepared_dir(
                args.prepared_root,
                model_cfg,
                experiment["max_len"],
                args.random_state,
            )
            prepare_dataset_once(
                data_dir=args.data_dir,
                prepared_dir=prepared_dir,
                model_cfg=model_cfg,
                max_len=experiment["max_len"],
                valid_size=args.valid_size,
                random_state=args.random_state,
            )

            print("\n" + "=" * 90, flush=True)
            print(f"[{run_index}/{total}] {output_dir.name}", flush=True)
            print("=" * 90, flush=True)

            command = [
                sys.executable,
                "-u",
                str(args.train_script),
                "--prepared-dir",
                str(prepared_dir),
                "--output-dir",
                str(output_dir),
                "--model-name",
                model_cfg["model_name"],
                "--train-batch-size",
                "4",
                "--eval-batch-size",
                "8",
                "--gradient-accumulation-steps",
                "4",
                "--epochs",
                "6",
                "--learning-rate",
                experiment["lr"],
                "--weight-decay",
                "0.01",
                "--warmup-ratio",
                "0.1",
                "--early-stopping-patience",
                "2",
                "--random-state",
                str(args.random_state),
                "--logging-steps",
                "100",
                "--num-workers",
                "4",
                "--class-weight-mode",
                experiment["class_weight_mode"],
                "--pooling",
                experiment["pooling"],
                "--classifier-type",
                experiment["classifier_type"],
                "--dropout",
                experiment["dropout"],
                "--precision",
                "none",
                "--gradient-checkpointing",
            ]
            if model_cfg.get("trust_remote_code", False):
                command.append("--trust-remote-code")

            subprocess.run(command, check=True)
            collect_results(args.result_root)

    collect_results(args.result_root)
    print("\nAll experiments finished.", flush=True)
    print(f"Summary: {args.result_root / 'tuning_summary.csv'}", flush=True)


if __name__ == "__main__":
    main()
