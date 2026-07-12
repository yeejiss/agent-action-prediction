import argparse
import json
import random
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from datasets import Dataset, DatasetDict
from transformers import AutoTokenizer


MODEL_CONFIGS = [
    {
        "tag": "qwen2_5_coder_7b_teacher_lora_3090",
        "model_name": "Qwen/Qwen2.5-Coder-7B",
        "trust_remote_code": False,
    },
]

EXPERIMENTS = [
    {
        "name": "teacher_lora_grouphead_len256_lr2e-4",
        "prompt_version": "structured_v5",
        "max_len": 256,
        "lr": "2e-4",
        "class_weight_mode": "sqrt_balanced",
    },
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
                raise ValueError(f"JSON parse error at {path}, line {line_no}: {exc}") from exc
    return rows


def bucket(value: int, cuts: list[int], prefix: str) -> str:
    for cut in cuts:
        if value <= cut:
            return f"{prefix}_LE_{cut}"
    return f"{prefix}_GT_{cuts[-1]}"

# 추추가
def safe_str(value: Any, default: str = "none") -> str:
    if value is None:
        return default

    text = str(value).strip()
    return text if text else default


def truncate_text(text: str, max_chars: int = 500) -> str:
    text = " ".join(safe_str(text, "").split())

    if not text:
        return "none"

    if len(text) <= max_chars:
        return text

    return text[:max_chars].rstrip() + "..."

def format_language_mix(language_mix: dict) -> str:
    if not language_mix:
        return "{}"

    items = []

    for language, ratio in sorted(
        language_mix.items(),
        key=lambda x: x[1],
        reverse=True,
    ):
        try:
            ratio_text = f"{float(ratio):.2f}"
        except (TypeError, ValueError):
            ratio_text = safe_str(ratio)

        items.append(f"{language}: {ratio_text}")

    return "{" + ", ".join(items) + "}"


def format_open_files(
    open_files: list,
    max_files: int = 4,
) -> str:
    if not open_files:
        return "none"

    file_names = []

    for file_path in open_files[:max_files]:
        path_text = safe_str(file_path)

        # 전체 경로 대신 마지막 2개 정도만 남김
        path = Path(path_text)
        parts = path.parts

        if len(parts) >= 2:
            short_path = "/".join(parts[-2:])
        else:
            short_path = path.name or path_text

        file_names.append(short_path)

    remaining = len(open_files) - len(file_names)

    if remaining > 0:
        file_names.append(f"... (+{remaining} more)")

    return ", ".join(file_names)

# history 포맷
def extract_action_name(item: dict) -> str:
    return safe_str(
        item.get("name"),
        "unknown_action",
    )


def extract_result_summary(item: dict) -> str:
    return truncate_text(
        item.get("result_summary"),
        max_chars=120,
    )



def extract_user_text(item: dict) -> str:
    return truncate_text(
        item.get("content"),
        max_chars=180
    )

def format_action_args(item:dict, max_chars:int=100) -> str:
    args = item.get("args") or {}

    if not args:
        return "none"
    
    text = json.dumps(
        args,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",",":"),
    )
    return truncate_text(text, max_chars=max_chars)

def format_recent_history(
    history: list,
    max_events: int = 4,
) -> str:
    if not history:
        return "- none"
    
    recent_events = history[-max_events:]
    formatted_events = []


    for item in recent_events:
        role = item.get("role")

        if role == "user":
            formatted_events.append(
                f"- user: {extract_user_text(item)}"
            )

        elif role == "assistant_action":
            action_name = extract_action_name(item)
            result_summary = extract_result_summary(item)

            formatted_events.append(
                f"- assistant_action: {action_name}, "
                f"args={format_action_args(item)}, "
                f"result_summary={result_summary}"
            )
        else:
            raise ValueError(
                f"Unexpected history role:{role!r}"
            )

    return "\n".join(formatted_events)

# ============================================================
# Coarse label mapping for group-specific heads
# ============================================================
# fine action -> coarse group
# final inference still uses the fine action head; this group is used as an auxiliary task.
ACTION_TO_COARSE_GROUP = {
    # A. 탐색/조회 계열
    "grep_search": "A_search",
    "read_file": "A_search",
    "glob_pattern": "A_search",
    "list_directory": "A_search",

    # B. 생성/수정 계열
    "apply_patch": "B_edit",
    "edit_file": "B_edit",
    "write_file": "B_edit",

    # C. 실행/검사 계열
    "run_bash": "C_execute",
    "run_tests": "C_execute",
    "lint_or_typecheck": "C_execute",

    # D. 대화/계획/외부정보/응답 계열
    "ask_user": "D_dialog",
    "plan_task": "D_dialog",
    "web_search": "D_dialog",
    "respond_only": "D_dialog",
}


def get_coarse_group(action: str) -> str:
    if action not in ACTION_TO_COARSE_GROUP:
        known = ", ".join(sorted(ACTION_TO_COARSE_GROUP))
        raise ValueError(f"Unknown action for coarse mapping: {action!r}. Known actions: {known}")
    return ACTION_TO_COARSE_GROUP[action]


# 키워드 태그
PROMPT_KEYWORDS = {
    "KW_APPLY_PATCH": [
        "고쳐줘", "추가해줘", "add", "바꿔줘", "손봐줘", "한꺼번에", "fix"
    ],
    "KW_EDIT_FILE": [
        "고쳐줘", "추가해줘", "손봐줘", "바꿔줘", "넣어줘", "고쳐", "fix", "add"
    ],
    "KW_WRITE_FILE": [
        "만들어줘", "하나 만들어줘", "새로 하나", "새로",
        "파일 하나", "파일로", "새로 만들어줘", "써줘", "생성해줘"
    ],
    "KW_READ_FILE": [
        "열어봐", "열어줘", "열어서", "보여줘", "보자", "open", "읽어봐"
    ],
    "KW_GREP_SEARCH": [
        "어디서", "있는지", "찾아줘", "찾아봐", "검색해", "grep",
        "어디", "있나"
    ],
    "KW_GLOB_PATTERN": [
        "패턴으로", "glob", "있는지", "어디", "보여줘", "open"
    ],
    "KW_LIST_DIRECTORY": [
        "뭐뭐", "목록", "디렉토리", "폴더", "구조", "ls",
        "있는지", "보자", "보여줘"
    ],
    "KW_RUN_TESTS": [
        "테스트", "test", "tests", "돌려봐", "돌려보자",
        "한번 돌려", "한번 돌려보자", "돌려줘"
    ],
    "KW_RUN_BASH": [
        "run", "빌드", "실행", "돌려봐", "돌려보자", "한번",
        "다시", "돌려서"
    ],
    "KW_LINT_TYPECHECK": [
        "타입", "typecheck", "type check", "정적분석",
        "lint", "mypy", "ruff", "돌려서", "돌려봐"
    ],
    "KW_WEB_SEARCH": [
        "공식", "공식 문서", "요즘", "최신", "문서",
        "검색", "찾아봐", "보통"
    ],
    "KW_PLAN_TASK": [
        "단계", "단계부터", "계획", "작업", "쪼개줘",
        "순서", "plan", "steps", "잡아줘"
    ],
    "KW_ASK_USER": [
        "할지", "할지 모르겠어", "모르겠어", "도와줄래",
        "모르겠어 도와줄래", "좋을지", "help", "단계"
    ],
    "KW_RESPOND_ONLY": [
        "지금까지", "여기까지", "요약해줘", "마무리하고",
        "여기까지 하고", "summarize", "진행한", "정리해줘"
    ],
}


def extract_prompt_keyword_tags(prompt: str, max_tags: int = 6) -> list[str]:
    p = (prompt or "").lower()
    tags = []

    for tag, keywords in PROMPT_KEYWORDS.items():
        if any(kw.lower() in p for kw in keywords):
            tags.append(tag)

    return tags[:max_tags] if tags else ["KW_NONE"]


def build_text(sample: dict, prompt_version: str = "structured_v5") -> str:
    if prompt_version != "structured_v5":
        raise ValueError(f"Unknown prompt_version: {prompt_version}")

    history = sample.get("history") or []

    meta = sample.get("session_meta") or {}
    workspace = meta.get("workspace") or {}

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
    ci_status = workspace.get("last_ci_status", "none")
    git_dirty_val = workspace.get("git_dirty", False)    

    #추가 피처1 : 직전 행동 + CI 결과 (run_tests 직후 분기가 특히 강함)
    test_outcome_tag = f"{last_action}_CI_{ci_status}"

    #추가 피처2 : git 상태 + 직전 행동 (탐색 vs 수정-검증 패턴)
    git_action_tag = f"GIT_{git_dirty_val}_{last_action}"

    # v4 : 키워드 태그 추가
    current_prompt = sample.get("current_prompt", "")
    prompt_keyword_tags = extract_prompt_keyword_tags(current_prompt)

    open_ext_str = " ".join(f"EXT_{ext}" for ext in open_extensions) if open_extensions else "none"

    return "task: classification | query: " + "\n".join(
        [
            f"[CURRENT PROMPT] {sample.get('current_prompt', '')}",
            f"[PROMPT_KEYWORDS] {' '.join(prompt_keyword_tags)}", #v2
            f"[LAST_ACTION] {last_action}",
            f"[PREV_ACTION] {prev_action}",
            f"[ACTION_TRANSITION] {prev_action}_TO_{last_action}",
            f"[TEST_OUTCOME] {test_outcome_tag}",      # 추가
            f"[GIT_ACTION] {git_action_tag}",           # 추가
            f"[HISTORY_LEN] HLEN_{history_len}",
            f"[TURN] {turn_index}",
            f"[OPEN_COUNT] {bucket(open_count, [0, 1, 2, 4], 'OPEN')}",
            f"[OPEN_EXTENSIONS] {open_ext_str}",
            # f"[CI] CI_{ci_status}",
            # f"[GIT] GIT_{git_dirty_val}",
            f"[TOP_LANGUAGE] LANG_{top_language}",
            f"[LOC] {bucket(loc, [100, 1000, 5000, 20000], 'LOC')}",
            f"[ELAPSED] {bucket(elapsed, [60, 180, 600, 1800], 'ELAPSED')}",
        ]
    )




# def build_text(
#     sample: dict,
#     prompt_version: str = "structured_v5_history",
# ) -> str:
#     if prompt_version != "structured_v5_history":
#         raise ValueError(
#             f"Unknown prompt_version: {prompt_version}"
#         )

#     history = sample.get("history") or []

#     meta = sample.get("session_meta") or {}
#     workspace = meta.get("workspace") or {}

#     current_prompt = safe_str(
#         sample.get("current_prompt"),
#         "",
#     )

#     language_pref = safe_str(
#         meta.get("language_pref"),
#         "unknown",
#     )

#     turn_index = int(
#         meta.get("turn_index", 0) or 0
#     )
#     elapsed = int(
#         meta.get("elapsed_session_sec", 0) or 0
#     )
#     budget_tokens_remaining = int(
#         meta.get("budget_tokens_remaining", 0) or 0
#     )

#     language_mix = (
#         workspace.get("language_mix") or {}
#     )
#     loc = int(
#         workspace.get("loc", 0) or 0
#     )
#     git_dirty_val = bool(
#         workspace.get("git_dirty", False)
#     )
#     open_files = (
#         workspace.get("open_files") or []
#     )
#     ci_status = safe_str(
#         workspace.get("last_ci_status"),
#         "none",
#     ).lower()

#     # 예상하지 못한 값이 들어오면 그대로 쓰기보다 unknown 처리
#     if ci_status not in {
#         "passed",
#         "failed",
#         "none",
#     }:
#         ci_status = "unknown"

#     language_mix_str = format_language_mix(
#         language_mix
#     )
#     open_files_str = format_open_files(
#         open_files,
#         max_files=4,
#     )
#     recent_history_str = format_recent_history(
#         history,
#         max_events=4,
#     )

#     turn_bucket = bucket(
#         turn_index,
#         [1, 2, 3, 5, 8, 12],
#         "TURN",
#     )
#     elapsed_bucket = bucket(
#         elapsed,
#         [60, 180, 600, 1800],
#         "ELAPSED",
#     )
#     loc_bucket = bucket(
#         loc,
#         [100, 1000, 5000, 20000],
#         "LOC",
#     )
#     prompt_keyword_tags = extract_prompt_keyword_tags(current_prompt)
#     prompt_cues_str = " ".join(prompt_keyword_tags)

#     return f"""
# Task: Predict the next action for the coding agent.

# ### Current Request
# {current_prompt}

# ### Prompt Cues
# {prompt_cues_str}

# ### Session
# language_pref={language_pref}
# turn_index={turn_index}
# elapsed_session_sec={elapsed}

# ### Workspace
# language_mix={language_mix_str}
# loc={loc}
# git_dirty={str(git_dirty_val).lower()}
# open_files={open_files_str}
# open_file_count={len(open_files)}
# last_ci_status={ci_status}

# ### Recent History
# {recent_history_str}
# """.strip()


def get_prepared_dir(prepared_root: Path, model_cfg: dict, experiment: dict, random_state: int) -> Path:
    return prepared_root / f"{model_cfg['tag']}_{experiment['prompt_version']}_len{experiment['max_len']}_seed{random_state}"


def prepare_dataset_once(*, data_dir: Path, prepared_dir: Path, model_cfg: dict, experiment: dict, random_state: int) -> None:
    done_flag = prepared_dir / "_SUCCESS"
    if done_flag.exists():
        print(f"Reuse prepared dataset: {prepared_dir}", flush=True)
        return

    print("\n" + "-" * 90, flush=True)
    print(f"Preparing tokenized dataset: {prepared_dir}", flush=True)
    print(f"  model_name     = {model_cfg['model_name']}", flush=True)
    print(f"  prompt_version = {experiment['prompt_version']}", flush=True)
    print(f"  max_len        = {experiment['max_len']}", flush=True)
    print("-" * 90, flush=True)

    if prepared_dir.exists():
        import shutil
        shutil.rmtree(prepared_dir)
    prepared_dir.mkdir(parents=True, exist_ok=True)

    train_samples = load_jsonl(data_dir / "train.jsonl")
    valid_samples = load_jsonl(data_dir / "valid.jsonl")

    for name, samples in [("train", train_samples), ("valid", valid_samples)]:
        missing = [s.get("id", "NO_ID") for s in samples if "action" not in s]
        if missing:
            raise ValueError(f"Missing action labels in {name}. Example: {missing[:3]}")

    classes = sorted({s["action"] for s in train_samples} | {s["action"] for s in valid_samples})
    label2id = {label: idx for idx, label in enumerate(classes)}
    id2label = {idx: label for label, idx in label2id.items()}

    coarse_classes = sorted({get_coarse_group(action) for action in classes})
    coarse_label2id = {label: idx for idx, label in enumerate(coarse_classes)}
    coarse_id2label = {idx: label for label, idx in coarse_label2id.items()}

    def make_dataset(samples: list[dict]) -> Dataset:
        ids = [s["id"] for s in samples]
        texts = [build_text(s, experiment["prompt_version"]) for s in samples]
        true_actions = [s["action"] for s in samples]
        true_coarse = [get_coarse_group(a) for a in true_actions]
        labels = [label2id[a] for a in true_actions]
        coarse_labels = [coarse_label2id[g] for g in true_coarse]
        return Dataset.from_dict(
            {
                "id": ids,
                "text": texts,
                "labels": labels,
                "coarse_labels": coarse_labels,
                "true_action": true_actions,
                "true_coarse": true_coarse,
            }
        )

    dataset = DatasetDict(
        {
            "train": make_dataset(train_samples),
            "valid": make_dataset(valid_samples),
        }
    )

    tokenizer = AutoTokenizer.from_pretrained(
        model_cfg["model_name"],
        trust_remote_code=model_cfg.get("trust_remote_code", False),
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    # =========================================================
    # 입력 프롬프트 및 토큰화 결과 샘플 확인하기
    # =========================================================
    preview_text = dataset["train"][0]["text"]

    preview_without_truncation = tokenizer(
        preview_text,
        truncation=False,
        add_special_tokens=True,
    )

    preview_with_truncation = tokenizer(
        preview_text,
        truncation=True,
        max_length=experiment["max_len"],
        add_special_tokens=True,
    )

    preview_decoded = tokenizer.decode(
        preview_with_truncation["input_ids"],
        skip_special_tokens=False,
    )

    print("\n" + "=" * 100, flush=True)
    print("[INPUT PREVIEW: FIRST TRAIN SAMPLE]", flush=True)
    print("=" * 100, flush=True)
    print(f"id              : {dataset['train'][0]['id']}", flush=True)
    print(f"true_action     : {dataset['train'][0]['true_action']}", flush=True)
    print(f"true_coarse     : {dataset['train'][0]['true_coarse']}", flush=True)
    print(f"tokens_before   : {len(preview_without_truncation['input_ids'])}", flush=True)
    print(f"tokens_after    : {len(preview_with_truncation['input_ids'])}", flush=True)
    print(f"max_length      : {experiment['max_len']}", flush=True)
    print(
        f"was_truncated   : "
        f"{len(preview_without_truncation['input_ids']) > experiment['max_len']}",
        flush=True,
    )

    print("\n[BUILT TEXT]", flush=True)
    print(preview_text, flush=True)

    print("\n[ACTUAL TOKENIZER INPUT AFTER TRUNCATION]", flush=True)
    print(preview_decoded, flush=True)
    print("=" * 100 + "\n", flush=True)

    # ==============================================================

    def tokenize_batch(batch):
        return tokenizer(batch["text"], truncation=True, max_length=experiment["max_len"])

    tokenized = dataset.map(tokenize_batch, batched=True, remove_columns=["text"])
    tokenized.save_to_disk(str(prepared_dir / "dataset"))
    tokenizer.save_pretrained(prepared_dir / "tokenizer")

    manifest = {
        "model_tag": model_cfg["tag"],
        "model_name": model_cfg["model_name"],
        "trust_remote_code": model_cfg.get("trust_remote_code", False),
        "prompt_version": experiment["prompt_version"],
        "max_length": experiment["max_len"],
        "random_state": random_state,
        "num_train": len(train_samples),
        "num_valid": len(valid_samples),
        "num_classes": len(classes),
        "num_coarse_classes": len(coarse_classes),
        "coarse_groups": coarse_classes,
    }
    with (prepared_dir / "manifest.json").open("w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    with (prepared_dir / "label2id.json").open("w", encoding="utf-8") as f:
        json.dump(label2id, f, ensure_ascii=False, indent=2)
    with (prepared_dir / "id2label.json").open("w", encoding="utf-8") as f:
        json.dump({str(k): v for k, v in id2label.items()}, f, ensure_ascii=False, indent=2)
    with (prepared_dir / "coarse_label2id.json").open("w", encoding="utf-8") as f:
        json.dump(coarse_label2id, f, ensure_ascii=False, indent=2)
    with (prepared_dir / "coarse_id2label.json").open("w", encoding="utf-8") as f:
        json.dump({str(k): v for k, v in coarse_id2label.items()}, f, ensure_ascii=False, indent=2)

    pd.DataFrame(
        [
            {"id": s["id"], "split": "train", "action": s["action"], "coarse_group": get_coarse_group(s["action"])}
            for s in train_samples
        ]
        + [
            {"id": s["id"], "split": "valid", "action": s["action"], "coarse_group": get_coarse_group(s["action"])}
            for s in valid_samples
        ]
    ).to_csv(prepared_dir / "split_manifest.csv", index=False)

    done_flag.write_text("ok\n", encoding="utf-8")
    print(f"Prepared dataset saved: {prepared_dir}", flush=True)
    print(f"Train samples: {len(train_samples):,} / Valid samples: {len(valid_samples):,}", flush=True)
    print(f"Fine classes: {len(classes)} / Coarse classes: {len(coarse_classes)} {coarse_classes}", flush=True)


def collect_results(result_root: Path) -> None:
    rows = []
    for model_cfg in MODEL_CONFIGS:
        for experiment in EXPERIMENTS:
            output_dir = result_root / f"{model_cfg['tag']}_{experiment['name']}"
            summary_path = output_dir / "qwen_summary.csv"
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

    summary = pd.DataFrame(rows).sort_values(["valid_macro_f1", "valid_accuracy"], ascending=False)
    summary.to_csv(result_root / "tuning_summary.csv", index=False)
    print("\nCurrent Qwen tuning ranking", flush=True)
    cols = [
        "model_tag", "experiment", "model_name", "prompt_version", "learning_rate",
        "max_length", "architecture", "class_weight_mode", "coarse_loss_weight",
        "valid_macro_f1", "valid_accuracy", "valid_weighted_f1",
        "valid_coarse_macro_f1", "valid_coarse_accuracy"
    ]
    print(summary[[c for c in cols if c in summary.columns]].to_string(index=False), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--result-root", type=Path, required=True)
    parser.add_argument("--prepared-root", type=Path, required=True)
    parser.add_argument("--train-script", type=Path, default=Path("./train_qwen.py"))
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
            summary_path = output_dir / "qwen_summary.csv"

            if args.skip_completed and summary_path.exists():
                print(f"[{run_index}/{total}] Skip completed: {output_dir.name}", flush=True)
                continue

            prepared_dir = get_prepared_dir(args.prepared_root, model_cfg, experiment, args.random_state)
            prepare_dataset_once(
                data_dir=args.data_dir,
                prepared_dir=prepared_dir,
                model_cfg=model_cfg,
                experiment=experiment,
                random_state=args.random_state,
            )

            print("\n" + "=" * 90, flush=True)
            print(f"[{run_index}/{total}] {output_dir.name}", flush=True)
            print("=" * 90, flush=True)

            command = [
                sys.executable, "-u", str(args.train_script),
                "--prepared-dir", str(prepared_dir),
                "--output-dir", str(output_dir),
                "--model-name", model_cfg["model_name"],
                "--train-batch-size", "2",
                "--eval-batch-size", "4",
                "--gradient-accumulation-steps", "8",
                "--epochs", "4",
                "--learning-rate", experiment["lr"],
                "--weight-decay", "0.01",
                "--warmup-ratio", "0.1",
                "--early-stopping-patience", "2",
                "--random-state", str(args.random_state),
                "--logging-steps", "50",
                "--num-workers", "4",
                "--class-weight-mode", experiment["class_weight_mode"],
                "--coarse-class-weight-mode", "sqrt_balanced",
                "--coarse-loss-weight", "0.1",
                "--dropout", "0.1",
                "--precision", "bf16",
                "--gradient-checkpointing",
                "--lora-r", "8",
                "--lora-alpha", "16",
                "--lora-dropout", "0.05",
            ]
            if model_cfg.get("trust_remote_code", False):
                command.append("--trust-remote-code")

            subprocess.run(command, check=True)
            collect_results(args.result_root)

    collect_results(args.result_root)
    print("\nAll Qwen experiments finished.", flush=True)
    print(f"Summary: {args.result_root / 'tuning_summary.csv'}", flush=True)


if __name__ == "__main__":
    main()
