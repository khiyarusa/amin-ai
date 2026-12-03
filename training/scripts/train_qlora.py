#!/usr/bin/env python3
"""QLoRA fine-tuning for Amin AI on a single 16 GB GPU (Colab T4 target).

This trains a LoRA adapter only. It does not modify the base weights and does
not merge/export; use merge_adapter.py + export_gguf.sh afterwards.

Run a data/tokenizer check without a GPU:
    python training/scripts/train_qlora.py --dry-run
"""

from __future__ import annotations

import argparse
import inspect
import json
import math
import sys
import traceback
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from app.prompt import SYSTEM_PROMPT  # noqa: E402


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def render_prompt(tokenizer, messages: list[dict[str, str]]) -> str:
    kwargs = {"tokenize": False, "add_generation_prompt": True}
    try:
        return tokenizer.apply_chat_template(
            messages, enable_thinking=False, **kwargs
        )
    except TypeError:
        return tokenizer.apply_chat_template(messages, **kwargs)


def build_features(
    tokenizer,
    rows: list[dict[str, str]],
    max_seq_len: int,
) -> tuple[list[dict[str, list[int]]], dict[str, int]]:
    features: list[dict[str, list[int]]] = []
    skipped = {"too_long": 0, "short_answer": 0, "invalid": 0}
    eos = tokenizer.eos_token or "<|im_end|>"
    for row in rows:
        messages = row.get("messages") or []
        user = next((m["content"] for m in messages if m.get("role") == "user"), "")
        answer = next((m["content"] for m in messages if m.get("role") == "assistant"), "")
        if not user.strip() or not answer.strip():
            skipped["invalid"] += 1
            continue

        prompt_text = render_prompt(
            tokenizer,
            [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user.strip()},
            ],
        )
        prompt_ids = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
        if len(prompt_ids) >= max_seq_len - 16:
            skipped["too_long"] += 1
            continue

        answer_text = answer.strip()
        if not answer_text.endswith(eos):
            answer_text += eos
        answer_ids = tokenizer(answer_text, add_special_tokens=False)["input_ids"]
        room = max_seq_len - len(prompt_ids)
        answer_ids = answer_ids[:room]
        if len(answer_ids) < 8:
            skipped["short_answer"] += 1
            continue

        features.append(
            {
                "input_ids": prompt_ids + answer_ids,
                "attention_mask": [1] * (len(prompt_ids) + len(answer_ids)),
                "labels": [-100] * len(prompt_ids) + answer_ids,
            }
        )
    return features, skipped


def stats(features: list[dict[str, list[int]]]) -> dict[str, float]:
    lengths = [len(item["input_ids"]) for item in features]
    if not lengths:
        return {}
    lengths.sort()
    return {
        "count": len(lengths),
        "min_tokens": lengths[0],
        "median_tokens": lengths[len(lengths) // 2],
        "max_tokens": lengths[-1],
        "mean_tokens": round(sum(lengths) / len(lengths), 1),
    }


def make_collator(tokenizer, torch):
    pad_id = tokenizer.pad_token_id

    class Collator:
        def __call__(self, batch: list[dict[str, list[int]]]) -> dict[str, Any]:
            width = max(len(item["input_ids"]) for item in batch)
            input_ids, attention, labels = [], [], []
            for item in batch:
                pad = width - len(item["input_ids"])
                input_ids.append(item["input_ids"] + [pad_id] * pad)
                attention.append(item["attention_mask"] + [0] * pad)
                labels.append(item["labels"] + [-100] * pad)
            return {
                "input_ids": torch.tensor(input_ids, dtype=torch.long),
                "attention_mask": torch.tensor(attention, dtype=torch.long),
                "labels": torch.tensor(labels, dtype=torch.long),
            }

    return Collator()


def main() -> int:
    parser = argparse.ArgumentParser(description="Amin QLoRA training.")
    parser.add_argument("--model", default="Qwen/Qwen3-1.7B")
    parser.add_argument("--train", default=str(ROOT / "training/output/train.jsonl"))
    parser.add_argument("--valid", default=str(ROOT / "training/output/valid.jsonl"))
    parser.add_argument("--out", default=str(ROOT / "training/output/adapter"))
    parser.add_argument("--max-seq-len", type=int, default=2048)
    parser.add_argument("--epochs", type=float, default=1.0)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--max-train-samples", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dry-run", action="store_true", help="tokenize only; no GPU/model")
    parser.add_argument("--resume", default="", help="checkpoint dir to resume from")
    parser.add_argument("--no-auto-fit", action="store_true", help="do not shrink 4B settings automatically")
    args = parser.parse_args()

    # A 4B model with 1.7B-sized batches does not fit on a free 16 GB T4.
    # These defaults are deliberately conservative; override with --no-auto-fit.
    if not args.no_auto_fit and "4b" in args.model.lower():
        if args.batch_size > 1:
            print("AUTO-FIT: 4B -> batch-size 1 (T4 memory)")
            args.batch_size = 1
        if args.max_seq_len > 1536:
            print("AUTO-FIT: 4B -> max-seq-len 1536")
            args.max_seq_len = 1536
        if args.grad_accum < 16:
            print("AUTO-FIT: 4B -> grad-accum 16")
            args.grad_accum = 16
        if args.lora_r < 32:
            print("AUTO-FIT: 4B -> lora-r 32")
            args.lora_r = 32
        if args.lr > 1e-4:
            print("AUTO-FIT: 4B -> lr 1e-4")
            args.lr = 1e-4

    train_rows = load_jsonl(Path(args.train))
    valid_rows = load_jsonl(Path(args.valid))
    if args.max_train_samples:
        train_rows = train_rows[: args.max_train_samples]

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    train_features, skipped_train = build_features(tokenizer, train_rows, args.max_seq_len)
    valid_features, skipped_valid = build_features(tokenizer, valid_rows, args.max_seq_len)
    print("train:", stats(train_features), "skipped:", skipped_train)
    print("valid:", stats(valid_features), "skipped:", skipped_valid)

    if not train_features or not valid_features:
        raise SystemExit("Not enough usable training/validation examples after tokenization.")

    if args.dry_run:
        sample = train_features[0]
        print("dry run OK; no model was loaded.")
        print("first example tokens:", len(sample["input_ids"]))
        print("masked label positions:", sum(1 for x in sample["labels"] if x == -100))
        return 0

    import torch
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import (
        AutoModelForCausalLM,
        BitsAndBytesConfig,
        Trainer,
        TrainingArguments,
    )

    bf16 = torch.cuda.is_bf16_supported()
    compute_dtype = torch.bfloat16 if bf16 else torch.float16
    print(f"GPU: {torch.cuda.get_device_name(0)} | bf16={bf16}")

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=compute_dtype,
        bnb_4bit_use_double_quant=True,
    )
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        quantization_config=bnb_config,
        device_map={"": 0},
        torch_dtype=compute_dtype,
        trust_remote_code=True,
    )
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    model.config.use_cache = False

    lora_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ],
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    steps_per_epoch = math.ceil(
        len(train_features) / max(1, args.batch_size * args.grad_accum)
    )
    total_steps = max(1, math.ceil(steps_per_epoch * args.epochs))
    warmup_steps = max(1, int(total_steps * 0.03))

    training_kwargs: dict[str, Any] = {
        "output_dir": str(out_dir / "checkpoints"),
        "per_device_train_batch_size": args.batch_size,
        "per_device_eval_batch_size": args.batch_size,
        "gradient_accumulation_steps": args.grad_accum,
        "learning_rate": args.lr,
        "num_train_epochs": args.epochs,
        "lr_scheduler_type": "cosine",
        "warmup_steps": warmup_steps,
        "logging_steps": 10,
        "save_strategy": "steps",
        "save_steps": 100,
        "save_total_limit": 2,
        "max_grad_norm": 0.3,
        "optim": "paged_adamw_8bit",
        "fp16": not bf16,
        "bf16": bf16,
        "report_to": [],
        "remove_unused_columns": False,
        "gradient_checkpointing": True,
        "dataloader_pin_memory": True,
        "seed": args.seed,
        "data_seed": args.seed,
    }
    params = inspect.signature(TrainingArguments.__init__).parameters
    eval_key = "eval_strategy" if "eval_strategy" in params else "evaluation_strategy"
    training_kwargs[eval_key] = "steps"
    training_kwargs["eval_steps"] = 100

    # Transformers occasionally renames/removes TrainingArguments fields.
    # Drop anything this installed version does not accept and report it.
    unsupported = [key for key in training_kwargs if key not in params]
    for key in unsupported:
        print(f"WARNING: TrainingArguments has no '{key}'; dropping it.")
        training_kwargs.pop(key, None)
    training_kwargs["warmup_steps"] = min(
        warmup_steps, max(1, total_steps)
    )

    training_args = TrainingArguments(**training_kwargs)

    trainer_kwargs: dict[str, Any] = {
        "model": model,
        "args": training_args,
        "train_dataset": train_features,
        "eval_dataset": valid_features,
        "data_collator": make_collator(tokenizer, torch),
    }
    trainer_params = inspect.signature(Trainer.__init__).parameters
    if "processing_class" in trainer_params:
        trainer_kwargs["processing_class"] = tokenizer
    else:
        trainer_kwargs["tokenizer"] = tokenizer

    trainer = Trainer(**trainer_kwargs)
    result = trainer.train(
        resume_from_checkpoint=args.resume if args.resume else None
    )
    model.save_pretrained(out_dir)
    tokenizer.save_pretrained(out_dir)

    summary = {
        "base_model": args.model,
        "adapter_dir": str(out_dir),
        "train_examples": len(train_features),
        "valid_examples": len(valid_features),
        "max_seq_len": args.max_seq_len,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "grad_accum": args.grad_accum,
        "learning_rate": args.lr,
        "lora_r": args.lora_r,
        "lora_alpha": args.lora_alpha,
        "metrics": result.metrics,
        "train_token_stats": stats(train_features),
        "skipped": {"train": skipped_train, "valid": skipped_valid},
    }
    (out_dir / "training_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


def safe_main() -> int:
    try:
        return main()
    except SystemExit:
        raise
    except BaseException:
        traceback.print_exc()
        try:
            out = ROOT / "training" / "output"
            out.mkdir(parents=True, exist_ok=True)
            (out / "train-error.log").write_text(
                traceback.format_exc(), encoding="utf-8"
            )
            print(f"\nFull error saved to {out / 'train-error.log'}")
        except Exception:
            pass
        print(
            "\nTRAINING FAILED. If the traceback mentions CUDA out of memory, "
            "rerun with --batch-size 1 --max-seq-len 1024. If it mentions an "
            "import or version error, install training/requirements-colab.txt."
        )
        return 1


if __name__ == "__main__":
    raise SystemExit(safe_main())
