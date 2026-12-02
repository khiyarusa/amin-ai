#!/usr/bin/env python3
"""Merge a trained LoRA adapter into the Qwen3 base model (fp16).

Run on the Colab GPU after training:
    python training/scripts/merge_adapter.py \
        --adapter training/output/adapter \
        --out training/output/merged
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer


def main() -> int:
    parser = argparse.ArgumentParser(description="Merge Amin LoRA adapter.")
    parser.add_argument("--base", default="Qwen/Qwen3-1.7B")
    parser.add_argument("--adapter", default="training/output/adapter")
    parser.add_argument("--out", default="training/output/merged")
    parser.add_argument("--dtype", choices=["float16", "bfloat16"], default="float16")
    args = parser.parse_args()

    dtype = torch.float16 if args.dtype == "float16" else torch.bfloat16
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    print("Loading tokenizer…")
    tokenizer = AutoTokenizer.from_pretrained(args.base, trust_remote_code=True)
    print("Loading base model…")
    base = AutoModelForCausalLM.from_pretrained(
        args.base,
        torch_dtype=dtype,
        device_map={"": 0},
        trust_remote_code=True,
    )
    print("Loading adapter…")
    model = PeftModel.from_pretrained(base, args.adapter)
    print("Merging…")
    merged = model.merge_and_unload()
    merged.save_pretrained(out, safe_serialization=True)
    tokenizer.save_pretrained(out)
    (out / "merge_info.json").write_text(
        json.dumps(
            {"base": args.base, "adapter": args.adapter, "dtype": args.dtype},
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Merged model saved to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
