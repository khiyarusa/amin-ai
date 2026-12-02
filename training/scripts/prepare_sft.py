#!/usr/bin/env python3
"""Build clean train/validation JSONL files for Amin's QLoRA experiment.

Inputs:
  - data/curated/amin_persona_fa.jsonl  (project-owned, committed)
  - data/curated/public_fa_raw.jsonl    (downloaded, Apache-2.0, not committed)

Outputs:
  - training/output/train.jsonl
  - training/output/valid.jsonl
  - training/output/manifest.json

The evaluation set is checked for overlap and never included in training.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PERSIAN_DIGITS = str.maketrans("۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩", "01234567890123456789")
EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
PHONE = re.compile(r"(?:\+?98|0)?9\d{9}")
LONG_DIGITS = re.compile(r"\b\d{10,}\b")


def normalize(text: str) -> str:
    text = text.translate(PERSIAN_DIGITS)
    text = text.replace("ي", "ی").replace("ك", "ک").replace("ۀ", "ه")
    text = re.sub(r"[\u064B-\u0652\u0670\u0640]", "", text)
    text = re.sub(r"[ \t]+", " ", text)
    return re.sub(r"\s+", " ", text).strip().lower()


def ngrams(text: str, size: int = 5) -> set[str]:
    words = normalize(text).split()
    if len(words) < size:
        return {" ".join(words)} if words else set()
    return {" ".join(words[i : i + size]) for i in range(len(words) - size + 1)}


def jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def persian_ratio(text: str) -> float:
    letters = re.findall(r"[A-Za-z\u0600-\u06FF]", text)
    if not letters:
        return 0.0
    return len(re.findall(r"[\u0600-\u06FF]", text)) / len(letters)


def load_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as handle:
        for number, line in enumerate(handle, 1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                print(f"skip {path.name}:{number}: {exc}")
    return rows


def conversation(row: dict) -> tuple[str, str] | None:
    messages = row.get("messages")
    if messages:
        user = next((m.get("content", "") for m in messages if m.get("role") == "user"), "")
        assistant = next(
            (m.get("content", "") for m in messages if m.get("role") == "assistant"), ""
        )
        return (user.strip(), assistant.strip()) if user.strip() and assistant.strip() else None
    instruction = (row.get("instruction") or "").strip()
    extra = (row.get("input") or "").strip()
    output = (row.get("output") or "").strip()
    if not instruction or not output:
        return None
    return (f"{instruction}\n\n{extra}" if extra else instruction, output)


def load_eval_prompts(path: Path) -> tuple[list[str], list[set[str]]]:
    prompts = []
    grams = []
    for row in load_jsonl(path):
        for turn in row.get("turns", []):
            prompts.append(normalize(turn))
            grams.append(ngrams(turn))
    return prompts, grams


def main() -> int:
    parser = argparse.ArgumentParser(description="Prepare Amin SFT data.")
    parser.add_argument("--persona", default=str(ROOT / "data/curated/amin_persona_fa.jsonl"))
    parser.add_argument("--public", default=str(ROOT / "data/curated/public_fa_raw.jsonl"))
    parser.add_argument("--eval", default=str(ROOT / "eval/persian_eval.jsonl"))
    parser.add_argument("--out", default=str(ROOT / "training/output"))
    parser.add_argument("--max-total", type=int, default=1800)
    parser.add_argument("--valid-ratio", type=float, default=0.02)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--near-overlap", type=float, default=0.72)
    args = parser.parse_args()

    sources = [Path(args.persona), Path(args.public)]
    raw: list[tuple[dict, str]] = []
    for path in sources:
        if not path.exists():
            print(f"missing source (skipped): {path}")
            continue
        label = "amin_persona" if path == Path(args.persona) else "public"
        for row in load_jsonl(path):
            raw.append((row, label))

    if not raw:
        raise SystemExit("No input data found. Run fetch_public_fa.py first.")

    eval_prompts, eval_grams = load_eval_prompts(Path(args.eval))
    eval_exact = set(eval_prompts)

    kept: list[dict] = []
    seen: set[str] = set()
    stats: Counter[str] = Counter()
    removed: Counter[str] = Counter()

    for row, label in raw:
        pair = conversation(row)
        if pair is None:
            removed["invalid"] += 1
            continue
        user, answer = pair
        meta = row.get("meta") or {}
        source = meta.get("source") or label
        topic = meta.get("topic") or ""

        if not (3 <= len(user) <= 1600):
            removed["user_length"] += 1
            continue
        if not (20 <= len(answer) <= 4000):
            removed["answer_length"] += 1
            continue
        if persian_ratio(user) < 0.5 or persian_ratio(answer) < 0.5:
            removed["not_persian"] += 1
            continue
        if EMAIL.search(user) or EMAIL.search(answer) or PHONE.search(user) or PHONE.search(answer):
            removed["possible_pii"] += 1
            continue
        if LONG_DIGITS.search(user) or LONG_DIGITS.search(answer):
            removed["long_digits"] += 1
            continue
        if normalize(user) == normalize(answer):
            removed["identical"] += 1
            continue

        key = normalize(user)[:300] + "|" + normalize(answer)[:300]
        if key in seen:
            removed["duplicate"] += 1
            continue

        norm_user = normalize(user)
        if norm_user in eval_exact:
            removed["eval_exact"] += 1
            continue
        grams = ngrams(user)
        if any(jaccard(grams, e) >= args.near_overlap for e in eval_grams):
            removed["eval_near"] += 1
            continue

        seen.add(key)
        kept.append(
            {
                "messages": [
                    {"role": "user", "content": user},
                    {"role": "assistant", "content": answer},
                ],
                "meta": {
                    "source": source,
                    "license": meta.get("license", "unknown"),
                    "synthetic": bool(meta.get("synthetic", False)),
                    "topic": topic,
                },
            }
        )
        stats[label] += 1
        if len(kept) >= args.max_total:
            break

    if len(kept) < 50:
        raise SystemExit(f"Only {len(kept)} usable examples; refusing to build a tiny/toy set.")

    rng = random.Random(args.seed)
    rng.shuffle(kept)
    valid_count = max(10, int(len(kept) * args.valid_ratio))
    valid = kept[:valid_count]
    train = kept[valid_count:]

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    def write(name: str, rows: list[dict]) -> str:
        path = out_dir / name
        with path.open("w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        return hashlib.sha256(path.read_bytes()).hexdigest()

    train_hash = write("train.jsonl", train)
    valid_hash = write("valid.jsonl", valid)

    topics = Counter(row["meta"]["topic"] for row in kept)
    manifest = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "schema_version": 1,
        "sources": [
            {
                "name": "amin_persona",
                "path": str(Path(args.persona).relative_to(ROOT)),
                "license": "project-owned",
            },
            {
                "name": "public_persian_synthetic",
                "path": str(Path(args.public).relative_to(ROOT)),
                "license": "Apache-2.0",
                "synthetic": True,
                "note": "LLM-generated; review upstream card and sample quality.",
            },
        ],
        "filters": {
            "user_chars": [3, 1600],
            "answer_chars": [20, 4000],
            "persian_ratio_min": 0.5,
            "pii_regex": True,
            "dedupe": True,
            "eval_exact_overlap": True,
            "eval_near_overlap_jaccard_5gram": args.near_overlap,
        },
        "counts": {
            "total": len(kept),
            "train": len(train),
            "valid": len(valid),
            "by_input": dict(stats),
            "topics": dict(topics.most_common(20)),
            "removed": dict(removed),
        },
        "hashes": {"train.jsonl": train_hash, "valid.jsonl": valid_hash},
        "eval_file": str(Path(args.eval).relative_to(ROOT)),
    }
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print(f"train: {len(train)} | valid: {len(valid)} | total: {len(kept)}")
    print(f"inputs: {dict(stats)}")
    print(f"removed: {dict(removed)}")
    print(f"output: {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
