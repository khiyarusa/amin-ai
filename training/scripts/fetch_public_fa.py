#!/usr/bin/env python3
"""Fetch a licensed public Persian instruction set for the first QLoRA experiment.

Default source: Heydaritoday/Persian-Synthetic-Instruct (Apache-2.0).
It is LLM-generated synthetic data, not human-authored; the manifest records
this. High-risk topics (medical, legal, financial) are excluded by default.

The raw download is a local artifact and is not committed.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from huggingface_hub import hf_hub_download, list_repo_files

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_REPO = "Heydaritoday/Persian-Synthetic-Instruct"
DEFAULT_LICENSE = "Apache-2.0"
EXCLUDE_TOPICS = ("پزشکی", "سلامت", "حقوق", "مالی", "سرمایه", "دارو")


def main() -> int:
    parser = argparse.ArgumentParser(description="Fetch public Persian SFT data.")
    parser.add_argument("--repo", default=DEFAULT_REPO)
    parser.add_argument("--license", default=DEFAULT_LICENSE)
    parser.add_argument("--out", default=str(ROOT / "data" / "curated" / "public_fa_raw.jsonl"))
    parser.add_argument("--cache", default=str(ROOT / "data" / "curated" / ".cache"))
    parser.add_argument("--max-per-topic", type=int, default=60)
    parser.add_argument("--max-total", type=int, default=1800)
    args = parser.parse_args()

    files = [
        name
        for name in list_repo_files(args.repo, repo_type="dataset")
        if name.endswith(".jsonl") and not any(topic in name for topic in EXCLUDE_TOPICS)
    ]
    files.sort()
    if not files:
        raise SystemExit("No suitable .jsonl files found in the dataset repo.")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cache = Path(args.cache)
    cache.mkdir(parents=True, exist_ok=True)

    total = 0
    per_topic: dict[str, int] = {}
    kept_topics: list[str] = []
    with out_path.open("w", encoding="utf-8") as output:
        for filename in files:
            if total >= args.max_total:
                break
            topic = re.sub(r"_dataset\.jsonl$", "", Path(filename).name)
            try:
                local = hf_hub_download(
                    repo_id=args.repo,
                    repo_type="dataset",
                    filename=filename,
                    cache_dir=str(cache),
                )
            except Exception as exc:  # network/auth errors should be visible
                print(f"skip {filename}: {exc}")
                continue
            kept = 0
            with open(local, encoding="utf-8") as handle:
                for line in handle:
                    if total >= args.max_total or kept >= args.max_per_topic:
                        break
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        row = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    user = (row.get("instruction") or "").strip()
                    extra = (row.get("input") or "").strip()
                    answer = (row.get("output") or "").strip()
                    if not user or not answer:
                        continue
                    if extra:
                        user = f"{user}\n\n{extra}"
                    record = {
                        "messages": [
                            {"role": "user", "content": user},
                            {"role": "assistant", "content": answer},
                        ],
                        "meta": {
                            "source": args.repo,
                            "license": args.license,
                            "synthetic": True,
                            "topic": row.get("topic") or topic,
                            "subtopic": row.get("subtopic") or "",
                        },
                    }
                    output.write(json.dumps(record, ensure_ascii=False) + "\n")
                    total += 1
                    kept += 1
            if kept:
                per_topic[topic] = kept
                kept_topics.append(topic)
            print(f"{filename}: {kept} examples")

    metadata = {
        "source": args.repo,
        "license": args.license,
        "synthetic": True,
        "generator": "GPT-4.1-mini / GPT-4.1-nano per upstream card",
        "excluded_topic_markers": list(EXCLUDE_TOPICS),
        "max_per_topic": args.max_per_topic,
        "max_total": args.max_total,
        "examples": total,
        "topics": per_topic,
        "note": "Review upstream license and sample quality before redistribution or commercial use.",
    }
    out_path.with_suffix(".manifest.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"\nWrote {total} examples to {out_path}")
    print(f"Topics: {len(kept_topics)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
