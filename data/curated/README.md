# Curated training data

## Committed

- `amin_persona_fa.jsonl` — 30 hand-written Persian examples for Amin's
  identity, tone, honesty, refusals and basic Iranian cultural context.
  License: project-owned. Small by design; not enough for general training.

- `manifest.example.json` — template for future dataset provenance.

## Downloaded locally (not committed)

- `public_fa_raw.jsonl` — filtered examples from
  `Heydaritoday/Persian-Synthetic-Instruct` (Apache-2.0, LLM-generated).
  Created by `training/scripts/fetch_public_fa.py`.
- `.cache/` — Hugging Face download cache.

## Generated locally (not committed)

- `training/output/train.jsonl`, `valid.jsonl`, `manifest.json` — cleaned split
  produced by `training/scripts/prepare_sft.py`.

Rules:

1. No private user conversations.
2. No copyrighted text without permission.
3. No evaluation-set examples in training.
4. Every dataset needs a source, license, consent status and checksum.
5. User memory is stored elsewhere and never mixed into training data.

See `docs/DATA_AND_TRAINING.md` and `training/README.md`.
