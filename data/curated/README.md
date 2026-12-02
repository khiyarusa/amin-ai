# Curated training data (Stage 2+)

This directory is intentionally empty in Stage 1. No training data has been
collected or downloaded.

Future contents:

- `manifest.json` — one entry per dataset: source, license, consent, checksum.
- `train.jsonl` / `valid.jsonl` — chat-format training examples.
- `rejected/` — filtered samples kept for audit.

Rules:

1. No private user conversations.
2. No copyrighted text without permission.
3. No evaluation-set examples.
4. Every file needs a license and provenance entry.
5. User memory is stored elsewhere and never mixed into training data.

See `docs/DATA_AND_TRAINING.md`.
