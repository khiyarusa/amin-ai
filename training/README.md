# Training (Stage 2 — not implemented)

Stage 1 does **not** train or fine-tune anything. This directory exists so the
future work has a clean home and does not get mixed with the base model,
evaluation data, or generated artifacts.

Planned layout:

```text
training/
  configs/
    qlora-qwen3-1.7b.yaml
  scripts/
    01_prepare_dataset.py
    02_train_qlora.py
    03_merge_adapter.py
    04_convert_to_gguf.sh
  README.md
```

Planned workflow:

1. Freeze the evaluation set and record the baseline.
2. Collect only licensed/consented data; write `data/curated/manifest.json`.
3. Filter PII, deduplicate, check evaluation overlap, split train/valid.
4. Train a small QLoRA adapter (GPU with ~8–12 GB VRAM recommended).
5. Merge, convert to GGUF, quantize, and run the same evaluation set.
6. Publish a model card with before/after results and provenance.

Hardware note: the AWS t3.small (2 GB RAM) must not be used for training.
The target RX 580 is suitable for inference, not reliable Windows training.
Use a temporary cloud GPU for training and keep evaluation local.

Acceptance rule: no "improved" claim without a real before/after evaluation and
human review. See `docs/DATA_AND_TRAINING.md`.
