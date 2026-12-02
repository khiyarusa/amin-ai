# Model provenance — Amin AI Stage 1

This file is the internal lineage record. It must be updated whenever the base
model, quantization, prompt, or weights change.

## Product identity

- Product name: **Amin AI** / **امین ای‌آی**
- Version: **0.1.0 (Stage 1 prototype)**
- Owner of the product identity, interface, system prompt, packaging and
  documentation: the Amin AI project.
- Amin AI is **not** a foundation model trained from scratch. It is a
  product built on an open-weight base model.

## Base model

| Field | Value |
|---|---|
| Base model | Qwen3-1.7B |
| Developer | Alibaba Qwen |
| Upstream repository | https://huggingface.co/Qwen/Qwen3-1.7B |
| License | Apache License 2.0 |
| License text | https://huggingface.co/Qwen/Qwen3-1.7B/blob/main/LICENSE |
| Parameters | 1.7B total (1.4B non-embedding) |
| Context length | 32,768 tokens (upstream); Amin runs 4,096 in Stage 1 |
| GGUF source | https://huggingface.co/unsloth/Qwen3-1.7B-GGUF |
| GGUF file | `Qwen3-1.7B-Q4_K_M.gguf` |
| Quantization | Q4_K_M |
| File size | 1,107,409,472 bytes |
| SHA-256 | `b139949c5bd74937ad8ed8c8cf3d9ffb1e99c866c823204dc42c0d91fa181897` |
| Modification | None to the weights. Prompting and chat-template settings only. |
| Training by Amin AI | **No** |

Fallback profile (not used by default):

| Field | Value |
|---|---|
| Base model | Qwen3-0.6B (Apache-2.0) |
| GGUF file | `Qwen3-0.6B-Q4_K_M.gguf` |
| SHA-256 | `ac2d97712095a558e31573f62f466a3f9d93990898b0ec79d7c974c1780d524a` |
| Purpose | Very low-memory fallback; measurably weaker Persian quality |

## Inference stack

| Component | Version | License |
|---|---|---|
| llama.cpp | b12929 (`1.1.0-dev`, commit aa6dbb713) | MIT |
| llama-server | bundled in b12929 | MIT |
| FastAPI / Uvicorn / httpx | see `pyproject.toml` | MIT / BSD |
| Vazirmatn font | variable woff2 | SIL OFL 1.1 |

The llama.cpp binaries are downloaded from the official `ggml-org/llama.cpp`
GitHub release and verified by SHA-256 in `runtime/manifest.json`.

## What Amin adds on top of the base model

1. A Persian system prompt defining identity, honesty rules and safety bounds
   (`app/prompt.py`).
2. Non-thinking mode enabled through the Qwen3 chat template
   (`chat_template_kwargs.enable_thinking = false`).
3. A Persian RTL interface and a local-only FastAPI proxy.
4. A Persian evaluation set and reproducible evaluation tooling.
5. Product packaging, setup and run scripts for Windows 10.

## Required attribution

When distributing Amin AI or a model derived from it, keep:

- a copy of the Apache License 2.0 and the Qwen3 NOTICE/attribution;
- a clear statement that the base model is Qwen3-1.7B by Alibaba Qwen;
- this provenance file (or an equivalent record) with the exact model hash.

Amin AI must not be described as a model "created from scratch" or as an
independently trained foundation model.

## Stage 2 experiment (prepared, not trained)

| Field | Value |
|---|---|
| Base | Qwen3-1.7B (unchanged) |
| Adapter | none yet |
| Training code | `training/scripts/train_qlora.py` |
| Colab notebook | `training/notebooks/amin_qlora_colab.ipynb` |
| Persona data | 30 project-owned examples |
| Public data (local only) | Heydaritoday/Persian-Synthetic-Instruct, Apache-2.0, synthetic, filtered |
| Evaluation gate | frozen 37-item set, before/after, human review |
| Claim of improvement | none |

No adapter, merged model or GGUF derived from training exists at the time of
this record. When one is produced, add its hash, data manifest, training
configuration, hardware and before/after results here.

## Change log

| Date | Change | Effect on weights |
|---|---|---|
| 2026-12-02 | Stage 1: Qwen3-1.7B Q4_K_M selected; prompt + UI + eval added | None |
