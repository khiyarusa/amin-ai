# Third-party notices

Amin AI's own source code is licensed under the MIT License (see `LICENSE`).
The following third-party components are used or redistributed with Amin AI.

## Qwen3-1.7B (base model weights)

- Copyright: Alibaba Qwen
- License: Apache License 2.0
- Source: https://huggingface.co/Qwen/Qwen3-1.7B
- GGUF conversion: https://huggingface.co/unsloth/Qwen3-1.7B-GGUF
- The model weights are **not** committed to this repository. They are
  downloaded by the user from Hugging Face and verified by SHA-256.
- Required attribution: "Built on Qwen3-1.7B by Alibaba Qwen, licensed under
  Apache-2.0."

A copy of the Apache License 2.0 is included at `licenses/Apache-2.0.txt`.

## llama.cpp

- Copyright: The ggml authors and contributors
- License: MIT
- Source: https://github.com/ggml-org/llama.cpp
- License text: `licenses/llama.cpp-MIT.txt`
- Version used: b12929
- Binaries are downloaded from the official GitHub release and verified by
  SHA-256 in `runtime/manifest.json`; they are not committed.

## Vazirmatn font

- Copyright: 2015 The Vazirmatn Project Authors
- License: SIL Open Font License 1.1
- Source: https://github.com/rastikerdar/vazirmatn
- Files: `web/assets/Vazirmatn.woff2`, `web/assets/Vazirmatn-OFL.txt`

## Python dependencies

| Package | License |
|---|---|
| FastAPI | MIT |
| Starlette | BSD-3-Clause |
| Uvicorn | BSD-3-Clause |
| httpx | BSD-3-Clause |
| pydantic | MIT |
| pytest (development only) | MIT |

## Persian evaluation research data

The model-selection document cites aggregate scores from the independent
**Open Persian LLM Leaderboard v2** (21 tasks):

- Leaderboard: https://huggingface.co/spaces/opll-org/Open-Persian-LLM-Leaderboard
- Data: https://huggingface.co/spaces/opll-org/Open-Persian-LLM-Leaderboard/blob/main/leaderboard_data.jsonl
- Accessed: 2026-12-02

Only aggregate scores are cited. No leaderboard data is redistributed in this
repository.
