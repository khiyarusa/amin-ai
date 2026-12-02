#!/usr/bin/env bash
# Convert the merged Amin model to GGUF and quantize to Q4_K_M.
# Run inside Colab/Linux after merge_adapter.py.
#
# Usage:
#   bash training/scripts/export_gguf.sh training/output/merged training/output/amin-q4_k_m.gguf
set -euo pipefail

MERGED="${1:-training/output/merged}"
OUT="${2:-training/output/amin-q4_k_m.gguf}"
LLAMA_TAG="b12929"
LLAMA_DIR="${LLAMA_DIR:-/content/llama.cpp}"
BIN_DIR="${BIN_DIR:-/content/llama-bin}"
F16="${OUT%.gguf}.f16.gguf"

if [ ! -f "$MERGED/config.json" ]; then
  echo "Merged model not found at $MERGED" >&2
  exit 1
fi

if [ ! -d "$LLAMA_DIR/.git" ]; then
  echo "Cloning llama.cpp $LLAMA_TAG…"
  git clone --depth 1 --branch "$LLAMA_TAG" https://github.com/ggml-org/llama.cpp.git "$LLAMA_DIR"
fi

python -m pip install -q gguf sentencepiece protobuf

echo "Converting HF model to f16 GGUF…"
python "$LLAMA_DIR/convert_hf_to_gguf.py" "$MERGED" --outtype f16 --outfile "$F16"

if [ ! -x "$BIN_DIR/llama-quantize" ]; then
  echo "Downloading prebuilt llama.cpp $LLAMA_TAG for quantization…"
  mkdir -p "$BIN_DIR"
  ARCHIVE="/tmp/llama-$LLAMA_TAG-ubuntu.tar.gz"
  curl -sSL --retry 3 -o "$ARCHIVE" \
    "https://github.com/ggml-org/llama.cpp/releases/download/$LLAMA_TAG/llama-$LLAMA_TAG-bin-ubuntu-x64.tar.gz"
  echo "683bf10b1e76e6277fe3d3c37c49088d89b742b53696f598cbfa47e25af4d7a4  $ARCHIVE" | sha256sum -c -
  tar -xzf "$ARCHIVE" -C "$BIN_DIR" --strip-components=1
fi

echo "Quantizing to Q4_K_M…"
"$BIN_DIR/llama-quantize" "$F16" "$OUT" Q4_K_M

echo ""
echo "Done: $OUT ($(du -h "$OUT" | cut -f1))"
sha256sum "$OUT"
echo "Copy this GGUF to models/ on the Windows PC and keep the hash in a manifest."
