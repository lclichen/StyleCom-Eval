#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

MODEL="thomas/clip-vit-base-patch32"
OUT="modelscope_hub/thomas/clip-vit-base-patch32"

mkdir -p "$OUT"

modelscope download \
  --model "$MODEL" \
  --include \
    config.json \
    pytorch_model.bin \
    preprocessor_config.json \
    merges.txt \
    vocab.json \
    tokenizer.json \
    tokenizer_config.json \
    special_tokens_map.json \
  --local_dir "$OUT"

echo "Done. Files:"
ls -lah "$OUT"
