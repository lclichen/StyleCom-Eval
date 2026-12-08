#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

modelscope download \
  --model tomg-group-umd/CSD-ViT-L \
  --local_dir checkpoints/CSD-ViT-L
