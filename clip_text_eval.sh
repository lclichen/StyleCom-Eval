#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

# By default (--methods all), scans every subdirectory under method_comparison/
# and writes per-method *_clip_standard.json files to clip_eval_results_standard/.
python clip_text_for_standard_format.py \
  --manifest-dir TF-ICON_json \
  --clip-backend transformers \
  --weights modelscope_hub/thomas/clip-vit-base-patch32/pytorch_model.bin

