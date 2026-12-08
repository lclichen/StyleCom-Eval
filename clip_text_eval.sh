#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

# conda activate stylecom_eval
#
# 默认 --methods all：会扫描 method_comparison 下「每一个」子目录；新增方法后需重新跑本脚本，
# 才会在 clip_eval_results_standard/ 里多出对应的 *_clip_standard.json（旧 json 不会自动更新）。

# OpenCLIP：--weights 为 OpenCLIP 可读文件（如 open_clip_pytorch_model.bin），等价 create_model_and_transforms(..., pretrained=该路径)
python clip_text_for_standard_format.py \
  --manifest-dir TF-ICON_json \
  --clip-backend transformers \
  --weights modelscope_hub/thomas/clip-vit-base-patch32/pytorch_model.bin

