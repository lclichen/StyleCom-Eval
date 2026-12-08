#!/usr/bin/env bash
# Default NUM_GPUS=8 (multi-GPU method sharding in csd_eval.py). Override: NUM_GPUS=1 ./csd_eval.sh
set -e
cd "$(dirname "$0")"
python csd_eval.py --ckpt "${CKPT:-checkpoints/CSD-ViT-L/tomg-group-umd/CSD-ViT-L}" --num-gpus "${NUM_GPUS:-8}" "$@"
