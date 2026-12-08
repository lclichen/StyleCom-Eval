#!/usr/bin/env bash
# Run all five StyleCom evaluation metrics (DINO-fg, CLIP-T, SSIM-bg / LPIPS-bg, and CSD).
#
# Usage:
#   bash eval_all.sh              # run all four metric jobs in parallel
#   SERIAL=1 bash eval_all.sh     # run one after another (recommended for single-GPU setups)
#
# Optional environment variables:
#   NUM_GPUS=1                    # GPUs for csd_eval.sh (default: 8)
#   CKPT=...                      # CSD checkpoint path
#   DINO_MODEL=...                # DINOv2 model path or HF hub ID (default: checkpoints/dinov2-base)
#   BG_EVAL_EXTRA="..."           # extra flags passed to bg_quality_eval.py (e.g. "--border 0 --net alex")

set -uo pipefail
cd "$(dirname "$0")"
ROOT=$(pwd)

BG_EVAL_EXTRA=${BG_EVAL_EXTRA:-}
DINO_MODEL=${DINO_MODEL:-checkpoints/dinov2-base}

job_dino() {
  echo "[DINO-fg] start"
  cd "$ROOT"
  python dino_patch_selfsim_for_standard_format.py \
    --gen-mask-filename mask_bg_fg_fix.png \
    --dino-model "${DINO_MODEL}"
  echo "[DINO-fg] done"
}

job_clip() {
  echo "[CLIP-T] start"
  cd "$ROOT"
  bash clip_text_eval.sh
  echo "[CLIP-T] done"
}

job_bg() {
  echo "[SSIM-bg / LPIPS-bg] start"
  cd "$ROOT"
  # shellcheck disable=SC2086
  bash bg_quality_eval.sh ${BG_EVAL_EXTRA}
  echo "[SSIM-bg / LPIPS-bg] done"
}

job_csd() {
  echo "[CSD] start"
  cd "$ROOT"
  bash csd_eval.sh
  echo "[CSD] done"
}

run_serial() {
  local ec=0
  job_dino || ec=1
  job_clip || ec=1
  job_bg || ec=1
  job_csd || ec=1
  return "$ec"
}

run_parallel() {
  local pids=()
  job_dino & pids+=($!)
  job_clip & pids+=($!)
  job_bg & pids+=($!)
  job_csd & pids+=($!)
  local ec=0
  for pid in "${pids[@]}"; do
    if ! wait "$pid"; then
      ec=1
    fi
  done
  return "$ec"
}

if [[ "${SERIAL:-0}" == 1 ]]; then
  echo "Running evaluation jobs serially (SERIAL=1)..."
  run_serial
else
  echo "Running all four evaluation jobs in parallel (set SERIAL=1 to run sequentially)..."
  run_parallel
fi

ec=$?
if [[ $ec -ne 0 ]]; then
  echo "eval_all.sh: one or more jobs failed (exit $ec)" >&2
fi
exit "$ec"
