#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${ROOT_DIR}"

# W&B defaults (can be overridden by environment variables)
export WANDB_ENTITY="${WANDB_ENTITY:-ircv-e2e}"
export WANDB_PROJECT="${WANDB_PROJECT:-bevformer-dyt}"
export WANDB_DIR="${WANDB_DIR:-${ROOT_DIR}/wandb_logs}"

CFG_BASELINE="projects/configs/bevformer_fp16/bevformer_tiny_fp16.py"
CFG_E1="projects/configs/bevformer_fp16/bevformer_tiny_fp16_dyt_e1.py"
CFG_E2="projects/configs/bevformer_fp16/bevformer_tiny_fp16_dyt_e2.py"
CFG_PERILN_E1="projects/configs/bevformer_fp16/bevformer_tiny_fp16_periln_e1.py"

usage() {
  cat <<EOF
Usage:
  # Train
  bash tools/analysis_tools/run_dyt_ablation.sh train <baseline|e1|e2|periln_e1> <gpus> [extra train args...]

  # Evaluate mAP (nuScenes bbox metric)
  bash tools/analysis_tools/run_dyt_ablation.sh eval <baseline|e1|e2|periln_e1> <checkpoint> <gpus> [extra test args...]

  # Measure FPS
  bash tools/analysis_tools/run_dyt_ablation.sh fps <baseline|e1|e2|periln_e1> <checkpoint> [samples] [log_interval]

Examples:
  bash tools/analysis_tools/run_dyt_ablation.sh train e2 8 --work-dir work_dirs/bev_tiny_dyt_e2
  bash tools/analysis_tools/run_dyt_ablation.sh train periln_e1 8 --work-dir work_dirs/bev_tiny_periln_e1
  bash tools/analysis_tools/run_dyt_ablation.sh eval e2 work_dirs/bev_tiny_dyt_e2/latest.pth 8
  bash tools/analysis_tools/run_dyt_ablation.sh fps e2 work_dirs/bev_tiny_dyt_e2/latest.pth 2000 50

Notes:
  - E1/E2/periln_e1 configs include WandbLoggerHook.
  - Default W&B target: entity=${WANDB_ENTITY}, project=${WANDB_PROJECT}.
  - Run 'wandb login' once before training.
EOF
}

variant_to_cfg() {
  local variant="$1"
  case "${variant}" in
    baseline) echo "${CFG_BASELINE}" ;;
    e1) echo "${CFG_E1}" ;;
    e2) echo "${CFG_E2}" ;;
    periln_e1) echo "${CFG_PERILN_E1}" ;;
    *)
      echo "Unknown variant: ${variant}" >&2
      usage
      exit 1
      ;;
  esac
}

if [[ $# -lt 1 ]]; then
  usage
  exit 1
fi

MODE="$1"
shift

case "${MODE}" in
  train)
    if [[ $# -lt 2 ]]; then
      usage
      exit 1
    fi
    VARIANT="$1"
    GPUS="$2"
    shift 2
    CFG="$(variant_to_cfg "${VARIANT}")"
    echo "[DyT Ablation][Train] variant=${VARIANT} cfg=${CFG} gpus=${GPUS}"
    echo "[DyT Ablation][Train] W&B entity=${WANDB_ENTITY} project=${WANDB_PROJECT}"
    bash tools/fp16/dist_train.sh "${CFG}" "${GPUS}" "$@"
    ;;

  eval)
    if [[ $# -lt 3 ]]; then
      usage
      exit 1
    fi
    VARIANT="$1"
    CKPT="$2"
    GPUS="$3"
    shift 3
    CFG="$(variant_to_cfg "${VARIANT}")"
    echo "[DyT Ablation][Eval] variant=${VARIANT} cfg=${CFG} ckpt=${CKPT} gpus=${GPUS}"
    bash tools/dist_test.sh "${CFG}" "${CKPT}" "${GPUS}" "$@"
    ;;

  fps)
    if [[ $# -lt 2 ]]; then
      usage
      exit 1
    fi
    VARIANT="$1"
    CKPT="$2"
    SAMPLES="${3:-2000}"
    LOG_INTERVAL="${4:-50}"
    CFG="$(variant_to_cfg "${VARIANT}")"
    echo "[DyT Ablation][FPS] variant=${VARIANT} cfg=${CFG} ckpt=${CKPT} samples=${SAMPLES}"
    PYTHONPATH="$(pwd):${PYTHONPATH:-}" \
      python tools/analysis_tools/benchmark.py \
      "${CFG}" \
      --checkpoint "${CKPT}" \
      --samples "${SAMPLES}" \
      --log-interval "${LOG_INTERVAL}"
    ;;

  *)
    usage
    exit 1
    ;;
esac
