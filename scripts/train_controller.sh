#!/usr/bin/env bash
# Extra CLI overrides can follow, e.g. scripts/train_controller.sh --epochs 50 --horizon 20
set -euo pipefail
cd "$(dirname "$0")/.."
.venv/bin/python -m wm_atari.train_controller --wm-checkpoint checkpoints/pong_v1_latest.pt --run-name pong_v1 "$@"
