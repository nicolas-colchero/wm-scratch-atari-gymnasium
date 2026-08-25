#!/usr/bin/env bash
# Extra CLI overrides can follow, e.g. scripts/train_pong.sh --epochs 200 --batch-size 64
set -euo pipefail
cd "$(dirname "$0")/.."
.venv/bin/python -m wm_atari.train --run-name pong "$@"
