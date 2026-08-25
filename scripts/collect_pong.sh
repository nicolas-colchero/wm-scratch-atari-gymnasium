#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
.venv/bin/python -m wm_atari.collect --episodes "${1:-200}" --out-dir data/pong
