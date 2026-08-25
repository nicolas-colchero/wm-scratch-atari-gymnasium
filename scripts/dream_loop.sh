#!/usr/bin/env bash
# On-policy fine-tuning loop: alternates collecting real episodes with the CURRENT controller
# (epsilon-greedy for exploration), fine-tuning the world model a few more epochs on the enlarged
# dataset (survival_bonus enabled), and fine-tuning the controller a few more epochs against the
# updated world model -- each stage resumes from the previous round's checkpoint rather than
# retraining from scratch, since the policy isn't expected to change drastically round to round.
set -euo pipefail
cd "$(dirname "$0")/.."

ROUNDS="${ROUNDS:-5}"
EPISODES_PER_ROUND="${EPISODES_PER_ROUND:-50}"
WM_EPOCHS_PER_ROUND="${WM_EPOCHS_PER_ROUND:-10}"
CTRL_EPOCHS_PER_ROUND="${CTRL_EPOCHS_PER_ROUND:-20}"
SURVIVAL_BONUS="${SURVIVAL_BONUS:-0.01}"
BALL_TRACK_SCALE="${BALL_TRACK_SCALE:-0.0}"
RUN_NAME="${RUN_NAME:-pong_v1}"

wm_ckpt="checkpoints/${RUN_NAME}_latest.pt"
ctrl_ckpt="checkpoints/${RUN_NAME}_controller_latest.pt"
wm_epochs=$(.venv/bin/python -c "import torch; print(torch.load('$wm_ckpt', map_location='cpu')['epoch'] + 1)")
ctrl_epochs=$(.venv/bin/python -c "import torch; print(torch.load('$ctrl_ckpt', map_location='cpu')['epoch'] + 1)")

for round in $(seq 1 "$ROUNDS"); do
    epsilon=$(.venv/bin/python -c "print(max(0.4 - 0.07 * ($round - 1), 0.05))")
    wm_epochs=$((wm_epochs + WM_EPOCHS_PER_ROUND))
    ctrl_epochs=$((ctrl_epochs + CTRL_EPOCHS_PER_ROUND))

    echo "=== round $round/$ROUNDS: epsilon=$epsilon wm_epochs=$wm_epochs ctrl_epochs=$ctrl_epochs ==="

    .venv/bin/python -m wm_atari.collect_onpolicy \
        --checkpoint "$ctrl_ckpt" --episodes "$EPISODES_PER_ROUND" --epsilon "$epsilon"

    .venv/bin/python -m wm_atari.train \
        --run-name "$RUN_NAME" --resume "$wm_ckpt" --epochs "$wm_epochs" \
        --survival-bonus "$SURVIVAL_BONUS" --ball-track-scale "$BALL_TRACK_SCALE"

    .venv/bin/python -m wm_atari.train_controller \
        --wm-checkpoint "$wm_ckpt" --run-name "$RUN_NAME" --resume "$ctrl_ckpt" --epochs "$ctrl_epochs"

    echo "--- round $round eval ---"
    .venv/bin/python -m wm_atari.eval_controller --checkpoint "$ctrl_ckpt" --episodes 10
done
