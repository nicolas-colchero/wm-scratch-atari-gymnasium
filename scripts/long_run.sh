#!/usr/bin/env bash
# Long unattended training run for the current approach (on-policy dream-loop with survival_bonus
# + ball_track_scale reward shaping): bootstrap a world model + controller from scratch, then keep
# running on-policy rounds (collect with current controller -> fine-tune world model -> fine-tune
# controller -> eval) until a wall-clock time budget is spent, rather than a fixed round count --
# per-round throughput is only known approximately (~18 min/round measured on a smaller config
# during earlier development), so a time budget is what actually lands us in a requested N-hour
# window instead of a round count that could under- or overshoot it.
set -euo pipefail
cd "$(dirname "$0")/.."

RUN_NAME="${RUN_NAME:-pong_v1}"
DATA_DIR="${DATA_DIR:-data/pong}"
CKPT_DIR="${CKPT_DIR:-checkpoints}"
LOG_DIR="${LOG_DIR:-runs}"
GIF_PREFIX="${GIF_PREFIX:-eval_final_ep}"
SURVIVAL_BONUS="${SURVIVAL_BONUS:-0.01}"
BALL_TRACK_SCALE="${BALL_TRACK_SCALE:-0.0005}"
BUDGET_HOURS="${BUDGET_HOURS:-11}"
INIT_EPISODES="${INIT_EPISODES:-500}"
INIT_WM_EPOCHS="${INIT_WM_EPOCHS:-150}"
INIT_CTRL_EPOCHS="${INIT_CTRL_EPOCHS:-150}"
EPISODES_PER_ROUND="${EPISODES_PER_ROUND:-50}"
WM_EPOCHS_PER_ROUND="${WM_EPOCHS_PER_ROUND:-10}"
CTRL_EPOCHS_PER_ROUND="${CTRL_EPOCHS_PER_ROUND:-25}"
# Floor of the epsilon-greedy decay used for on-policy data collection -- previously 0.05, which
# meant nearly all on-policy data past round ~6 came from the controller's own (possibly stuck)
# policy. Raised default here since a plateaued run showed no sign of world-model exploitation
# (imagined reward stayed flat, not diverging above real returns), leaving insufficient real
# exploration as the leading hypothesis for the plateau.
EPSILON_FLOOR="${EPSILON_FLOOR:-0.20}"
EVAL_EPISODES="${EVAL_EPISODES:-20}"
# Set when extending a previous invocation's run rather than starting fresh: skips bootstrap
# (reusing the existing latest checkpoints) and offsets the epsilon-decay schedule so exploration
# picks up where it left off instead of spiking back to 0.4 on a controller that's already decent.
ROUND_OFFSET="${ROUND_OFFSET:-0}"

start_ts=$(date +%s)
deadline=$(( start_ts + BUDGET_HOURS * 3600 ))

wm_ckpt="${CKPT_DIR}/${RUN_NAME}_latest.pt"
ctrl_ckpt="${CKPT_DIR}/${RUN_NAME}_controller_latest.pt"

echo "=== $(date) budget=${BUDGET_HOURS}h data_dir=${DATA_DIR} ckpt_dir=${CKPT_DIR} log_dir=${LOG_DIR} survival_bonus=${SURVIVAL_BONUS} ball_track_scale=${BALL_TRACK_SCALE} round_offset=${ROUND_OFFSET} epsilon_floor=${EPSILON_FLOOR} eval_episodes=${EVAL_EPISODES} ==="

if [ -f "$wm_ckpt" ] && [ -f "$ctrl_ckpt" ]; then
    echo "=== $(date) found existing checkpoints, skipping bootstrap and resuming ==="
    wm_epochs=$(.venv/bin/python -c "import torch; print(torch.load('$wm_ckpt', map_location='cpu')['epoch'] + 1)")
    ctrl_epochs=$(.venv/bin/python -c "import torch; print(torch.load('$ctrl_ckpt', map_location='cpu')['epoch'] + 1)")
    echo "--- resume eval ---"
    .venv/bin/python -m wm_atari.eval_controller --checkpoint "$ctrl_ckpt" --episodes "$EVAL_EPISODES"
else
    echo "=== $(date) bootstrap: collecting ${INIT_EPISODES} random episodes ==="
    .venv/bin/python -m wm_atari.collect --episodes "$INIT_EPISODES" --out-dir "$DATA_DIR"

    echo "=== $(date) bootstrap: world model, ${INIT_WM_EPOCHS} epochs from scratch ==="
    .venv/bin/python -m wm_atari.train --run-name "$RUN_NAME" --epochs "$INIT_WM_EPOCHS" \
        --data-dir "$DATA_DIR" --ckpt-dir "$CKPT_DIR" --log-dir "$LOG_DIR" \
        --survival-bonus "$SURVIVAL_BONUS" --ball-track-scale "$BALL_TRACK_SCALE"

    echo "=== $(date) bootstrap: controller, ${INIT_CTRL_EPOCHS} epochs from scratch ==="
    .venv/bin/python -m wm_atari.train_controller --wm-checkpoint "$wm_ckpt" --run-name "$RUN_NAME" \
        --ckpt-dir "$CKPT_DIR" --log-dir "$LOG_DIR" --epochs "$INIT_CTRL_EPOCHS"

    echo "--- bootstrap eval ---"
    .venv/bin/python -m wm_atari.eval_controller --checkpoint "$ctrl_ckpt" --episodes "$EVAL_EPISODES"

    wm_epochs="$INIT_WM_EPOCHS"
    ctrl_epochs="$INIT_CTRL_EPOCHS"
fi

round=0
while [ "$(date +%s)" -lt "$deadline" ]; do
    round=$((round + 1))
    epsilon=$(.venv/bin/python -c "print(max(0.4 - 0.07 * ($round + $ROUND_OFFSET - 1), $EPSILON_FLOOR))")
    wm_epochs=$((wm_epochs + WM_EPOCHS_PER_ROUND))
    ctrl_epochs=$((ctrl_epochs + CTRL_EPOCHS_PER_ROUND))

    echo "=== $(date) round $round: epsilon=$epsilon wm_epochs=$wm_epochs ctrl_epochs=$ctrl_epochs ==="

    .venv/bin/python -m wm_atari.collect_onpolicy \
        --checkpoint "$ctrl_ckpt" --episodes "$EPISODES_PER_ROUND" --epsilon "$epsilon" --out-dir "$DATA_DIR"

    .venv/bin/python -m wm_atari.train \
        --run-name "$RUN_NAME" --resume "$wm_ckpt" --epochs "$wm_epochs" \
        --data-dir "$DATA_DIR" --ckpt-dir "$CKPT_DIR" --log-dir "$LOG_DIR" \
        --survival-bonus "$SURVIVAL_BONUS" --ball-track-scale "$BALL_TRACK_SCALE"

    .venv/bin/python -m wm_atari.train_controller \
        --wm-checkpoint "$wm_ckpt" --run-name "$RUN_NAME" --resume "$ctrl_ckpt" --epochs "$ctrl_epochs" \
        --ckpt-dir "$CKPT_DIR" --log-dir "$LOG_DIR"

    echo "--- round $round eval ---"
    .venv/bin/python -m wm_atari.eval_controller --checkpoint "$ctrl_ckpt" --episodes "$EVAL_EPISODES"
done

echo "=== $(date) LONG_RUN_DONE after $round on-policy rounds (wm_epochs=$wm_epochs ctrl_epochs=$ctrl_epochs) ==="
.venv/bin/python -m wm_atari.eval_controller --checkpoint "$ctrl_ckpt" --episodes 20 \
    --gif-episodes "0,10" --gif-prefix "$GIF_PREFIX"
