"""Builds the wrapped ALE/Pong-v5 environment used for both data collection and rollout eval."""

import ale_py
import gymnasium
from gymnasium.wrappers import AtariPreprocessing

GAME_ID = "ALE/Pong-v5"
FRAME_SKIP = 4
SCREEN_SIZE = 64
NUM_ACTIONS = 6  # Pong's discrete action space


def make_env(render_mode=None):
    gymnasium.register_envs(ale_py)
    # frameskip=1 + repeat_action_probability=0 on the base env: AtariPreprocessing does its own
    # frame skipping (with max-pooling over the last two frames), and disabling sticky actions
    # keeps the dynamics deterministic given (state, action) for this first world-model version.
    env = gymnasium.make(
        GAME_ID,
        frameskip=1,
        repeat_action_probability=0.0,
        render_mode=render_mode,
    )
    env = AtariPreprocessing(
        env,
        frame_skip=FRAME_SKIP,
        screen_size=SCREEN_SIZE,
        grayscale_obs=False,
        scale_obs=False,
        terminal_on_life_loss=False,
    )
    return env
