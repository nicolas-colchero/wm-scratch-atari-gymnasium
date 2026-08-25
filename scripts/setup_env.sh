#!/usr/bin/env bash
# Creates a Python 3.10 venv (system Python is too new for this stack) and installs deps.
set -euo pipefail
cd "$(dirname "$0")/.."

uv venv --python 3.10 .venv
uv pip install -p .venv/bin/python -r requirements.txt

.venv/bin/python -c "
import torch, gymnasium, ale_py
print('torch', torch.__version__, 'cuda available:', torch.cuda.is_available())
gymnasium.register_envs(ale_py)
env = gymnasium.make('ALE/Pong-v5')
obs, info = env.reset(seed=0)
print('env obs shape:', obs.shape, 'action space:', env.action_space)
env.close()
print('setup OK')
"
