# Local setup notes (this machine)

Hardware: single **NVIDIA RTX 4060 Laptop GPU, 8GB VRAM**, driver 610.43.03.

## Environment

- Python 3.10 venv at `.venv/` (`uv venv --python 3.10`, via `scripts/setup_env.sh`). System
  Python is 3.14, too new for this stack.
- `torch==2.3.0+cu121` -- same known-working combo as the sibling `robotics-control-world-model`
  project on this machine (`torch.cuda.is_available() == True` confirmed).
- `gymnasium[atari,accept-rom-license]==0.29.1` + `ale-py==0.8.1`: the `accept-rom-license` extra
  pulls in `AutoROM`, which fetches the Pong ROM automatically on install -- no manual ROM import
  needed (unlike older ALE setups).
- `numpy<2`: pinned for compatibility with this gymnasium/ale-py version.

## Model size / VRAM

The world model is small: ~2.8M params (4-layer conv encoder/decoder + a 256-dim GRU + small
MLPs). `.build-tools/smoke_test_memory.py` measured peak VRAM on the real model across
`(batch_size, seq_len)`:

| batch_size | seq_len | peak VRAM |
|---|---|---|
| 8  | 50  | 0.30 GB |
| 16 | 50  | 0.58 GB |
| 32 | 50  | 1.12 GB |
| 16 | 100 | 1.12 GB |
| 32 | 100 | 2.22 GB |
| 64 | 50  | 2.22 GB |
| 32 | 150 | 3.31 GB |
| 48 | 100 | 3.31 GB |
| 64 | 100 | 4.40 GB |

`config.py` defaults to `batch_size=32, seq_len=50` (~1.1GB peak) -- lots of headroom on this
card (unlike the DINO-WM sibling project, which is VRAM-constrained at batch_size=4-8). Room to
go bigger (longer sequences matter more than batch size for RSSM training quality) if training
plateaus and VRAM isn't the bottleneck.

## Data

Random-policy Pong episodes average ~900-1000 steps (at frame_skip=4), collected at ~1.8
episodes/sec (no rendering). 200 episodes -> ~185k steps, ~19MB on disk (uint8, compressed
`.npz`) -- cheap enough to collect much more if needed.

## Known benign warning

Training/eval both print a one-time `UserWarning: Plan failed with a cudnnException:
CUDNN_BACKEND_EXECUTION_PLAN_DESCRIPTOR ... CUDNN_STATUS_NOT_SUPPORTED` on the first backward
pass. This is cuDNN trying an autotuned conv algorithm that doesn't fit the small 1x1/2x2 spatial
sizes in this model's decoder, then falling back to one that works -- training proceeds normally
after it. Not a real problem, just noisy.

## Env/action design choices

- `wm_atari/env.py` disables ALE sticky actions (`repeat_action_probability=0.0`) so dynamics are
  deterministic given (state, action) for this first version -- sticky actions add aleatoric
  uncertainty a stochastic latent *can* model, but it's one more thing to debug if predictions
  look off. Worth revisiting if this world model is later used to train a controller (the
  standard ALE evaluation protocol uses sticky actions).
- Reward/continue heads condition on `[h_t, z_t, a_t]` (action included), not just `[h_t, z_t]`
  -- see the docstring in `wm_atari/models/world_model.py` for why (avoids an off-by-one
  convention question about which timestep a reward "belongs to").
