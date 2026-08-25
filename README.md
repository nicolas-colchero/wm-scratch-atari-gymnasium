# Training a World Model on an Atari Game

A World Model + controller for Atari Pong, built from scratch in PyTorch: a Recurrent State-Space
Model (RSSM, DreamerV3-style) paired with an Actor/Critic trained purely on imagined rollouts
through the learned model -- the standard Dreamer recipe. Data comes from `ALE/Pong-v5` rollouts
collected via Gymnasium.

The world model (encoder, dynamics, decoder, reward/continue prediction) learns to predict what
happens next given the past and an action sequence. The controller (Actor/Critic) then learns to
play by imagining trajectories through that learned model -- it never sees the real environment
during training, only at data-collection and eval time.

## Previous approaches

Chronological record of what was tried, why, and whether it worked -- kept honest rather than
tidied up, including the runs that didn't help. Sourced from `CLAUDE-CONVERSATIONS/` and this
project's session history.

### 1. Naive approach: world model + controller on random-policy data, raw reward

RSSM (originally diagonal-Gaussian latents) + Actor/Critic, trained purely on randomly-collected
episodes, imagining rollouts against the frozen world model with the raw, unshaped Pong reward
(+1/-1/0).

**Result: failed outright.** Eval score was -20.9 +/- 0.3 over 10 episodes -- statistically
indistinguishable from a literal random policy (-20.4 in the same environment). The policy had
collapsed: 74% of its probability mass sat on a single action almost regardless of state, entropy
down to 0.16 nats out of a possible 1.79.

**Diagnosed cause:** Pong's reward is extremely sparse (0 on almost every step, +-1 only at the
rare point-scoring instant). Over a 15-step imagined horizon starting from *random-policy* states,
the large majority of rollouts see zero reward, so the actor-critic gradient signal was close to
pure noise -- combined with a weak entropy bonus (`entropy_scale=1e-3`), the policy collapsed onto
whatever action got reinforced early by chance rather than learning to track the ball.

### 2. On-policy exploration for the world model + a survival-bonus reward

Two changes made together: (a) `collect_onpolicy.py`/`dream_loop.sh` -- alternate collecting real
episodes with the *current* controller (epsilon-greedy) instead of pure random, fine-tune the world
model, fine-tune the controller, eval, repeat -- so training data reflects the states the
controller will actually face once it isn't just flailing randomly; (b) `survival_bonus`, a small
constant (+0.01) added to the reward-head's training target on every step, to densify the sparse
reward signal (a rally survived longer accumulates more shaped return than one conceded
immediately).

**Result: real, unambiguous improvement from the collapsed baseline**, though the run was
interrupted before finishing. Mean eval return climbed round over round: -21.00 -> -19.70 -> -17.10
-> -13.90 across the first 4 of 5 planned on-policy rounds (session ended mid-round-5). Still
losing badly by round 4, but the collapse was clearly broken.

### 3. More complex heuristic reward: RAM-derived ball tracking

Added `ball_track_scale` on top of `survival_bonus` -- a dense proxy reward,
`-scale * |player_y - ball_y|` (masked to zero when the ball isn't in play), pulled from ALE's RAM
during data collection rather than the latent (the RSSM's latent isn't decoded into interpretable
coordinates, so exact positions come from `wm_atari/ram_pong.py` instead).

**Result: not performing too good either** (this project's own assessment going into the next
phase) -- the added ball-tracking term didn't produce a clear further improvement over
survival-bonus alone.

### 4. Longer training runs on the same (ball-tracking) approach

Wiped stale data/checkpoints and tried simply giving the same approach much more training time:

- **11-hour run from scratch**: eval climbed from -13.2 (bootstrap) to -1.05 (best), with the
  final 3 evals of the run being its 3 best -- looked like genuine, still-improving progress.
- **+6h extension, same config**: regressed to -4.70. The -1.05 result turned out to be a lucky
  high point in a noisy band, not a real trend.
- **Diagnosis + fix**: hypothesized the exploration-epsilon floor (decayed to 0.05 by ~round 6,
  meaning on-policy data collection was almost entirely on-policy with little real exploration)
  was letting the controller settle into a self-reinforcing loop. Fix: raised the floor to 0.20,
  pruned the ~1050 episodes that had been collected at the old 0.05 floor out of `data/pong/`, and
  bumped per-round eval from 10 to 20 episodes (10 was too noisy to trust round-to-round
  comparisons).
- **+6h extension with the fix** (survived one mid-run interruption of unexplained cause -- not
  OOM, not a reboot/suspend -- resumed cleanly from checkpoint, no progress lost): final result
  -2.80, with one round briefly touching +0.35 (this project's first-ever positive/winning eval)
  that did not hold in the following round.

**Conclusion across all ~37 on-policy rounds in this phase**: the model oscillates in roughly a -1
to -6 return band with no sustained, confirmed improvement. The epsilon fix didn't clearly resolve
the plateau either -- the final result sat between the two prior outcomes, well within eval noise.

### 5. Diagnosis before choosing a new architecture

While reading "Learning to Play Atari in a World of Tokens" (arXiv 2406.01361, the DART paper,
transformer + VQ-VAE world model), which argues RNN/RSSM world models struggle with long-range
dependencies, three options were on the table: (1) just train more (already empirically
contradicted by phase 4), (2) DreamerV3-style fixes to the existing RSSM, (3) a full
transformer/token-based rewrite per the paper.

Before picking, ran a concrete diagnostic (`wm_atari/visualize.py`, reading the actual rendered
frames rather than eyeballing the gif): the posterior (teacher-forced) branch reconstructed
perfectly, but open-loop imagination visibly **decohered after ~80 steps** -- the rendered score
digits drifted into wrong, non-converging values (e.g. true "2-0" vs. imagined "19-0") while
paddle/ball shapes stayed structurally sane. Direct, first-party evidence of the failure mode the
paper describes -- though the controller's own imagination horizon is only 15 steps, well inside
that 80-step point, so this wasn't proof it was *the* cause of the return plateau, just a
confirmed, real defect.

**Decision: option 2**, DreamerV3-style fixes to the existing RSSM, not a transformer rewrite --
scoped to categorical latents, KL balancing with free bits, a symlog+twohot reward head (bucket
range corrected to Pong's actual small reward scale rather than DreamerV3's generic default, which
would have been too coarse to resolve the shaping terms), a symlog-MSE critic, and a
return-normalized actor loss. See the "Architecture" section above for what actually landed.

### 6. DreamerV3-style rewrite: first real improvement

Implemented and verified (numerical sanity checks, a VRAM/param recheck, and a full pipeline smoke
test including the exact `visualize.py` diagnostic that caught the phase-5 bug), then run from
scratch for 6 hours (bootstrap: 500 random episodes, 150 world-model epochs, 150 controller
epochs; then 5 on-policy rounds) with the same reward-shaping values and epsilon-floor fix carried
forward from phase 4 (`survival_bonus=0.005`, `ball_track_scale=0.0003`, `EPSILON_FLOOR=0.20`).

**Result: best in the project's history, by a clear margin.**

| checkpoint | mean return (20 eps) |
|---|---|
| bootstrap | -1.95 |
| round 1 | +4.35 |
| round 2 | +0.90 |
| round 3 | -1.10 |
| round 4 | +1.25 |
| round 5 | +2.50 |
| **final** | **+2.55 +/- 1.88** |

4 of 5 post-bootstrap rounds scored positive (net-winning), and the final eval's stddev (1.88) is
notably tighter than earlier rounds (2.6-3.1) or anything phase 4 ever produced -- reads as more
reliable play, not a lucky high-variance spike (every previous run's single best-ever number
topped out at -1.05, or a one-off +0.35 that immediately reverted). Bootstrap training itself took
noticeably longer than the old architecture (~3h25m of the 6h budget vs. ~2.3h before -- categorical
latents + twohot/KL-balancing add real compute), leaving fewer on-policy rounds than phase 4's runs
got, which makes the result more notable, not less. Next step: more training time to see whether
this keeps climbing or settles into a new (much higher) plateau -- not yet known which.

## Setup

```bash
scripts/setup_env.sh
```

Creates a `uv`-managed Python 3.10 venv (system Python is too new for this stack) at `.venv/`,
installs `requirements.txt` (`torch==2.3.0+cu121`, `gymnasium[atari,accept-rom-license]`,
`ale-py`, ...), and verifies CUDA + the Pong ROM both work.

## Collect data

```bash
scripts/collect_pong.sh 200   # 200 random-policy episodes -> data/pong/*.npz
```

Frames are 64x64x3 RGB (`gymnasium.wrappers.AtariPreprocessing`, frame_skip=4, sticky actions
disabled for deterministic dynamics -- see `wm_atari/env.py`). Episodes are stored uint8 on disk;
normalized to `[-0.5, 0.5]` only at batch-load time. Each episode also stores RAM-derived
`ball_x`/`ball_y`/`player_y` (`wm_atari/ram_pong.py`), used only if `ball_track_scale` reward
shaping is enabled (see below).

Once a controller exists, `wm_atari.collect_onpolicy` collects more episodes acting with the
*current* controller (epsilon-greedy over its own policy, `--epsilon`) instead of uniform random,
so the world model and controller see states their own improving behavior actually visits:

```bash
.venv/bin/python -m wm_atari.collect_onpolicy --checkpoint checkpoints/pong_v1_controller_latest.pt \
    --episodes 50 --epsilon 0.2
```

## Train the world model

```bash
scripts/train_pong.sh                      # defaults from wm_atari/config.py
scripts/train_pong.sh --epochs 200 --batch-size 64   # override any Config field
scripts/train_pong.sh --survival-bonus 0.005 --ball-track-scale 0.0003   # reward shaping (opt-in)
```

Logs to `runs/<run-name>/` (tensorboard: `tensorboard --logdir runs`), checkpoints every epoch to
`checkpoints/<run-name>_epoch####.pt` and `checkpoints/<run-name>_latest.pt`.

Loss = image reconstruction (MSE) + reward (symlog + twohot discrete regression, cross-entropy --
see `wm_atari/models/heads.py`'s `RewardHead`) + continue/done (BCE) + a DreamerV3-style KL-
balancing term (`wm_atari/utils.py`'s `categorical_kl_balanced`: separately-weighted, free-bits-
floored `dyn_loss`/`rep_loss`, replacing a plain free-nats KL). `survival_bonus`/`ball_track_scale`
(both default 0.0, opt-in via CLI flags) shape the reward-head's *training target* only -- densify
Pong's sparse +-1/0 reward signal without touching the raw stored `.npz` reward.

## Train the controller

```bash
scripts/train_controller.sh --wm-checkpoint checkpoints/pong_v1_latest.pt
scripts/train_controller.sh --epochs 50 --horizon 20   # override any ControllerConfig field
```

Loads a frozen world-model checkpoint, then trains an Actor (categorical policy) and Critic
(symlog-space value function) purely against imagined rollouts (`wm_atari/imagination.py`), using
lambda-returns and a return-normalized advantage (`wm_atari/models/actor_critic.py`'s
`ReturnNormalizer`: EMA 5th/95th-percentile scaling, DreamerV3-style, so the actor loss stays
well-conditioned regardless of the current return scale). Checkpoints every epoch the same way as
world-model training.

## On-policy dream loop

The full Dreamer-style outer loop -- collect on-policy -> fine-tune world model -> fine-tune
controller -> eval, repeated -- so both models see states the *current* (improving) policy
actually visits, not just the original random-policy data distribution:

```bash
BUDGET_HOURS=6 SURVIVAL_BONUS=0.005 BALL_TRACK_SCALE=0.0003 scripts/long_run.sh
```

`scripts/long_run.sh` is the main entry point: if no checkpoints exist yet it bootstraps from
scratch (random-policy data collection, then world-model + controller training), then runs
on-policy rounds until a wall-clock time budget (`BUDGET_HOURS`) is spent, rather than a fixed
round count -- self-paces to actually land in the requested time window regardless of per-round
throughput. Exploration epsilon decays each round toward a floor (`EPSILON_FLOOR`, default 0.20 --
kept well above 0, not decayed to near-zero, since collapsing exploration too early was diagnosed
as a contributor to a training plateau in an earlier run). See the script's env-var defaults for
every other knob (episodes/epochs per round, eval episode count, etc.). `scripts/dream_loop.sh` is
an older, simpler variant: a fixed `ROUNDS` count instead of a time budget, and requires checkpoints
to already exist (no bootstrap) -- kept for reference, `long_run.sh` is the one to use.

## Evaluate / visualize

Two different checks, for two different things:

```bash
.venv/bin/python -m wm_atari.eval_controller --checkpoint checkpoints/pong_v1_controller_latest.pt \
    --episodes 10 --gif-episodes "0,5" --gif-prefix eval_ep
```

Runs the controller live in the *real* environment (real frame -> RSSM posterior step -> actor
picks action -> env.step) and reports return statistics -- "how good is the policy, actually."

```bash
.venv/bin/python -m wm_atari.visualize --checkpoint checkpoints/pong_v1_latest.pt \
    --context-steps 20 --imagine-steps 150 --out rollout.gif
```

Produces a GIF with three tracks side by side per frame: ground truth | posterior reconstruction
(model sees every real frame) | context-then-imagined (model sees only the first `context-steps`
real frames, then predicts blind from the prior for `imagine-steps`, using the real action
sequence). The third track staying visually/logically coherent vs. decohering is the actual test of
whether the world model's *dynamics* are trustworthy for imagination -- training loss curves alone
don't tell you that. (A long `--imagine-steps` run on this exact script is what originally caught
the RSSM decohering on long horizons and motivated the DreamerV3-style rewrite below.)

## Architecture

See `wm_atari/models/`:
- `encoder.py` -- `ConvEncoder`, 64x64x3 frame -> 1024-dim embedding (4-layer strided CNN)
- `rssm.py` -- `RSSM`, the recurrent core: `h_t = GRU([z_{t-1}, a_{t-1}], h_{t-1})`, prior
  `p(z_t|h_t)` for imagination, posterior `q(z_t|h_t, embed_t)` for training. Latents are
  categorical (32 groups x 32 classes, straight-through sampled with 1% unimix -- Dreamer-v2/v3
  style), trained with KL balancing + free bits (`utils.py`'s `categorical_kl_balanced`) instead
  of a single free-nats floor -- replaced the original diagonal-Gaussian (Dreamer-v1 style)
  latents after a diagnostic showed open-loop imagination decohering on long horizons.
- `decoder.py` -- `ConvDecoder`, `[h_t,z_t]` -> reconstructed frame (mirrors the encoder)
- `heads.py` -- `RewardHead` (symlog + twohot discrete regression over `reward_buckets` bins,
  DreamerV3-style -- see `utils.py`'s `symlog`/`symexp`/`twohot_encode`) / `ContinueHead` (plain
  MLP), both on `[h_t, z_t, a_t]`.
- `world_model.py` -- wires the above together and computes the training loss
- `actor_critic.py` -- `Actor` (categorical policy), `Critic` (predicts `symlog(value)`, not a raw
  scalar), `ReturnNormalizer` (running percentile-based advantage scaling)

`wm_atari/imagination.py` drives imagined rollouts (`imagine_ahead`) and computes lambda-returns
for controller training; `wm_atari/train_controller.py` is the training loop that ties it together.

See `wm_atari/config.py` for every hyperparameter (model sizes, batch/seq_len, loss weights) --
`Config` for the world model, `ControllerConfig` for the actor/critic.

## Repo layout

```
wm_atari/            training/eval code (see above)
.build-tools/         smoke_test_memory.py -- VRAM-vs-(batch_size,seq_len) probe, used once to
                      pick config.py defaults for this machine's GPU
scripts/               setup_env.sh, collect_pong.sh, train_pong.sh, train_controller.sh,
                      dream_loop.sh, long_run.sh (see "On-policy dream loop" above)
data/pong/            collected episodes (.npz, gitignored)
checkpoints/           model checkpoints (gitignored)
runs/                   tensorboard logs (gitignored)
```

See `NOTES.md` for this machine's hardware/environment specifics.
