"""Central config: model sizes, training hyperparameters, paths. Plain dataclass, no Hydra —
override individual fields via CLI flags in train.py rather than a config-file matrix."""

from dataclasses import dataclass


@dataclass
class Config:
    # data / env
    data_dir: str = "data/pong"
    num_actions: int = 6
    image_size: int = 64

    # model sizes
    embed_dim: int = 1024  # ConvEncoder output dim
    deter_dim: int = 256  # GRU hidden state h_t
    stoch_groups: int = 32  # number of categorical latent groups in z_t
    stoch_classes: int = 32  # classes per group (flat z_t dim = stoch_groups*stoch_classes)
    unimix: float = 0.01  # fraction of uniform mass mixed into every categorical group's probs --
    # keeps no class's probability from ever hitting exactly zero (prevents dead/collapsed classes)
    hidden_dim: int = 256  # width of prior/posterior/reward/continue MLPs
    conv_depth: int = 32  # base channel count for encoder/decoder convs

    # training
    # .build-tools/smoke_test_memory.py measured peak VRAM on this model (4.9M params -- grew from
    # 2.8M when z_t switched from a 32-dim Gaussian to 32x32=1024-dim categorical latents, but VRAM
    # barely moved since the conv encoder/decoder dominate compute, not the state-conditioned MLPs)
    # across (batch_size, seq_len) combos on the RTX 4060 Laptop's 8GB card: batch=32/seq_len=50
    # peaks at ~1.2GB, leaving a comfortable margin -- room to go bigger later if training is too
    # slow, this just isn't the constraint yet.
    batch_size: int = 32
    seq_len: int = 50
    steps_per_epoch: int = 200
    epochs: int = 50
    lr: float = 3e-4
    grad_clip_norm: float = 100.0
    free_bits: float = 1.0  # nats floor on dyn_loss/rep_loss individually, applied before scaling
    dyn_scale: float = 0.5  # weight on KL(sg(post)||prior) -- trains the prior/dynamics
    rep_scale: float = 0.1  # weight on KL(post||sg(prior)) -- regularizes the posterior, weaker
    reward_scale: float = 1.0
    continue_scale: float = 1.0
    survival_bonus: float = 0.0  # added to the reward-head target, not stored/env reward -- see
    # world_model.py's loss() for why (densifies Pong's sparse +-1/0 reward)
    ball_track_scale: float = 0.0  # weight on -|player_y - ball_y| added to the reward-head
    # target, from RAM-derived ball_x/ball_y/player_y (wm_atari/ram_pong.py) -- zero only when
    # the ball isn't in play (see replay_buffer.py); see world_model.py's loss() for the formula
    reward_buckets: int = 255  # discrete regression buckets for the reward head (symlog space)
    reward_bucket_min: float = -1.5  # symlog(1.5)=~0.92, comfortably covers +-1 point events --
    reward_bucket_max: float = 1.5  # deliberately narrower than DreamerV3's generic +-20 default,
    # since that range gives ~0.16 raw-unit spacing near zero -- coarser than our reward shaping
    # terms (survival_bonus, ball_track_scale), which would collapse into the same bucket as a
    # true zero reward. This range gives ~0.012 raw-unit spacing near zero instead.

    # misc
    device: str = "cuda"
    seed: int = 0
    ckpt_dir: str = "checkpoints"
    log_dir: str = "runs"

    @property
    def stoch_flat_dim(self):
        """Flattened categorical latent dim -- not a dataclass field (so it's invisible to
        dataclasses.fields()/asdict(), meaning no risk of it desyncing from stoch_groups*
        stoch_classes in a saved checkpoint's cfg dict)."""
        return self.stoch_groups * self.stoch_classes


@dataclass
class ControllerConfig:
    """Config for train_controller.py, which trains an Actor/Critic against a frozen world
    model loaded from a checkpoint -- kept separate from Config so its CLI only exposes
    controller-relevant flags; world-model architecture fields come from the loaded checkpoint's
    saved cfg, not duplicated here."""

    context_steps: int = 20  # real frames observed before handing off to imagination
    horizon: int = 15  # imagined steps per rollout
    gamma: float = 0.99
    lam: float = 0.95  # TD(lambda) mixing factor for return targets
    hidden_dim: int = 256
    lr: float = 8e-5
    entropy_scale: float = 1e-3
    batch_size: int = 32
    steps_per_epoch: int = 200
    epochs: int = 100
    return_norm_decay: float = 0.99  # EMA decay for the running return-scale percentile tracker
    return_norm_limit: float = 1.0  # floor on the percentile range (DreamerV3's max(1, range))
    return_norm_low_pct: float = 0.05
    return_norm_high_pct: float = 0.95

    # misc
    device: str = "cuda"
    seed: int = 0
    ckpt_dir: str = "checkpoints"
    log_dir: str = "runs"
