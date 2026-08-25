"""Small MLP heads reading the RSSM state [h_t, z_t]: reward (symlog+twohot discrete regression)
and continue (episode-not-done probability, i.e. 1 - P(done))."""

import torch
import torch.nn as nn
import torch.nn.functional as F

from wm_atari.utils import symexp


def _mlp(in_dim, hidden_dim, out_dim):
    return nn.Sequential(
        nn.Linear(in_dim, hidden_dim),
        nn.ReLU(),
        nn.Linear(hidden_dim, hidden_dim),
        nn.ReLU(),
        nn.Linear(hidden_dim, out_dim),
    )


class RewardHead(nn.Module):
    """Predicts a distribution over `num_buckets` fixed positions in symlog space (DreamerV3-style
    discrete regression) instead of a single scalar -- trained via cross-entropy against a twohot
    encoding of the symlog-transformed target (see world_model.py's loss()), which gives a much
    better-behaved gradient signal than plain MSE when the target's magnitude varies hugely between
    steps (rare +-1 point events vs. a near-zero shaping reward most other steps)."""

    def __init__(self, state_dim, hidden_dim, num_buckets, bucket_min, bucket_max):
        super().__init__()
        self.net = _mlp(state_dim, hidden_dim, num_buckets)
        self.register_buffer("buckets", torch.linspace(bucket_min, bucket_max, num_buckets))

    def forward(self, state):
        """Raw bucket logits: [...,num_buckets]. Use directly for the training cross-entropy
        loss; use .predict() for a raw-scale scalar reward."""
        return self.net(state)

    def predict(self, state):
        """Expected reward in RAW (non-symlog) space: [...]. This is what imagination.py and any
        other consumer of "the reward" should call -- not forward()."""
        probs = F.softmax(self.forward(state), dim=-1)
        return symexp((probs * self.buckets).sum(-1))


class ContinueHead(nn.Module):
    def __init__(self, state_dim, hidden_dim):
        super().__init__()
        self.net = _mlp(state_dim, hidden_dim, 1)

    def forward(self, state):
        """Returns continue logits (pre-sigmoid); pair with BCEWithLogitsLoss."""
        return self.net(state).squeeze(-1)
