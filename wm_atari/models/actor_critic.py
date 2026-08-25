"""Controller networks: a categorical policy (Actor) and a state-value function (Critic), both
reading the RSSM state [h_t, z_t]. Trained against a frozen world model via imagined rollouts --
see wm_atari/imagination.py."""

import torch
import torch.nn as nn
from torch.distributions import Categorical

from wm_atari.models.heads import _mlp
from wm_atari.utils import symexp


class Actor(nn.Module):
    def __init__(self, state_dim, num_actions, hidden_dim):
        super().__init__()
        self.net = _mlp(state_dim, hidden_dim, num_actions)

    def dist(self, state):
        return Categorical(logits=self.net(state))


class Critic(nn.Module):
    """Predicts symlog(value), not raw value -- train against symlog(lambda_return targets) with
    plain MSE (a simpler stand-in for DreamerV3's full twohot critic; still gets the main benefit
    of not having the loss dominated by whatever the largest-magnitude return in a batch is)."""

    def __init__(self, state_dim, hidden_dim):
        super().__init__()
        self.net = _mlp(state_dim, hidden_dim, 1)

    def forward(self, state):
        """symlog-space prediction: [...]. Train against symlog(returns) directly."""
        return self.net(state).squeeze(-1)

    def value(self, state):
        """Raw-scale scalar value: [...]. Use this for lambda-return bootstrapping."""
        return symexp(self.forward(state))


class ReturnNormalizer(nn.Module):
    """Tracks a running (EMA) estimate of the 5th/95th percentile range of lambda-returns, used to
    scale the actor's advantage so its loss stays well-conditioned regardless of the return scale
    (DreamerV3's "percentile scaling", floored at return_norm_limit so a near-constant-reward phase
    doesn't blow the normalization up by dividing by a tiny range). Buffers only (no learnable
    nn.Parameters), so its state round-trips through state_dict() the same way actor/critic do."""

    def __init__(self, decay=0.99, limit=1.0, low_pct=0.05, high_pct=0.95):
        super().__init__()
        self.decay, self.limit, self.low_pct, self.high_pct = decay, limit, low_pct, high_pct
        self.register_buffer("low", torch.zeros(()))
        self.register_buffer("high", torch.zeros(()))
        self.register_buffer("initialized", torch.zeros((), dtype=torch.bool))

    @torch.no_grad()
    def update(self, returns):
        """returns: any-shape raw-scale lambda-returns for this batch. Updates the EMA in place and
        returns the current scalar scale = max(limit, high-low) to divide the advantage by."""
        flat = returns.detach().flatten()
        lo, hi = torch.quantile(flat, self.low_pct), torch.quantile(flat, self.high_pct)
        if not self.initialized:
            self.low.copy_(lo)
            self.high.copy_(hi)
            self.initialized.fill_(True)
        else:
            self.low.mul_(self.decay).add_(lo, alpha=1 - self.decay)
            self.high.mul_(self.decay).add_(hi, alpha=1 - self.decay)
        return torch.clamp(self.high - self.low, min=self.limit)
