"""RSSM core: deterministic recurrent state h_t plus a stochastic categorical latent z_t (a flat
concat of `stoch_groups` independent categorical-over-`stoch_classes` one-hot vectors, straight-
through sampled -- DreamerV2/V3 style, replacing this model's original continuous-Gaussian z_t).

    h_t = GRU([z_{t-1}, a_{t-1}], h_{t-1})
    prior      p(z_t | h_t)          -- used for open-loop imagination (no observation)
    posterior  q(z_t | h_t, embed_t) -- used during training (sees the real frame's embedding)

`state` elsewhere in this codebase means concat(h, z), the input decoder/heads condition on.
"""

import torch
import torch.distributions as D
import torch.nn as nn
import torch.nn.functional as F


class RSSM(nn.Module):
    def __init__(self, embed_dim, num_actions, deter_dim, stoch_groups, stoch_classes, hidden_dim, unimix=0.01):
        super().__init__()
        self.deter_dim = deter_dim
        self.stoch_groups = stoch_groups
        self.stoch_classes = stoch_classes
        self.stoch_dim = stoch_groups * stoch_classes  # flat dim, kept as attr name for min diff
        self.unimix = unimix
        self.gru = nn.GRUCell(self.stoch_dim + num_actions, deter_dim)
        self.prior_net = nn.Sequential(
            nn.Linear(deter_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, self.stoch_dim),  # flat groups*classes logits
        )
        self.posterior_net = nn.Sequential(
            nn.Linear(deter_dim + embed_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, self.stoch_dim),
        )

    def initial_state(self, batch_size, device):
        h = torch.zeros(batch_size, self.deter_dim, device=device)
        z = torch.zeros(batch_size, self.stoch_dim, device=device)
        return h, z

    def _logits_to_sample(self, logits_flat):
        """logits_flat: [...,groups*classes] -> (z straight-through sample, probs), both
        [...,groups*classes]. unimix folds a small fraction of uniform probability into every
        group so no class's probability ever hits exactly zero (avoids dead/collapsed classes)."""
        shape = logits_flat.shape[:-1]
        logits = logits_flat.view(*shape, self.stoch_groups, self.stoch_classes)
        probs = F.softmax(logits, dim=-1)
        if self.unimix > 0:
            uniform = torch.ones_like(probs) / self.stoch_classes
            probs = (1 - self.unimix) * probs + self.unimix * uniform
        sample = D.OneHotCategorical(probs=probs).sample()  # hard sample, no grad
        z = sample + probs - probs.detach()  # straight-through estimator
        return z.reshape(*shape, self.stoch_dim), probs.reshape(*shape, self.stoch_dim)

    def step_prior(self, h_prev, z_prev, action_prev):
        h = self.gru(torch.cat([z_prev, action_prev], dim=-1), h_prev)
        z, probs = self._logits_to_sample(self.prior_net(h))
        return h, z, probs

    def step_posterior(self, h_prev, z_prev, action_prev, embed):
        h, _, prior_probs = self.step_prior(h_prev, z_prev, action_prev)
        z, post_probs = self._logits_to_sample(self.posterior_net(torch.cat([h, embed], dim=-1)))
        return h, z, prior_probs, post_probs

    def observe(self, embeds, actions):
        """Teacher-forced pass over a real sequence, used for training.

        embeds: [B,L,embed_dim] encoder output per step. actions: [B,L,num_actions] one-hot,
        actions[:,t] is the action taken AT step t (so it feeds into computing h_{t+1}; step 0
        has no previous action and uses a zero vector).

        Returns stacked [B,L,...] tensors: h, z, prior_probs, post_probs.
        """
        B, L, _ = embeds.shape
        h, z = self.initial_state(B, embeds.device)
        zero_action = torch.zeros(B, actions.shape[-1], device=embeds.device)
        keys = ["h", "z", "prior_probs", "post_probs"]
        outs = {k: [] for k in keys}
        for t in range(L):
            action_prev = zero_action if t == 0 else actions[:, t - 1]
            h, z, prior_probs, post_probs = self.step_posterior(h, z, action_prev, embeds[:, t])
            for k, v in zip(keys, [h, z, prior_probs, post_probs]):
                outs[k].append(v)
        return {k: torch.stack(v, dim=1) for k, v in outs.items()}

    def imagine(self, h, z, actions):
        """Open-loop rollout from a starting (h, z) using the prior only -- no observations.

        actions: [B,L,num_actions], actions[:,t] is the action applied at imagined step t to
        produce (h_{t+1}, z_{t+1}). Returns stacked [B,L,...] tensors: h, z (steps 1..L, i.e. the
        starting state itself is not included in the output).
        """
        B, L, _ = actions.shape
        hs, zs = [], []
        for t in range(L):
            h, z, _ = self.step_prior(h, z, actions[:, t])
            hs.append(h)
            zs.append(z)
        return torch.stack(hs, dim=1), torch.stack(zs, dim=1)
