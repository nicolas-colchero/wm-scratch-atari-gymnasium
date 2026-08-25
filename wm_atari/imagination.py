"""Imagined rollouts through the frozen RSSM prior, driven by a learned Actor -- distinct from
RSSM.imagine(), which replays a fixed, pre-decided action sequence (used by visualize.py) rather
than an online policy."""

import torch
import torch.nn.functional as F


def imagine_ahead(wm, actor, h0, z0, horizon, num_actions):
    """Roll `horizon` steps forward, sampling actions from `actor` at each imagined state.

    The action taken at imagined step t produces reward_t (via
    reward_head([state_t, action_t])) and state_{t+1}, matching the (state_t, action_t) ->
    reward_t convention WorldModel.loss() already uses. wm's own forward passes (step_prior,
    reward_head, continue_head) run under no_grad since the world model is frozen here; only the
    actor/critic computation graph needs gradients.

    Returns dict of stacked tensors: states [B,horizon+1,state_dim] (root state included),
    logp/entropy [B,horizon], reward/cont [B,horizon].
    """
    h, z = h0, z0
    hs, zs, logps, ents, rewards, conts = [h0], [z0], [], [], [], []
    for _ in range(horizon):
        state = torch.cat([h, z], dim=-1)
        dist = actor.dist(state)
        action = dist.sample()
        action_onehot = F.one_hot(action, num_actions).float()
        logps.append(dist.log_prob(action))
        ents.append(dist.entropy())
        with torch.no_grad():
            head_in = torch.cat([state, action_onehot], dim=-1)
            rewards.append(wm.reward_head.predict(head_in))  # raw-scale expected reward
            conts.append(torch.sigmoid(wm.continue_head(head_in)))
            h, z, _ = wm.rssm.step_prior(h, z, action_onehot)
        hs.append(h)
        zs.append(z)
    states = torch.cat([torch.stack(hs, dim=1), torch.stack(zs, dim=1)], dim=-1)
    return {
        "states": states,
        "logp": torch.stack(logps, dim=1),
        "entropy": torch.stack(ents, dim=1),
        "reward": torch.stack(rewards, dim=1),
        "cont": torch.stack(conts, dim=1),
    }


def lambda_return(reward, cont, value, gamma, lam):
    """TD(lambda) returns. reward, cont: [B,H]. value: [B,H+1], the critic evaluated on every
    imagined state (root..H). Returns targets R: [B,H] for states root..H-1."""
    R = [value[:, -1]]
    for t in reversed(range(reward.shape[1])):
        bootstrap = (1 - lam) * value[:, t + 1] + lam * R[0]
        R.insert(0, reward[:, t] + gamma * cont[:, t] * bootstrap)
    return torch.stack(R[:-1], dim=1)
