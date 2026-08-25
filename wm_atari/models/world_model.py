"""Wires encoder + RSSM + decoder + reward/continue heads together and computes the training loss.

Reward and continue are predicted from [state_t, action_t] (not state_t alone) -- i.e. "given the
belief state at step t and the action taken there, predict the resulting reward/continuation".
This sidesteps any off-by-one ambiguity about which state a reward "belongs to": it matches the
(obs_t, action_t, reward_t, done_t) tuples exactly as collected, with no index shifting needed.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from wm_atari.models.decoder import ConvDecoder
from wm_atari.models.encoder import ConvEncoder
from wm_atari.models.heads import ContinueHead, RewardHead
from wm_atari.models.rssm import RSSM
from wm_atari.utils import categorical_kl_balanced, normalize_image, symlog, twohot_encode


class WorldModel(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        state_dim = cfg.deter_dim + cfg.stoch_flat_dim
        self.encoder = ConvEncoder(cfg.conv_depth)
        self.rssm = RSSM(
            cfg.embed_dim, cfg.num_actions, cfg.deter_dim,
            cfg.stoch_groups, cfg.stoch_classes, cfg.hidden_dim, cfg.unimix,
        )
        self.decoder = ConvDecoder(state_dim, cfg.conv_depth)
        self.reward_head = RewardHead(
            state_dim + cfg.num_actions, cfg.hidden_dim,
            cfg.reward_buckets, cfg.reward_bucket_min, cfg.reward_bucket_max,
        )
        self.continue_head = ContinueHead(state_dim + cfg.num_actions, cfg.hidden_dim)

    def loss(self, obs, action, reward, done, ball_x=None, ball_y=None, player_y=None):
        """obs: [B,L,H,W,3] uint8, action: [B,L] int64, reward: [B,L] float, done: [B,L] bool.
        ball_x/ball_y/player_y: [B,L] float, RAM-derived (wm_atari/ram_pong.py), 0 where the ball
        isn't in play; optional, only used when cfg.ball_track_scale != 0.
        Returns (total_loss, metrics_dict)."""
        cfg = self.cfg
        B, L = action.shape

        image = normalize_image(obs)  # [B,L,3,H,W]
        embeds = self.encoder(image.flatten(0, 1)).view(B, L, cfg.embed_dim)
        action_onehot = F.one_hot(action, cfg.num_actions).float()  # [B,L,num_actions]

        out = self.rssm.observe(embeds, action_onehot)
        state = torch.cat([out["h"], out["z"]], dim=-1)  # [B,L,state_dim]

        recon = self.decoder(state.flatten(0, 1)).view(B, L, 3, cfg.image_size, cfg.image_size)
        image_loss = F.mse_loss(recon, image, reduction="none").flatten(2).sum(-1).mean()

        head_in = torch.cat([state, action_onehot], dim=-1)
        reward_logits = self.reward_head(head_in.flatten(0, 1)).view(B, L, cfg.reward_buckets)
        # survival_bonus is added to the training target only, not to reward as stored on disk --
        # it densifies Pong's near-all-zero reward (real points are rare) so a rally the agent
        # survives longer accumulates more return than one where it concedes immediately, without
        # touching the raw environment signal in data/pong/*.npz.
        reward_target = reward + cfg.survival_bonus
        if cfg.ball_track_scale != 0.0 and ball_x is not None:
            # Dense proxy reward: penalize the paddle for being far from the ball's height, in
            # raw RAM byte units (~0-190 range). ball_x == ball_y == 0 is the "ball not in play"
            # sentinel (serve/between-points) from ram_pong.py -- masked out rather than treated
            # as a real position of 0, which would otherwise look like a huge tracking error.
            ball_in_play = (ball_x != 0) | (ball_y != 0)
            track_term = -cfg.ball_track_scale * (player_y - ball_y).abs() * ball_in_play.float()
            reward_target = reward_target + track_term
        # Discrete (symlog+twohot) regression instead of plain MSE: cross-entropy against a
        # twohot-encoded target gives a much better-conditioned gradient across the huge magnitude
        # gap between rare +-1 point events and the near-zero shaping reward on most other steps
        # (see RewardHead's docstring). reward_head.buckets lives on the same device as the model.
        target_twohot = twohot_encode(symlog(reward_target), self.reward_head.buckets)
        reward_loss = -(target_twohot * F.log_softmax(reward_logits, dim=-1)).sum(-1).mean()

        continue_logits = self.continue_head(head_in.flatten(0, 1)).view(B, L)
        continue_target = (~done).float()
        continue_loss = F.binary_cross_entropy_with_logits(continue_logits, continue_target)

        # KL balancing (DreamerV3-style) replaces the old single free-nats KL: dyn_loss trains the
        # prior (the branch open-loop imagination actually uses) to chase the posterior, weighted
        # much more heavily than rep_loss (which pulls the posterior toward the prior) -- see
        # categorical_kl_balanced's docstring in utils.py for the full reasoning.
        kl_loss, dyn_loss, rep_loss, dyn_kl_raw, rep_kl_raw = categorical_kl_balanced(
            out["post_probs"], out["prior_probs"],
            cfg.stoch_groups, cfg.stoch_classes, cfg.free_bits, cfg.dyn_scale, cfg.rep_scale,
        )

        total = (
            image_loss
            + cfg.reward_scale * reward_loss
            + cfg.continue_scale * continue_loss
            + kl_loss  # dyn_scale/rep_scale already applied inside categorical_kl_balanced
        )
        metrics = {
            "loss/total": total.item(),
            "loss/image": image_loss.item(),
            "loss/reward": reward_loss.item(),
            "loss/continue": continue_loss.item(),
            "loss/kl_dyn": dyn_loss.item(),
            "loss/kl_rep": rep_loss.item(),
            "loss/kl_dyn_raw": dyn_kl_raw.item(),
            "loss/kl_rep_raw": rep_kl_raw.item(),
        }
        return total, metrics
