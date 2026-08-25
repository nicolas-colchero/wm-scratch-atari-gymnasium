"""Seeding, image normalization, symlog/twohot scalar-prediction helpers, and the categorical
KL-balancing loss shared by train.py/train_controller.py/visualize.py."""

import random

import numpy as np
import torch


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def normalize_image(obs_uint8):
    """[..., H, W, 3] uint8 in [0,255] -> [..., 3, H, W] float in [-0.5, 0.5]."""
    x = obs_uint8.float() / 255.0 - 0.5
    return x.movedim(-1, -3)


def denormalize_image(x):
    """[..., 3, H, W] float in [-0.5, 0.5] -> [..., H, W, 3] uint8 in [0,255]."""
    x = ((x + 0.5).clamp(0, 1) * 255.0).round().to(torch.uint8)
    return x.movedim(-3, -1)


def symlog(x):
    """Log-compresses magnitude while preserving sign: symlog(x) = sign(x)*log(1+|x|). Used so a
    single small regression/classification head can handle wildly different target scales without
    the loss being dominated by the largest-magnitude examples. Inverse: symexp."""
    return torch.sign(x) * torch.log1p(torch.abs(x))


def symexp(x):
    """Inverse of symlog: symexp(x) = sign(x)*(exp(|x|)-1)."""
    return torch.sign(x) * (torch.exp(torch.abs(x)) - 1)


def twohot_encode(x, buckets):
    """x: [...] targets already in symlog space. buckets: [K] sorted ascending 1-D tensor of fixed
    bucket positions (symlog space). Returns [...,K]: a soft one-hot-ish target with weight on the
    two bucket neighbors of x, linearly interpolated so the weights sum to 1 per row -- this is
    what the reward head's cross-entropy loss is computed against, instead of a hard class label,
    so the discrete regression can still represent values that fall between bucket centers."""
    K = buckets.shape[0]
    x = x.clamp(buckets[0], buckets[-1])
    idx = torch.searchsorted(buckets, x.contiguous(), right=True).clamp(1, K - 1) - 1
    idx_next = (idx + 1).clamp(max=K - 1)
    b_lo, b_hi = buckets[idx], buckets[idx_next]
    w_hi = (x - b_lo) / (b_hi - b_lo).clamp_min(1e-8)
    w_hi = torch.where(idx == idx_next, torch.zeros_like(w_hi), w_hi)
    w_lo = 1.0 - w_hi
    out = torch.zeros(*x.shape, K, device=x.device, dtype=x.dtype)
    out.scatter_add_(-1, idx.unsqueeze(-1), w_lo.unsqueeze(-1))
    out.scatter_add_(-1, idx_next.unsqueeze(-1), w_hi.unsqueeze(-1))
    return out


def categorical_kl(probs_a, probs_b, groups, classes):
    """probs_a, probs_b: [...,groups*classes] flat, already unimix-mixed. Returns [...]: KL summed
    over the class dim within each group, then summed over groups (matches the old Gaussian KL's
    "sum over the whole latent dim" convention, just done group-by-group first)."""
    a = probs_a.view(*probs_a.shape[:-1], groups, classes)
    b = probs_b.view(*probs_b.shape[:-1], groups, classes)
    kl = (a * (a.clamp_min(1e-8).log() - b.clamp_min(1e-8).log())).sum(-1)  # [...,groups]
    return kl.sum(-1)  # [...]


def categorical_kl_balanced(post_probs, prior_probs, groups, classes, free_bits, dyn_scale, rep_scale):
    """DreamerV3-style KL balancing + free bits, replacing the old single free-nats KL. Split into
    two differently-weighted terms instead of one: dyn_loss=KL(sg(post)||prior) trains the prior
    (the branch open-loop imagination actually uses) to chase the posterior; rep_loss=
    KL(post||sg(prior)) regularizes the posterior towards the prior, but much more weakly
    (dyn_scale=0.5 vs rep_scale=0.1 by default) -- this puts most of the KL pressure on fixing the
    prior/dynamics rather than shrinking the posterior, which is what open-loop imagination quality
    actually depends on. Each term is floored at `free_bits` nats per timestep (same
    floor-then-mean convention the old free_nats_kl used) *before* scaling, so scaling can't be
    used to cheat below the floor.
    Returns (total, dyn_loss, rep_loss, dyn_kl_raw, rep_kl_raw) -- all scalars, the last two
    (unfloored) are for logging/diagnostics only."""
    dyn_kl = categorical_kl(post_probs.detach(), prior_probs, groups, classes)
    rep_kl = categorical_kl(post_probs, prior_probs.detach(), groups, classes)
    dyn_loss = dyn_kl.clamp(min=free_bits).mean()
    rep_loss = rep_kl.clamp(min=free_bits).mean()
    total = dyn_scale * dyn_loss + rep_scale * rep_loss
    return total, dyn_loss, rep_loss, dyn_kl.mean(), rep_kl.mean()
