"""Builds the real WorldModel and runs synthetic forward/backward passes at increasing
(batch_size, seq_len) to report peak VRAM -- used once to pick safe config.py defaults for this
machine's 8GB card. Mirrors the same approach used in ../robotics-control-world-model."""

import torch

from wm_atari.config import Config
from wm_atari.models.world_model import WorldModel


def peak_vram_gb(batch_size, seq_len):
    torch.cuda.reset_peak_memory_stats()
    cfg = Config()
    model = WorldModel(cfg).cuda()
    optim = torch.optim.Adam(model.parameters(), lr=cfg.lr)

    obs = torch.randint(
        0, 256, (batch_size, seq_len, cfg.image_size, cfg.image_size, 3), dtype=torch.uint8
    ).cuda()
    action = torch.randint(0, cfg.num_actions, (batch_size, seq_len)).cuda()
    reward = torch.randn(batch_size, seq_len).cuda()
    done = torch.zeros(batch_size, seq_len, dtype=torch.bool).cuda()

    loss, _ = model.loss(obs, action, reward, done)
    loss.backward()
    optim.step()

    peak = torch.cuda.max_memory_allocated() / 1e9
    del model, optim, obs, action, reward, done, loss
    torch.cuda.empty_cache()
    return peak


if __name__ == "__main__":
    combos = [
        (8, 50),
        (16, 50),
        (32, 50),
        (16, 100),
        (32, 100),
        (64, 50),
        (32, 150),
        (48, 100),
        (64, 100),
    ]
    print(f"{'batch_size':>10} {'seq_len':>8} {'peak_vram_gb':>14}")
    for batch_size, seq_len in combos:
        try:
            peak = peak_vram_gb(batch_size, seq_len)
            print(f"{batch_size:>10} {seq_len:>8} {peak:>14.2f}")
        except torch.cuda.OutOfMemoryError:
            print(f"{batch_size:>10} {seq_len:>8} {'OOM':>14}")
            torch.cuda.empty_cache()
