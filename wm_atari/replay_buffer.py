"""Episode storage on disk (.npz per episode) and a sequence-window Dataset for training."""

import glob
import os

import numpy as np
import torch
from torch.utils.data import Dataset


def save_episode(path, obs, action, reward, done):
    """obs: uint8 [T,H,W,3], action: int64 [T], reward: float32 [T], done: bool [T]."""
    np.savez_compressed(path, obs=obs, action=action, reward=reward, done=done)


class SequenceDataset(Dataset):
    """Samples fixed-length windows of (obs, action, reward, done) from episodes on disk.

    Each __getitem__ draws a fresh random (episode, start index) pair, so this dataset has no
    fixed length in the usual sense — `length` just controls how many samples make up one epoch.
    """

    def __init__(self, data_dir, seq_len, length=10_000, require_fields=()):
        """require_fields: episode .npz keys that must be present, e.g. ("ball_x",) to restrict
        to RAM-tagged episodes. Needed because untagged episodes fall back to ball_x=ball_y=0,
        which loss() reads as "ball not in play" -- mixing tagged and untagged episodes would
        give visually-similar states conflicting reward-head targets (real shaping vs. silent
        zero), which is exactly the kind of noisy signal that caused an actor collapse in
        practice. Only pass require_fields when cfg.ball_track_scale != 0."""
        self.paths = sorted(glob.glob(os.path.join(data_dir, "*.npz")))
        if not self.paths:
            raise FileNotFoundError(f"no episodes found under {data_dir}")
        self.seq_len = seq_len
        self.length = length
        # Episode lengths, so we only sample episodes long enough for a full window.
        self.episode_lens = []
        keep = []
        for p in self.paths:
            with np.load(p) as data:
                if require_fields and not all(f in data for f in require_fields):
                    self.episode_lens.append(0)
                    continue
                self.episode_lens.append(len(data["action"]))
                keep.append(p)
        if require_fields:
            dropped = len(self.paths) - len(keep)
            print(f"SequenceDataset: require_fields={require_fields} kept {len(keep)}/{len(self.paths)} episodes ({dropped} dropped)")
        self.usable = [i for i, n in enumerate(self.episode_lens) if n >= seq_len]
        if not self.usable:
            raise ValueError(
                f"no episode has >= seq_len={seq_len} steps "
                f"(longest is {max(self.episode_lens)})"
            )

    def __len__(self):
        return self.length

    def __getitem__(self, idx):
        ep_idx = self.usable[np.random.randint(len(self.usable))]
        with np.load(self.paths[ep_idx]) as data:
            obs, action, reward, done = data["obs"], data["action"], data["reward"], data["done"]
            # ball_x/ball_y/player_y (RAM-derived) are only present in episodes collected after
            # the ball-tracking reward was added -- older episodes fall back to all-zeros, which
            # is exactly the "ball not in play" sentinel world_model.py's loss() already expects,
            # so it naturally contributes zero shaping term rather than needing separate handling.
            n = len(action)
            ball_x = data["ball_x"] if "ball_x" in data else np.zeros(n, dtype=np.uint8)
            ball_y = data["ball_y"] if "ball_y" in data else np.zeros(n, dtype=np.uint8)
            player_y = data["player_y"] if "player_y" in data else np.zeros(n, dtype=np.uint8)
        start = np.random.randint(0, n - self.seq_len + 1)
        end = start + self.seq_len
        return {
            "obs": torch.from_numpy(obs[start:end]),  # [L,H,W,3] uint8
            "action": torch.from_numpy(action[start:end]).long(),  # [L]
            "reward": torch.from_numpy(reward[start:end]).float(),  # [L]
            "done": torch.from_numpy(done[start:end]).bool(),  # [L]
            "ball_x": torch.from_numpy(ball_x[start:end].astype(np.float32)),  # [L]
            "ball_y": torch.from_numpy(ball_y[start:end].astype(np.float32)),  # [L]
            "player_y": torch.from_numpy(player_y[start:end].astype(np.float32)),  # [L]
        }
