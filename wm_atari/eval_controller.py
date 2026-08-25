"""CLI: run a trained controller live in the real Atari env (online: real frame -> RSSM
posterior step -> actor picks action -> env.step), report return statistics, and optionally save
a gameplay GIF. Distinct from visualize.py, which replays a fixed recorded action sequence with
no policy involved."""

import argparse

import imageio.v2 as imageio
import numpy as np
import torch
import torch.nn.functional as F

from wm_atari.config import Config
from wm_atari.env import make_env
from wm_atari.models.actor_critic import Actor
from wm_atari.models.world_model import WorldModel
from wm_atari.utils import normalize_image


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True, help="controller checkpoint")
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--max-steps", type=int, default=2000)
    parser.add_argument("--deterministic", action="store_true", help="greedy argmax instead of sampling")
    parser.add_argument("--gif", default=None, help="if set, save the first episode's frames here")
    parser.add_argument("--seed", type=int, default=None, help="seed torch + per-episode env resets for reproducibility")
    parser.add_argument("--gif-episodes", default=None, help="comma-separated episode indices to save individual GIFs for, e.g. '3,41' (overrides --gif)")
    parser.add_argument("--gif-prefix", default="eval_ep", help="output path prefix when using --gif-episodes: {prefix}{idx}.gif")
    args = parser.parse_args()

    if args.seed is not None:
        torch.manual_seed(args.seed)
    gif_episodes = set(int(x) for x in args.gif_episodes.split(",")) if args.gif_episodes else None

    ctrl_ckpt = torch.load(args.checkpoint, map_location="cpu")
    wm_ckpt = torch.load(ctrl_ckpt["wm_checkpoint"], map_location="cpu")
    wm_cfg = Config(**wm_ckpt["cfg"])
    device = torch.device(wm_cfg.device if torch.cuda.is_available() else "cpu")

    wm = WorldModel(wm_cfg).to(device)
    wm.load_state_dict(wm_ckpt["model"])
    wm.eval()

    state_dim = wm_cfg.deter_dim + wm_cfg.stoch_flat_dim
    actor = Actor(state_dim, wm_cfg.num_actions, ctrl_ckpt["cfg"]["hidden_dim"]).to(device)
    actor.load_state_dict(ctrl_ckpt["actor"])
    actor.eval()

    env = make_env()
    returns = []
    frames = None
    gif_frames = {}

    with torch.no_grad():
        for ep in range(args.episodes):
            h, z = wm.rssm.initial_state(1, device)
            prev_action_onehot = torch.zeros(1, wm_cfg.num_actions, device=device)
            reset_seed = (args.seed + ep) if args.seed is not None else None
            obs, info = env.reset(seed=reset_seed)
            ep_return = 0.0
            wants_gif = (gif_episodes is not None and ep in gif_episodes) or (gif_episodes is None and args.gif and ep == 0)
            ep_frames = [] if wants_gif else None

            for _ in range(args.max_steps):
                if ep_frames is not None:
                    ep_frames.append(obs.copy())

                obs_t = torch.from_numpy(obs).unsqueeze(0).to(device)
                embed = wm.encoder(normalize_image(obs_t))
                h, z, _, _ = wm.rssm.step_posterior(h, z, prev_action_onehot, embed)

                state = torch.cat([h, z], dim=-1)
                dist = actor.dist(state)
                action = dist.probs.argmax(dim=-1) if args.deterministic else dist.sample()

                obs, reward, terminated, truncated, info = env.step(action.item())
                ep_return += reward
                prev_action_onehot = F.one_hot(action, wm_cfg.num_actions).float()

                if terminated or truncated:
                    break

            returns.append(ep_return)
            print(f"episode {ep}: return={ep_return}")
            if ep_frames is not None:
                if gif_episodes is not None:
                    gif_frames[ep] = ep_frames
                else:
                    frames = ep_frames

    env.close()

    returns = np.array(returns)
    print(f"mean return: {returns.mean():.2f} +/- {returns.std():.2f} over {len(returns)} episodes")

    if gif_episodes is not None:
        for ep, ep_frames in gif_frames.items():
            path = f"{args.gif_prefix}{ep}.gif"
            imageio.mimsave(path, ep_frames, fps=15)
            print(f"wrote {path} ({len(ep_frames)} frames)")
    elif args.gif and frames is not None:
        imageio.mimsave(args.gif, frames, fps=15)
        print(f"wrote {args.gif} ({len(frames)} frames)")


if __name__ == "__main__":
    main()
