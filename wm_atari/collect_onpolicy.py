"""CLI: collect Pong episodes acting with a trained controller (epsilon-greedy over its own
policy) rather than a uniformly random policy, and append them into data/pong/ using the same
auto-numbering as collect.py. Used between fine-tuning rounds so the world model and controller
see states their own (improving) behavior actually visits, not just random play."""

import argparse
import os

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

from wm_atari.config import Config
from wm_atari.env import make_env
from wm_atari.models.actor_critic import Actor
from wm_atari.models.world_model import WorldModel
from wm_atari.ram_pong import read_ram_state
from wm_atari.utils import normalize_image


def collect_episode(env, wm, actor, num_actions, epsilon, device, seed):
    obs_list, action_list, reward_list, done_list = [], [], [], []
    ball_x_list, ball_y_list, player_y_list = [], [], []
    obs, info = env.reset(seed=seed)
    h, z = wm.rssm.initial_state(1, device)
    prev_action_onehot = torch.zeros(1, num_actions, device=device)
    done = False
    while not done:
        with torch.no_grad():
            obs_t = torch.from_numpy(obs).unsqueeze(0).to(device)
            embed = wm.encoder(normalize_image(obs_t))
            h, z, _, _ = wm.rssm.step_posterior(h, z, prev_action_onehot, embed)
            if np.random.rand() < epsilon:
                action = env.action_space.sample()
            else:
                dist = actor.dist(torch.cat([h, z], dim=-1))
                action = dist.sample().item()

        obs_list.append(obs)
        action_list.append(action)
        next_obs, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated
        ball_x, ball_y, player_y = read_ram_state(env.unwrapped.ale)
        reward_list.append(reward)
        done_list.append(done)
        ball_x_list.append(ball_x)
        ball_y_list.append(ball_y)
        player_y_list.append(player_y)
        obs = next_obs
        prev_action_onehot = F.one_hot(torch.tensor([action], device=device), num_actions).float()

    return (
        np.stack(obs_list).astype(np.uint8),
        np.array(action_list, dtype=np.int64),
        np.array(reward_list, dtype=np.float32),
        np.array(done_list, dtype=bool),
        np.array(ball_x_list, dtype=np.uint8),
        np.array(ball_y_list, dtype=np.uint8),
        np.array(player_y_list, dtype=np.uint8),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True, help="controller checkpoint")
    parser.add_argument("--episodes", type=int, default=50)
    parser.add_argument("--epsilon", type=float, default=0.2, help="probability of a random action")
    parser.add_argument("--out-dir", default="data/pong")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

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

    os.makedirs(args.out_dir, exist_ok=True)
    existing = len([f for f in os.listdir(args.out_dir) if f.endswith(".npz")])

    env = make_env()
    total_steps = 0
    for i in tqdm(range(args.episodes), desc="collecting (on-policy)"):
        obs, action, reward, done, ball_x, ball_y, player_y = collect_episode(
            env, wm, actor, wm_cfg.num_actions, args.epsilon, device, seed=args.seed + existing + i
        )
        path = os.path.join(args.out_dir, f"episode_{existing + i:05d}.npz")
        np.savez_compressed(
            path, obs=obs, action=action, reward=reward, done=done,
            ball_x=ball_x, ball_y=ball_y, player_y=player_y,
        )
        total_steps += len(action)
    env.close()
    print(f"collected {args.episodes} episodes, {total_steps} steps, into {args.out_dir} (epsilon={args.epsilon})")


if __name__ == "__main__":
    main()
