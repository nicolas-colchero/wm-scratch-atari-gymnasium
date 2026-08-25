"""CLI: collect random-policy Pong episodes into data/pong/ as .npz files."""

import argparse
import os

import numpy as np
from tqdm import tqdm

from wm_atari.env import make_env
from wm_atari.ram_pong import read_ram_state


def collect_episode(env, seed):
    obs_list, action_list, reward_list, done_list = [], [], [], []
    ball_x_list, ball_y_list, player_y_list = [], [], []
    obs, info = env.reset(seed=seed)
    done = False
    while not done:
        action = env.action_space.sample()
        next_obs, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated
        ball_x, ball_y, player_y = read_ram_state(env.unwrapped.ale)
        obs_list.append(obs)
        action_list.append(action)
        reward_list.append(reward)
        done_list.append(done)
        ball_x_list.append(ball_x)
        ball_y_list.append(ball_y)
        player_y_list.append(player_y)
        obs = next_obs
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
    parser.add_argument("--episodes", type=int, default=200)
    parser.add_argument("--out-dir", default="data/pong")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    existing = len([f for f in os.listdir(args.out_dir) if f.endswith(".npz")])

    env = make_env()
    total_steps = 0
    for i in tqdm(range(args.episodes), desc="collecting"):
        obs, action, reward, done, ball_x, ball_y, player_y = collect_episode(env, seed=args.seed + existing + i)
        path = os.path.join(args.out_dir, f"episode_{existing + i:05d}.npz")
        np.savez_compressed(
            path, obs=obs, action=action, reward=reward, done=done,
            ball_x=ball_x, ball_y=ball_y, player_y=player_y,
        )
        total_steps += len(action)
    env.close()
    print(f"collected {args.episodes} episodes, {total_steps} steps, into {args.out_dir}")


if __name__ == "__main__":
    main()
