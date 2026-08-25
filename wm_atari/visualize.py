"""CLI: load a checkpoint, take one real episode, and produce a GIF comparing:
  - ground truth frames
  - posterior reconstruction (model sees every real frame)
  - open-loop imagination (model sees only a context prefix, then predicts blind from the prior,
    using the real action sequence -- this is the actual "does the world model work" check: do
    imagined frames stay visually coherent, or degrade into a blur?)
"""

import argparse
import dataclasses

import imageio.v2 as imageio
import numpy as np
import torch
import torch.nn.functional as F

from wm_atari.config import Config
from wm_atari.env import make_env
from wm_atari.models.world_model import WorldModel
from wm_atari.utils import denormalize_image, normalize_image


def rollout_episode(env, max_steps):
    obs_list, action_list = [], []
    obs, info = env.reset()
    for _ in range(max_steps):
        action = env.action_space.sample()
        obs_list.append(obs)
        action_list.append(action)
        obs, reward, terminated, truncated, info = env.step(action)
        if terminated or truncated:
            break
    return np.stack(obs_list), np.array(action_list, dtype=np.int64)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--context-steps", type=int, default=20)
    parser.add_argument("--imagine-steps", type=int, default=30)
    parser.add_argument("--out", default="rollout.gif")
    args = parser.parse_args()

    ckpt = torch.load(args.checkpoint, map_location="cpu")
    cfg = Config(**ckpt["cfg"])
    device = torch.device(cfg.device if torch.cuda.is_available() else "cpu")

    model = WorldModel(cfg).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    env = make_env()
    total_steps = args.context_steps + args.imagine_steps
    obs_np, action_np = rollout_episode(env, total_steps)
    env.close()
    T = len(action_np)
    if T < total_steps:
        raise RuntimeError(f"episode ended after {T} steps, need {total_steps}; try a shorter request")

    obs = torch.from_numpy(obs_np[: total_steps + 1]).unsqueeze(0).to(device)  # [1,T+1,H,W,3]
    action = torch.from_numpy(action_np[:total_steps]).unsqueeze(0).to(device)  # [1,T]
    action_onehot = F.one_hot(action, cfg.num_actions).float()

    with torch.no_grad():
        image_all = normalize_image(obs[:, :total_steps])  # frames 0..T-1
        embeds = model.encoder(image_all[0]).unsqueeze(0)

        # Full posterior pass (teacher-forced every step) for the reconstruction track.
        post_out = model.rssm.observe(embeds, action_onehot)
        post_state = torch.cat([post_out["h"], post_out["z"]], dim=-1)
        recon = model.decoder(post_state[0])  # [T,3,H,W]

        # Posterior over the context prefix only, then open-loop imagination for the rest.
        ctx_embeds = embeds[:, : args.context_steps]
        ctx_actions = action_onehot[:, : args.context_steps]
        ctx_out = model.rssm.observe(ctx_embeds, ctx_actions)
        h0, z0 = ctx_out["h"][:, -1], ctx_out["z"][:, -1]
        imagine_actions = action_onehot[:, args.context_steps : total_steps]
        h_img, z_img = model.rssm.imagine(h0, z0, imagine_actions)
        img_state = torch.cat([h_img, z_img], dim=-1)
        imagined = model.decoder(img_state[0])  # [imagine_steps,3,H,W]

    ground_truth = denormalize_image(image_all[0]).cpu().numpy()  # [T,H,W,3]
    recon_np = denormalize_image(recon).cpu().numpy()
    imagined_np = denormalize_image(imagined).cpu().numpy()

    # Imagination track: real frames for the context prefix, imagined frames after.
    imagine_track = np.concatenate([ground_truth[: args.context_steps], imagined_np], axis=0)

    frames = []
    for t in range(total_steps):
        row = np.concatenate([ground_truth[t], recon_np[t], imagine_track[t]], axis=1)
        frames.append(row)
    imageio.mimsave(args.out, frames, fps=10)
    print(f"wrote {args.out} ({total_steps} frames, 64x{64*3} per frame: "
          f"[ground truth | posterior recon | context-then-imagined])")


if __name__ == "__main__":
    main()
