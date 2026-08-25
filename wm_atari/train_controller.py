"""CLI: train an Actor/Critic controller against a frozen, pre-trained world model, purely on
imagined rollouts through the RSSM prior. Logs to tensorboard and checkpoints every epoch."""

import argparse
import dataclasses
import os

import torch
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from wm_atari.config import Config, ControllerConfig
from wm_atari.imagination import imagine_ahead, lambda_return
from wm_atari.models.actor_critic import Actor, Critic, ReturnNormalizer
from wm_atari.models.world_model import WorldModel
from wm_atari.replay_buffer import SequenceDataset
from wm_atari.utils import normalize_image, set_seed, symexp, symlog


def parse_args():
    parser = argparse.ArgumentParser()
    for field in dataclasses.fields(ControllerConfig):
        parser.add_argument(f"--{field.name.replace('_', '-')}", type=type(field.default), default=None)
    parser.add_argument("--run-name", default="pong")
    parser.add_argument("--wm-checkpoint", required=True)
    parser.add_argument("--resume", default=None, help="path to a controller checkpoint to resume from")
    return parser.parse_args()


def build_config(args):
    cfg = ControllerConfig()
    for field in dataclasses.fields(ControllerConfig):
        value = getattr(args, field.name)
        if value is not None:
            setattr(cfg, field.name, value)
    return cfg


def main():
    args = parse_args()
    cfg = build_config(args)
    set_seed(cfg.seed)

    device = torch.device(cfg.device if torch.cuda.is_available() else "cpu")

    wm_ckpt = torch.load(args.wm_checkpoint, map_location=device)
    wm_cfg = Config(**wm_ckpt["cfg"])
    wm = WorldModel(wm_cfg).to(device)
    wm.load_state_dict(wm_ckpt["model"])
    wm.eval()
    wm.requires_grad_(False)

    state_dim = wm_cfg.deter_dim + wm_cfg.stoch_flat_dim
    actor = Actor(state_dim, wm_cfg.num_actions, cfg.hidden_dim).to(device)
    critic = Critic(state_dim, cfg.hidden_dim).to(device)
    return_norm = ReturnNormalizer(
        cfg.return_norm_decay, cfg.return_norm_limit, cfg.return_norm_low_pct, cfg.return_norm_high_pct
    ).to(device)
    optimizer = torch.optim.Adam(list(actor.parameters()) + list(critic.parameters()), lr=cfg.lr)

    start_epoch = 0
    if args.resume:
        ckpt = torch.load(args.resume, map_location=device)
        actor.load_state_dict(ckpt["actor"])
        critic.load_state_dict(ckpt["critic"])
        return_norm.load_state_dict(ckpt["return_norm"])
        optimizer.load_state_dict(ckpt["optimizer"])
        start_epoch = ckpt["epoch"] + 1
        print(f"Resumed from {args.resume} at epoch {start_epoch}")

    dataset = SequenceDataset(
        wm_cfg.data_dir, cfg.context_steps, length=cfg.batch_size * cfg.steps_per_epoch
    )
    loader = DataLoader(dataset, batch_size=cfg.batch_size, num_workers=4, drop_last=True)

    os.makedirs(cfg.ckpt_dir, exist_ok=True)
    run_dir = os.path.join(cfg.log_dir, args.run_name + "_controller")
    writer = SummaryWriter(run_dir)

    step = start_epoch * cfg.steps_per_epoch
    for epoch in range(start_epoch, cfg.epochs):
        pbar = tqdm(loader, desc=f"epoch {epoch}")
        for batch in pbar:
            obs = batch["obs"].to(device, non_blocking=True)
            action = batch["action"].to(device, non_blocking=True)
            B, L = action.shape

            with torch.no_grad():
                image = normalize_image(obs)
                embeds = wm.encoder(image.flatten(0, 1)).view(B, L, wm_cfg.embed_dim)
                action_onehot = torch.nn.functional.one_hot(action, wm_cfg.num_actions).float()
                ctx_out = wm.rssm.observe(embeds, action_onehot)
                h0, z0 = ctx_out["h"][:, -1], ctx_out["z"][:, -1]

            out = imagine_ahead(wm, actor, h0, z0, cfg.horizon, wm_cfg.num_actions)
            value_symlog_all = critic(out["states"])  # symlog space
            value_raw_all = symexp(value_symlog_all)  # raw scale, for lambda-return bootstrapping
            returns = lambda_return(out["reward"], out["cont"], value_raw_all, cfg.gamma, cfg.lam)

            weight = torch.ones_like(returns)
            for t in range(1, cfg.horizon):
                weight[:, t] = weight[:, t - 1] * cfg.gamma * out["cont"][:, t - 1].detach()

            value_pred_symlog = value_symlog_all[:, :-1]
            critic_loss = (weight * (value_pred_symlog - symlog(returns.detach())).pow(2)).mean()

            value_pred_raw = value_raw_all[:, :-1].detach()
            advantage = (returns - value_pred_raw).detach()
            scale = return_norm.update(returns)  # EMA-updated in place, returns current scale
            advantage_norm = advantage / scale
            actor_loss = -(weight * (out["logp"] * advantage_norm + cfg.entropy_scale * out["entropy"])).mean()

            loss = actor_loss + critic_loss
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            writer.add_scalar("loss/actor", actor_loss.item(), step)
            writer.add_scalar("loss/critic", critic_loss.item(), step)
            writer.add_scalar("reward/imagined_mean", out["reward"].mean().item(), step)
            writer.add_scalar("return_norm/scale", scale.item(), step)
            pbar.set_postfix(actor=actor_loss.item(), critic=critic_loss.item(), rew=out["reward"].mean().item())
            step += 1

        ckpt = {
            "actor": actor.state_dict(),
            "critic": critic.state_dict(),
            "return_norm": return_norm.state_dict(),
            "optimizer": optimizer.state_dict(),
            "wm_checkpoint": args.wm_checkpoint,
            "cfg": dataclasses.asdict(cfg),
            "epoch": epoch,
        }
        ckpt_path = os.path.join(cfg.ckpt_dir, f"{args.run_name}_controller_epoch{epoch:04d}.pt")
        torch.save(ckpt, ckpt_path)
        latest_path = os.path.join(cfg.ckpt_dir, f"{args.run_name}_controller_latest.pt")
        torch.save(ckpt, latest_path)

    writer.close()


if __name__ == "__main__":
    main()
