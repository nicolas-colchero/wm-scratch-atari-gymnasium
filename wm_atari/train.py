"""CLI: train the world model against collected episodes, logging to tensorboard and
checkpointing every epoch."""

import argparse
import dataclasses
import os

import torch
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from wm_atari.config import Config
from wm_atari.models.world_model import WorldModel
from wm_atari.replay_buffer import SequenceDataset
from wm_atari.utils import set_seed


def parse_args():
    parser = argparse.ArgumentParser()
    for field in dataclasses.fields(Config):
        parser.add_argument(f"--{field.name.replace('_', '-')}", type=type(field.default), default=None)
    parser.add_argument("--run-name", default="pong")
    parser.add_argument("--resume", default=None, help="path to a checkpoint to resume from")
    return parser.parse_args()


def build_config(args):
    cfg = Config()
    for field in dataclasses.fields(Config):
        value = getattr(args, field.name)
        if value is not None:
            setattr(cfg, field.name, value)
    return cfg


def main():
    args = parse_args()
    cfg = build_config(args)
    set_seed(cfg.seed)

    device = torch.device(cfg.device if torch.cuda.is_available() else "cpu")
    model = WorldModel(cfg).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr)

    start_epoch = 0
    if args.resume:
        ckpt = torch.load(args.resume, map_location=device)
        model.load_state_dict(ckpt["model"])
        if "optimizer" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer"])
        start_epoch = ckpt["epoch"] + 1
        print(f"Resumed from {args.resume} at epoch {start_epoch}")

    require_fields = ("ball_x",) if cfg.ball_track_scale != 0.0 else ()
    dataset = SequenceDataset(
        cfg.data_dir, cfg.seq_len, length=cfg.batch_size * cfg.steps_per_epoch,
        require_fields=require_fields,
    )
    loader = DataLoader(dataset, batch_size=cfg.batch_size, num_workers=4, drop_last=True)

    os.makedirs(cfg.ckpt_dir, exist_ok=True)
    run_dir = os.path.join(cfg.log_dir, args.run_name)
    writer = SummaryWriter(run_dir)

    step = start_epoch * cfg.steps_per_epoch
    for epoch in range(start_epoch, cfg.epochs):
        pbar = tqdm(loader, desc=f"epoch {epoch}")
        for batch in pbar:
            obs = batch["obs"].to(device, non_blocking=True)
            action = batch["action"].to(device, non_blocking=True)
            reward = batch["reward"].to(device, non_blocking=True)
            done = batch["done"].to(device, non_blocking=True)
            ball_x = batch["ball_x"].to(device, non_blocking=True)
            ball_y = batch["ball_y"].to(device, non_blocking=True)
            player_y = batch["player_y"].to(device, non_blocking=True)

            loss, metrics = model.loss(obs, action, reward, done, ball_x, ball_y, player_y)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip_norm)
            optimizer.step()

            for k, v in metrics.items():
                writer.add_scalar(k, v, step)
            pbar.set_postfix(
                loss=metrics["loss/total"], img=metrics["loss/image"],
                kl_dyn=metrics["loss/kl_dyn_raw"], kl_rep=metrics["loss/kl_rep_raw"],
            )
            step += 1

        ckpt = {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "cfg": dataclasses.asdict(cfg),
            "epoch": epoch,
        }
        ckpt_path = os.path.join(cfg.ckpt_dir, f"{args.run_name}_epoch{epoch:04d}.pt")
        torch.save(ckpt, ckpt_path)
        latest_path = os.path.join(cfg.ckpt_dir, f"{args.run_name}_latest.pt")
        torch.save(ckpt, latest_path)

    writer.close()


if __name__ == "__main__":
    main()
