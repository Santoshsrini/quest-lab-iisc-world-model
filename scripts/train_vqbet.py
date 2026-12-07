"""Train goal-conditioned VQ-BeT on frozen-encoder embeddings.

Stage 1: residual-VQ action tokenizer on action blocks.
Stage 2: VQ-BeT policy head (codes + offset) on (z_hist, z_goal).

Disconnect-proof: writes <out_dir>/last.pt every --ckpt_every steps and resumes
from it automatically (same W&B run id). Final model: <out_dir>/vqbet.pt.

Usage:
  python scripts/train_vqbet.py --emb_dir $DRIVE/embeddings/lewm \
      --out_dir $DRIVE/checkpoints/vqbet_lewm --run_name vqbet_lewm
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import time
import uuid
from pathlib import Path

import torch

from questwm.data import EmbeddingSampler
from questwm.io import build_vqbet, save_vqbet


def get_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--emb_dir", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--run_name", default="vqbet")
    ap.add_argument("--wandb_project", default="quest-wm")
    ap.add_argument("--no_wandb", action="store_true")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--seed", type=int, default=0)
    # data
    ap.add_argument("--frameskip", type=int, default=5)
    ap.add_argument("--n_hist", type=int, default=3)
    ap.add_argument("--goal_min", type=int, default=1)
    ap.add_argument("--goal_max", type=int, default=60)
    # tokenizer
    ap.add_argument("--vq_steps", type=int, default=6000)
    ap.add_argument("--vq_batch", type=int, default=2048)
    ap.add_argument("--vq_lr", type=float, default=1e-3)
    ap.add_argument("--vq_layers", type=int, default=2)
    ap.add_argument("--codebook_size", type=int, default=16)
    ap.add_argument("--vq_latent_dim", type=int, default=64)
    ap.add_argument("--vq_hidden_dim", type=int, default=256)
    # policy
    ap.add_argument("--steps", type=int, default=40000)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--wd", type=float, default=1e-2)
    ap.add_argument("--d_model", type=int, default=256)
    ap.add_argument("--depth", type=int, default=4)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--offset_weight", type=float, default=100.0)
    ap.add_argument("--secondary_weight", type=float, default=0.5)
    # bookkeeping
    ap.add_argument("--log_every", type=int, default=100)
    ap.add_argument("--val_every", type=int, default=1000)
    ap.add_argument("--ckpt_every", type=int, default=2000)
    return ap.parse_args()


def model_cfg(args, emb_dim: int) -> dict:
    keys = ["n_hist", "vq_layers", "codebook_size", "vq_latent_dim", "vq_hidden_dim",
            "d_model", "depth", "heads", "dropout", "offset_weight", "secondary_weight", "frameskip"]
    cfg = {k: getattr(args, k) for k in keys}
    cfg.update(emb_dim=emb_dim, action_dim=2 * args.frameskip)
    return cfg


def cosine_lr(step: int, total: int, base: float, warmup: int = 500) -> float:
    if step < warmup:
        return base * (step + 1) / warmup
    p = (step - warmup) / max(1, total - warmup)
    return base * 0.5 * (1 + torch.cos(torch.tensor(p * 3.14159265)).item())


def main():
    args = get_args()
    torch.manual_seed(args.seed)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    dev = args.device

    kw = dict(frameskip=args.frameskip, n_hist=args.n_hist, goal_min=args.goal_min,
              goal_max=args.goal_max, device=dev, seed=args.seed)
    train = EmbeddingSampler(args.emb_dir, split="train", **kw)
    val = EmbeddingSampler(args.emb_dir, split="val", **kw)
    print(f"train samples {len(train)} ({train.n_episodes} eps) | val {len(val)} ({val.n_episodes} eps) | dim {train.dim}")

    cfg = model_cfg(args, train.dim)
    policy = build_vqbet(cfg).to(dev)
    vq = policy.vqvae
    head_params = [p for n, p in policy.named_parameters() if not n.startswith("vqvae.")]
    vq_opt = torch.optim.AdamW(vq.parameters(), lr=args.vq_lr, weight_decay=1e-4)
    opt = torch.optim.AdamW(head_params, lr=args.lr, weight_decay=args.wd)

    state = {"stage": "vq", "step": 0, "wandb_id": None, "best_val": float("inf")}
    last = out / "last.pt"
    if last.exists():
        ck = torch.load(last, map_location=dev)
        policy.load_state_dict(ck["policy"])
        vq_opt.load_state_dict(ck["vq_opt"])
        opt.load_state_dict(ck["opt"])
        state = ck["state"]
        print(f"resumed from {last}: stage={state['stage']} step={state['step']}")

    run = None
    if not args.no_wandb:
        import wandb

        state["wandb_id"] = state["wandb_id"] or uuid.uuid4().hex[:8]
        run = wandb.init(project=args.wandb_project, name=args.run_name, id=state["wandb_id"],
                         resume="allow", config={**vars(args), **cfg})

    def log(d: dict, step: int):
        if run is not None:
            run.log(d, step=step)

    def save_last():
        torch.save({"policy": policy.state_dict(), "vq_opt": vq_opt.state_dict(),
                    "opt": opt.state_dict(), "state": state, "cfg": cfg}, str(last) + ".tmp")
        os.replace(str(last) + ".tmp", last)

    # save on Colab SIGTERM (runtime shutdown) so at most a few seconds are lost
    signal.signal(signal.SIGTERM, lambda *_: (save_last(), os._exit(0)))
    (out / "args.json").write_text(json.dumps({**vars(args), "model_cfg": cfg}, indent=2))

    # ---------------- stage 1: tokenizer ----------------
    if state["stage"] == "vq":
        vq.train()
        t0 = time.time()
        while state["step"] < args.vq_steps:
            s = state["step"]
            for g in vq_opt.param_groups:
                g["lr"] = cosine_lr(s, args.vq_steps, args.vq_lr, warmup=200)
            o = vq(train.sample_actions(args.vq_batch))
            vq_opt.zero_grad(set_to_none=True)
            o["loss"].backward()
            vq_opt.step()
            state["step"] += 1
            if s % args.log_every == 0:
                with torch.no_grad():
                    used = [o["codes"][:, l].unique().numel() for l in range(vq.n_layers)]
                print(f"[vq {s}] recon {o['recon_loss'].item():.4f} commit {o['commit_loss'].item():.4f} codes used {used} ({time.time() - t0:.0f}s)", flush=True)
                log({"vq/recon": o["recon_loss"].item(), "vq/commit": o["commit_loss"].item(),
                     **{f"vq/codes_used_l{l}": u for l, u in enumerate(used)}}, step=s)
            if s % args.ckpt_every == 0:
                save_last()
        vq.eval()
        with torch.no_grad():
            r = vq(val.sample_actions(8192))
        print(f"tokenizer val recon mse {r['recon_loss'].item():.4f}")
        log({"vq/val_recon": r["recon_loss"].item()}, step=args.vq_steps)
        state.update(stage="policy", step=0)
        save_last()

    # ---------------- stage 2: policy ----------------
    policy.train()
    offset = args.vq_steps  # keep one monotonic W&B step axis
    t0 = time.time()
    while state["step"] < args.steps:
        s = state["step"]
        for g in opt.param_groups:
            g["lr"] = cosine_lr(s, args.steps, args.lr)
        b = train.sample(args.batch)
        o = policy.loss(b["z_hist"], b["z_goal"], b["action"])
        opt.zero_grad(set_to_none=True)
        o["loss"].backward()
        torch.nn.utils.clip_grad_norm_(head_params, 1.0)
        opt.step()
        state["step"] += 1

        if s % args.log_every == 0:
            msg = {f"train/{k}": float(v) for k, v in o.items()}
            print(f"[pol {s}] loss {o['loss'].item():.3f} mse {o['action_mse'].item():.4f} "
                  f"acc0 {o['code0_acc'].item():.2f} ({time.time() - t0:.0f}s)", flush=True)
            log({**msg, "lr": opt.param_groups[0]["lr"]}, step=offset + s)
        if s % args.val_every == 0 or state["step"] == args.steps:
            policy.eval()
            with torch.no_grad():
                vb = val.sample(4096)
                vo = policy.loss(vb["z_hist"], vb["z_goal"], vb["action"])
                greedy = policy.sample(vb["z_hist"], vb["z_goal"], greedy=True)
                g_mse = torch.mean((greedy - vb["action"]) ** 2).item()
            policy.train()
            vmsg = {f"val/{k}": float(v) for k, v in vo.items()}
            vmsg["val/greedy_action_mse"] = g_mse
            print(f"   val loss {vo['loss'].item():.3f} greedy mse {g_mse:.4f} acc0 {vo['code0_acc'].item():.2f}")
            log(vmsg, step=offset + s)
            if vo["loss"].item() < state["best_val"]:
                state["best_val"] = vo["loss"].item()
                save_vqbet(out / "vqbet_best.pt", policy, cfg, {"step": s, "emb_dir": args.emb_dir})
        if s % args.ckpt_every == 0:
            save_last()

    save_last()
    save_vqbet(out / "vqbet.pt", policy, cfg, {"step": args.steps, "emb_dir": args.emb_dir})
    print("saved", out / "vqbet.pt")
    if run is not None:
        run.finish()


if __name__ == "__main__":
    main()
