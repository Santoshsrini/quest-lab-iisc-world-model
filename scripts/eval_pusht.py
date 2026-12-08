"""Goal-conditioned PushT evaluation (LeWM protocol) with swappable planners.

Protocol (identical to stable-worldmodel scripts/plan/eval_wm.py / LeWM paper):
50 start states sampled from the dataset (seed 42), goal = state 25 env steps
later in the same episode, 50-step budget, frameskip/action block 5.

Methods:
  --solver cem                        M0: LeWM + CEM (300 samples x 30 iters)
  --solver vqbet --num_samples 1 --greedy --receding_horizon 1
                                      M1: VQ-BeT policy on LeWM latents
  --solver vqbet --num_samples N [--n_refine k]
                                      M2: LeWM planning with VQ-BeT prior
  --solver random                     sanity floor

Example:
  python scripts/eval_pusht.py --solver vqbet --vqbet_ckpt $CKPT/vqbet.pt \
      --num_samples 64 --tag m2_n64 --out_dir $DRIVE/results
"""

from __future__ import annotations

import os

os.environ.setdefault("MUJOCO_GL", "egl")

import argparse
import json
import time
from pathlib import Path

import numpy as np
import stable_pretraining as spt
import torch
from sklearn import preprocessing
from torchvision.transforms import v2 as transforms

from questwm.solver import TimedSolver

import stable_worldmodel as swm


def get_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--solver", default="cem", choices=["cem", "vqbet", "random"])
    ap.add_argument("--tag", required=True, help="name of this run in results/W&B")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--wm", default="quentinll/lewm-pusht", help="load_pretrained name")
    ap.add_argument("--vqbet_ckpt", default=None)
    ap.add_argument("--dataset", default="pusht_expert_train.h5")
    ap.add_argument("--num_eval", type=int, default=50)
    ap.add_argument("--goal_offset", type=int, default=25)
    ap.add_argument("--eval_budget", type=int, default=50)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--horizon", type=int, default=5)
    ap.add_argument("--receding_horizon", type=int, default=5)
    ap.add_argument("--history_len", type=int, default=1)
    ap.add_argument("--action_block", type=int, default=5)
    # CEM
    ap.add_argument("--cem_samples", type=int, default=300)
    ap.add_argument("--cem_steps", type=int, default=30)
    ap.add_argument("--cem_topk", type=int, default=30)
    # VQ-BeT prior
    ap.add_argument("--num_samples", type=int, default=64)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--greedy", action="store_true")
    ap.add_argument("--n_refine", type=int, default=0)
    ap.add_argument("--refine_samples", type=int, default=64)
    ap.add_argument("--topk", type=int, default=8)
    ap.add_argument("--policy_encoder", default=None, choices=[None, "resnet18", "dinov2"],
                    help="B1: VQ-BeT trained on these features instead of LeWM latents (policy only)")
    ap.add_argument("--no_video", action="store_true")
    ap.add_argument("--n_videos", type=int, default=4, help="successful rollouts to upload to W&B (plus half as many failures)")
    ap.add_argument("--no_wandb", action="store_true")
    ap.add_argument("--wandb_project", default="quest-wm")
    return ap.parse_args()


def img_transform(size: int = 224):
    return transforms.Compose([
        transforms.ToImage(),
        transforms.ToDtype(torch.float32, scale=True),
        transforms.Normalize(**spt.data.dataset_stats.ImageNet),
        transforms.Resize(size=size),
    ])


def episode_col(ds) -> str:
    names = set(ds.column_names) | set(getattr(ds, "_schema_names", ()))
    return "episode_idx" if "episode_idx" in names else "ep_idx"


def main():
    args = get_args()
    out_dir = Path(args.out_dir) / args.tag
    out_dir.mkdir(parents=True, exist_ok=True)

    world = swm.World(env_name="swm/PushT-v1", num_envs=args.num_eval,
                      max_episode_steps=2 * args.eval_budget, image_shape=(224, 224))
    transform = {"pixels": img_transform(), "goal": img_transform()}

    keys = ["action", "proprio", "state"]
    dataset = swm.data.load_dataset(args.dataset, keys_to_cache=keys)
    col = episode_col(dataset)
    process = {}
    for k in keys:
        data = dataset.get_col_data(k)
        data = data[~np.isnan(data).any(axis=1)]
        process[k] = preprocessing.StandardScaler().fit(data)
        if k != "action":
            process[f"goal_{k}"] = process[k]

    timed = None
    if args.solver == "random":
        policy = swm.policy.RandomPolicy()
    else:
        from questwm.wm import load_lewm

        model = load_lewm(args.wm, "cuda")
        model.interpolate_pos_encoding = True
        cost = swm.planning.ShootingCostEvaluator(model, swm.planning.GoalMSE())
        if args.solver == "cem":
            solver = swm.planning.solver.CEMSolver(
                cost=cost, batch_size=args.num_eval, num_samples=args.cem_samples, var_scale=1.0,
                n_steps=args.cem_steps, topk=args.cem_topk, device="cuda", seed=args.seed)
        else:
            from questwm.io import load_vqbet
            from questwm.solver import VQBeTPriorSolver

            vqbet, _ = load_vqbet(args.vqbet_ckpt, "cuda")
            feat = None
            if args.policy_encoder:
                from questwm.encoders import build_encoder

                feat, _ = build_encoder(args.policy_encoder, "cuda")
            solver = VQBeTPriorSolver(
                feat_encoder=feat,
                cost=cost, policy=vqbet, num_samples=args.num_samples, temperature=args.temperature,
                greedy=args.greedy, n_refine=args.n_refine, refine_samples=args.refine_samples,
                topk=args.topk, wm_history=getattr(model.predictor, "num_frames", 3),
                device="cuda", seed=args.seed)
        timed = TimedSolver(solver)
        cfg = swm.PlanConfig(horizon=args.horizon, receding_horizon=args.receding_horizon,
                             history_len=args.history_len, action_block=args.action_block)
        policy = swm.policy.WorldModelPolicy(solver=timed, config=cfg, process=process, transform=transform)

    # ---- sample start states exactly like eval_wm.py ----
    ep_ids = np.unique(dataset.get_col_data(col))
    ep_col, step_col = dataset.get_col_data(col), dataset.get_col_data("step_idx")
    ep_len = np.array([step_col[ep_col == e].max() + 1 for e in ep_ids])
    max_start = dict(zip(ep_ids, ep_len - args.goal_offset - 1))
    valid = np.nonzero(step_col <= np.array([max_start[e] for e in ep_col]))[0]
    rng = np.random.default_rng(args.seed)
    rows = np.sort(valid[rng.choice(len(valid), size=args.num_eval, replace=False)])
    eval_eps, eval_start = ep_col[rows], step_col[rows]

    world.set_policy(policy)
    t0 = time.time()
    metrics = world.evaluate(
        dataset=dataset, start_steps=eval_start.tolist(), goal_offset=args.goal_offset,
        eval_budget=args.eval_budget, episodes_idx=eval_eps.tolist(),
        callables=[{"method": "_set_state", "args": {"state": {"value": "state"}}},
                   {"method": "_set_goal_state", "args": {"goal_state": {"value": "goal_state"}}}],
        video=None if args.no_video else out_dir,
    )
    wall = time.time() - t0

    result = {
        "tag": args.tag,
        "args": vars(args),
        "metrics": {k: (v.tolist() if hasattr(v, "tolist") else v) for k, v in metrics.items()},
        "eval_wall_s": wall,
        "solve_time_mean_s": float(np.mean(timed.times)) if timed and timed.times else None,
        "n_solves": len(timed.times) if timed else 0,
    }
    print(json.dumps({k: v for k, v in result.items() if k != "args"}, indent=2, default=str))
    (out_dir / "result.json").write_text(json.dumps(result, indent=2, default=str))

    if not args.no_wandb:
        import wandb

        run = wandb.init(project=args.wandb_project, name=f"eval/{args.tag}", job_type="eval", config=vars(args))
        flat = {f"eval/{k}": v for k, v in result["metrics"].items() if np.isscalar(v)}
        flat.update({"eval/solve_time_mean_s": result["solve_time_mean_s"], "eval/wall_s": wall})
        run.log(flat)
        succ = list(result["metrics"].get("episode_successes", []))
        run.log({"eval/episodes": wandb.Table(columns=["env", "success"],
                                              data=[[i, bool(s)] for i, s in enumerate(succ)])})
        # videos are env_<i>.mp4 (panels: agent | dataset | goal); log labelled successes + failures
        ok = [i for i, s in enumerate(succ) if s][:args.n_videos]
        bad = [i for i, s in enumerate(succ) if not s][:max(1, args.n_videos // 2)]
        for kind, ids in (("success", ok), ("failure", bad)):
            for i in ids:
                mp4 = out_dir / f"env_{i}.mp4"
                if mp4.exists():
                    run.log({f"video/{kind}_env{i}": wandb.Video(str(mp4), format="mp4",
                                                                 caption=f"{args.tag} env {i}: {kind}")})
        run.finish()


if __name__ == "__main__":
    main()
