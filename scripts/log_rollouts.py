"""Upload labelled success / failure rollout videos of finished evals to W&B.

Each eval folder holds result.json and env_<i>.mp4 (panels: agent | dataset | goal);
episode_successes[i] says whether env i reached the goal pose. Nothing is re-run.

Usage:
  python scripts/log_rollouts.py --results $DRIVE/results --tags m2p_prior64_ref3 m1_policy_greedy
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--tags", nargs="+", required=True)
    ap.add_argument("--n_success", type=int, default=6)
    ap.add_argument("--n_failure", type=int, default=3)
    ap.add_argument("--wandb_project", default="quest-wm")
    args = ap.parse_args()

    import wandb

    for tag in args.tags:
        d = Path(args.results) / tag
        r = json.loads((d / "result.json").read_text())
        succ = [bool(s) for s in r["metrics"]["episode_successes"]]
        ok = [i for i, s in enumerate(succ) if s]
        bad = [i for i, s in enumerate(succ) if not s]
        print(f"{tag}: {len(ok)}/{len(succ)} successful | successes {ok} | failures {bad}")
        if not list(d.glob("env_*.mp4")):
            print("  no videos (run was made with --no_video); skipping upload")
            continue
        run = wandb.init(project=args.wandb_project, name=f"rollouts/{tag}", job_type="rollouts",
                         config={"tag": tag, "success_rate": r["metrics"]["success_rate"]})
        run.log({"episodes": wandb.Table(columns=["env", "success"], data=[[i, s] for i, s in enumerate(succ)])})
        for kind, ids in (("success", ok[:args.n_success]), ("failure", bad[:args.n_failure])):
            for i in ids:
                mp4 = d / f"env_{i}.mp4"
                if mp4.exists():
                    run.log({f"{kind}/env{i}": wandb.Video(str(mp4), format="mp4",
                                                          caption=f"{tag} env {i}: {kind}")})
        run.finish()


if __name__ == "__main__":
    main()
