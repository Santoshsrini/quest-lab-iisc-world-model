"""Pre-compute frozen-encoder embeddings for every frame of the PushT dataset.

The LeWM encoder is frozen for VQ-BeT training (M1/M2), so we encode the
dataset once and train VQ-BeT on 192-d vectors instead of images.

Outputs (in --out_dir):
  emb.npy        (N, D) float16   per-frame embeddings
  action.npy     (N, 2) float32   z-scored per-step actions (NaN -> 0)
  state.npy      (N, S) float32   raw env state (for probing)
  ep_len.npy, ep_offset.npy       episode layout (same as the .h5)
  meta.json                       encoder name, action mean/std, shapes

Usage (Colab):
  python scripts/embed_dataset.py --h5 /content/data/datasets/pusht_expert_train.h5 \
      --encoder lewm --out_dir /content/drive/MyDrive/quest_wm/embeddings/lewm
"""

from __future__ import annotations

import argparse
import json
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import h5py
import numpy as np
import torch
import torch.nn.functional as F

try:
    import hdf5plugin  # noqa: F401  (registers compression filters used by swm)
except ImportError:
    pass

IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


from questwm.encoders import build_encoder  # noqa: E402


def preprocess(u8: torch.Tensor, size: int) -> torch.Tensor:
    x = u8.permute(0, 3, 1, 2).float().div_(255.0)
    if x.shape[-1] != size or x.shape[-2] != size:
        x = F.interpolate(x, size=(size, size), mode="bilinear", antialias=True, align_corners=False)
    return (x - IMAGENET_MEAN.to(x.device)) / IMAGENET_STD.to(x.device)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--h5", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--encoder", default="lewm", choices=["lewm", "resnet18", "dinov2"])
    ap.add_argument("--img_size", type=int, default=224)
    ap.add_argument("--chunk", type=int, default=1024)
    ap.add_argument("--max_episodes", type=int, default=0, help="0 = all")
    ap.add_argument("--work_dir", default="/content/emb_work", help="local scratch dir")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    # Write everything to fast local disk, then copy to out_dir (Drive) at the end:
    # random-access memmap writes on the Drive FUSE mount are slow/unreliable.
    # meta.json is copied last, so its presence on Drive marks a complete run.
    final = Path(args.out_dir)
    out = Path(args.work_dir) / final.name
    out.mkdir(parents=True, exist_ok=True)
    f = h5py.File(args.h5, "r")
    print("h5 keys:", {k: (f[k].shape, f[k].dtype) for k in f.keys()})

    ep_len, ep_off = f["ep_len"][:], f["ep_offset"][:]
    if args.max_episodes:
        ep_len, ep_off = ep_len[: args.max_episodes], ep_off[: args.max_episodes]
    n_total = int(ep_off[-1] + ep_len[-1])
    # re-pack episodes contiguously (they already are in swm files; assert it)
    assert ep_off[0] == 0 and np.all(ep_off[1:] == np.cumsum(ep_len)[:-1]), "non-contiguous episodes"

    # actions: z-score with stats over non-NaN rows (same as eval StandardScaler)
    act = f["action"][:n_total].astype(np.float32)
    valid = ~np.isnan(act).any(1)
    mean, std = act[valid].mean(0), act[valid].std(0)
    act_n = np.nan_to_num((act - mean) / std, nan=0.0).astype(np.float32)
    np.save(out / "action.npy", act_n)
    if "state" in f:
        np.save(out / "state.npy", f["state"][:n_total].astype(np.float32))
    np.save(out / "ep_len.npy", ep_len)
    np.save(out / "ep_offset.npy", ep_off)

    enc, dim = build_encoder(args.encoder, args.device)
    emb = np.lib.format.open_memmap(out / "emb.npy", mode="w+", dtype=np.float16, shape=(n_total, dim))
    pix = f["pixels"]
    starts = list(range(0, n_total, args.chunk))
    read = lambda s: pix[s : min(s + args.chunk, n_total)]  # noqa: E731

    t0 = time.time()
    use_amp = args.device == "cuda"
    with ThreadPoolExecutor(max_workers=2) as pool, torch.inference_mode():
        fut = pool.submit(read, starts[0])
        for i, s in enumerate(starts):
            u8 = fut.result()
            if i + 1 < len(starts):
                fut = pool.submit(read, starts[i + 1])
            x = torch.from_numpy(np.ascontiguousarray(u8)).to(args.device, non_blocking=True)
            x = preprocess(x, args.img_size)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                z = enc(x)
            emb[s : s + len(u8)] = z.float().cpu().numpy().astype(np.float16)
            if i % 50 == 0:
                done = s + len(u8)
                rate = done / (time.time() - t0)
                print(f"{done}/{n_total} frames  {rate:.0f} fr/s  eta {(n_total - done) / rate / 60:.1f} min", flush=True)
    emb.flush()

    meta = {
        "encoder": args.encoder,
        "dim": dim,
        "n_frames": n_total,
        "n_episodes": int(len(ep_len)),
        "action_mean": mean.tolist(),
        "action_std": std.tolist(),
        "img_size": args.img_size,
        "h5": str(args.h5),
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    print("encoded in", round((time.time() - t0) / 60, 1), "min; copying to", final, flush=True)
    final.mkdir(parents=True, exist_ok=True)
    files = sorted(p for p in out.iterdir() if p.name != "meta.json") + [out / "meta.json"]
    for p in files:
        shutil.copyfile(p, final / p.name)
    print("done ->", final)


if __name__ == "__main__":
    main()
