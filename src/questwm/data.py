"""GPU-resident sampler over pre-computed embeddings (see scripts/embed_dataset.py).

One sample = (z_hist (h, D), z_goal (D), action_block (fs * 2)) where
  * z_hist are the frames t - fs*(h-1), ..., t (clamped to the episode start,
    which matches ``pad_history`` at inference time),
  * the action block is the ``fs`` z-scored actions a_t .. a_{t+fs-1},
    flattened exactly like stable-worldmodel's frameskip blocks,
  * the goal is frame t + g with g ~ U{goal_min, goal_max} env steps,
    clipped to the last frame of the episode (hindsight relabelling).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch


class EmbeddingSampler:
    def __init__(
        self,
        emb_dir: str | Path,
        frameskip: int = 5,
        n_hist: int = 3,
        goal_min: int = 1,
        goal_max: int = 60,
        val_frac: float = 0.05,
        split: str = "train",
        device: str = "cuda",
        seed: int = 0,
    ) -> None:
        d = Path(emb_dir)
        self.meta = json.loads((d / "meta.json").read_text())
        ep_len = np.load(d / "ep_len.npy").astype(np.int64)
        ep_off = np.load(d / "ep_offset.npy").astype(np.int64)

        rng = np.random.default_rng(1234)  # fixed episode split, independent of seed
        perm = rng.permutation(len(ep_len))
        n_val = max(1, int(round(val_frac * len(ep_len))))
        eps = np.sort(perm[:n_val] if split == "val" else perm[n_val:])

        self.device = device
        self.fs, self.h = frameskip, n_hist
        self.goal_min, self.goal_max = goal_min, goal_max
        self.emb = torch.from_numpy(np.load(d / "emb.npy")).to(device)
        self.act = torch.from_numpy(np.load(d / "action.npy")).to(device)
        self.dim = self.emb.size(1)

        # valid start indices t (global): need t + fs <= episode end (action block)
        # and at least one future frame for the goal.
        starts, ep_first, ep_last = [], [], []
        for e in eps:
            L, o = ep_len[e], ep_off[e]
            n_valid = L - frameskip
            if n_valid <= 0:
                continue
            idx = np.arange(o, o + n_valid)
            starts.append(idx)
            ep_first.append(np.full(n_valid, o))
            ep_last.append(np.full(n_valid, o + L - 1))
        self.t = torch.from_numpy(np.concatenate(starts)).to(device)
        self.first = torch.from_numpy(np.concatenate(ep_first)).to(device)
        self.last = torch.from_numpy(np.concatenate(ep_last)).to(device)
        self.gen = torch.Generator(device=device).manual_seed(seed)
        self.n_episodes = len(eps)

    def __len__(self) -> int:
        return self.t.numel()

    def action_blocks(self, t: torch.Tensor) -> torch.Tensor:
        idx = t[:, None] + torch.arange(self.fs, device=self.device)[None]
        return self.act[idx].reshape(t.numel(), -1)

    def sample(self, batch_size: int) -> dict:
        i = torch.randint(0, len(self), (batch_size,), device=self.device, generator=self.gen)
        t, first, last = self.t[i], self.first[i], self.last[i]
        offs = torch.arange(self.h - 1, -1, -1, device=self.device) * self.fs  # (h,) oldest first
        hist_idx = torch.maximum(t[:, None] - offs[None], first[:, None])
        g = torch.randint(self.goal_min, self.goal_max + 1, (batch_size,), device=self.device, generator=self.gen)
        goal_idx = torch.minimum(t + g, last)
        return {
            "z_hist": self.emb[hist_idx].float(),
            "z_goal": self.emb[goal_idx].float(),
            "action": self.action_blocks(t),
        }

    def sample_actions(self, batch_size: int) -> torch.Tensor:
        i = torch.randint(0, len(self), (batch_size,), device=self.device, generator=self.gen)
        return self.action_blocks(self.t[i])
