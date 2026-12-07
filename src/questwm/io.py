"""Save/load a trained VQ-BeT (tokenizer + policy) as one self-describing file."""

from __future__ import annotations

from pathlib import Path

import torch

from questwm.vqbet import ActionVQVAE, VQBeTPolicy


def build_vqbet(cfg: dict) -> VQBeTPolicy:
    vq = ActionVQVAE(
        action_dim=cfg["action_dim"],
        latent_dim=cfg["vq_latent_dim"],
        hidden_dim=cfg["vq_hidden_dim"],
        n_layers=cfg["vq_layers"],
        codebook_size=cfg["codebook_size"],
    )
    return VQBeTPolicy(
        vq,
        emb_dim=cfg["emb_dim"],
        n_hist=cfg["n_hist"],
        d_model=cfg["d_model"],
        depth=cfg["depth"],
        heads=cfg["heads"],
        dropout=cfg["dropout"],
        offset_weight=cfg["offset_weight"],
        secondary_weight=cfg["secondary_weight"],
    )


def save_vqbet(path: str | Path, policy: VQBeTPolicy, cfg: dict, extra: dict | None = None) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"cfg": cfg, "state_dict": policy.state_dict(), **(extra or {})}, path)


def load_vqbet(path: str | Path, device: str = "cpu") -> tuple[VQBeTPolicy, dict]:
    ckpt = torch.load(path, map_location="cpu")
    policy = build_vqbet(ckpt["cfg"])
    policy.load_state_dict(ckpt["state_dict"])
    return policy.to(device).eval(), ckpt
