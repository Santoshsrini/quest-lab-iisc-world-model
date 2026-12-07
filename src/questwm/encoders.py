"""Frozen observation encoders shared by embedding pre-computation and evaluation.

Every encoder takes ImageNet-normalised images (B, 3, 224, 224) and returns
(B, D) features, so features computed offline (scripts/embed_dataset.py) and
online (VQBeTPriorSolver with ``feat_encoder``) match exactly.
"""

from __future__ import annotations

import torch


def build_encoder(name: str, device: str):
    """Returns (encode_fn, dim)."""
    if name == "lewm":
        import stable_worldmodel as swm

        wm = swm.wm.utils.load_pretrained("quentinll/lewm-pusht").to(device).eval()

        def enc(x: torch.Tensor) -> torch.Tensor:
            return wm.encode({"pixels": x[:, None]})["emb"][:, 0]

        return enc, 192
    if name == "resnet18":
        import torchvision

        net = torchvision.models.resnet18(weights="IMAGENET1K_V1")
        net.fc = torch.nn.Identity()
        return net.to(device).eval(), 512
    if name == "dinov2":
        net = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14")
        return net.to(device).eval(), 384
    raise ValueError(f"unknown encoder {name}")
