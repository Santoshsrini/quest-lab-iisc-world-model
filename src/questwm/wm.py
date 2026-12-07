"""Load the pretrained LeWM world model robustly across `transformers` versions.

The HF checkpoint (quentinll/lewm-pusht) was saved with transformers 4.x, where
the ViT encoder's keys look like ``encoder.encoder.layer.{i}.attention.attention.query``.
transformers 5.x renamed them (``encoder.layers.{i}.attention.q_proj`` ...).
We pin transformers<5 on Colab; this loader additionally remaps the keys if a
newer version is installed anyway.
"""

from __future__ import annotations

import logging
import re

import torch

log = logging.getLogger(__name__)

# old (transformers 4.x) -> new (5.x) ViT parameter names
_V4_TO_V5 = [
    (r"encoder\.encoder\.layer\.(\d+)\.attention\.attention\.query\.", r"encoder.layers.\1.attention.q_proj."),
    (r"encoder\.encoder\.layer\.(\d+)\.attention\.attention\.key\.", r"encoder.layers.\1.attention.k_proj."),
    (r"encoder\.encoder\.layer\.(\d+)\.attention\.attention\.value\.", r"encoder.layers.\1.attention.v_proj."),
    (r"encoder\.encoder\.layer\.(\d+)\.attention\.output\.dense\.", r"encoder.layers.\1.attention.o_proj."),
    (r"encoder\.encoder\.layer\.(\d+)\.intermediate\.dense\.", r"encoder.layers.\1.mlp.fc1."),
    (r"encoder\.encoder\.layer\.(\d+)\.output\.dense\.", r"encoder.layers.\1.mlp.fc2."),
    (r"encoder\.encoder\.layer\.(\d+)\.layernorm_(before|after)\.", r"encoder.layers.\1.layernorm_\2."),
]


def remap_vit_keys(state_dict: dict, target_keys: set[str]) -> dict:
    out = {}
    for k, v in state_dict.items():
        nk = k
        if k not in target_keys:
            for pat, rep in _V4_TO_V5:
                nk2 = re.sub(pat, rep, k)
                if nk2 != k:
                    nk = nk2
                    break
        out[nk] = v
    return out


def load_lewm(name: str = "quentinll/lewm-pusht", device: str = "cuda"):
    """Pretrained LeWM in eval mode, frozen."""
    from hydra.utils import instantiate
    from stable_worldmodel.data import get_cache_dir
    from stable_worldmodel.wm import utils as wmu

    try:
        model = wmu.load_pretrained(name)
    except RuntimeError as e:
        if "state_dict" not in str(e):
            raise
        log.warning("LeWM key mismatch (newer transformers?) -> remapping ViT keys")
        ckpt_path, config = wmu._resolve(name, get_cache_dir(sub_folder="checkpoints"))
        model = instantiate(config)
        sd = torch.load(ckpt_path, map_location="cpu")
        sd = remap_vit_keys(sd, set(model.state_dict().keys()))
        model.load_state_dict(sd, strict=True)
    model = model.to(device).eval()
    model.requires_grad_(False)
    return model
