"""VQ-BeT on JEPA latents.

Two stages, following VQ-BeT (Lee et al., 2024):
  1. ``ActionVQVAE``: an MLP encoder/decoder with a residual vector quantizer
     that maps an action block (``frameskip`` consecutive 2D PushT actions,
     flattened to ``action_dim`` = 10) to ``n_layers`` discrete codes.
  2. ``VQBeTPolicy``: a small transformer that reads a history of world-model
     latents ``z_{t-h+1..t}`` plus a goal latent ``z_g`` and predicts the codes
     hierarchically (primary code first, then each residual code conditioned
     on the ones before it) plus a continuous offset.

The policy never sees pixels: it consumes the embeddings of a frozen LeWM
encoder, so it can also be run *inside* the world model (see ``imagine``),
where the next latent comes from the LeWM predictor instead of the encoder.

Kept compatible with torch>=1.12 (no scaled_dot_product_attention).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


def mlp(inp: int, hidden: int, out: int, depth: int = 2, dropout: float = 0.0) -> nn.Sequential:
    layers: list[nn.Module] = []
    d = inp
    for _ in range(depth - 1):
        layers += [nn.Linear(d, hidden), nn.GELU(), nn.Dropout(dropout)]
        d = hidden
    layers.append(nn.Linear(d, out))
    return nn.Sequential(*layers)


# --------------------------------------------------------------------------
# Stage 1: residual VQ action tokenizer
# --------------------------------------------------------------------------
class ResidualVQ(nn.Module):
    """Residual vector quantizer with EMA codebook updates and dead-code reset.

    Codebooks are initialised from the first training batch, so there is no
    separate k-means pass.
    """

    def __init__(
        self,
        dim: int,
        n_layers: int = 2,
        codebook_size: int = 16,
        decay: float = 0.99,
        eps: float = 1e-5,
        dead_threshold: float = 1e-3,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.n_layers = n_layers
        self.codebook_size = codebook_size
        self.decay = decay
        self.eps = eps
        self.dead_threshold = dead_threshold
        self.register_buffer("codebooks", torch.randn(n_layers, codebook_size, dim))
        self.register_buffer("ema_count", torch.ones(n_layers, codebook_size))
        self.register_buffer("ema_sum", self.codebooks.clone())
        self.register_buffer("initialized", torch.tensor(False))

    @torch.no_grad()
    def _init_from(self, x: torch.Tensor) -> None:
        residual = x
        for layer in range(self.n_layers):
            idx = torch.randint(0, residual.size(0), (self.codebook_size,), device=x.device)
            self.codebooks[layer] = residual[idx]
            self.ema_sum[layer] = residual[idx]
            self.ema_count[layer].fill_(1.0)
            residual = residual - self._quantize(residual, layer)[1]
        self.initialized.fill_(True)

    def _quantize(self, residual: torch.Tensor, layer: int) -> tuple[torch.Tensor, torch.Tensor]:
        cb = self.codebooks[layer]
        dist = residual.pow(2).sum(-1, keepdim=True) - 2 * residual @ cb.t() + cb.pow(2).sum(-1)[None]
        idx = dist.argmin(-1)
        return idx, cb[idx]

    @torch.no_grad()
    def _ema_update(self, residual: torch.Tensor, idx: torch.Tensor, layer: int) -> None:
        onehot = F.one_hot(idx, self.codebook_size).type_as(residual)
        count = onehot.sum(0)
        summed = onehot.t() @ residual
        self.ema_count[layer].mul_(self.decay).add_(count, alpha=1 - self.decay)
        self.ema_sum[layer].mul_(self.decay).add_(summed, alpha=1 - self.decay)
        n = self.ema_count[layer].sum()
        smoothed = (self.ema_count[layer] + self.eps) / (n + self.codebook_size * self.eps) * n
        self.codebooks[layer] = self.ema_sum[layer] / smoothed[:, None]
        # restart codes that are (almost) never used with random residuals
        dead = self.ema_count[layer] < self.dead_threshold
        if dead.any():
            ridx = torch.randint(0, residual.size(0), (int(dead.sum()),), device=residual.device)
            self.codebooks[layer][dead] = residual[ridx]
            self.ema_sum[layer][dead] = residual[ridx]
            self.ema_count[layer][dead] = 1.0

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """x: (B, dim) -> (quantized with straight-through grad, codes (B, L), commit loss)."""
        if self.training and not bool(self.initialized):
            self._init_from(x.detach())
        residual = x
        quantized = torch.zeros_like(x)
        codes = []
        for layer in range(self.n_layers):
            idx, q = self._quantize(residual.detach(), layer)
            if self.training:
                self._ema_update(residual.detach(), idx, layer)
                q = self.codebooks[layer][idx]
            quantized = quantized + q
            residual = residual - q
            codes.append(idx)
        commit = F.mse_loss(x, quantized.detach())
        quantized_st = x + (quantized - x).detach()
        return quantized_st, torch.stack(codes, -1), commit

    def codes_to_latent(self, codes: torch.Tensor) -> torch.Tensor:
        """codes: (..., L) long -> (..., dim)."""
        out = 0
        for layer in range(self.n_layers):
            out = out + self.codebooks[layer][codes[..., layer]]
        return out


class ActionVQVAE(nn.Module):
    """Tokenises an action block into ``n_layers`` residual codes."""

    def __init__(
        self,
        action_dim: int = 10,
        latent_dim: int = 64,
        hidden_dim: int = 256,
        n_layers: int = 2,
        codebook_size: int = 16,
        commit_weight: float = 0.25,
    ) -> None:
        super().__init__()
        self.action_dim = action_dim
        self.n_layers = n_layers
        self.codebook_size = codebook_size
        self.commit_weight = commit_weight
        self.encoder = mlp(action_dim, hidden_dim, latent_dim, depth=3)
        self.decoder = mlp(latent_dim, hidden_dim, action_dim, depth=3)
        self.rvq = ResidualVQ(latent_dim, n_layers, codebook_size)

    def forward(self, action: torch.Tensor) -> dict:
        z = self.encoder(action)
        zq, codes, commit = self.rvq(z)
        recon = self.decoder(zq)
        recon_loss = F.mse_loss(recon, action)
        return {
            "recon": recon,
            "codes": codes,
            "recon_loss": recon_loss,
            "commit_loss": commit,
            "loss": recon_loss + self.commit_weight * commit,
        }

    @torch.no_grad()
    def encode_codes(self, action: torch.Tensor) -> torch.Tensor:
        return self.rvq(self.encoder(action))[1]

    def decode_codes(self, codes: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.rvq.codes_to_latent(codes))


# --------------------------------------------------------------------------
# Stage 2: goal-conditioned VQ-BeT head on latents
# --------------------------------------------------------------------------
def focal_loss(logits: torch.Tensor, target: torch.Tensor, gamma: float = 2.0) -> torch.Tensor:
    logp = F.log_softmax(logits, -1).gather(-1, target[:, None]).squeeze(-1)
    return (-(1 - logp.exp()).pow(gamma) * logp).mean()


class VQBeTPolicy(nn.Module):
    """Predicts the next action block from latent history + goal latent.

    Tokens: [goal, z_{t-h+1}, ..., z_t] -> transformer -> last token feature.
    Code heads are hierarchical: head l sees the feature plus one-hots of codes
    0..l-1. The offset head sees the feature plus the chosen code latents.
    """

    def __init__(
        self,
        vqvae: ActionVQVAE,
        emb_dim: int = 192,
        n_hist: int = 3,
        d_model: int = 256,
        depth: int = 4,
        heads: int = 4,
        dropout: float = 0.1,
        offset_weight: float = 100.0,
        secondary_weight: float = 0.5,
        focal_gamma: float = 2.0,
    ) -> None:
        super().__init__()
        self.vqvae = vqvae  # trained in stage 1; stage 2 optimises only the head params
        self.n_hist = n_hist
        self.emb_dim = emb_dim
        self.offset_weight = offset_weight
        self.secondary_weight = secondary_weight
        self.focal_gamma = focal_gamma
        K, L, A = vqvae.codebook_size, vqvae.n_layers, vqvae.action_dim

        self.in_proj = nn.Sequential(nn.LayerNorm(emb_dim), nn.Linear(emb_dim, d_model))
        self.pos = nn.Parameter(torch.zeros(1, n_hist + 1, d_model))  # slot 0 = goal
        nn.init.normal_(self.pos, std=0.02)
        layer = nn.TransformerEncoderLayer(
            d_model, heads, 4 * d_model, dropout, activation="gelu", batch_first=True, norm_first=True
        )
        self.trunk = nn.TransformerEncoder(layer, depth)
        self.out_norm = nn.LayerNorm(d_model)
        self.code_heads = nn.ModuleList(
            [mlp(d_model + l * K, 4 * d_model, K, depth=2) for l in range(L)]
        )
        self.offset_head = mlp(d_model + vqvae.rvq.dim, 4 * d_model, A, depth=3)

    def train(self, mode: bool = True):
        super().train(mode)
        self.vqvae.eval()  # tokenizer stays frozen (EMA codebooks must not move)
        return self

    def features(self, z_hist: torch.Tensor, z_goal: torch.Tensor) -> torch.Tensor:
        """z_hist: (B, h, D) with h <= n_hist (front-padded by repetition); z_goal: (B, D)."""
        z_hist = pad_history(z_hist, self.n_hist)
        tokens = torch.cat([z_goal[:, None], z_hist], 1)
        x = self.in_proj(tokens) + self.pos
        x = self.trunk(x)
        return self.out_norm(x[:, -1])

    def _code_logits(self, h: torch.Tensor, prev_codes: list[torch.Tensor], layer: int) -> torch.Tensor:
        K = self.vqvae.codebook_size
        inp = [h] + [F.one_hot(c, K).type_as(h) for c in prev_codes]
        return self.code_heads[layer](torch.cat(inp, -1))

    def loss(self, z_hist: torch.Tensor, z_goal: torch.Tensor, action: torch.Tensor) -> dict:
        codes = self.vqvae.encode_codes(action)  # (B, L), teacher forcing targets
        h = self.features(z_hist, z_goal)
        out = {}
        code_loss = 0.0
        for layer in range(self.vqvae.n_layers):
            logits = self._code_logits(h, [codes[:, i] for i in range(layer)], layer)
            ce = focal_loss(logits, codes[:, layer], self.focal_gamma)
            w = 1.0 if layer == 0 else self.secondary_weight
            code_loss = code_loss + w * ce
            out[f"code{layer}_loss"] = ce.detach()
            out[f"code{layer}_acc"] = (logits.argmax(-1) == codes[:, layer]).float().mean()
        with torch.no_grad():
            latent = self.vqvae.rvq.codes_to_latent(codes)
            base = self.vqvae.decoder(latent)
        offset = self.offset_head(torch.cat([h, latent], -1))
        pred = base + offset
        offset_loss = F.mse_loss(pred, action)
        out["offset_loss"] = offset_loss.detach()
        out["action_mse"] = offset_loss.detach()
        out["loss"] = code_loss + self.offset_weight * offset_loss
        return out

    @torch.no_grad()
    def sample(
        self,
        z_hist: torch.Tensor,
        z_goal: torch.Tensor,
        temperature: float = 1.0,
        greedy: bool = False,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Returns an action block (B, action_dim) in normalised action space."""
        h = self.features(z_hist, z_goal)
        codes: list[torch.Tensor] = []
        for layer in range(self.vqvae.n_layers):
            logits = self._code_logits(h, codes, layer)
            if greedy or temperature <= 0:
                c = logits.argmax(-1)
            else:
                probs = F.softmax(logits.float() / temperature, -1)
                c = torch.multinomial(probs, 1, generator=generator).squeeze(-1)
            codes.append(c)
        codes_t = torch.stack(codes, -1)
        latent = self.vqvae.rvq.codes_to_latent(codes_t)
        return self.vqvae.decoder(latent) + self.offset_head(torch.cat([h, latent], -1))


def pad_history(z_hist: torch.Tensor, n: int) -> torch.Tensor:
    """Keep the last ``n`` steps; if fewer, repeat the oldest one at the front."""
    if z_hist.size(1) >= n:
        return z_hist[:, -n:]
    pad = z_hist[:, :1].expand(-1, n - z_hist.size(1), -1)
    return torch.cat([pad, z_hist], 1)


# --------------------------------------------------------------------------
# Imagination: run the policy inside the LeWM world model
# --------------------------------------------------------------------------
@torch.no_grad()
def imagine(
    wm: nn.Module,
    policy: VQBeTPolicy,
    emb_ctx: torch.Tensor,
    act_past: torch.Tensor,
    z_goal: torch.Tensor,
    horizon: int,
    temperature: float = 1.0,
    greedy: bool = False,
    wm_history: int = 3,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Autoregressively sample a plan: a_k ~ pi(z_{<=k}, z_g); z_{k+1} = pred(z, a).

    emb_ctx: (M, Hc, D) encoded context frames; act_past: (M, Hc-1, A) executed
    blocks between them; z_goal: (M, D). Mirrors ``LeWM.rollout`` indexing.
    Returns (plan (M, horizon, A), latents (M, Hc + horizon, D)).
    """
    emb_list = list(emb_ctx.unbind(1))
    acts = list(act_past.unbind(1))
    plan = []
    for k in range(horizon):
        z_hist = torch.stack(emb_list, 1)
        a = policy.sample(z_hist, z_goal, temperature=temperature, greedy=greedy, generator=generator)
        a = a.to(emb_ctx.dtype)
        acts.append(a)
        plan.append(a)
        n = len(emb_list)
        lo = max(0, n - wm_history)
        act_emb = wm.action_encoder(torch.stack(acts[lo:n], 1))
        z_next = wm.predict(torch.stack(emb_list[lo:], 1), act_emb)[:, -1]
        emb_list.append(z_next)
    return torch.stack(plan, 1), torch.stack(emb_list, 1)
