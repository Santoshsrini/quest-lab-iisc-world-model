"""Planning solvers that use VQ-BeT as a learned, multimodal proposal prior.

Drop-in replacements for ``stable_worldmodel.planning.solver.CEMSolver``: they
implement the same ``Solver`` protocol (``configure``/``solve``/``action_dim``/
``horizon``/``n_envs``) and score candidates with the same ``Costable``
(``ShootingCostEvaluator(LeWM, GoalMSE)``), so results are directly comparable
with the LeWM + CEM baseline.

Modes (all through ``VQBeTPriorSolver``):
  * policy only (M1):  num_samples=1, greedy=True, n_refine=0 -> no scoring.
  * prior sampling (M2): num_samples=N, sample N imagined plans, keep the one
    whose final predicted latent is closest to the goal latent.
  * prior + CEM refine (M2+): after prior sampling, run ``n_refine`` CEM
    iterations whose initial elites are the best prior samples.
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np
import torch

from questwm.vqbet import VQBeTPolicy, imagine


def _expand(info_dict: dict, n: int, device, dtype) -> dict:
    """(B, ...) -> (B, n, ...) for tensors/arrays, as CEMSolver does."""
    out = {}
    for k, v in info_dict.items():
        if torch.is_tensor(v):
            tgt = dtype if v.is_floating_point() else None
            v = v.to(device=device, dtype=tgt)
            out[k] = v.unsqueeze(1).expand(v.size(0), n, *v.shape[1:])
        elif isinstance(v, np.ndarray):
            out[k] = np.repeat(v[:, None], n, axis=1)
        else:
            out[k] = v
    return out


class VQBeTPriorSolver:
    def __init__(
        self,
        cost: Any,
        policy: VQBeTPolicy,
        num_samples: int = 64,
        temperature: float = 1.0,
        greedy: bool = False,
        include_greedy: bool = True,
        n_refine: int = 0,
        refine_samples: int = 64,
        topk: int = 8,
        min_std: float = 0.05,
        wm_history: int = 3,
        device: str = "cuda",
        seed: int = 0,
        verbose: bool = False,
        feat_encoder=None,
    ) -> None:
        # feat_encoder: optional (B,3,H,W)->(B,D) encoder for a policy trained on
        # non-LeWM features (baseline B1). Policy-only: no imagination/scoring.
        self.feat_encoder = feat_encoder
        self.cost = cost
        self.policy = policy.to(device).eval()
        self.num_samples = num_samples
        self.temperature = temperature
        self.greedy = greedy
        self.include_greedy = include_greedy
        self.n_refine = n_refine
        self.refine_samples = refine_samples
        self.topk = topk
        self.min_std = min_std
        self.wm_history = wm_history
        self.device = device
        self.verbose = verbose
        self.gen = torch.Generator(device=device).manual_seed(seed)
        self.solve_times: list[float] = []
        try:
            self._dtype = next(cost.parameters()).dtype
        except (AttributeError, StopIteration):
            self._dtype = torch.float32

    # ---- Solver protocol -------------------------------------------------
    def configure(self, *, action_space: Any, n_envs: int, config: Any) -> None:
        self._action_space = action_space
        self._n_envs = n_envs
        self._config = config
        self._action_dim = int(np.prod(action_space.shape[1:]))

    @property
    def n_envs(self) -> int:
        return self._n_envs

    @property
    def action_dim(self) -> int:
        return self._action_dim * self._config.action_block

    @property
    def horizon(self) -> int:
        return self._config.horizon

    def __call__(self, *args, **kwargs) -> dict:
        return self.solve(*args, **kwargs)

    # ---- helpers ---------------------------------------------------------
    @property
    def wm(self):
        return self.cost.model

    def _encode(self, pixels: torch.Tensor) -> torch.Tensor:
        return self.wm.encode({"pixels": pixels.to(self.device, self._dtype)})["emb"]

    def _score(self, info_dict: dict, emb_ctx, z_goal_seq, candidates: torch.Tensor) -> torch.Tensor:
        """candidates (B, S, H, A) -> cost (B, S) using the shared Costable."""
        S = candidates.size(1)
        infos = _expand(info_dict, S, self.device, self._dtype)
        # pre-populate cached embeddings so the evaluator does not re-encode
        infos["emb"] = emb_ctx.unsqueeze(1).expand(-1, S, -1, -1)
        infos["goal_emb"] = z_goal_seq
        return self.cost.get_cost(infos, candidates.to(self._dtype))

    # ---- main ------------------------------------------------------------
    @torch.inference_mode()
    def solve(self, info_dict: dict, init_action: torch.Tensor | None = None) -> dict:
        t0 = time.time()
        B = len(next(iter(info_dict.values())))
        H, A = self.horizon, self.action_dim

        pixels = info_dict["pixels"]  # (B, Hc, C, h, w)
        if self.feat_encoder is not None:
            # B1: policy on external features, executed open-loop for the horizon
            flat = lambda x: x.to(self.device, torch.float32).flatten(0, 1)  # noqa: E731
            z_ctx = self.feat_encoder(flat(pixels)).float().view(B, pixels.size(1), -1)
            z_g = self.feat_encoder(flat(info_dict["goal"])).float().view(B, -1, z_ctx.size(-1))[:, -1]
            a = self.policy.sample(z_ctx, z_g, temperature=self.temperature, greedy=self.greedy, generator=self.gen)
            self.solve_times.append(time.time() - t0)
            return {"actions": a[:, None].expand(B, H, A).float().cpu()}

        emb_ctx = self._encode(pixels)  # (B, Hc, D)
        z_goal_seq = self._encode(info_dict["goal"])  # (B, 1, D)
        z_goal = z_goal_seq[:, -1]
        act_past = info_dict.get("action_history")
        if act_past is None:
            act_past = emb_ctx.new_zeros(B, emb_ctx.size(1) - 1, A)
        act_past = act_past.to(self.device, self._dtype)

        N = self.num_samples
        rep = lambda x: x.repeat_interleave(N, 0)  # noqa: E731
        plans, _ = imagine(
            self.wm, self.policy, rep(emb_ctx), rep(act_past), rep(z_goal), H,
            temperature=self.temperature, greedy=self.greedy,
            wm_history=self.wm_history, generator=self.gen,
        )
        plans = plans.view(B, N, H, A)
        if self.include_greedy and not self.greedy and N > 1:
            g, _ = imagine(self.wm, self.policy, emb_ctx, act_past, z_goal, H, greedy=True,
                           wm_history=self.wm_history)
            plans[:, 0] = g

        out: dict = {}
        if N == 1 and self.n_refine == 0:
            best = plans[:, 0]
        else:
            costs = self._score(info_dict, emb_ctx, z_goal_seq, plans)
            cand, cand_cost = plans, costs
            for _ in range(self.n_refine):
                k = min(self.topk, cand.size(1))
                vals, idx = torch.topk(cand_cost, k, dim=1, largest=False)
                elites = cand[torch.arange(B, device=self.device)[:, None], idx]
                mean, std = elites.mean(1), elites.std(1, unbiased=False).clamp_min(self.min_std)
                noise = torch.randn(B, self.refine_samples, H, A, device=self.device,
                                    dtype=mean.dtype, generator=self.gen)
                new = mean[:, None] + std[:, None] * noise
                new_cost = self._score(info_dict, emb_ctx, z_goal_seq, new)
                cand = torch.cat([elites, new], 1)
                cand_cost = torch.cat([vals, new_cost], 1)
            best_idx = cand_cost.argmin(1)
            best = cand[torch.arange(B, device=self.device), best_idx]
            out["costs"] = cand_cost.min(1).values.float().cpu().tolist()

        dt = time.time() - t0
        self.solve_times.append(dt)
        if self.verbose:
            print(f"VQBeTPrior solve: B={B} N={N} refine={self.n_refine} {dt:.3f}s")
        out["actions"] = best.detach().float().cpu()
        return out


class TimedSolver:
    """Wraps any solver to record wall-clock time per ``solve()`` call.

    The ``Solver`` protocol members are defined explicitly (not via
    ``__getattr__``): since Python 3.12, ``isinstance`` against a
    runtime-checkable Protocol uses static attribute lookup and would not see
    delegated attributes.
    """

    def __init__(self, solver: Any) -> None:
        self._s = solver
        self.times: list[float] = []

    def configure(self, *, action_space: Any, n_envs: int, config: Any) -> None:
        self._s.configure(action_space=action_space, n_envs=n_envs, config=config)

    @property
    def n_envs(self) -> int:
        return self._s.n_envs

    @property
    def action_dim(self) -> int:
        return self._s.action_dim

    @property
    def horizon(self) -> int:
        return self._s.horizon

    def __call__(self, *a, **kw) -> dict:
        return self.solve(*a, **kw)

    def solve(self, *a, **kw) -> dict:
        cuda = torch.cuda.is_available()
        if cuda:
            torch.cuda.synchronize()
        t = time.time()
        out = self._s.solve(*a, **kw)
        if cuda:
            torch.cuda.synchronize()
        self.times.append(time.time() - t)
        return out
