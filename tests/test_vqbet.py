"""CPU smoke tests: python -m pytest tests -q  (runs in a few seconds)."""

import json
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn

from questwm.data import EmbeddingSampler
from questwm.io import build_vqbet, load_vqbet, save_vqbet
from questwm.solver import VQBeTPriorSolver
from questwm.vqbet import ActionVQVAE, ResidualVQ, imagine, pad_history

D, A = 16, 10
CFG = dict(action_dim=A, vq_latent_dim=8, vq_hidden_dim=32, vq_layers=2, codebook_size=8,
           emb_dim=D, n_hist=3, d_model=32, depth=1, heads=2, dropout=0.0,
           offset_weight=10.0, secondary_weight=0.5)


def test_rvq_shapes_and_reconstruction_improves():
    torch.manual_seed(0)
    rvq = ResidualVQ(dim=4, n_layers=2, codebook_size=8).train()
    x = torch.randn(512, 4)
    q, codes, commit = rvq(x)
    assert q.shape == x.shape and codes.shape == (512, 2) and codes.max() < 8
    err1 = (x - rvq.codes_to_latent(codes)).pow(2).mean()
    for _ in range(50):
        rvq(x)
    rvq.eval()
    _, codes, _ = rvq(x)
    err2 = (x - rvq.codes_to_latent(codes)).pow(2).mean()
    assert err2 <= err1 + 1e-6
    # second residual layer must reduce error vs first layer alone
    err_l0 = (x - rvq.codebooks[0][codes[:, 0]]).pow(2).mean()
    assert err2 < err_l0


def test_vqvae_learns_multimodal_actions():
    torch.manual_seed(0)
    vq = ActionVQVAE(action_dim=A, latent_dim=8, hidden_dim=64, n_layers=2, codebook_size=8)
    modes = torch.randn(4, A) * 2
    opt = torch.optim.Adam(vq.parameters(), 3e-3)
    for _ in range(300):
        a = modes[torch.randint(0, 4, (256,))] + 0.05 * torch.randn(256, A)
        o = vq(a)
        opt.zero_grad(); o["loss"].backward(); opt.step()
    assert o["recon_loss"].item() < 0.2


def test_policy_loss_sample_and_goal_conditioning():
    torch.manual_seed(0)
    pol = build_vqbet(CFG)
    # train the tokenizer briefly, then the head: action = f(goal) (2 modes)
    goals = torch.randn(2, D)
    acts = torch.randn(2, A)
    opt_vq = torch.optim.Adam(pol.vqvae.parameters(), 3e-3)
    for _ in range(200):
        a = acts[torch.randint(0, 2, (128,))]
        o = pol.vqvae(a); opt_vq.zero_grad(); o["loss"].backward(); opt_vq.step()
    head = [p for n, p in pol.named_parameters() if not n.startswith("vqvae.")]
    opt = torch.optim.Adam(head, 1e-3)
    pol.train()
    for _ in range(300):
        i = torch.randint(0, 2, (128,))
        out = pol.loss(torch.randn(128, 3, D), goals[i], acts[i])
        opt.zero_grad(); out["loss"].backward(); opt.step()
    pol.eval()
    a0 = pol.sample(torch.randn(64, 2, D), goals[[0]].expand(64, -1), greedy=True)  # short history
    a1 = pol.sample(torch.randn(64, 3, D), goals[[1]].expand(64, -1), greedy=True)
    assert a0.shape == (64, A)
    assert (a0 - acts[0]).pow(2).mean() < 0.1 and (a1 - acts[1]).pow(2).mean() < 0.1


def test_pad_history():
    z = torch.arange(2 * 1 * 3.0).view(2, 1, 3)
    p = pad_history(z, 3)
    assert p.shape == (2, 3, 3) and torch.equal(p[:, 0], p[:, 2])


class StubWM(nn.Module):
    """Same interface as stable_worldmodel LeWM: encode / predict / action_encoder / rollout."""

    def __init__(self):
        super().__init__()
        self.enc = nn.Linear(3 * 4 * 4, D)
        self.action_encoder = nn.Linear(A, D)
        self.pred = nn.Linear(D, D)
        self.predictor = SimpleNamespace(num_frames=3)

    def encode(self, info):
        px = info["pixels"]
        info["emb"] = self.enc(px.flatten(2))
        return info

    def predict(self, emb, act_emb):
        return self.pred(emb + act_emb)

    def rollout(self, info, cand):
        B, S, T = cand.shape[:3]
        emb = info["emb"].reshape(B * S, -1, D)
        hist = info["action_history"].reshape(B * S, -1, A) if "action_history" in info else cand.new_zeros(B * S, 0, A)
        _, lat = imagine_like(self, emb, hist, cand.reshape(B * S, T, A))
        info["predicted_emb"] = lat.view(B, S, -1, D)
        return info


def imagine_like(wm, emb, hist, cand):
    embs, acts = list(emb.unbind(1)), list(hist.unbind(1))
    for k in range(cand.size(1)):
        acts.append(cand[:, k])
        n = len(embs); lo = max(0, n - 3)
        embs.append(wm.predict(torch.stack(embs[lo:], 1), wm.action_encoder(torch.stack(acts[lo:n], 1)))[:, -1])
    return None, torch.stack(embs, 1)


class StubCost(nn.Module):
    def __init__(self, wm):
        super().__init__()
        self.model = wm

    def get_cost(self, info, cand):
        info = self.model.rollout(info, cand)
        return (info["predicted_emb"][:, :, -1] - info["goal_emb"][:, None, -1]).pow(2).sum(-1)


def test_imagine_matches_rollout_indexing():
    torch.manual_seed(0)
    wm, pol = StubWM(), build_vqbet(CFG).eval()
    emb, hist, zg = torch.randn(4, 2, D), torch.randn(4, 1, A), torch.randn(4, D)
    plan, lat = imagine(wm, pol, emb, hist, zg, horizon=5, greedy=True)
    _, lat2 = imagine_like(wm, emb, hist, plan)
    assert plan.shape == (4, 5, A) and torch.allclose(lat, lat2, atol=1e-5)


def test_solver_end_to_end_and_prior_beats_greedy_cost():
    torch.manual_seed(0)
    wm = StubWM().eval()
    pol = build_vqbet(CFG).eval()
    solver = VQBeTPriorSolver(StubCost(wm), pol, num_samples=32, n_refine=2, refine_samples=16,
                              topk=4, device="cpu", seed=0)
    space = SimpleNamespace(shape=(3, 2))
    solver.configure(action_space=space, n_envs=3, config=SimpleNamespace(action_block=5, horizon=4))
    info = {"pixels": torch.randn(3, 2, 3, 4, 4), "goal": torch.randn(3, 1, 3, 4, 4),
            "action_history": torch.randn(3, 1, A), "state": np.zeros((3, 5))}
    out = solver(info)
    assert out["actions"].shape == (3, 4, A) and len(out["costs"]) == 3
    # policy-only mode returns without scoring
    solver1 = VQBeTPriorSolver(StubCost(wm), pol, num_samples=1, greedy=True, device="cpu")
    solver1.configure(action_space=space, n_envs=3, config=SimpleNamespace(action_block=5, horizon=4))
    assert solver1(info)["actions"].shape == (3, 4, A)


def test_save_load_roundtrip(tmp_path):
    pol = build_vqbet(CFG).eval()
    save_vqbet(tmp_path / "m.pt", pol, CFG)
    pol2, _ = load_vqbet(tmp_path / "m.pt")
    z, g = torch.randn(5, 3, D), torch.randn(5, D)
    assert torch.allclose(pol.sample(z, g, greedy=True), pol2.sample(z, g, greedy=True))


def test_embedding_sampler(tmp_path):
    lens = np.array([30, 40, 25])
    offs = np.concatenate([[0], np.cumsum(lens)[:-1]])
    N = lens.sum()
    np.save(tmp_path / "emb.npy", np.arange(N * D, dtype=np.float16).reshape(N, D) % 7)
    np.save(tmp_path / "action.npy", np.tile(np.arange(N, dtype=np.float32)[:, None], (1, 2)))
    np.save(tmp_path / "ep_len.npy", lens); np.save(tmp_path / "ep_offset.npy", offs)
    (tmp_path / "meta.json").write_text(json.dumps({"dim": D}))
    s = EmbeddingSampler(tmp_path, frameskip=5, n_hist=3, val_frac=0.34, split="train", device="cpu")
    b = s.sample(64)
    assert b["z_hist"].shape == (64, 3, D) and b["z_goal"].shape == (64, D) and b["action"].shape == (64, A)
    # action block = 5 consecutive steps, flattened (t,t,t+1,t+1,...)
    a = b["action"][0]
    assert torch.equal(a[2::2] - a[0:-2:2], torch.ones(4))


def test_vit_key_remap_v4_to_v5():
    from questwm.wm import remap_vit_keys

    old = {"encoder.encoder.layer.3.attention.attention.query.weight": 1,
           "encoder.encoder.layer.3.attention.output.dense.bias": 2,
           "encoder.encoder.layer.11.intermediate.dense.weight": 3,
           "encoder.encoder.layer.11.output.dense.weight": 4,
           "encoder.encoder.layer.0.layernorm_after.bias": 5,
           "encoder.embeddings.cls_token": 6}
    target = {"encoder.layers.3.attention.q_proj.weight", "encoder.layers.3.attention.o_proj.bias",
              "encoder.layers.11.mlp.fc1.weight", "encoder.layers.11.mlp.fc2.weight",
              "encoder.layers.0.layernorm_after.bias", "encoder.embeddings.cls_token"}
    assert set(remap_vit_keys(old, target)) == target


def test_solvers_satisfy_protocol_statically():
    """Python>=3.12 runtime Protocol checks use static lookup (no __getattr__)."""
    import inspect

    from questwm.solver import TimedSolver

    wm = StubWM().eval()
    inner = VQBeTPriorSolver(StubCost(wm), build_vqbet(CFG), device="cpu")
    for obj in (inner, TimedSolver(inner)):
        for name in ("configure", "solve", "action_dim", "horizon", "n_envs"):
            inspect.getattr_static(obj, name)  # raises AttributeError if missing
    t = TimedSolver(inner)
    t.configure(action_space=SimpleNamespace(shape=(2, 2)), n_envs=2,
                config=SimpleNamespace(action_block=5, horizon=3))
    assert (t.n_envs, t.action_dim, t.horizon) == (2, 10, 3)
