# Quest Lab IISc — World Models: VQ-BeT × JEPA world models on PushT

This project combines a **JEPA latent world model** (LeWorldModel, or LeWM) with
**VQ-BeT**, a behaviour-cloning policy that splits actions into discrete codes
plus a continuous offset. Experiments are on goal-conditioned PushT.

## Idea

LeWM plans with CEM: it samples Gaussian action sequences, rolls each one out
in latent space, and keeps the plan whose final latent lands closest to the
goal latent. Gaussian samples ignore the fact that PushT behaviour is
**multimodal** (for example, pushing the T from its left side or its right
side). VQ-BeT captures exactly this structure with discrete action codes.

We use VQ-BeT as a **learned, multimodal proposal prior inside the JEPA world
model**:

```
o_t, o_goal ──LeWM encoder (frozen)──► z_t, z_g
for each of N samples (in parallel):
    for k in 0..H-1:  a_k ~ VQ-BeT(z_{≤k}, z_g)          # code sampling = mode choice
                      z_{k+1} = LeWM predictor(z_{≤k}, a_k)   # imagination
cost = ‖z_H − z_g‖²  →  execute best plan (MPC), optional CEM refinement
```

| ID | Method |
|---|---|
| M0 | LeWM + CEM (paper baseline, 300 samples × 30 iterations) |
| M1 | VQ-BeT on frozen LeWM latents (policy only, no planning) |
| M2 | LeWM planning with the VQ-BeT prior (N imagined samples, optional CEM refinement) |
| B1 | VQ-BeT on frozen ResNet-18 (ImageNet) features (representation baseline) |

## Layout

```
src/questwm/vqbet.py     residual-VQ tokenizer, goal-conditioned VQ-BeT head, imagine()
src/questwm/solver.py    VQBeTPriorSolver (stable-worldmodel Solver protocol)
src/questwm/data.py      GPU sampler over pre-computed embeddings
src/questwm/encoders.py  frozen encoders (lewm / resnet18 / dinov2)
scripts/embed_dataset.py pre-compute per-frame embeddings of the PushT .h5
scripts/train_vqbet.py   2-stage training, auto-resume, W&B
scripts/eval_pusht.py    LeWM evaluation protocol (50 episodes, goal +25 steps, 50-step budget)
notebooks/colab_pusht.ipynb  end-to-end Colab runner (every step skips if already done)
```

## Running

Open `notebooks/colab_pusht.ipynb` in Colab on an L4 GPU and run all cells.
It needs these Colab Secrets: `GH_TOKEN`, `WANDB_API_KEY`, and optionally `HF_TOKEN`.

Local tests run on CPU: `python -m pytest tests -q`.

Built on [stable-worldmodel](https://github.com/galilai-group/stable-worldmodel)
and [LeWorldModel](https://github.com/lucas-maes/le-wm). The pretrained world
model is `quentinll/lewm-pusht` and the data is `quentinll/lewm-pusht` (a
Hugging Face dataset).
