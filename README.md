# VQ-BeT × JEPA: Learned Priors for World-Model Planning

Quest Lab, IISc: a Physical AI research sprint on goal-conditioned **PushT**.

We combine a **JEPA world model** (LeWorldModel, or LeWM) with **VQ-BeT**, a behaviour-cloning policy that represents actions as discrete codes plus a continuous offset. VQ-BeT acts as a **learned, multimodal proposal prior** for planning in LeWM's latent space. Imitation alone, CEM search alone and the combination are compared on the same benchmark.

**Headline:** VQ-BeT prior + CEM refinement (M2+) reaches **92%** success at **1.36 s** per replan. The LeWM paper's CEM planner reaches **90%** at **31 s**, so M2+ matches it about 23× faster, using 256 instead of 9,000 imagined rollouts.

---

## Task and protocol

The protocol is the same as in the LeWM paper (stable-worldmodel `swm/PushT-v1`):

- **Data:** the LeWM / DINO-WM PushT dataset, 18,685 noisy expert episodes (2.34M frames, 224×224 images).
- **Episodes:** 50 evaluation episodes (seed 42). Each starts from a random state of an expert episode. The **goal is the state 25 steps later in that same episode**, given as an image.
- **Budget:** 50 environment steps.
- **Success:** the T-block is within 20 units and 20° of the goal pose, and the agent is near its goal position.
- **Actions:** 2-D pusher velocities, z-scored and grouped into **blocks of 5 steps (10-d)**. Frameskip is 5, as in LeWM.
- **Inputs:** the models see **images only** (no simulator state, no timestep).

## Architecture

### LeWorldModel: pretrained by the LeWM authors, frozen here
- Checkpoint `quentinll/lewm-pusht`, trained end to end from pixels on this PushT dataset.
- **Encoder:** ViT-tiny (patch 14) → CLS token → MLP projector → **192-d embedding**.
- **Predictor:** 6-layer transformer with AdaLN action conditioning over a 3-frame history. It predicts the next embedding.
- **Loss:** prediction MSE + λ·**SIGReg**. SIGReg pushes the embeddings toward an isotropic Gaussian, which prevents representation collapse without EMA or stop-gradient tricks.

### Feature encoders (frozen; every frame is pre-computed once)
| Encoder | Pretrained on | Dimension |
|---|---|---|
| LeWM encoder | PushT (JEPA) | 192 |
| ResNet-18 | ImageNet classification | 512 |

### VQ-BeT (Lee et al., 2024): trained by us, both stages
- **Stage 1, action tokeniser:**
  - action block (10) → MLP encoder (10→256→256→**64**);
  - **residual VQ**: 2 codebooks × **16 codes** (a primary code, plus a secondary code for the residual), updated by EMA;
  - MLP decoder (64→256→256→10).
  - Loss: reconstruction MSE + 0.25 × commitment. 6k steps, batch 2048.
- **Stage 2, goal-conditioned policy:**
  - input tokens `[z_goal, z_{t-10}, z_{t-5}, z_t]`;
  - 4-layer transformer (256-d, 4 heads);
  - **code heads**: primary code, then secondary code given the primary (focal loss);
  - **offset head** (10-d). Action = decode(codes) + offset (MSE).
  - Hindsight goals sampled **1–60 steps ahead**. 40k steps, batch 512, AdamW 3e-4, cosine schedule.
- **Variants:** one model on LeWM embeddings and one on ResNet-18 features. Both were trained identically, about 11 min each on an A100.

## Methods

| ID | Method | How actions are chosen |
|---|---|---|
| B1 | VQ-BeT on ResNet-18 features | policy only: one greedy 5-step block, then replan |
| M1 | VQ-BeT on LeWM embeddings | same as B1, with LeWM embeddings |
| M0 | LeWM + CEM (LeWM paper) | 300 Gaussian plans × 30 iterations (top-30 elites), 5 blocks = 25 steps, scored by `‖ẑ_H − z_goal‖²` in LeWM |
| M2 | VQ-BeT prior + LeWM planning | sample N plans in imagination (VQ-BeT proposes a block → LeWM predicts the next embedding → repeat for 5 blocks); execute the plan closest to the goal |
| M2+ | VQ-BeT prior + CEM refinement | M2 with 64 samples, then 3 CEM rounds started from the best 8 plans |

M0, M2 and M2+ execute the chosen 25-step plan and then replan (2 replans per episode).

## Results

| Method | Imagined rollouts / replan | Time / replan | Success |
|---|---|---|---|
| Random | – | – | 8% |
| B1: VQ-BeT on ResNet-18 | 0 (policy only) | 0.09 s | 20% |
| M1: VQ-BeT on LeWM | 0 (policy only) | 0.13 s | 36% |
| M0: CEM 64 × 3 | 192 | 1.17 s | 40% |
| M0: CEM 300 × 5 | 1,500 | 6.24 s | 78% |
| M0: CEM 300 × 30 (paper setting) | 9,000 | 31.04 s | 90% |
| M2: VQ-BeT prior, N = 16 | 16 | 0.53 s | 82% |
| M2: VQ-BeT prior, N = 64 | 64 | 0.81 s | 84% |
| M2: VQ-BeT prior, N = 256 | 256 | 2.35 s | 82% |
| **M2+: VQ-BeT prior (64) + CEM (3 rounds)** | **256** | **1.36 s** | **92%** |

*50 episodes, seed 42. Times are for all 50 environments planned together on one A100. The LeWM paper reports 96% for M0; our reproduction gets 90%.*

### Findings
- **Planning beats imitation alone.** The same VQ-BeT policy goes from 36% (M1) to 82–84% when its proposals are scored in LeWM (M2).
- **World-model embeddings help the policy.** LeWM embeddings (M1, 36%) beat generic ResNet features (B1, 20%).
- **A learned prior makes search efficient.** At about 1.2 s per replan, CEM reaches 40% while VQ-BeT-guided planning reaches 82–92%. More than 16 samples doesn't help; CEM refinement adds the remaining precision.
- **M2+ matches the paper's planner** (92% vs 90%) about 23× faster.

**Caveats:**
- Single seed and 50 episodes, so each number is roughly ±6 points.
- The benchmark measures 25-step goal reaching, not the classic full "push the T into the green slot" task.

## Setup: Colab ↔ GitHub ↔ Drive ↔ W&B

```
Mac (code + CPU tests) ──git push──► private GitHub repo ──git pull──► Colab (GPU runtime)
                                                                          │  reads/writes
                                                                          ▼
                                       Google Drive: MyDrive/quest_wm/{data, embeddings, checkpoints, results, figures}
                                                                          │  logs
                                                                          ▼
                                                                  Weights & Biases (project quest-wm)
```

- **Code** is written and tested locally on CPU, then pushed to GitHub.
- **Colab** clones or pulls the repo and installs it in editable mode (`pip install -e`), so a `git pull` picks up code changes immediately.
- **The notebook** (`notebooks/colab_pusht.ipynb`) is a thin runner: mount Drive, pull, install, then call `scripts/*.py`.
- **Secrets** (`GH_TOKEN`, `WANDB_API_KEY`) live in Colab Secrets, never in the repo.
- **Drive** keeps everything that must survive a runtime reset: the dataset, embeddings, checkpoints, results and videos. Every step **skips work whose outputs already exist**, and training resumes from `last.pt`. After a disconnect, just re-run the cells.
- A new runtime needs only the setup cells (Drive, pull, install, plus decompressing the dataset to local disk if evaluating).
- **W&B** logs the training curves, evaluation metrics and rollout videos.

## Repository layout

```
src/questwm/vqbet.py      residual-VQ tokenizer, goal-conditioned VQ-BeT policy, imagine()
src/questwm/solver.py     VQBeTPriorSolver (M1/M2/M2+/B1) + TimedSolver, plugs into stable-worldmodel
src/questwm/data.py       GPU sampler over pre-computed embeddings (hindsight goals)
src/questwm/wm.py         load the pretrained LeWM (with checkpoint key remapping)
src/questwm/encoders.py   frozen encoders: lewm / resnet18 / dinov2
scripts/embed_dataset.py  pixels → per-frame embeddings on Drive
scripts/train_vqbet.py    stage 1 + stage 2 training, auto-resume, W&B
scripts/eval_pusht.py     LeWM evaluation protocol with any planner (cem / vqbet / random)
scripts/log_rollouts.py   upload labelled success/failure videos to W&B
notebooks/colab_pusht.ipynb  end-to-end Colab runner
tests/test_vqbet.py       CPU tests
```

## Running

1. Open `notebooks/colab_pusht.ipynb` in Colab with a GPU runtime. Add `GH_TOKEN` and `WANDB_API_KEY` to Colab Secrets and enable notebook access.
2. Run the notebook top to bottom: setup → data → M0 sanity check → embeddings → VQ-BeT training → evaluations → results table.
3. Local tests: `python -m pytest tests -q`.

Dependencies are pinned in `colab_requirements.txt`: stable-worldmodel at a fixed GitHub commit, and `transformers<5`.

## Next steps
- Extra seeds and a success-vs-compute Pareto sweep (notebook cells already added).
- Full slot-insertion task (coverage metric), and a second task: OGBench-Cube.
- M3: joint training of the LeWM encoder with the VQ-BeT loss.

## References
- LeWorldModel: [lucas-maes/le-wm](https://github.com/lucas-maes/le-wm); checkpoint and data `quentinll/lewm-pusht` on Hugging Face.
- stable-worldmodel: [galilai-group/stable-worldmodel](https://github.com/galilai-group/stable-worldmodel).
- VQ-BeT: Lee et al., *Behavior Generation with Latent Actions*, ICML 2024.
