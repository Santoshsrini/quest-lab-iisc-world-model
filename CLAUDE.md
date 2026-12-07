# CLAUDE.md

Quest Lab (IISc) research sprint: VQ-BeT × JEPA (LeWorldModel) on PushT. See README.md.

## Environment constraints
- The Mac (M1, 8 GB) has under 1 GB of free disk. Do NOT pip install heavy packages locally.
  Run local tests with the existing conda env plus scratchpad NumPy<2:
  `PYTHONPATH=<scratchpad>/pylib:src ~/miniconda3/envs/vq-bet/bin/python -m pytest tests -q`
  (that env has torch 1.12, so code in src/ must avoid torch>=2-only APIs such as
  F.scaled_dot_product_attention).
- All GPU work runs on Colab Pro (L4) through notebooks/colab_pusht.ipynb. Code reaches
  Colab through a private GitHub repo. Persistent state lives in Drive under
  MyDrive/quest_wm/{data,embeddings,checkpoints,results}.
- third_party/ (gitignored) holds read-only clones of le-wm, stable-worldmodel and dino_wm.

## Conventions
- Pin stable-worldmodel to the GitHub commit in colab_requirements.txt (PyPI 0.1.1 is OLDER and lacks swm.planning). Its CEMSolver takes `cost=` (ShootingCostEvaluator),
  not `model=`. le-wm's own eval.py targets an older API: use our scripts/eval_pusht.py.
- Actions are z-scored per 2D step, then flattened into 10-d blocks (frameskip 5),
  matching swm's training and evaluation.
- Every long-running script must be resumable and skip work whose outputs already exist.
