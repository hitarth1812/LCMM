# LCMM v1.0.0 (proposed release notes - not tagged yet)

## What is in this release
- `notebooks/training/train_v6.ipynb`: training notebook (v5 behaviour unchanged by default flags; Phase C presets C0-C5).
- `notebooks/training/train_v6_phaseC_queue.ipynb`, `train_v6_phaseD_queue.ipynb`: unattended queues. Phase D = 3 seeds x
  {learned hybrid, last-32 summary, true recency} + a trained random-selection baseline, one tokenizer, per-window results,
  article-clustered statistics, writer gradient diagnostics in scientific notation, `environment.json`.
- `notebooks/evaluation/eval_suite_v6.ipynb`: diagnostic suite (memory ablations, selection swaps, drop tests, gap, needle,
  writer diagnostics D1-D6, article-clustered paired bootstrap).
- `notebooks/evaluation/eval_needle_v6.ipynb`: needle evaluation with token-level accuracy, top-k, MRR, stored-vs-retrieved
  breakdown, an in-context copy control and a fine-tuned positive control.
- `scripts/`: `quickstart.py` (CPU demo), `reproduce_phaseD_tables.py`, `export_configs.py`. `configs/`: settings as JSON.
- `notebooks/training/train_v5_control_last32.ipynb`, `notebooks/evaluation/eval_v5_control_last32.ipynb`: trained last-32
  control and its paired comparison with the learned hybrid; run records in `data/`.
- `scripts/custom_selection.py`: score your own memory selection rule.
- `requirements.txt`, `docs/REPRODUCIBILITY.md`, `results/phase_c_summary.md`, executed notebooks in `notebooks/runs/`.

## Known limitations
See `docs/REPRODUCIBILITY.md`, section 7 (v5 checkpoint and log not retained; v6/Phase C and control checkpoints not in the repository;
Phase D and needle results not produced yet; per-window files of the control evaluation not downloaded yet).

## How to tag it (run these yourself, in a terminal; this file only suggests them)
```powershell
git status --short
git add -- .gitignore README.md requirements.txt RELEASE_NOTES.md docs scripts configs data results notebooks
git diff --cached --stat
git commit -m "Add v6 notebooks, Phase C/D queues, needle evaluation, scripts, configs and reproducibility docs"
git tag -a v1.0.0 -m "LCMM v1.0.0"
git push origin main --tags
```
Then create the release on GitHub from the tag (title `LCMM v1.0.0`, body = this file) for the SIMPAC submission. The repository is
already public, so everything you push is visible to anyone.
