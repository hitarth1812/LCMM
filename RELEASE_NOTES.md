# v1.0.3

- New: `scripts/rule_study.py` scores six hand-written selection rules on a trained checkpoint; results for the original hybrid
  and the control are in `data/`. `evaluate_rule` also reports recall loss when given `rare=`.
- Documentation points to the checkpoints attached to release v1.0.2.

# v1.0.2

- Checkpoints of the original v5 hybrid and the last-32 control, the tokenizer and the article index are attached to the
  [release](https://github.com/hitarth1812/LCMM/releases/tag/v1.0.2). The repeat of the hybrid is not.
- The original v5 checkpoint (step 86,469), listed below as not retained, has been recovered. It reproduces its first evaluation.
- New: the same-step comparison with the last-32 control (per-window losses in `data/`, `scripts/paired_same_step.py`,
  `notebooks/evaluation/eval_v5_original_vs_control.ipynb`). No difference is detected in loss, recall loss or recall top-1.

# LCMM v1.0.1

v1.0.1 is v1.0.0 plus a Code Ocean run script, documentation corrections and figure label fixes. The model, training and evaluation
results are unchanged.

## New since v1.0.0
- `run`: Code Ocean entry point. It runs `scripts/quickstart.py` and `scripts/custom_selection.py` on the CPU and saves their output
  to `/results`. It shows that the code runs; it does not reproduce the paper's numbers.
- `.gitattributes`: keeps `run` and shell scripts on LF line endings, so they also work when checked out on Windows.
- Documentation now describes the v5 hybrid (32 slots: 16 fixed tail states + 16 writer picks) as the primary model and v4 (64 slots) as
  an exploratory pilot. It states the result of the trained last-32 control: no measured benefit of the learned writer over a trained
  recency memory (one seed per model).
- Checkpoints: not public, available from the author on request.
- Figures: cross-attention layers are labelled from 1 in figure 3 and the evaluation plots (`scripts/relabel_fig3.py`), and the
  footer of the pipeline figure stays inside the canvas.

## Contents (from v1.0.0)
- `notebooks/training/train_v6.ipynb`: training notebook (v5 behaviour unchanged by default flags; Phase C presets C0-C5).
- `notebooks/training/train_v6_phaseC_queue.ipynb`, `train_v6_phaseD_queue.ipynb`: unattended queues. Phase D (not run yet) = 3 seeds x
  {learned hybrid, last-32 summary, true recency} + a trained random-selection baseline, one tokenizer, per-window results,
  article-clustered statistics, writer gradient diagnostics in scientific notation, `environment.json`.
- `notebooks/evaluation/eval_suite_v6.ipynb`: diagnostic suite (memory ablations, selection swaps, drop tests, gap, needle,
  writer diagnostics D1-D6, article-clustered paired bootstrap).
- `notebooks/evaluation/eval_needle_v6.ipynb`: needle evaluation (not run yet) with token-level accuracy, top-k, MRR, stored-vs-retrieved
  breakdown, an in-context copy control and a fine-tuned positive control.
- `scripts/`: `quickstart.py` (CPU demo), `reproduce_phaseD_tables.py`, `export_configs.py`. `configs/`: settings as JSON.
- `notebooks/training/train_v5_control_last32.ipynb`, `notebooks/evaluation/eval_v5_control_last32.ipynb`: trained last-32
  control and its paired comparison with the learned hybrid; run records in `data/`.
- `scripts/custom_selection.py`: score your own memory selection rule.
- `requirements.txt`, `docs/REPRODUCIBILITY.md`, `results/phase_c_summary.md`, executed notebooks in `notebooks/runs/`.

## Known limitations
See `docs/REPRODUCIBILITY.md`, section 7: the original v5 checkpoint and training log were not retained; the other checkpoints are not in the
repository; Phase D and the needle evaluation with positive controls have not been run; the per-window files of the control
evaluation are not in the repository.
