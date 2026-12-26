# Reproducibility guide

What you can run, in which environment, what each run produces, and what is **not** available. Nothing here is claimed
beyond what was executed; items not yet run are marked **NOT RUN**.

## 1. Environments

| Use | Environment | Evidence |
|---|---|---|
| Paper runs (training, evaluation) | Kaggle, Tesla T4 16 GB, Python 3.12.13, torch 2.10.0+cu128 | printed in the executed notebooks under `notebooks/runs/` |
| Last-32 control training | Kaggle, Tesla T4, Python 3.12.13, torch 2.10.0+cu128; **all package versions recorded** and pinned in [`../requirements.txt`](../requirements.txt) | [`../data/v5_control_last32_env.txt`](../data/v5_control_last32_env.txt) |
| Last-32 control evaluation (with the paired comparison) | Kaggle, Tesla T4, Python 3.13.16, torch 2.11.0+cu130 (other package versions not recorded) | `notebooks/runs/eval_v5_control_last32_executed.ipynb` |
| Same-step comparison, original v5 hybrid against the control | Windows 11, RTX 3050 6 GB, Python 3.10.11, torch 2.5.1+cu121 | [`../data/v5_original_vs_control_eval_summary.json`](../data/v5_original_vs_control_eval_summary.json), per-window CSVs in `data/` |
| Local checks of `scripts/` and of the notebooks on tiny data | Windows 11, Python 3.10.11, torch 2.5.1 (CPU or RTX 3050 6 GB). A fresh install of the pinned versions has **NOT** been tested | this repository |
| Phase D and needle notebooks | any Kaggle T4 | each writes `environment.json` (Python, torch, CUDA, GPU, versions of numpy / tokenizers / datasets / ..., full `pip freeze`) into its output |

For the **earlier** Kaggle runs (v4, v5, v6 retrain, Phase C) only Python and torch versions were recorded; the other package
versions were installed unpinned by the setup cell and are unknown. This is a known limitation, not an omission in this file.

## 2. Quick start (no GPU, about 30 s)

```powershell
pip install -r requirements.txt
python scripts/quickstart.py
```

It builds a tiny LCMM from the notebook model code, prints which prefix positions each memory rule keeps (learned hybrid,
last-M tail, true recency) and checks that the memory path is live and that the true-recency memory cannot see tokens older than its
window. Losses are for random data and an untrained model; it only shows that the code runs.

## 3. Configuration files

[`../configs/`](../configs/) holds a readable copy of the settings that live inside the notebooks (regenerate with
`python scripts/export_configs.py`; the notebooks remain the source of truth):

| File | Content |
|---|---|
| `model_and_training_defaults.json` | the full `CFG` of `train_v6` (model size, optimiser, data, evaluation) |
| `phase_c_presets.json` | presets C0-C5 of the 30,000-step controls |
| `phase_d_queue.json` | Phase D arms, seeds, run order, equivalence margin |
| `needle_eval.json` | needle evaluation settings (trials, depths, fine-tuning budget) |

## 4. Running the experiments (Kaggle)

| Step | Notebook | Needs | Produces |
|---|---|---|---|
| Train one configuration | `notebooks/training/train_v6.ipynb` | GPU T4, Internet | `ckpt_*.pt`, `results_*.json`, `log_*.csv`, `curves_*.png` |
| **Phase D**: 3 seeds x 3 arms + random baseline, one tokenizer, per-window results | `notebooks/training/train_v6_phaseD_queue.ipynb` | GPU T4, about 28 GPU h over 3-4 sessions (estimate) | `PHASE_D_SUMMARY.md/.json`, `pw_*.npz`, `diag_*.json`, `environment.json`, `phaseD_bundle.zip` |
| Diagnostic suite on a checkpoint | `notebooks/evaluation/eval_suite_v6.ipynb` | a checkpoint + the data files | `eval_suite_<run>.json`, figures |
| **Needle evaluation with positive controls** | `notebooks/evaluation/eval_needle_v6.ipynb` | Phase D checkpoints | `NEEDLE_SUMMARY.md`, `needle_results.json`, `needle_bundle.zip` |

All notebooks are standalone: the model, data and evaluation code are copied into each, and the shared code cells carry the same
`CODE_ID` (`4cb03e9e55a4`).

## 5. Regenerating tables without a GPU

```powershell
python scripts/reproduce_phaseD_tables.py <folder with the unzipped phaseD_bundle.zip>
```

Re-runs the statistics cell of the Phase D notebook (per-seed table, mean / SD / t-intervals, paired differences with article
bootstrap intervals, writer diagnostics) on the saved per-window files. The input folder is not modified; the result is written to
`<folder>/reproduced/`. The same code produces the tables on Kaggle, so the two cannot differ. (Tested on the local smoke outputs;
**NOT RUN on real Phase D results yet**, because they do not exist yet.)

## 6. Which result comes from where

| Paper item | Source |
|---|---|
| v5 memory ablations, selection swaps, needle (zero-shot), gap | `notebooks/runs/eval_suite_v5_2_hybrid16_M32_executed.ipynb` (v5 checkpoint) |
| Trained last-32 control vs the original v5 hybrid (same 86,469 steps, paired, one seed each) | `../data/v5_control_last32_paired_vs_v5_original.csv`; recomputed by `scripts/paired_same_step.py`; procedure in `notebooks/evaluation/eval_v5_original_vs_control.ipynb` |
| Trained last-32 control vs the retrained learned hybrid (paired, one seed each) | `notebooks/runs/eval_v5_control_last32_executed.ipynb`; training logs in `data/` |
| Retrain (88,150 steps) ablations, writer diagnostics D1-D6, article-clustered intervals | `notebooks/runs/train_v6_hybrid16_M32_executed.ipynb`, `eval_suite_v6_hybrid16_M32_executed.ipynb` |
| Six hand-written rules swapped into the original v5 hybrid and the control (software paper) | `../data/rule_study_*.json`, written by `scripts/rule_study.py` (RTX 3050, torch 2.5.1+cu121, 189 s per model) |
| Phase C single-seed controls | [`../results/phase_c_summary.md`](../results/phase_c_summary.md), `notebooks/runs/train_v6_C*_executed.ipynb`, `train_v6_phaseC_queue_C5_C2_C3_C4partial_executed.ipynb` |
| Three-seed comparison on one tokenizer | Phase D: **NOT RUN yet** |
| Needle positive controls, token-level accuracy, top-k, MRR | `eval_needle_v6.ipynb`: **NOT RUN yet** |
| Measured cost table | local measurement on an RTX 3050 laptop GPU (the measurement record is not in this repository) |

## 7. Artifact availability (what is missing)

| Artifact | Status |
|---|---|
| Executed notebooks with outputs (`notebooks/runs/`) | in the repository |
| v4 checkpoint (`ckpt_lcmm_learned.pt`, 213 MB) | on the author's disk, excluded from git by `.gitignore` |
| v5 checkpoint (`lcmm_hybrid16_M32`, step 86,469) | recovered after release v1.0.1; it reproduces its first evaluation (loss 3.7039, recall loss 4.4275, recall top-1 0.3157, 37,563 recall tokens). Public: attached to release v1.0.2 as `lcmm_v5_original_step86469.pt` |
| v5 **training log** | **not retained**. The v5 test-time exchanges and ablations have window-level intervals only |
| v6 retrain checkpoint (88,150 steps) and Phase C checkpoints (C0, C1, C2, C3, C5) | not public; available from the author on request |
| Last-32 control checkpoint (86,469 steps) | public: attached to release v1.0.2 |
| Per-window results of the control evaluation (`eval_control_bundle.zip`) | **not downloaded yet**; only the rounded tables in the executed notebook (see `../data/README.md`) |
| C4 (full context, 12 layers) | stopped at step 16,401 of 30,000; unfinished, not reported |
| Phase D and needle outputs | **NOT RUN yet** |
| Versioned release | git tags `v1.0.0` and `v1.0.1`; see [`../RELEASE_NOTES.md`](../RELEASE_NOTES.md) |
