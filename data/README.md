# Run records of the trained last-32 control (`v5_control_last32`)

Small text outputs copied from the Kaggle training run. No checkpoints, tokens or other large files live here.

| File | Content |
|---|---|
| `v5_control_last32_env.txt` | Python, torch, GPU and package versions, `CODE_ID`, parameter count |
| `v5_control_last32_data_fingerprint.json` | tokenizer SHA-256, token and article counts, first evaluation batch hash |
| `v5_control_last32_train_log.csv`, `v5_control_last32_loss_curve.csv`, `v5_control_last32_val_log.jsonl` | training and periodic validation losses |
| `results_v5_control_last32.json` | final training-time evaluation and the full configuration |

## Same-step comparison with the original v5 hybrid

Both checkpoints at step 86,469, scored in one run on the same 1,024 windows (RTX 3050, torch 2.5.1). `doc_id` identifies the
article, `*_sum` columns are sums over the tokens of a window.

| File | Content |
|---|---|
| `v5_hybrid16_M32_per_window.csv` | per-window losses and hits of the original v5 hybrid |
| `v5_control_last32_per_window.csv` | the same for the control, from the same run |
| `v5_control_last32_paired_vs_v5_original.csv` | paired differences with window and article-clustered intervals |
| `v5_original_vs_control_eval_summary.json` | all sections of that run, and the check that the hybrid reproduces its first evaluation |
| `v5_original_checkpoint_info.json` | step, training time and parameter count stored in the original v5 checkpoint |
| `rule_study_hybrid_step86469.json`, `rule_study_control_step86469.json` | six hand-written rules swapped into the original hybrid and the control (`scripts/rule_study.py`, same 1,024 windows) |

`python scripts/paired_same_step.py` recomputes the paired table from the two CSVs.

## Not here yet

The Kaggle evaluation against the **retrain** writes four files into `eval_control_bundle.zip`. They have **not** been
downloaded, so they are not in this folder:

- `v5_control_last32_eval_summary.json`
- `v5_control_last32_per_window.csv` (the file of that name here comes from the same-step run above)
- `hybrid16_M32_step88150_per_window.csv`
- `v5_control_last32_paired_vs_hybrid.csv`

Their printed (rounded) tables are in `../notebooks/runs/eval_v5_control_last32_executed.ipynb`.
