# Run records of the trained last-32 control (`v5_control_last32`)

Small text outputs copied from the Kaggle training run. No checkpoints, tokens or other large files live here.

| File | Content |
|---|---|
| `v5_control_last32_env.txt` | Python, torch, GPU and package versions, `CODE_ID`, parameter count |
| `v5_control_last32_data_fingerprint.json` | tokenizer SHA-256, token and article counts, first evaluation batch hash |
| `v5_control_last32_train_log.csv`, `v5_control_last32_loss_curve.csv`, `v5_control_last32_val_log.jsonl` | training and periodic validation losses |
| `results_v5_control_last32.json` | final training-time evaluation and the full configuration |

## Not here yet

The evaluation notebook writes four more files into `eval_control_bundle.zip`. They have **not** been downloaded from
Kaggle, so they are not in this folder:

- `v5_control_last32_eval_summary.json`
- `v5_control_last32_per_window.csv`
- `hybrid16_M32_step88150_per_window.csv`
- `v5_control_last32_paired_vs_hybrid.csv`

Their printed (rounded) tables are in `../notebooks/runs/eval_v5_control_last32_executed.ipynb`.
