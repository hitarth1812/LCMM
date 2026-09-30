# Notebooks

All notebooks target **Kaggle (GPU T4 ×1)**. Use the highest version of each kind; older ones are kept for history (see [../docs/notebook_history.md](../docs/notebook_history.md)).

## Training — `training/`
| File | Status | Notes |
|---|---|---|
| `train_v1.ipynb` | superseded | first version |
| `train_v2.ipynb` | superseded | fp32 norm safety, zero-init cross-attn output, writer gradient test, `random` writer test |
| `train_v4.ipynb` | **current** | adds streaming Wikipedia from Hugging Face / Kaggle Structured Contents as data sources |

`MODE` / `WRITER` in the config cell select the run: `lcmm/learned` (proposed), `full_context` (upper bound), `suffix_only` (lower bound), `lcmm/norm`, `lcmm/random`.

## Evaluation — `evaluation/`
| File | Status | Notes |
|---|---|---|
| `eval_suite_v1.ipynb` | superseded | sections A–E |
| `eval_suite_v2.ipynb` | superseded | reads the uploaded `lcmm-output` dataset, re-packs Kaggle-extracted checkpoint folders |
| `eval_suite_v3.ipynb` | superseded | rebuilds tokenizer/tokens/docs if not attached; data-mismatch guard |
| `eval_suite_v4.ipynb` | **current** | adds Section F (gap evaluation) |

Needs `ckpt_lcmm_learned.pt`, `tokens_hf.bin`, `docs_hf.npy`, `tokenizer_hf.json`. Writes `eval_suite_<run>.json` plus figures.

## Executed runs: `runs/` (these have outputs)
| File | Original Kaggle download | What it is |
|---|---|---|
| `train_v4_lcmm_learned_executed.ipynb` | `notebook54929bab1a.ipynb` | training run, `lcmm/learned`, stopped at step 90,069 |
| `eval_suite_v3_executed.ipynb` | `notebook54929bab1a (1).ipynb` | eval suite run, sections A–E |
| `eval_suite_v4_executed.ipynb` | `notebook54929bab1a (2).ipynb` | eval suite run incl. Section F and extra probes (latest) |

Results from these are summarised in [../docs/findings.md](../docs/findings.md).
