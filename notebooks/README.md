# Notebooks

All notebooks target **Kaggle (GPU T4 ×1)**. Use the highest version of each kind; older ones are kept for history (see [../docs/notebook_history.md](../docs/notebook_history.md)).

## Training — `training/`
| File | Status | Notes |
|---|---|---|
| `train_v1.ipynb` | superseded | first version |
| `train_v2.ipynb` | superseded | fp32 norm safety, zero-init cross-attn output, writer gradient test, `random` writer test |
| `train_v4.ipynb` | superseded | adds streaming Wikipedia from Hugging Face / Kaggle Structured Contents as data sources |
| `train_v5.ipynb` | **current** | fixes from the v4 eval: hybrid writer (16 fixed tail + learned picks), M=32, memory dropout, 500M tokens, fixed-step eval grid; optional state slots and forward-only encoder |

`MODE` / `WRITER` in the config cell select the run: `lcmm/learned` (proposed), `full_context` (upper bound), `suffix_only` (lower bound), `lcmm/norm`, `lcmm/random`.

## Evaluation — `evaluation/`
| File | Status | Notes |
|---|---|---|
| `eval_suite_v1.ipynb` | superseded | sections A–E |
| `eval_suite_v2.ipynb` | superseded | reads the uploaded `lcmm-output` dataset, re-packs Kaggle-extracted checkpoint folders |
| `eval_suite_v3.ipynb` | superseded | rebuilds tokenizer/tokens/docs if not attached; data-mismatch guard |
| `eval_suite_v4.ipynb` | superseded | adds Section F (gap evaluation) |
| `eval_suite_v5_1.ipynb` | superseded | for v5 checkpoints (also loads v4): state-slot ablations, writer-only picks, Sections G (chunk value) and H (repeat count) |
| `eval_suite_v5_2.ipynb` | **current** | measurement fixes: writer-only Spearman and drop tests, tail-only / picks-only variants, writer-pick hit rate, different-article wrong-memory control |

Needs a checkpoint (`ckpt_lcmm_learned.pt` for v4, `ckpt_lcmm_hybrid16_M32.pt` for v5), `tokens_hf.bin`, `docs_hf.npy`, `tokenizer_hf.json`. Writes `eval_suite_<run>.json` plus figures.

## Executed runs: `runs/` (these have outputs)
| File | Original Kaggle download | What it is |
|---|---|---|
| `train_v4_lcmm_learned_executed.ipynb` | `notebook54929bab1a.ipynb` | training run, `lcmm/learned`, stopped at step 90,069 |
| `eval_suite_v3_executed.ipynb` | `notebook54929bab1a (1).ipynb` | eval suite run, sections A–E |
| `eval_suite_v4_executed.ipynb` | `notebook54929bab1a (2).ipynb` | eval suite run incl. Section F and extra probes (latest) |

| `eval_suite_v5_hybrid16_M32_executed.ipynb` | `notebooke28cdac39e.ipynb` | v5 eval suite run on `lcmm_hybrid16_M32` (step 86,469), sections A–H, eval v5_1 |
| `eval_suite_v5_2_hybrid16_M32_executed.ipynb` | `notebooke28cdac39e (2).ipynb` | same checkpoint re-measured with eval v5_2 (**most recent, corrected**) |

Results: v4 in [../docs/findings.md](../docs/findings.md), v5 in [../docs/v5_findings.md](../docs/v5_findings.md) and [../docs/v5_2_findings.md](../docs/v5_2_findings.md). Overview: [../PROJECT_OVERVIEW.md](../PROJECT_OVERVIEW.md).
