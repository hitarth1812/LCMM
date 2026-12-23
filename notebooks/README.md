# Notebooks

All notebooks target **Kaggle (GPU T4 ×1)**. Use the highest version of each kind; older ones are kept for history (see [../docs/notebook_history.md](../docs/notebook_history.md)).

## Training — `training/`
| File | Status | Notes |
|---|---|---|
| `train_v1.ipynb` | superseded | first version |
| `train_v2.ipynb` | superseded | fp32 norm safety, zero-init cross-attn output, writer gradient test, `random` writer test |
| `train_v4.ipynb` | superseded | adds streaming Wikipedia from Hugging Face / Kaggle Structured Contents as data sources |
| `train_v5.ipynb` | superseded (reproduced exactly by v6 with default flags) | fixes from the v4 eval: hybrid writer (16 fixed tail + learned picks), M=32, memory dropout, 500M tokens, fixed-step eval grid; optional state slots and forward-only encoder |
| `train_v6.ipynb` | **current** | standalone notebook, v5 code unchanged (no behaviour change with default flags); `PHASE_C` presets C0–C5 (30k-step controls); flags `WRITER_NO_WD`, `ENC_WINDOW` (default off = v5); final gap-0/512 evaluation; `RUN_TAG` naming; refuses to resume a checkpoint already past `TOTAL_STEPS` |
| `train_v6_phaseC_queue.ipynb` | **current (Phase C)** | runs the pending controls C5, C2, C3, C4 back to back from `train_v6` code (run cells embedded verbatim; same `CODE_ID`); skips finished runs, resumes an unfinished one from its checkpoint, retries once with `BATCH=8, ACCUM=2` on CUDA out-of-memory, writes `PHASE_C_SUMMARY.md` (GATE 2 table, differences, seed-spread rule) and `phaseC_bundle.zip` |

| `train_v6_phaseD_queue.ipynb` | **current (Phase D)** | reviewer-requested comparison: 3 seeds x {learned hybrid, last-32 summary, true recency} + a trained random-selection baseline on ONE tokenizer (checked by a data fingerprint); Phase C runs C5 / C2 are re-evaluated, not retrained; per-window article-clustered statistics; writer gradient norms in scientific notation; writes `environment.json` and `phaseD_bundle.zip` |
| `train_v5_control_last32.ipynb` | **current (control)** | the v5 model with the memory fixed to the last 32 encoder states (`WRITER="last32"`, no writer module, 17,602,792 parameters) trained for exactly 86,469 steps with every other setting equal to v5; pre-training asserts, `data/` log/env/fingerprint outputs, resumable. About 10.4 h on a T4 |

`MODE` / `WRITER` in the config cell select the run: `lcmm/learned` (proposed), `full_context` (upper bound), `suffix_only` (lower bound), `lcmm/norm`, `lcmm/random`.

## Evaluation — `evaluation/`
| File | Status | Notes |
|---|---|---|
| `eval_suite_v1.ipynb` | superseded | sections A–E |
| `eval_suite_v2.ipynb` | superseded | reads the uploaded `lcmm-output` dataset, re-packs Kaggle-extracted checkpoint folders |
| `eval_suite_v3.ipynb` | superseded | rebuilds tokenizer/tokens/docs if not attached; data-mismatch guard |
| `eval_suite_v4.ipynb` | superseded | adds Section F (gap evaluation) |
| `eval_suite_v5_1.ipynb` | superseded | for v5 checkpoints (also loads v4): state-slot ablations, writer-only picks, Sections G (chunk value) and H (repeat count) |
| `eval_suite_v5_2.ipynb` | superseded (sections A–H are reused verbatim in v6) | measurement fixes: writer-only Spearman and drop tests, tail-only / picks-only variants, writer-pick hit rate, different-article wrong-memory control |
| `eval_suite_v6.ipynb` | **current** | standalone; v5_2 sections A–H (same model/data code cells as `train_v6`) + Phase B diagnostics D1–D6 (writer-score spread and Gumbel exploration, oracle picks, final metrics, gain by suffix position, needle detail, article-clustered CIs) and a GATE 1 read-out; asserts it reproduces the executed v5_2 first-batch loss |

| `eval_needle_v6.ipynb` | **current (needle)** | needle-in-a-haystack with token-level top-1/5/10 accuracy, MRR, exact match with CIs, stored-vs-retrieved breakdown, in-context copy control and a fine-tuned positive control on held-out names; never changes the trained checkpoints (works on copies) |
| `eval_v5_control_last32.ipynb` | **current (control)** | evaluates the trained last-32 control on the 1,024 held-out windows (own / no / another article's memory, chunk probes, cross-attention, gap, needle) and compares it window by window with the v5 hybrid: paired deltas of val loss, recall loss and recall top-1 with window and article-clustered 95% CIs; exports `data/v5_control_last32_per_window.csv`. Needs the control output and the v5 hybrid checkpoint (step 86,469) as inputs |

Needs a checkpoint (`ckpt_lcmm_learned.pt` for v4, `ckpt_lcmm_hybrid16_M32.pt` for v5), `tokens_hf.bin`, `docs_hf.npy`, `tokenizer_hf.json`. Writes `eval_suite_<run>.json` plus figures.

## Executed runs: `runs/` (these have outputs)
| File | Original Kaggle download | What it is |
|---|---|---|
| `train_v4_lcmm_learned_executed.ipynb` | `notebook54929bab1a.ipynb` | training run, `lcmm/learned`, stopped at step 90,069 |
| `eval_suite_v3_executed.ipynb` | `notebook54929bab1a (1).ipynb` | eval suite run, sections A–E |
| `eval_suite_v4_executed.ipynb` | `notebook54929bab1a (2).ipynb` | eval suite run incl. Section F and extra probes (latest) |

| `eval_suite_v5_hybrid16_M32_executed.ipynb` | `notebooke28cdac39e.ipynb` | v5 eval suite run on `lcmm_hybrid16_M32` (step 86,469), sections A–H, eval v5_1 |
| `eval_suite_v5_2_hybrid16_M32_executed.ipynb` | `notebooke28cdac39e (2).ipynb` | same checkpoint re-measured with eval v5_2 (corrected) |
| `train_v6_hybrid16_M32_executed.ipynb` | `notebook54929bab1a (3).ipynb` | `train_v6` retrain of the v5 config, 88,150 steps, finished |
| `eval_v5_control_last32_executed.ipynb` | `notebook329ee7cb31.ipynb` | last-32 control evaluation with the paired comparison against the 88,150-step retrain |
| `eval_v5_control_last32_first_run_executed.ipynb` | `lcmm-version-7 (5).ipynb` | earlier run of the same evaluation; paired comparison skipped (checkpoint not attached) |
| `eval_suite_v6_hybrid16_M32_executed.ipynb` | `lcmm-version-5.ipynb` | `eval_suite_v6` (A–H + Phase B D1–D6, GATE 1) on that checkpoint (**most recent**) |

Results: v4 in [../docs/findings.md](../docs/findings.md), v5 in [../docs/v5_findings.md](../docs/v5_findings.md) and [../docs/v5_2_findings.md](../docs/v5_2_findings.md), v6 retrain + Phase B in [../docs/v6_phase_b_findings.md](../docs/v6_phase_b_findings.md). Overview: [../PROJECT_OVERVIEW.md](../PROJECT_OVERVIEW.md).

## Running v6 on Kaggle
1. **Both notebooks are standalone.** All code is in cells, so you only upload the `.ipynb`. Data streams from the web (HF Wikipedia) as before. `CODE_ID` in the model cell fingerprints the model/data/eval code and is saved with the results.
2. `eval_suite_v6`: attach the training output that holds `ckpt_lcmm_hybrid16_M32.pt` and set `INPUT_ROOT` (cell 1) to its path (default: the train_v6 run `lcmm-version-5`).
3. **Phase C:** in `train_v6`, set `PHASE_C = "C0"` … `"C5"` (one run per session) and attach `lcmm-version-5` so the tokenizer/token files are reused, not rebuilt. Each run writes `results_<run>.json` with final metrics and a `gap` block (G = 0 and 512).
4. After the run, download the whole `/kaggle/working` folder (`eval_suite_v6_<run>.json`, `phase_b_<run>.json`, figures; for training also `log_*.csv`, `eval_*.jsonl`, `results_*.json`).
5. **Phase C queue:** upload `train_v6_phaseC_queue.ipynb`, attach the C0 run's output (data cache + C0 results) and the C1 run's output, GPU T4 x1, Internet ON, Save & Run All. About 8.5 h for C5+C2+C3, then a second version with the first one's output attached for C4 (about 5.6 h, estimated). Download `phaseC_bundle.zip`.
| `train_v6_phaseC_queue_C5_C2_C3_C4partial_executed.ipynb` | `lcmm-version-7 (2).ipynb` | Phase C queue run: C5, C2, C3 finished, C4 stopped at step 16,401 |
