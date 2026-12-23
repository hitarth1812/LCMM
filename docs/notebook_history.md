# Notebook history

## Training
- **v1 → v2**
  - Experiment order changed: `full_context` runs first because it is slowest and fixes `TOTAL_STEPS` for equal-token comparisons.
  - Mixer output norm kept in ≥fp32 (fp16 overflow safety).
  - Cross-attention: output projection zero-initialised and gate bias 0 (was −4), so training still starts as plain Mamba without throttling early gradients.
  - Writer straight-through gradient moved to **after** `mem_norm` (RMSNorm is scale-invariant, so scaling before it gave the scorer ~zero gradient). Norm-writer uses the pre-norm magnitude.
  - New unit tests: `random` writer in the mode sweep, and a check that the learned writer receives a non-zero gradient.
- **v2 → v4**
  - Data source option: `hf` (stream `wikimedia/wikipedia` 20231101.en, auto-reconnect, optional `HF_TOKEN`) or `kaggle_sc` (Kaggle Structured Contents).
  - Cached files are tagged by source (`tokens_hf.bin` …) so sources never mix.

## Evaluation
- **v1 → v2**: input is the uploaded dataset `hitarthkhatiwala/lcmm-output`; a checkpoint that Kaggle auto-extracted into a folder is re-zipped so `torch.load` works.
- **v2 → v3**: if tokenizer/tokens/docs are missing they are rebuilt exactly as in training; aborts if first-batch loss > 7.0 (tokenizer/data mismatch guard).
- **v3 → v4**: Section F — gap evaluation (prefix ends G = 0/128/256/512 tokens before the suffix).

## v5 (training `train_v5`, evaluation `eval_suite_v5_1`)
- **Training:** hybrid writer (fixed last 16 tokens + learned picks), `WRITER="tail"` control, M=32, `MEM_DROPOUT=0.1`, `TOKEN_BUDGET` 500M, speed calibration at steps 1500–2500, evals on a fixed step grid, clip-rate and writer grad-norm logging; optional `STATE_SLOTS`, `ENC_BIDIR=False`, `GAP_MAX`. See [v5_findings.md](v5_findings.md).
- **Evaluation:** loads v5 and v4 checkpoints; state-slot ablations; writer-only picks reported separately from the fixed tail; attention share on state slots; Section G (which prefix chunk carries the value) and Section H (gain by repeat count).

## Evaluation v5_2
- Measurement fixes on the same v5 checkpoint, no retraining: Spearman(writer score, attention) and drop tests computed within writer picks only (the fixed tail's scores are never used); new tail-only and picks-only variants; separate writer-pick hit rate; gap column renamed to `writer picks in last 64`; wrong-memory control always uses a different article. See [v5_2_findings.md](v5_2_findings.md).

## v6 (training `train_v6`, evaluation `eval_suite_v6`) — Phase A refactor + Phase B diagnostics
- **Shared code:** model (verbatim copy of `train_v5` code cell index 4), data prep and sampler (`train_v5` cells 6–7), `evaluate()` (`train_v5` cell 9), eval helpers (`eval_suite_v5_2` cell 5) and the correctness tests are written as functions in code cells. `train_v6` and `eval_suite_v6` hold identical copies of the model/data/eval cells; `CODE_ID` fingerprints them. Both notebooks stay standalone (no package, no repo link). Checked locally before release: identical parameters, logits, selection and writer gradients vs the v5 cell code in 10 configurations; the v4 checkpoint loads strictly and gives identical logits; both notebooks run end to end on a tiny CPU/GPU configuration.
- **Training:** new flag `WRITER_NO_WD` (default `False` = v5); `RUN_TAG` naming suffix; refuses to resume a checkpoint that is already past `TOTAL_STEPS`; `CODE_ID` stored in the config.
- **Evaluation:** sections A–H verbatim from v5_2; a reproduction check against the executed v5_2 first-batch loss (3.969); Phase B diagnostics D1 (writer-score spread, pick-boundary margin and fp16 ties, Gumbel exploration per τ, σ′ at picks, score vs distance), D2 (oracle picks, upper bound), D3 (final `evaluate()` on 200 batches, tokens processed, training hours), D4 (gain by suffix position, 8 bins), D5 (needle code-token rank/probability, attention on stored needle slots), D6 (article-clustered bootstrap); GATE 1 read-out cell; writes `phase_b_<run>.json`. The reproduction check is keyed `<run>@<step>`, so it only applies to the original v5 checkpoint (step 86,469). The default `INPUT_ROOT` is the train_v6 run output (`lcmm-version-5`).
- **Runs:**
  - `train_v6` retrained the v5 config: 88,150 steps, val 3.7149.
  - `eval_suite_v6` was run on that checkpoint.
  - Results and the GATE 1 decision are in [v6_phase_b_findings.md](v6_phase_b_findings.md).

## v6, Phase C (trained controls, short protocol)
- **`PHASE_C` presets** in the `train_v6` config cell. Each preset sets `TOTAL_STEPS=30000` and run tag `_p30k`; the seed is 1234 unless stated.
  - C0: hybrid16_M32 (reference).
  - C1: `WRITER="tail"` (summary tail).
  - C2: `WRITER="tail"` + `ENC_WINDOW=32` (true recency cache).
  - C3: `suffix_only`.
  - C4: `full_context` with `DEC_LAYERS=12` (17.6M params vs 17.8M).
  - C5: C0 with `SEED=4321`.
- **New flag `ENC_WINDOW`** (default 0 = v5): the encoder sees only the last N prefix tokens, and memory = those N states at their real positions.
  - It is implemented in the additions block (`LCMM.encode` falls through to the unchanged v5 method when the flag is 0).
  - `check_cfg()` rejects it unless `WRITER="tail"`, `M=N` and there are no state slots.
  - Tests: off = bit-identical (hybrid and tail); on = memory ignores tokens before the window, depends on tokens inside it, no causality leak.
- **`FINAL_GAPS=(0, 512)`** (reporting only): the final cell runs `gap_eval` for every mode. It uses the same windows as eval Section F (it matched Section F exactly on a local checkpoint) and fills the GATE 2 "gap-512" column.
- **Run names:** they get `_encwin<N>`, plus `_s<SEED>` when the seed is not 1234.
- **Fix:** the tests now run on a config with every v6 flag at its default. Before, a C2 run's `ENC_WINDOW` leaked into the v5 tests and failed them.
- **Checks:** all six presets run end to end locally, and the flag-off model is bit-identical to the `train_v5` cell code in 9 configs (logits, picks, all gradients). `CODE_ID` is `4cb03e9e55a4`.
- **`train_v6_phaseC_queue.ipynb`:** queue runner for the pending Phase C controls (C5, C2, C3, C4). Code cells 1-5 and the run cells (embedded as text, checked identical to `train_v6` cells 7-14) are unchanged, so `CODE_ID` stays `4cb03e9e55a4`. New: preflight of all six presets, skip-if-finished (`results_*.json` with `finished: true`), resume of an unfinished run, one out-of-memory retry (`BATCH=8, ACCUM=2`), GATE 2 summary with the seed-spread reading rule, `phaseC_bundle.zip`. Smoke-tested locally (tiny synthetic data; queue, skip, OOM retry, session-limit stop and resume); not yet run on Kaggle.

## Reviewer-requested additions (Phase D, needle evaluation, reproducibility)
- **`train_v6_phaseD_queue.ipynb`:** same model/data/evaluation/run cells as `train_v6` (verified identical by the builder; `CODE_ID` `4cb03e9e55a4`).
  - Only change in the run cells: the writer gradient norm in the training log is printed as `%.3e` (was `%.3f`, which showed 0.000).
  - New: data fingerprint check (a run on a different tokenizer or split is refused), per-window scoring of 4,096 fixed validation windows, fp32 writer gradient diagnostics, adoption of finished Phase C runs, seed/arm statistics with article-clustered bootstrap and an a-priori equivalence margin of 0.01 nats, `environment.json`.
- **`eval_needle_v6.ipynb`:** new evaluation notebook (parts A, B1, B2, see `notebooks/README.md`); it reuses the `train_v6` code cells unchanged.
- **Repository:** `scripts/`, `configs/`, `requirements.txt`, `results/`, `docs/REPRODUCIBILITY.md`, `RELEASE_NOTES.md`.
- **`train_v5_control_last32.ipynb`:** trained last-32 recency control. Model/data/evaluation cells are those of `train_v6` with three asserted edits to the model cell (`"last32"` added to `LCMM.WRITERS`; for `last32` the writer MLP is built and immediately deleted, so every later layer gets exactly v5's initial weights; `last32` selects `arange(P - M, P)` like `tail`). `CODE_ID` is recomputed (`919a3c74e1e2`). Resuming picks the checkpoint with the highest step and carries the earlier logs over. A data guard stops the run unless the data have 168,794 articles, 1,687 held out and 500.1M tokens. Pre-training tests: SSD scan vs recurrence, decoder causality, memory-dropout equivalence, control integrity (slots 992..1023, no writer parameters, parameter difference to the hybrid = 148,225). Local smoke test passed (tiny data); the real run has NOT been executed.
- **`eval_v5_control_last32.ipynb`:** evaluation of that control plus a per-window paired comparison with the v5 hybrid. Same eval seed as `eval_suite_v5_2/v6` (999). Local smoke test passed with a synthetic hybrid checkpoint; the real run has NOT been executed.
- **`train_v6_phaseD_queue.ipynb` fix (data guard):** a first Kaggle session trained three runs on the 20M-token `wiki_v5_PILOT` token file (the guide had said to attach that folder for its tokenizer; the data cell looked up each file separately and had no size check). Those results are NOT usable. The notebook now takes all three data files from one folder, stops unless they are the v5 data (168,794 articles, 1,687 held out, 500.1M tokens), re-uses no Phase C checkpoint (`ADOPT = {}`), and its guide is corrected.
