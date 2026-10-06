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
