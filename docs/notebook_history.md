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
