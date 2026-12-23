# Model summary

> **This page describes the v4 pilot (64 slots).** The primary model is v5 (`lcmm_hybrid16_M32`): the same blocks and parameter count
> (17,751,017), but 32 slots (last 16 states + 16 writer picks), 10% memory dropout and 500.1M training tokens. The trained last-32 control
> has no writer and 17,602,792 parameters. See [../PROJECT_OVERVIEW.md](../PROJECT_OVERVIEW.md).

## Architecture
| Component | Detail |
|---|---|
| Token embedding | 16,384 × 384, tied with the LM head |
| Encoder | 2 × `BiLayer` (forward + reversed SSD scan, separate params, summed) over the 1024-token prefix |
| **Laya Writer** | MLP scorer `Linear(384,384) → GELU → Linear(384,1)`; v4 keeps the **top-64** prefix states in original order (v5: 16 picks + the last 16 states) |
| Writer training | Gumbel top-k exploration (τ 1.0 → 0.1) + straight-through weight `σ(score)` applied after `mem_norm` |
| Slot positions | `Embedding(1024, 384)` added to each kept state, so slots know where they came from |
| Decoder | 6 causal SSD layers over the 256-token suffix |
| Memory read | `GatedCrossAttn` after decoder layers 3 and 6 (`CROSS_EVERY=3`), 6 heads, no mask; zero-init output projection so it starts as plain Mamba |
| SSD block | d_state 64, expand 2, headdim 64, chunk 64 (Mamba-2-style, pure PyTorch, checked against a sequential recurrence) |

**Parameters: 17,751,017** (from the checkpoint). Baselines `full_context` / `suffix_only` have ≈12.0M (no encoder or cross-attention).

## Modes (same targets in every mode)
| MODE / WRITER | Role |
|---|---|
| `lcmm` / `learned` | v4 pilot (the primary v5 model uses `hybrid`) |
| `lcmm` / `norm` | heuristic writer (pre-norm magnitude) |
| `lcmm` / `random` | selection baseline |
| `full_context` | decoder reads the whole prefix (upper-ish bound) |
| `suffix_only` | no prefix access (lower bound) |

## Training setup of v4 (from the checkpoint's saved config)
| | |
|---|---|
| Data | `wikimedia/wikipedia` 20231101.en, streamed; ≈150M tokens, articles ≥1281 tokens; 16k BPE tokenizer |
| Window | P=1024 prefix, S=256 suffix (+1 target shift) |
| Optimiser | LR 1.5e-3 (min 10%), warmup 500, weight decay 0.1, clip 1.0, batch 16 |
| Validation | last 1% of documents; rare-token mask = top 1000 |
| Seed | 1234 |
| Checkpoint state | step **90,069** of 96,854 planned; 38,749 s (**10.76 h**) of training |

Note: the checkpoint stopped at 93% of the planned schedule, so the LR had not fully decayed.

## Known caveats
- Mamba-2 (SSD), not Mamba-3: no complex state or trapezoidal discretisation, no custom CUDA kernels.
- The "Laya Writer" is a scorer trained from scratch, not the pretrained `convaiinnovations/laya` model.
- Parameter counts differ between `lcmm` and the baselines. For a matched baseline run `full_context` with `DEC_LAYERS=12`.
- The sampler weights articles by window count, so long articles are over-represented.
- The generation cell is a demo that re-runs the parallel decoder each step. O(1)-per-token recurrent inference is not implemented.
