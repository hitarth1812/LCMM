# LCMM — Laya Compressive Memory Mamba

A small long-context language model that **compresses a 1024-token prefix into 64 memory slots** (6.25%) and uses them to predict the next 256 tokens. Trained on English Wikipedia on a single Kaggle T4.

```
prefix (1024 tok) ──► bidirectional SSD encoder ──► Laya Writer (top-64 tokens) ──► 64 memory slots
                                                                                        │ gated cross-attention
suffix (256 tok)  ──► causal SSD decoder (6 layers) ◄──────────────────────────────────┘ (every 3rd layer)
                                   └─► next-token logits (tied embedding head)
```

## Repository layout

```
LCMM/
├── README.md                  ← you are here
├── PROJECT_OVERVIEW.md        structure, flowcharts, all findings and conclusions to date
├── docs/
│   ├── model_summary.md       architecture, config, parameter count, training facts
│   ├── model_pipeline.md      end-to-end pipeline diagram, every component, version deltas
│   ├── findings.md            v4 run: what each eval measures, results, conclusions
│   ├── v5_findings.md         v5 run (hybrid16_M32) measured with eval v5_1
│   ├── v5_2_findings.md       same checkpoint, eval v5_2 (corrected measurements)
│   ├── version_comparison.md  all versions compared (code changes + v4 vs v5 measured)
│   ├── future_upgrades.md     roadmap: trained controls, writer, memory, data, eval, engineering
│   ├── literature_review_2025_2026.xlsx  related work 2025–2026: abstract, pipeline, data, method, results
│   └── notebook_history.md    what changed between notebook versions
├── notebooks/
│   ├── README.md              which notebook to run, in what order
│   ├── training/              train_v1 / v2 / v4 / v5   (Kaggle T4, ≤12 h)
│   ├── evaluation/            eval_suite_v1 … v5_2   (no retraining, paired bootstrap CIs)
│   └── runs/                  executed Kaggle notebooks WITH outputs (source of all results)
└── checkpoint/                ckpt_lcmm_learned.pt  (not tracked by git, see .gitignore)
```

## Quick facts

| | |
|---|---|
| Parameters | 17,751,017 |
| Blocks | Mamba-2-style SSD, pure PyTorch (not Mamba-3, no custom kernels) |
| Shape | d=384, 2 encoder (bidirectional) + 6 decoder layers, vocab 16,384 |
| Memory | M=64 slots chosen from P=1024 prefix tokens by a learned MLP scorer |
| Checkpoint | step 90,069 / 96,854 planned, 10.76 h of training |

## Headline findings (v4)
- Memory helps: suffix loss 3.716 vs 4.280 with no memory (−0.56 nats); val ppl 41.4.
- The learned writer beats random/norm/stride, but only just beats a fixed last-64 memory (−0.017 nats). It is largely recency-driven and does not favour rare tokens.
- 93% of the benefit survives a 512-token gap, but exact recall of a planted fact (needle probe) fails.

## Headline findings (v5, hybrid16_M32)
- Fair no-memory baseline: memory gain 0.173 nats (3.704 vs 3.877). Wrong memory is worse than none (+0.313).
- The writer now picks rare tokens (0.486 vs 0.360 in the prefix). A fixed last-32 memory matches the whole memory to within 0.003 nats, but eval v5_2 shows the writer picks add a small, significant gain on rare-token recall (0.100 nats over the tail) and their ranking beats random.
- 74% of the benefit remains at a 512-token gap. Needle recall appears only when the needle is in the stored tail.

**Start with [PROJECT_OVERVIEW.md](PROJECT_OVERVIEW.md).** Details: [docs/model_summary.md](docs/model_summary.md), then [docs/findings.md](docs/findings.md) (v4), [docs/v5_findings.md](docs/v5_findings.md) (v5), and the cross-version report [docs/version_comparison.md](docs/version_comparison.md).
