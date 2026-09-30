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
├── docs/
│   ├── model_summary.md       architecture, config, parameter count, training facts
│   ├── findings.md            what is verified, what each eval measures, results table
│   └── notebook_history.md    what changed between notebook versions
├── notebooks/
│   ├── README.md              which notebook to run, in what order
│   ├── training/              train_v1 / v2 / v4   (Kaggle T4, ≤12 h)
│   ├── evaluation/            eval_suite_v1 … v4   (no retraining, paired bootstrap CIs)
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

## Headline findings
- Memory helps: suffix loss 3.716 vs 4.280 with no memory (−0.56 nats); val ppl 41.4.
- The learned writer beats random/norm/stride, but only just beats a fixed last-64 memory (−0.017 nats). It is largely recency-driven and does not favour rare tokens.
- 93% of the benefit survives a 512-token gap, but exact recall of a planted fact (needle probe) fails.

Start with [docs/model_summary.md](docs/model_summary.md), then [docs/findings.md](docs/findings.md).
