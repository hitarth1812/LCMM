# LCMM — Laya Compressive Memory Mamba

A small long-context language model that **compresses a 1,024-token prefix into 32 memory slots** and uses them to predict the next 256 tokens. The slots are the last 16 prefix states (a fixed tail) plus 16 states picked by a learned scorer, the Laya Writer. Trained on English Wikipedia on a single Kaggle T4.

```
prefix (1024 tok) ──► bidirectional SSD encoder ──┬─► fixed tail (last 16 states) ──┬──► 32 memory slots
                                                  └─► Laya Writer (16 picks) ───────┘          │ gated cross-attention
suffix (256 tok)  ──► causal SSD decoder (6 layers) ◄──────────────────────────────────────────┘ (every 3rd layer)
                                   └─► next-token logits (tied embedding head)
```

This is the primary model (v5, `lcmm_hybrid16_M32`). A **trained last-32 recency control** (`v5_control_last32`) has no writer and
stores the last 32 states instead. The comparison shows no measured benefit of the learned writer over that trained recency memory.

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
│   ├── notebook_history.md    what changed between notebook versions
│   ├── v6_phase_b_findings.md retrain of the v5 config + writer diagnostics
│   └── REPRODUCIBILITY.md     environments, which result comes from which run, what is missing
├── notebooks/
│   ├── README.md              which notebook to run, in what order
│   ├── training/              train_v1 … v6, the Phase C / D queues, train_v5_control_last32
│   ├── evaluation/            eval_suite_v1 … v6, eval_needle_v6, eval_v5_control_last32
│   └── runs/                  executed Kaggle notebooks WITH outputs
├── run                        Code Ocean entry point (runs the two CPU demos)
├── scripts/                   quickstart.py, custom_selection.py, rule_study.py, paired_same_step.py, exports
├── configs/                   notebook settings as JSON
├── data/                      logs and records of the last-32 control run (no large files)
├── results/                   summary of the 30,000-step controls
└── checkpoint/                ckpt_lcmm_learned.pt  (not tracked by git, see .gitignore)
```

## Install and quick start
```powershell
git clone https://github.com/hitarth1812/lcmm.git
cd lcmm
pip install -r requirements.txt        # versions of the control training run (Python 3.12, torch 2.10.0)
python scripts/quickstart.py           # CPU demo, about 30 s: builds a tiny LCMM, shows what each memory rule keeps
python scripts/custom_selection.py     # CPU demo: scores a custom memory selection rule on a tiny untrained model
```
The two CPU demos need only `torch` and `numpy`; the other pinned packages are for the notebooks.

Training and the real experiments run on Kaggle (GPU T4 x1); see [notebooks/README.md](notebooks/README.md) and
[docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md) (environments, configuration files in `configs/`, which result comes from which
notebook, regenerating tables with `scripts/reproduce_phaseD_tables.py`, and a table of **unavailable** checkpoints and logs).
Release notes: [RELEASE_NOTES.md](RELEASE_NOTES.md).

## Code Ocean capsule
The `run` script in the repository root is the capsule's entry point. It runs `scripts/quickstart.py` and
`scripts/custom_selection.py` on the CPU and saves their output to `/results/quickstart.txt` and `/results/custom_selection.txt`.
Both demos use tiny untrained models and random tokens. The capsule shows that the code runs; it does **not** reproduce the
paper's numbers, which come from the executed notebooks in `notebooks/runs/`.

## Quickstart: Evaluating a Custom Selection Rule
A rule receives the prefix tokens, the encoder states and the memory budget `M`, and returns the prefix positions to keep.
It cannot see the suffix it is scored on. Run this from the repository root:

```python
import sys; sys.path.insert(0, "scripts")
import torch
from custom_selection import tiny_setup, load_setup, evaluate_rule

def every_other(prefix, states, M):          # prefix (B, P), states (B, P, d)
    B, P = prefix.shape
    return torch.arange(P - 2 * M + 1, P, 2).expand(B, M)   # (B, M) slot positions

model, windows, doc_ids = tiny_setup()       # untrained model, random tokens: a code check only
# model, windows, doc_ids = load_setup("ckpt_lcmm_hybrid16_M32.pt", "data_dir")   # real evaluation
evaluate_rule(model, windows, doc_ids, every_other)
```

It prints the suffix loss with the model's own memory, without memory and with your slots, plus a 95% article-clustered
interval for the difference. `load_setup` needs a checkpoint and the training run's `tokens_hf.bin` and `docs_hf.npy`.
The decoder is not retrained, so this tests a swap of slots, not a separately trained selection rule.

Pass `rare=rare_tokens("data_dir")` to get recall loss too (the loss on rare tokens that occur in the prefix).
`python scripts/rule_study.py CHECKPOINT DATA_DIR OUT.json` scores six hand-written rules; the results for the original
hybrid and the control are in `data/rule_study_*.json`. As a swap, keeping the 16 most recent rare tokens beside the last
16 states lowers recall loss by 0.029 (hybrid) and 0.047 (control) and raises overall loss by 0.0015 and 0.0088. No model
has been trained with that rule.

## Pretrained Checkpoints
Weights are not stored in git. They are attached to [release v1.0.2](https://github.com/hitarth1812/LCMM/releases/tag/v1.0.2), with the tokenizer (`tokenizer_hf.json`),
the article index (`docs_hf.npy`) and checksums.

| File | Memory rule | Training steps | Parameters | Availability |
|---|---|---|---|---|
| `lcmm_v5_original_step86469.pt` | learned hybrid, original v5 | 86,469 | 17,751,017 | release v1.0.2 |
| `lcmm_control_last32_step86469.pt` | last 32 states, no writer | 86,469 | 17,602,792 | release v1.0.2 |
| `ckpt_lcmm_hybrid16_M32.pt` | learned hybrid, retrain of v5 | 88,150 | 17,751,017 | from the author on request |

The files hold weights and configuration only, so training cannot be resumed from them. Scoring also needs `tokens_hf.bin`,
which the training notebook rebuilds from the public corpus with the released tokenizer. The original v5 checkpoint was
recovered after release v1.0.1 and reproduces its first evaluation; its training log was not retained. See
[docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md).

## Quick facts

| | Primary model (v5 hybrid) | Trained last-32 control |
|---|---|---|
| Run name | `lcmm_hybrid16_M32` | `v5_control_last32` |
| Memory | M=32 slots: last 16 states + 16 writer picks | M=32 slots: last 32 states, no writer |
| Parameters | 17,751,017 | 17,602,792 |
| Training steps | 86,469 (original v5); 88,150 (retrain) | 86,469 |

Both use a prefix of 1,024 tokens, a suffix of 256, d=384, 2 bidirectional encoder layers, 6 decoder layers, a 16,384-token vocabulary
and Mamba-2-style SSD blocks in pure PyTorch (not Mamba-3, no custom kernels).

## Headline findings (v5 hybrid and trained control)
Losses are in nats per token on 1,024 held-out windows. "Recall tokens" are rare target tokens that also occur in the prefix.

- **Memory helps, and it must be the right memory.** The original v5 model gains 0.173 nats over no memory (3.704 vs 3.877).
  Another article's memory costs +0.314 nats against the model's own, which is worse than no memory.
- **Swapping the slots of the original v5 model for the last 32 states** costs +0.0034 nats overall and +0.041 nats on recall
  tokens. This tests a decoder trained on the hybrid memory, not a separately trained model.
- **A recency control trained from scratch shows no detectable difference from the learned hybrid.** Against the original v5 model, at the same 86,469
  steps and on identical windows, control minus hybrid is +0.0008 nats in loss (95% article-clustered CI [-0.0039, +0.0052]),
  +0.0010 in recall loss ([-0.0178, +0.0200]) and -0.0028 in recall top-1 accuracy ([-0.0066, +0.0009]).
  `python scripts/paired_same_step.py` recomputes this from the per-window losses in `data/`.
- **Against the hybrid retrain** the control is 0.0339 nats lower on recall tokens ([-0.0573, -0.0106]; loss -0.0060,
  [-0.0125, +0.0012]). The two hybrid runs themselves differ by 0.0349 on recall, and the retrain had 1.9% more steps.
- **Conclusion: no measured benefit of the learned writer over a trained recency memory.** At equal steps there is no
  measured difference in the other direction either. There is one seed per model.
- In the original v5 model, 74% of the memory benefit remains at a 512-token gap. Exact recall of a planted fact (needle probe) is
  0 at every depth. Needle runs with positive controls and the three-seed comparison (Phase D) are **not run**.

## Exploratory pilot (v4, 64 slots)
v4 is an earlier pilot, not the main model. All 64 slots were chosen by the writer, with no fixed tail and no memory dropout. It was
trained on 150.1M tokens and stopped at step 90,069 of 96,854 (10.76 h). Its losses are not directly comparable with v5.

- Suffix loss 3.716 vs 4.280 with no memory (−0.56 nats; the no-memory baseline is out of distribution, so this gain is inflated); val ppl 41.4.
- The writer beats random/norm/stride selection when slots are swapped, but beats a fixed last-64 memory by only 0.017 nats. It is largely
  recency-driven and does not favour rare tokens.
- 93% of the benefit survives a 512-token gap, but exact recall of a planted fact (needle probe) fails.

**Start with [PROJECT_OVERVIEW.md](PROJECT_OVERVIEW.md).** Details: [docs/model_summary.md](docs/model_summary.md), then [docs/findings.md](docs/findings.md) (v4), [docs/v5_findings.md](docs/v5_findings.md) (v5), and the cross-version report [docs/version_comparison.md](docs/version_comparison.md).
