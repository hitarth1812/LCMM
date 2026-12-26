# LCMM: project overview

**LCMM (Laya Compressive Memory Mamba)** compresses a 1,024-token prefix into a small set of memory slots and uses them to predict the next 256 tokens. It is a 17.8M-parameter model built from Mamba-2-style (SSD) blocks in pure PyTorch and trained on English Wikipedia on one Kaggle T4.

This page is the single entry point: project structure, flowcharts, and **the findings of eval v5_2, updated with the trained last-32 control**. The primary model is v5 (`lcmm_hybrid16_M32`); v4 is an exploratory pilot.

---

## 1. Project structure

```
LCMM/
├── README.md                     short intro + headline findings
├── PROJECT_OVERVIEW.md           ← this page: structure, flowcharts, findings, conclusions
├── LICENSE
├── .gitignore                    excludes checkpoint/*.pt, *.bin, *.npy
│
├── docs/
│   ├── model_summary.md          architecture, config, parameter count, caveats
│   ├── model_pipeline.md         full pipeline diagram, all components, train vs eval path, version deltas
│   ├── notebook_history.md       what changed in every notebook version
│   ├── findings.md               v4 run (lcmm/learned, M=64): full results
│   ├── v5_findings.md            v5 run (hybrid16_M32) measured with eval v5_1
│   ├── v5_2_findings.md          same v5 checkpoint re-measured with eval v5_2 (corrected)
│   ├── version_comparison.md     v1→v5 code changes + v4 vs v5 measured comparison
│   ├── future_upgrades.md        phased roadmap of planned model upgrades
│   └── literature_review_2025_2026.xlsx   23 related papers (Mamba memory, learned cache compression)
│
├── notebooks/
│   ├── README.md                 which notebook is current, what each run is
│   ├── training/                 Kaggle training notebooks (no outputs)
│   │   ├── train_v1.ipynb
│   │   ├── train_v2.ipynb        bug fixes: writer gradient, cross-attn init, fp32 norm
│   │   ├── train_v4.ipynb        HF / Kaggle data streaming
│   │   └── train_v5.ipynb        hybrid writer, M=32, memory dropout, 500M tokens
│   ├── evaluation/               evaluation-suite notebooks (no outputs)
│   │   ├── eval_suite_v1 … v4.ipynb
│   │   ├── eval_suite_v5_1.ipynb v5 checkpoints, Sections A–H
│   │   └── eval_suite_v5_2.ipynb measurement fixes (current)
│   └── runs/                     executed Kaggle notebooks WITH outputs = source of every number
│       ├── train_v4_lcmm_learned_executed.ipynb
│       ├── eval_suite_v3_executed.ipynb
│       ├── eval_suite_v4_executed.ipynb
│       ├── eval_suite_v5_hybrid16_M32_executed.ipynb
│       └── eval_suite_v5_2_hybrid16_M32_executed.ipynb   (latest)
│
└── checkpoint/
    └── ckpt_lcmm_learned.pt      v4 weights, ~213 MB, not tracked by git
```

---

## 2. Flowcharts

### 2.1 Model architecture (v5 hybrid)

```mermaid
flowchart LR
    W["Wikipedia window<br/>1,024 prefix + 256 suffix tokens"] --> P["Prefix<br/>1,024 tokens"]
    W --> S["Suffix<br/>256 tokens"]

    P --> E["Encoder<br/>2 bidirectional SSD layers"]
    E --> T["Fixed tail<br/>last 16 token states"]
    E --> LW["Laya Writer<br/>MLP scorer → top-16 picks<br/>(Gumbel top-k, straight-through)"]
    T --> M["Memory<br/>32 slots + slot position embeddings<br/>RMSNorm"]
    LW --> M

    S --> D1["Decoder layers 1–3<br/>causal SSD"]
    D1 --> X1["Gated cross-attention<br/>reads memory"]
    M --> X1
    X1 --> D2["Decoder layers 4–6<br/>causal SSD"]
    D2 --> X2["Gated cross-attention<br/>reads memory"]
    M --> X2
    X2 --> O["Tied LM head<br/>next-token prediction"]

    MD["Memory dropout 10%<br/>(training only)"] -.-> M
```

v4 differs only in the memory: 64 slots, all chosen by the writer, no fixed tail, no memory dropout. The detailed component-by-component pipeline is in [docs/model_pipeline.md](docs/model_pipeline.md).

### 2.2 Research workflow (how each version was produced)

```mermaid
flowchart TD
    A["train_v1<br/>first LCMM notebook"] --> B["train_v2<br/>fix writer gradient, cross-attn init, fp16 safety"]
    B --> C["train_v4<br/>stream Wikipedia, 150M tokens"]
    C --> R4["Run: lcmm/learned, M=64<br/>90,069 steps, 10.8 h"]
    R4 --> E4["Eval suite v1→v4<br/>Sections A–F + probes"]
    E4 --> F4["v4 findings<br/>memory helps, but writer ≈ recency cache,<br/>stores newlines, not rare tokens"]
    F4 --> D["train_v5<br/>hybrid writer, M=32, memory dropout,<br/>500M tokens"]
    D --> R5["Run: hybrid16_M32<br/>86,469 steps"]
    R5 --> E51["Eval v5_1<br/>Sections A–H"]
    E51 --> E52["Eval v5_2<br/>measurement fixes, same checkpoint"]
    E52 --> F5["Current findings<br/>writer picks rare tokens; tail does most work;<br/>no measured benefit of the writer<br/>over a trained last-32 control"]
    F5 --> N["Next: Phase D (not run)<br/>three seeds per arm, one tokenizer"]
```

### 2.3 Evaluation suite (what every eval run measures)

```mermaid
flowchart LR
    CK["Checkpoint + rebuilt data<br/>1,024 fixed held-out windows"] --> SC["Self-check<br/>decomposed pass = model.forward"]
    SC --> A["A: ablations<br/>no memory, wrong memory, swaps, drop tests"]
    SC --> B["B: recall<br/>by category, suffix position, fact position"]
    SC --> C["C: writer + slots<br/>what is stored, attention use"]
    SC --> Dn["D: needle in a haystack"]
    SC --> Eb["E: other checkpoints"]
    SC --> Fg["F: gap 0–512 tokens"]
    SC --> G["G: which prefix chunk matters"]
    SC --> H["H: one-shot vs repeated tokens"]
    A & B & C & Dn & Eb & Fg & G & H --> J["Paired bootstrap 95% CIs<br/>eval_suite_*.json + figures"]
```

---

## 3. Runs evaluated so far

| | v4 | v5 (hybrid16_M32) |
|---|---|---|
| Memory | 64 slots, all chosen by the writer | 32 slots: 16 fixed tail + 16 writer picks |
| Memory dropout | none (no-memory baseline out of distribution) | 10% (fair no-memory baseline) |
| Data | 150.1M tokens, 514 val docs | 500.1M tokens, 1,687 val docs |
| Steps | 90,069 (93% of plan) | 86,469 |
| Parameters | 17.8M | 17.8M |
| Eval notebooks | v3, v4 | v5_1, **v5_2 (corrected)** |

The two runs differ in data, M and memory dropout, so compare patterns, not absolute losses.

---

## 4. Findings to date

### 4.1 Memory helps, and the help is document-specific
| | v4 | v5 (v5_2) |
|---|---|---|
| Val loss with own memory | 3.716 | 3.704 |
| Gain vs no memory | 0.564 (inflated baseline) | **0.173** (fair) |
| Penalty for another article's memory | +0.435 | +0.314 |
| Rare recall top-1: own vs none | 0.302 vs 0.236 | 0.316 vs 0.269 |
| Gain on suffix tokens 0–32 → 128–256 | 0.98 → 0.47 | 0.52 → 0.09 |

In v5 a wrong memory is worse than none, so the decoder really relies on its memory content.

### 4.2 Most of the value sits in the last tokens of the prefix
- A fixed last-M memory gets **97% (v4) and 98% (v5)** of the full memory's gain.
- In v5 the 16 fixed tail slots are worth 0.121 nats and take **72–82% of the decoder's attention**.
- Head of the prefix: 54% of the gain in v4, **9% in v5**. Middle: 59% → 48%.
- Caveat: the decoder never sees the prefix directly, so the tail also restores text continuity across the cut. Part of its value is the task setup.

### 4.3 The writer: from recency cache to rare-token picks, without a measured benefit
The table below comes from swaps and drops inside decoders trained with their own memory. A last-32 control trained from scratch
(`v5_control_last32`, no writer, one seed) shows no detectable difference from the original v5 hybrid at the same 86,469 steps: recall loss differs by +0.0010 nats
(article-clustered 95% CI [-0.0178, +0.0200]) and loss by +0.0008 ([-0.0039, +0.0052]). Against the hybrid retrain it is 0.0339 nats lower on
recall ([-0.0573, -0.0106]), about as much as the two hybrid runs differ from each other. So there is no measured benefit of the learned writer
over a trained recency memory.

| | v4 writer | v5 writer picks (v5_2) |
|---|---|---|
| Rare-token share stored (prefix: ~0.36) | **0.113** (avoids rare tokens) | **0.614** (prefers rare tokens) |
| Favourite token type | newline (5.2×), `\n` = 13.9% of slots | capitalised words, numbers |
| Picks within last 64 tokens | ~52% of all slots | 80–81% of picks |
| Drop top-scored vs drop random | top hurts more (0.017 vs 0.004 at k=16) | top hurts more: +0.001–0.002 val, +0.007–0.011 recall, **CIs above 0** |
| Value on top of a fixed tail | n/a | **0.023 nats overall, 0.100 on rare recall** |
| Picks vs extra tail tokens | own − tail: −0.017 | own − tail: −0.003 overall, −0.041 on recall |
| Score–attention correlation | −0.69 / −0.42 | ~0 (−0.016 / +0.010; v5_1's −0.30 was an artefact) |

### 4.4 Long range
| | v4 | v5 |
|---|---|---|
| Benefit kept at a 512-token gap | 93% | 74% |
| Own memory minus tail memory across gaps | −0.016 … −0.012 | −0.0008 … −0.0004 |
| One-shot rare tokens outside the last M: doc-specific gain | 0.82 | 0.49 |
| Writer stores from the early / middle third | ~0.5% / 1.0% | 0% / 0% |

### 4.5 Exact recall
- Needle in a haystack: **exact match 0 at every depth in both versions.**
- v5 shows the first sign of recall: when the needle is in the stored tail, its NLL falls to 7.98 vs 8.48 with no memory. Needles placed earlier are never stored.
- In v5, exact storage matters: an exact hit gains 0.95 nats vs 0.37 when nothing nearby is stored. In v4, neighbouring slots (contextual summaries) worked as well as exact ones.

### 4.6 Slot use
- Effective slots used by the decoder: 16–21 of 64 (v4); **about 7 of 32** (v5).
- 12–33% of slots get almost no attention.

---

## 5. Conclusions so far

1. **The compressive memory works.** A 32-slot memory of a 1,024-token prefix reduces suffix loss by 0.17 nats against a fair no-memory baseline, and the gain depends on the right article.
2. **Most of that gain comes from the end of the prefix.** A fixed tail recovers ~98% of it. The design question is now whether learned selection can add meaningfully on top, not whether memory helps.
3. **v5 fixed the writer's selection behaviour.** It went from avoiding rare tokens (v4) to strongly preferring them, and in the original v5 checkpoint its ranking was statistically better than random.
4. **No measured benefit of the learned writer over a trained recency memory.** In the original v5 decoder, dropping the picks costs 0.023 nats overall and 0.100 on recall tokens, and swapping them for extra tail tokens costs 0.041 on recall. A last-32 control trained from scratch closes that gap (section 4.3). One seed per model, so this does not show that recency is better.
5. **The writer is still short-sighted.** 80% of its picks sit in the last 64 tokens and nothing is stored from the first two thirds of the prefix, so long-range one-shot recall remains weak and the needle test fails outside the tail.
6. **The decoder ignores writer scores** when attending, and uses only about a fifth of the slots.
7. **Measurement matters.** Two v5_1 conclusions (writer ranking ≈ random, negative score–attention correlation) were artefacts corrected in v5_2. The v5 numbers here rest on v5_2; the control comparison is from `eval_v5_control_last32_executed.ipynb`.

## 6. Open questions and next steps
| Priority | Experiment | Why |
|---|---|---|
| 1 | Phase D: three seeds per arm on one tokenizer (**not run**) | The trained last-32 control has one seed; seed-to-seed variation is not measured |
| 2 | Train `suffix_only` | Trained lower bound |
| 3 | Push the writer away from the tail: e.g. exclude the last 64 positions from picks, or train with `GAP_MAX` | 80% of picks overlap the tail's neighbourhood |
| 4 | `log σ(score)` as a cross-attention logit bias | Attention currently ignores writer scores |
| 5 | `STATE_SLOTS=True`, `ENC_BIDIR=False` | Encoder summary states as memory; head chunk carries only 9% of the gain |
| 6 | Smaller M (e.g. 16) | Only ~7 of 32 slots are effectively used |

The full roadmap, with success criteria and run order, is in [docs/future_upgrades.md](docs/future_upgrades.md).

## 7. Caveats
- Mamba-2 (SSD) blocks in pure PyTorch, not Mamba-3. The "Laya Writer" is a small scorer trained from scratch, not the pretrained Laya model.
- Swap and chunk tests evaluate the trained decoder on inputs it was not trained with. They suggest, but do not prove, what a model trained that way would do.
- v4 and v5 differ in data, memory size and memory dropout.
- Only one seed per full-length run. The only full-length trained baseline is the last-32 control; the 30,000-step Phase C runs mix two tokenizers (see [results/phase_c_summary.md](results/phase_c_summary.md)).

Details: [docs/v5_2_findings.md](docs/v5_2_findings.md), [docs/v5_findings.md](docs/v5_findings.md), [docs/findings.md](docs/findings.md), [docs/version_comparison.md](docs/version_comparison.md).
