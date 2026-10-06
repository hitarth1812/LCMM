# Version comparison: v1 → v5

Only **v4** and **v5** have executed runs with measured results (`notebooks/runs/`). v1–v3 training notebooks were never executed in the files available, and the v1–v3 eval notebooks were only run against the v4 checkpoint (`eval_suite_v3_executed`), so they have no results of their own. This report therefore compares the code changes across all versions and the measured behaviour of v4 vs v5.

Sources: [findings.md](findings.md) (v4), [v5_findings.md](v5_findings.md) and [v5_2_findings.md](v5_2_findings.md) (v5; v5_2 corrects two v5_1 measurements and takes precedence), [notebook_history.md](notebook_history.md).

## 1. How the versions differ

### Training notebooks
| | v1 | v2 | v4 | v5 |
|---|---|---|---|---|
| Executed run available | no | no | **yes** (step 90,069) | no (eval of its checkpoint: yes) |
| Experiment order | learned → norm → … | `full_context` first (sets steps) | same as v2 | key control `tail`, plus state-slot and encoder variants |
| Mixer norm precision | fp16 | ≥fp32 | ≥fp32 | ≥fp32 |
| Cross-attention init | gate bias −4 | zero-init output proj, gate bias 0 | same | same |
| Writer gradient | before `mem_norm` (≈0 gradient) | after `mem_norm` + unit test | same | same |
| Writer types | learned, norm | + random | learned, norm, random | **hybrid (16 fixed tail + learned)**, tail, learned, norm, random |
| Data | Wikipedia cache | same | HF stream or Kaggle Structured Contents, 150M tokens | 500M tokens, rebuilt if cache is smaller |
| Memory size M | 64 | 64 | 64 | **32** |
| Memory dropout | no | no | no | **0.1** (fair no-memory baseline) |
| Eval schedule | every 45 min | every 45 min | every 45 min | fixed step grid |
| Speed calibration | steps 10–60 | steps 10–60 | steps 10–60 (run stopped at 93%) | steps 1500–2500, margin 0.93 |
| Options | | | | state slots, forward-only encoder, gap training |

### Evaluation notebooks
| | v1 | v2 | v3 | v4 | v5_1 |
|---|---|---|---|---|---|
| Sections | A–E | A–E | A–E | A–F | A–H |
| Loads | Kaggle notebook output | uploaded dataset, re-packs extracted checkpoints | rebuilds missing data, mismatch guard | same + Section F | v5 and v4 checkpoints |
| New analyses | | | | gap evaluation, chunk and repeat probes | state-slot ablations, writer-only picks, chunk value (G), repeat count (H) |

## 2. Measured comparison: v4 vs v5
Both are 17.8M-parameter `lcmm` models evaluated with the same method (1,024 held-out windows, paired bootstrap 95% CIs).

**Caution:** the runs differ in data size and validation split (514 vs 1,687 documents), M (64 vs 32), memory dropout and training length, so absolute losses are not strictly comparable. Compare the *patterns*. The v4 no-memory baseline was out of distribution, so its gain-vs-no-memory is inflated.

### Setup
| | v4 `lcmm/learned` | v5 `hybrid16_M32` |
|---|---|---|
| Steps | 90,069 of 96,854 (93%) | 86,469 |
| Corpus | 150.1M tokens | 500.1M tokens |
| Memory | 64 writer slots | 32 slots: 16 fixed tail + 16 writer |
| Memory dropout | 0 | 0.1 |
| Val loss (own memory) | 3.7158 | 3.7039 |

### Does memory help?
| | v4 | v5 |
|---|---|---|
| Gain vs no memory (nats) | 0.564 (baseline out of distribution) | **0.173** (fair baseline) |
| Penalty of a wrong window's memory vs own | +0.435 | +0.313 |
| Wrong memory worse than none? | no (0.435 < 0.564) | **yes** (0.313 > 0.173) |
| Recall top-1: own vs no memory | 0.302 vs 0.236 (+0.067) | 0.316 vs 0.269 (+0.047) |
| Benefit on suffix tokens 0–32 / 32–128 / 128–256 | 0.98 / 0.56 / 0.47 | 0.52 / 0.17 / 0.09 |

### Is the learned writer worth it?
| | v4 | v5 |
|---|---|---|
| Fixed tail memory vs own (Δ loss) | +0.017 | **+0.003** |
| Tail share of own gain | 97% | 98% |
| Own − tail across gaps G=0…512 | −0.016 … −0.012 | −0.0008 … −0.0003 |
| Beats random / norm / stride? | yes (by 0.12–0.23) | yes (by 0.06–0.14) |
| Drop top-k scored vs drop random-k | 0.017 vs 0.004 at k=16 (scored hurts more) | v5_2, within writer picks: top − random = +0.001–0.002 val, +0.007–0.011 recall (**CIs above 0**) |
| Value of writer picks on top of tail (v5_2) | n/a | 0.023 nats overall, 0.100 on recall |

In both versions the writer's ranking carries some information. In v5 (v5_2 measurement) the effect is small but significant, and concentrated on rare-token recall.

### What the writer selects
| | v4 | v5 |
|---|---|---|
| Rare-token share stored vs in prefix | 0.113 vs 0.361 | **0.486 vs 0.360** |
| Slots within the last 64 prefix tokens | ~52% | ~70% (81% of the writer's own picks) |
| Most preferred token type | newline/whitespace (5.2×) | capitalised words (1.29×) |
| Most stored token | `\n` (13.9% of slots) | ` the` (2.6%) |
| Distinct stored ids / entropy / top-10 share | 4,114 / 7.7 bits / 39% | 8,468 / 11.5 bits / 12.4% |
| Writer hit rate: early / middle / late third | 0.5% / 1.0% / 9.7% | 0% / 0% / 40% |

### How the decoder uses the slots
| | v4 | v5 |
|---|---|---|
| Effective slots (after layer 2 / 5) | 20.9 / 16.2 of 64 | 6.8 / 6.8 of 32 |
| Slots with < 1/(4M) attention mass | 19% / 12% | 33% / 19% |
| Spearman(writer score, attention) | −0.69 / −0.42 | ~0 over writer picks (−0.016 / +0.010, v5_2); v5_1's −0.30 / −0.25 was an artefact |
| Attention share on fixed tail / writer picks | n/a | 82% / 18% and 72% / 28% |
| Gate mean | 0.18 / 0.34 | 0.20 / 0.36 |

### Long range and recall
| | v4 | v5 |
|---|---|---|
| Benefit retained at gap 512 | 93% | 74% |
| Exact-hit slots: share / gain | 7% / 0.93 | 29% / 0.95 |
| Neighbour-stored slots: share / gain | 42% / 1.23 | 8% / 0.52 |
| Needle, very end: NLL with memory vs no memory | 8.788 vs 8.681 (no help) | **7.977 vs 8.476** (helps) |
| Needle exact match | 0 at every depth | 0 at every depth |
| One-shot rare, not in last M tokens: gain / doc-specific | 0.72 / 0.82 (last 64) | 0.27 / 0.49 (last 32) |
| Value of head chunk (share of own gain) | 54% | 9% |
| Value of middle chunk | 59% | 48% |
| Value of tail chunk | 97% (64 tokens) | 98% (32 tokens) |

## 3. Reading the comparison
1. **v5 delivered the engineering fixes it targeted:** a fair no-memory baseline, a writer that selects rare tokens, a more diverse token selection, and a needle probe that shows recall when the needle is in the stored tail.
2. **The learned writer matters only a little.** The fixed tail recovers 97–98% of the gain in both versions. In v5 the writer picks add 0.023 nats overall and 0.100 on rare recall over the tail, and their ranking beats random (v5_2). The v4 gap-evaluation advantage (own beats tail) shrank by an order of magnitude.
3. **Part of the apparent drop in memory gain (0.564 → 0.173) is a measurement correction, not a regression.** v4 compared against a baseline the model never saw in training. v5's wrong-memory-is-worse-than-none result (0.313 vs 0.173) is the more trustworthy picture of how the decoder relies on its memory.
4. **v5 stores less in total.** With M=32 and 7 effective slots, v5 retains less benefit at long gaps (74% vs 93%, partly because the baseline changed), and exact-position storage matters more (29% of recalled tokens are exact hits).
5. **Neither version recalls a planted fact exactly** (0 exact matches at every depth).
6. **Head of the prefix is nearly useless in v5** (9% of the gain), consistent with the idea that the backward scan adds little. `ENC_BIDIR=False` is the cheap next experiment.

## 4. What would settle the open questions
- Train v5 variants with identical steps and data: `WRITER="tail"` (the key control), `suffix_only`, `WRITER="learned"` at M=32, `STATE_SLOTS=True`, `ENC_BIDIR=False`. Then run Section E across them. Until then, conclusion 2 relies on swapping selections into a decoder trained on the hybrid memory.
- Resume or complete the training schedule (v4 stopped at 93%), and re-run v4 under v5's data and memory dropout to separate effects of the data and the method.
- The log σ(score) logit bias in cross-attention, which the training notebook lists as the next step if the writer stays unselective.
