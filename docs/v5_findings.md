# v5 run: hybrid16_M32

> **Correction (eval v5_2):** two results on this page were measurement artefacts of eval v5_1 and are superseded by [v5_2_findings.md](v5_2_findings.md): (1) the writer's ranking *is* better than random within its own picks (+0.001–0.002 val, +0.007–0.011 recall, CIs above 0), and the picks add 0.023 nats (0.100 on recall) on top of the tail; (2) the score–attention correlation is ~0 over writer picks, not negative. Everything else on this page is unchanged in v5_2.

Executed notebook: [`notebooks/runs/eval_suite_v5_hybrid16_M32_executed.ipynb`](../notebooks/runs/eval_suite_v5_hybrid16_M32_executed.ipynb) (original download `notebooke28cdac39e.ipynb`). Sources: [`train_v5.ipynb`](../notebooks/training/train_v5.ipynb), [`eval_suite_v5_1.ipynb`](../notebooks/evaluation/eval_suite_v5_1.ipynb).

All numbers are read from the executed notebook (paired bootstrap 95% CIs, 1,024 fixed held-out windows). The training notebook for this run was not executed in the files I have, so the final training metrics are not available. The one exception is the mid-training eval line you pasted (step 28,500, section 4).

## 1. What v5 changed (from the v4 findings)
| v4 finding | v5 change |
|---|---|
| Writer converged on the last tokens (52% of slots from the last 64) | `WRITER="hybrid"`: fixed last 16 tokens + writer picks the rest. `"tail"` added as the key control |
| Top-32 slots lost only ~0.03 nats vs 64 | `M=32` |
| "No memory" ablation was out of distribution | `MEM_DROPOUT=0.1`, so no-memory is a fair baseline and `gain_vs_nomem` is the main metric |
| Train/val gap grew (data repeated) | `TOKEN_BUDGET` 150M → 500M |
| Calibration stopped the run at 93% | Speed measured at steps 1500–2500 |
| Evals every 45 min | Evals on a fixed step grid |
| Optional | `STATE_SLOTS` (encoder final SSM states as slots), `ENC_BIDIR=False`, `GAP_MAX` (all off in this run) |

## 2. Run under evaluation
| | |
|---|---|
| Checkpoint | `ckpt_lcmm_hybrid16_M32.pt`, step **86,469**, 17.8M params |
| Memory | M=32 token slots (16 fixed tail + 16 writer picks), 0 state slots |
| Encoder | bidirectional; memory dropout 0.1 |
| Data | 500.1M tokens, 168,794 docs, 1,687 validation docs (rebuilt in the eval notebook, first-batch loss 3.969) |

**Not directly comparable with the v4 run:** different data size and validation split, different M, and memory dropout.

## 3. Results

### 3.1 Section A: ablations (val loss, lower is better)
| Variant | Val loss | Δ vs own [95% CI] | Recall loss |
|---|---|---|---|
| own (M=32) | 3.7039 | | 4.4275 |
| no memory | 3.8772 | +0.173 [0.169, 0.178] | 4.9766 |
| shuffled (other window's memory) | 4.0171 | +0.313 [0.305, 0.320] | 5.2747 |
| **tail (last 32 tokens)** | 3.7073 | **+0.003** [0.002, 0.005] | 4.4681 |
| norm / random / stride | 3.8402 / 3.7723 / 3.7675 | +0.136 / +0.068 / +0.064 | 4.88 / 4.69 / 4.67 |
| own top-4 / 8 / 16 | 3.8164 / 3.7672 / 3.7266 | +0.112 / +0.063 / +0.023 | |
| drop top-8 by writer score vs drop random-8 | 3.7153 vs 3.7184 | +0.011 vs +0.014 | |
| drop top-16 by writer score vs drop random-16 | 3.7326 vs 3.7393 | +0.029 vs +0.035 | |

The no-memory baseline is in-distribution here, so 0.173 is a fair gain. The v4 figure of 0.564 was inflated by an out-of-distribution baseline. A wrong memory is worse than no memory (+0.313 vs +0.173), so the decoder is misled by a mismatched memory.

### 3.2 Section B: recall
- Rare tokens seen in the prefix: top-1 accuracy 0.316 vs 0.269 without memory (gain 0.047 [0.043, 0.051]).
- Benefit fades along the suffix: 0.52 (tokens 0–32), 0.17 (32–128), 0.09 (128–256). Recall gain: 1.37, 0.55, 0.31.
- Writer hit rate by where the token last appeared: early third 0%, middle third 0%, late third 40% (±2: 52%).
- Exact storage matters more than in v4: an exact hit gains 0.954 (29% of recalled tokens), a stored neighbour 0.516, nothing stored 0.370.

### 3.3 Section C: writer and slots
- **Rare tokens are now selected.** Stored rare share is 0.486 vs 0.360 in the prefix (v4: 0.109 vs 0.361). Among the writer's own picks (fixed tail excluded) the rare share is 0.614.
- **But the picks are still near the end.** 81% of the writer's picks fall within the last 64 prefix tokens (uniform would be 4.8%).
- Stored tokens are diverse: 8,468 distinct ids, entropy 11.5 bits, top-10 share 12.4% (v4: 4,114 ids, 7.7 bits, 39%).
- Decoder attention uses few slots: effective slots **6.8 of 32** at both cross-attention layers. 33% and 19% of slots get < 1/(4M) of the mass. Gate means 0.20 and 0.36.
- Spearman(writer score, attention) is still negative (−0.30, −0.25), though weaker than v4. *(Artefact: v5_2 measures ~0 over writer picks only.)*

### 3.4 Section D: needle probe (zero-shot)
| Depth | Needle + memory NLL | No memory | Needle absent | Exact match | Answer tokens stored |
|---|---|---|---|---|---|
| early (5%) | 8.878 | 8.476 | 8.889 | 0 | 0% |
| middle (50%) | 8.869 | 8.476 | 8.889 | 0 | 0% |
| late (90%) | 8.825 | 8.476 | 8.889 | 0 | 7% |
| **very end** | **7.977** | 8.476 | 8.889 | 0 | 100% |

First sign of needle recall: at the very end the NLL falls clearly below both baselines. Exact match is still 0 everywhere, and nothing before the last tokens is stored.

### 3.5 Section F: gap evaluation
| G | Val loss | Gain vs no memory [CI] | Retained | Tail-32 gain | own − tail |
|---|---|---|---|---|---|
| 0 | 3.7344 | 0.168 [0.164, 0.173] | 100% | 0.167 | −0.0008 |
| 128 | 3.7608 | 0.142 [0.137, 0.146] | 84% | 0.141 | −0.0003 |
| 256 | 3.7695 | 0.133 [0.128, 0.138] | 79% | 0.132 | −0.0008 |
| 512 | 3.7786 | 0.124 [0.119, 0.128] | **74%** | 0.123 | −0.0004 |

Slots from the last 64 tokens: about 70% at every G. Retention is lower than v4's 93%, which is expected with the fair no-memory baseline.

### 3.6 Sections G and H
- **Prefix chunk value** (gain vs none, share of own gain): own 0.173 (100%), **tail-32 0.170 (98%)**, tail-16 0.151 (87%), tail-4 0.076 (44%), middle-32 0.083 (48%), head-32 0.015 (9%). Tail-1 alone (−0.176) and the writer's top-4 alone (−0.112) hurt overall, but have document-specific gain (0.198 and 0.360).
- **By repeat count:** one-shot rare tokens not in the last 32 (11,564) gain 0.272 from memory and 0.488 vs a shuffled memory. Gain grows with repeats (6+× not in last 32: 0.789). Own beats the tail memory in every bucket (−0.013 to −0.143).

### 3.7 Mid-training eval (pasted, step 28,500)
`val_loss 4.1142 (ppl 61.2)`, `recall_loss 5.1565`, `memory_gain 0.2458`, `gain_vs_nomem 0.1284`, `recall_gain_vs_nomem 0.3732`, `slots_in_last64 0.692`, `writer_rare_frac 0.4631` (prefix 0.3622). The run was one third of the way through, and the rare-token selection and ~69% tail share were already present then.

## 4. Conclusions
1. **v5 fixed the writer's rare-token selectivity** (0.486 stored vs 0.360 in the prefix, up from 0.109 in v4) and made the no-memory baseline fair.
2. **The learned part still adds almost nothing over a fixed tail.** Tail-32 matches own memory to within 0.003 nats and gets 98% of the gain, and own − tail is within ±0.001 at every gap. Dropping the writer's top picks hurts no more than dropping random ones. *(Corrected in v5_2: within writer picks the ranking is significantly better than random, and the picks add 0.023 nats overall, 0.100 on recall.)*
3. **The writer's picks are useful but few.** Its 16 picks are rare tokens 81% of the time near the end, they carry document-specific signal (one-shot doc-specific gain 0.49), and the writer top-4 is the best document-specific slice (0.36). Their total effect on loss is small.
4. **Decoder use is narrow:** about 7 of 32 slots effectively used.
5. **Long-range retention is 74% at G=512**, and the tail-32 memory retains it equally well, so adjacency is not the whole story but the benefit is not coming from deep storage either.
6. **Needle recall appears only when the needle is in the stored tail** (NLL 7.98 vs 8.48), never from head or middle.

## 5. Next steps
- Train the key control `WRITER="tail"` (and `suffix_only`) with the same steps and data, then run Section E. Without it, conclusion 2 rests on swaps with a decoder trained on the hybrid memory.
- Try `STATE_SLOTS=True` and `ENC_BIDIR=False` (head states carry almost no value here, 9% of the gain).
- Resume or run the training notebook to get final training metrics; the executed v5 training notebook is not in the Downloads folder.
