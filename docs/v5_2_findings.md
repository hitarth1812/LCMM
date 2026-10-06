# v5_2 eval: hybrid16_M32 re-measured

Executed notebook: [`notebooks/runs/eval_suite_v5_2_hybrid16_M32_executed.ipynb`](../notebooks/runs/eval_suite_v5_2_hybrid16_M32_executed.ipynb) (original download `notebooke28cdac39e (2).ipynb`). Source: [`notebooks/evaluation/eval_suite_v5_2.ipynb`](../notebooks/evaluation/eval_suite_v5_2.ipynb).

Same checkpoint as [v5_findings.md](v5_findings.md) (`ckpt_lcmm_hybrid16_M32.pt`, step 86,469, 500.1M-token data, 1,024 fixed windows, paired bootstrap 95% CIs). **No retraining.** v5_2 fixes measurement bugs in v5_1, so where the two disagree, **v5_2 is the correct reading.**

## 1. What v5_2 fixed
| Issue in v5_1 | Effect | Fix in v5_2 |
|---|---|---|
| Spearman(writer score, attention) ranked all slots, including the fixed tail, whose scores are never used | A negative correlation was built in for hybrids | Computed over writer picks only; attention share reported for tail vs picks |
| "Drop top-k by score" vs "drop random-k" drew from all slots | Compared dropping picks against dropping a mix that includes the tail | Drop tests within writer picks (tail always kept), plus a paired test top − random |
| Value of writer picks vs fixed tail not isolated | | New variants: writer picks only, fixed tail only |
| B3 hit rate counted fixed-tail hits | Late-third hit rate inflated | Separate writer-pick hit rate |
| Gap table "slots from last 64" measured the last M positions incl. tail | Mislabelled | `writer picks in last 64` |
| Shuffled control could reuse the same article | Understated the wrong-memory penalty | Always a different article (2 of 1,024 windows re-drawn) |

## 2. Results that changed

### 2.1 The writer's ranking carries information (small but significant)
Tail always kept; Δ = (drop top-k writer picks) − (drop random-k writer picks).

| k (of 16 picks) | Δ val [95% CI] | Δ recall [95% CI] |
|---|---|---|
| 4 | +0.0010 [0.0003, 0.0017] | +0.0071 [0.0034, 0.0107] |
| 8 | +0.0013 [0.0006, 0.0021] | +0.0103 [0.0063, 0.0145] |
| 12 | +0.0017 [0.0008, 0.0024] | +0.0107 [0.0061, 0.0150] |

All CIs are above 0. v5_1's "ranking no better than random" was an artefact of mixing tail slots into the random drop.

### 2.2 What each half of the hybrid memory is worth
| Variant | Val loss | Δ vs own [CI] | Δ recall vs own |
|---|---|---|---|
| own (16 tail + 16 picks) | 3.7039 | | |
| fixed tail only (drop all 16 picks) | 3.7266 | +0.0227 [0.0211, 0.0242] | +0.100 |
| writer picks only (drop the 16 tail) | 3.8245 | +0.1205 [0.1156, 0.1253] | +0.147 |
| tail 32 (picks replaced by 16 more tail tokens) | 3.7073 | +0.0034 [0.0021, 0.0046] | +0.041 |
| no memory | 3.8772 | +0.1733 [0.1686, 0.1778] | +0.549 |

- The 16 writer picks are worth **0.023 nats** on top of the tail (13% of the total memory gain) and **0.100 nats on recall tokens** (18% of the recall gain).
- The 16 tail slots are worth 0.121 nats, about five times the picks.
- Against 16 *more* tail tokens, the picks win by only 0.003 nats overall but **0.041 nats on recall** (CI above 0): the picks are more useful than extra tail tokens specifically for rare-token recall.

### 2.3 Score–attention correlation is ~0, not negative
| Cross-attn after layer | Spearman (writer picks only) | Attention on writer picks | Attention on fixed tail | Effective slots |
|---|---|---|---|---|
| 2 | −0.016 | 18% | 82% | 6.8 of 32 |
| 5 | +0.010 | 28% | 72% | 6.8 of 32 |

The decoder spends most attention on the tail. Among the picks, attention is unrelated to writer score.

### 2.4 Smaller corrections
- Writer-pick hit rate (tail excluded): early 0%, middle 0%, **late third 28.7%** (v5_1 reported 40% including tail hits).
- Writer picks within the last 64 prefix tokens: **80–81%** at every gap.
- Wrong-memory penalty with a guaranteed different article: +0.3137 (v5_1: +0.3132), essentially unchanged.

## 3. Results unchanged from v5_1
Memory gain vs no memory 0.173; recall top-1 0.316 vs 0.269; benefit along the suffix 0.52 → 0.17 → 0.09; rare share stored 0.486 vs 0.360 in the prefix (writer picks: 0.614); gap retention 74% at G=512 with own − tail within ±0.001; needle recall only at the very end (NLL 7.98 vs 8.48, exact match 0); tail-32 holds 98% of the gain, head-32 9%; one-shot rare tokens not in the last 32 get 0.49 nats of document-specific gain. Full tables are in [v5_findings.md](v5_findings.md).

## 4. Conclusions from v5_2
1. **The learned writer does add value, but it is small and recall-focused.** It is worth 0.023 nats overall and 0.100 nats on rare recall tokens on top of the tail, and its ranking beats random selection within its own picks.
2. **The fixed tail does most of the work** (82%/72% of attention, 0.12 nats). The notebook notes this is partly a property of the task: the decoder never sees the prefix, so the tail also restores continuity across the cut.
3. **The writer still looks near the end.** 80% of its picks are in the last 64 tokens and it never stores anything from the early or middle thirds.
4. **Attention is not guided by writer score.** The decoder does not prefer higher-scored picks.
5. The open question stays the same: train `WRITER="tail"` with the same steps and data and compare in Section E. Swap tests use a decoder trained on the hybrid memory.
