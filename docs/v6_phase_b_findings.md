# v6: retrain of the v5 config + Phase B diagnostics (GATE 1)

Executed notebooks (all numbers on this page are read from them):
- Training: [`notebooks/runs/train_v6_hybrid16_M32_executed.ipynb`](../notebooks/runs/train_v6_hybrid16_M32_executed.ipynb) (Kaggle download `notebook54929bab1a (3).ipynb`)
- Evaluation: [`notebooks/runs/eval_suite_v6_hybrid16_M32_executed.ipynb`](../notebooks/runs/eval_suite_v6_hybrid16_M32_executed.ipynb) (Kaggle notebook `lcmm-version-5`, download `lcmm-version-5.ipynb`)

Both runs used code `CODE_ID 3cdc1de5813b`. Their code cells match the repo notebooks at that point exactly. The later Phase C code (`4cb03e9e55a4`) only adds `ENC_WINDOW` (off by default; the flag-off model is bit-identical to v5), `gap_eval` and tests.

**This is a new checkpoint, not the v5 one.** `train_v6` retrained the v5 config from scratch: 88,150 steps, where the v5 run stopped at 86,469. The v5_2 numbers in [v5_2_findings.md](v5_2_findings.md) come from the old checkpoint and are only comparable approximately. The reproduction check (first-batch loss 3.969) is skipped for this checkpoint; its first-batch loss is 4.007.

## 1. Training run (`train_v6`, v5 config, all v6 flags off)
| | |
|---|---|
| Tests | all pass (SSD vs naive, causality in 10 configs, gradients, memory dropout, `WRITER_NO_WD` off = v5 grouping) |
| Data | 500.1M tokens, 168,794 docs, 1,687 val docs (same as v5) |
| Speed | calibrated 0.399 s/step at steps 1500–2500, 51.3k tok/s (T4) |
| Length | 88,150 steps, 1,805.3M window tokens, 9.76 h, finished |
| Final eval (200 batches) | val 3.7149 (ppl 41.05), recall 4.4932, no-memory 3.8805, `gain_vs_nomem` 0.1656, `recall_gain_vs_nomem` 0.5019, `memory_gain` 0.3085, `slots_in_last64` 0.581, `writer_rare_frac` 0.388 (prefix 0.361) |
| Mid-training vs v5 | step 29,000: val 4.1175, recall 5.1662, `gain_vs_nomem` 0.1394. The v5 log line at step 28,500 read val 4.1142, recall 5.1565, `gain_vs_nomem` 0.1284 |

Training-log observations:
- **Writer gradient:** its norm prints `0.000` (< 0.0005) from about step 700 to step 25k. It only reaches ~0.01 once τ falls below about 0.3.
- **Gradient clipping:** every logged step is clipped from step 49k (CLIP 1.0). The median grad norm rises from 0.75 to 1.97 while LR decays.
- **fp16 overflow:** 37 logged intervals show a `gn inf` step (GradScaler skips those).

## 2. Sections A–H on the new checkpoint (1,024 windows, seed 999; paired window bootstrap)
| | val Δ vs own [CI] | recall Δ vs own [CI] |
|---|---|---|
| own (M=32): loss | 3.7107 | 4.4624 |
| no memory | +0.1684 [0.1639, 0.1729] | +0.5064 [0.4882, 0.5244] |
| other article's memory | +0.3098 [0.3024, 0.3171] | +0.8308 [0.8028, 0.8582] |
| **tail (last 32)** | **−0.0021 [−0.0036, −0.0005]** | −0.0027 [−0.0088, 0.0036] |
| random 32 | +0.0379 [0.0353, 0.0402] | +0.1308 [0.1214, 0.1415] |
| fixed tail only (drop 16 picks) = value of picks | +0.0129 [0.0118, 0.0141] | +0.0456 [0.0407, 0.0512] |
| picks only (drop fixed tail) = value of tail | +0.1561 [0.1491, 0.1623] | +0.2654 [0.2484, 0.2826] |

- **Writer ranking (drop top-k − drop random-k picks):**
  - k=4: −0.0003 [−0.0008, 0.0001]; on recall −0.0030 [−0.0057, −0.0004].
  - k=8: −0.0001 [−0.0007, 0.0005].
  - k=12: +0.0005 [−0.0002, 0.0012].
  - The ranking carries no information, and on recall at k=4 the top picks matter slightly *less* than random ones.
- **Score vs decoder attention:** Spearman within picks is −0.13 / −0.14. 85–87% of attention goes to the fixed tail.
- **Change from v5_2 (old checkpoint):** there, tail−own was +0.0034 [0.0021, 0.0046], picks added 0.0227, and the ranking was slightly informative. **The writer's small edge did not survive the retrain**: the sign flipped and the value of the picks fell from 0.023 to 0.013.
- **Gap retention (F):** at G=512, 77% of the G=0 gain remains. own − tail is ≥ 0 at every gap: +0.0026 / +0.0008 / +0.0004 / +0.0012.
- **Where sources are stored (B3):** hit rate on recall-token sources is 1.7% in the early third of the prefix, 2.5% in the middle third and 28.9% in the late third. Exact-source hits gain 0.89 nats (B4).
- **Slices (H):** tail-32 gives 101% of own gain, middle-32 68%, head-32 20%.

## 3. Phase B diagnostics
### D1: writer scores (training τ schedule 1.0 → 0.1; this checkpoint is at τ=0.1)
| statistic (per window) | median | p10 | p90 |
|---|---|---|---|
| score std over 1,008 candidates | 7.28 | 6.35 | 8.30 |
| top-1 − median score | 30.84 | 24.53 | 37.60 |
| margin 16th − 17th score | 0.214 | 0.031 | 0.790 |
| fp16 spacing at the 16th score | 0.00195 | 0.00049 | 0.00391 |
| mean σ(s) of picks | 0.899 | 0.255 | 0.9998 |
| mean σ′(s) of picks (max 0.25) | 0.038 | 0.0002 | 0.106 |

| τ | picks changed by Gumbel noise | windows with no change |
|---|---|---|
| 1.0 | 12.9% | 0.1% |
| 0.55 | 7.1% | 2.1% |
| 0.1 | 1.4% | 40.6% |

- **Ties:** exact ties at the top-16 boundary occur in 0.5% of windows, so fp16 ties are ruled out.
- **Score vs distance:** pick rate falls steadily from 6.7% (positions 16–31 from the end) to 1.1% (512–1023); the mean z-score falls from 0.85 to −0.27.
- **Writer weights:** the first layer's weight norm is 14.0.
- **Reading:** the RC2 mechanism is confirmed on this checkpoint.
  - Scores are far apart compared with the Gumbel noise, so exploration is small even at τ=1 and almost gone by the end.
  - The straight-through gradient is damped by saturated σ′.
  - The writer mainly scores recency plus a rare-token preference.
  - Caveat: these are end-of-training scores, so they say nothing about exploration early in training.
  - Removing weight decay from the writer (`WRITER_NO_WD`) would probably *widen* the spread further.

### D2: oracle picks (rare suffix-target tokens' last prefix occurrence, outside the fixed tail; uses the suffix)
| comparison | Δ val [CI] | Δ recall [CI] |
|---|---|---|
| oracle − own | −0.0187 [−0.0203, −0.0173] | −0.1591 [−0.1695, −0.1495] |
| oracle − last-32 | −0.0166 [−0.0183, −0.0150] | −0.1564 [−0.1675, −0.1464] |
| **ceiling: fixed tail only − oracle** | **0.0316 [0.0301, 0.0333]**; article CI [0.0296, 0.0336] | 0.2046 [0.1937, 0.2168] |

- **Coverage:** there are 20.1 oracle candidates per window on average, and 70% of windows have at least 16. The oracle stores the exact source for 85% of recall tokens; the writer manages 21%.
- **Caveat:** oracle slots sit far back in the prefix, where the decoder rarely saw memory in training, so the ceiling may be *under*-estimated.

### D3: final metrics
`evaluate(model, 200)` reproduces the training notebook's final eval exactly (val 3.7149, `gain_vs_nomem` 0.1656, recall tokens 115,821). Tokens processed = step × ACCUM × BATCH × (P+S) = 88,150 × 1 × 16 × 1280 = 1,805,312,000.

### D4: gain vs no memory by suffix position
| suffix tokens | own | last-32 | random-32 | own − last-32 [CI] |
|---|---|---|---|---|
| 1–32 | 0.4945 | 0.5074 | 0.3628 | +0.0129 [0.0072, 0.0184] |
| 33–64 | 0.2258 | 0.2274 | 0.1666 | +0.0015 [−0.0034, 0.0066] |
| 65–96 | 0.1461 | 0.1504 | 0.1147 | +0.0043 [0.0005, 0.0087] |
| 225–256 | 0.0799 | 0.0786 | 0.0668 | −0.0013 [−0.0035, 0.0009] |

Own memory's deficit against last-32 sits at the start of the suffix. The writer's picks displace tail positions 17–32, which the first suffix tokens use for local continuation.

### D5: needle detail (zero-shot template, 128 trials per depth)
- **Very end, answer stored 100%:**
  - Attention on the answer slots is 0.39, against a uniform share of 0.106.
  - The median rank of the first code token is still 1089 (1165 without memory), with P ≈ 0.0002.
- **Other depths:** the answer is stored 0% (early, middle) or 4.7% (late) of the time.
- **Effect of memory on the answer:** mean log p(answer) is *lower* with memory (−8.15 to −8.52) than without it (−7.89) at every depth.
- **Reading:** this is a read-side failure for this probe: the model attends to the stored answer but cannot copy it. It supports RC5 for copy-style queries. In-distribution exact-source hits still gain 0.89 nats (B4).

### D6: article-clustered bootstrap
The 1,024 windows come from 531 articles (max 32 per article; 69% of windows share an article with another). Article CIs are 1.15× the window CIs at the median, up to 1.63× (gain vs no memory). Every comparison keeps its sign. The one exception: the D2 ceiling's article CI [0.0296, 0.0336] includes the 0.03 threshold.

## 4. GATE 1 decision
- **Result:** the ceiling is 0.0316 nats overall (above 0.03 on the point estimate and the window CI, but the article CI includes it) and 0.20 nats on recall tokens.
- **Decision (user, 2026-11-11):** proceed to Phase C. Selection has measurable but small room, concentrated on recall tokens, and D1 confirms the RC2 mechanism.
- **Note for the paper:** with the oracle ceiling at ~0.03 overall, no writer fix can show more than that on headline val loss. Fixes must be judged on recall loss, far-back hit rate, gap-512 own − tail and the needle.
