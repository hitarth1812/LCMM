# Findings

> **Source:** all numbers below are read from the executed Kaggle notebooks in `notebooks/runs/` (training run, eval suite v3, eval suite v4 with Section F). Nothing is estimated. Model: `lcmm` / `learned`, checkpoint step 90,069. CIs are paired bootstrap 95% over 1,024 held-out windows.

## 1. Training facts and fixes
- The model has 17,751,017 parameters and reached step 90,069 of 96,854 in 10.76 h on a T4.
- Training bugs were found and fixed between v1 and v2:
  - **Writer gradient:** applying the straight-through weight before `mem_norm` gave the scorer ~zero gradient, because RMSNorm is scale-invariant. The weight is now applied after the norm, and a unit test checks that the writer gets a real gradient.
  - **Norm writer:** scoring by post-norm magnitude is ~constant, so it now uses the pre-norm magnitude.
  - **Cross-attention start:** the old gate bias of −4 throttled early gradients into the memory path. It now uses a zero-initialised output projection and gate bias 0.
  - **fp16:** the mixer norm now runs in ≥fp32.
- Open risk noted in the notebook: the writer gradient only reaches selected tokens. If `writer_rare_frac` never exceeds `prefix_rare_frac`, the next step is a `log σ(score)` logit bias in cross-attention. **This risk materialised, see 3.4.**

## 2. What each evaluation answers
The eval suite uses the same fixed held-out windows for everything, with paired bootstrap 95% CIs.

| Section | Question | Reading the result |
|---|---|---|
| Training eval | Does the decoder use the memory? | `memory_gain` / `recall_gain` (loss with another window's prefix − loss with the true prefix) should be > 0 |
| A: memory ablations | Does the learned memory carry information? | Δ > 0 means worse than own memory. "Drop top-k scored" should hurt more than "drop random-k" if the writer's ranking matters |
| B: recall metrics | Where does the benefit come from? | B1 accuracy by category, B2 fade across the suffix, B3 recency bias, B4 exact vs contextual storage |
| C: writer and slots | Is the memory healthy? | Stored positions spread across the prefix, diverse token types, effective slots ≫ 1, few unused slots, positive score–attention correlation |
| D: needle in a haystack | Zero-shot retrieval of a planted fact | Accuracy vs needle depth |
| E: baselines | Is learning the writer worth it? | Other checkpoints on the same windows |
| F: gap evaluation | Long-range memory or recency cache? | Benefit vs G = 0/128/256/512; `own − tail < 0` means the learned writer beats a fixed last-64 memory |

## 3. Results

### 3.1 Training run (`train_v4_lcmm_learned_executed.ipynb`)
| Metric | Value |
|---|---|
| Steps / planned | 90,069 / 96,854 (`finished: false`, stopped by session limit; LR 1.67e-4 at stop, not fully decayed) |
| Train time / tokens seen | 10.76 h on a T4, 1,844.6M tokens (about 12 passes over the 150.1M-token corpus), ~47.5k tok/s |
| Final train loss | about 3.47–3.50 |
| Val loss / perplexity (200 batches) | 3.7226 / **41.37** |
| Recall loss (rare tokens seen in prefix) | 4.3826 over 107,205 tokens |
| Shuffled-prefix control | val 4.1563, recall 5.5096 |
| `memory_gain` / `recall_gain` | **0.434 / 1.127** (both > 0, so the decoder uses the memory) |
| Writer rare fraction vs prefix | **0.109 vs 0.361** (writer stores *fewer* rare tokens than chance) |
| Unit tests | SSD scan matches the naive recurrence; no causality leak in all five modes; writer grad norm 1.78e-4 (non-zero) |

### 3.2 Section A: memory ablations (val loss, lower is better)
| Variant | Val loss | Δ vs own [95% CI] | Recall loss |
|---|---|---|---|
| own (M=64) | 3.7158 | | 4.3565 |
| no memory (zeroed) | 4.2797 | +0.564 [0.552, 0.576] | 5.3947 |
| shuffled (other window's memory) | 4.1508 | +0.435 [0.421, 0.452] | 5.4813 |
| norm / random / stride (64 slots) | 3.9495 / 3.8449 / 3.8398 | +0.234 / +0.129 / +0.124 | 5.04 / 4.76 / 4.75 |
| **tail (last 64 tokens)** | 3.7323 | **+0.017** [0.015, 0.018] | 4.4113 |
| own top-8 / 16 / 32 | 3.9139 / 3.8189 / 3.7447 | +0.198 / +0.103 / +0.029 | |
| drop top-32 scored vs drop random-32 | 3.7594 vs 3.7275 | +0.044 vs +0.012 | |

Caveat from the notebook: swaps use a decoder trained on the writer's own picks, so a strategy doing worse here does not prove a model *trained* with it would do worse. Only the `lcmm/learned` model was trained, so Section E found no other checkpoints to compare.

### 3.3 Section B: recall
- **Rare tokens seen in the prefix:** top-1 accuracy 0.302 with memory vs 0.236 without (gain 0.067 [0.061, 0.072]).
- **Benefit fades along the suffix (B2):** gain 0.98 on suffix tokens 0–32, 0.56 on 32–128, 0.47 on 128–256. Recall gain falls from 1.77 to 0.83.
- **Recency bias (B3):** writer hit rate for the recalled token's source is 0.45% (early third), 1.0% (middle), 9.7% (late). Within ±2 tokens: 1.9%, 6.4%, 69%.
- **Exact storage is not required (B4):** a stored neighbour (±2) gives gain 1.23, more than an exact hit (0.93). Only 7% of recalled tokens are exact hits.

### 3.4 Section C: writer and slot use
- Selection ratios (stored share / prefix share): whitespace/newline **5.2×**, punctuation 1.5×, capitalised 1.1×, lowercase 0.79×, numbers 0.63×, word continuation 0.53×. The most stored token is `\n` (13.9% of slots).
- 4,114 distinct token ids stored of 15,266 in the prefix; stored-token entropy 7.7 bits; top-10 tokens take 39% of slots.
- About 52% of stored slots fall in the last 64 prefix tokens (Section F, "slots from last 64").
- Decoder cross-attention: effective slots **20.9** (after layer 2) and **16.2** (after layer 5) out of 64; 19% and 12% of slots get < 1/(4M) of the attention mass. Gate mean 0.18 and 0.34.
- Spearman(writer score, attention) is **negative** (−0.69 and −0.42): the decoder attends more to slots the writer scored *lower*.

### 3.5 Section D: needle in a haystack (zero-shot)
| Depth | Answer NLL with memory | No memory | Needle absent | Exact match | Answer tokens stored |
|---|---|---|---|---|---|
| early (5%) | 8.962 | 8.681 | 8.999 | 0.0 | 0.0% |
| middle (50%) | 8.936 | 8.681 | 8.999 | 0.0 | 0.0% |
| late (90%) | 8.854 | 8.681 | 8.999 | 0.0 | 87.5% |
| very end | 8.788 | 8.681 | 8.999 | 0.0 | 100% |

Memory never pushes the NLL below the no-memory level and exact match is 0 at every depth, even when the answer tokens were stored. There is no evidence of recalling a planted novel fact.

### 3.6 Section F: gap evaluation (prefix ends G tokens before the suffix)
| G | Val loss | Gain vs no memory [CI] | Retained vs G=0 | Tail-64 gain | own − tail (Δ loss) |
|---|---|---|---|---|---|
| 0 | 3.7181 | 0.563 [0.552, 0.575] | 100% | 0.548 | −0.016 |
| 128 | 3.7391 | 0.542 [0.531, 0.555] | 96% | 0.528 | −0.015 |
| 256 | 3.7465 | 0.535 [0.523, 0.547] | 95% | 0.522 | −0.013 |
| 512 | 3.7558 | 0.526 [0.514, 0.538] | 93% | 0.514 | −0.012 |

### 3.7 Extra probes (eval v4, last two cells)
- **Repeat-count split:** one-shot rare tokens *not* in the last 64 tokens (10,727) still gain 0.72 from memory and 0.82 versus a shuffled memory (document-specific). Gain grows with repeats (6+×: 1.42–1.49). Own beats tail-64 in every bucket (−0.03 to −0.11).
- **Which part of the prefix matters** (gain vs none, share of own gain): own 0.564 (100%), tail-64 0.547 (97%), tail-16 0.510 (90%), tail-4 0.423 (75%), middle-64 0.335 (59%), head-64 0.305 (54%). Document-specific gain for head/middle is tiny (0.030 / 0.063) versus 0.368 for tail-64 and 0.435 for own. Caveat from the notebook: the decoder was trained on mostly tail-heavy slots, so head/middle memories are partly out of distribution.

## 4. Conclusions
1. **The memory is used and helps.** It cuts suffix loss by 0.56 nats against no memory and 0.43 against a wrong window's memory, and the gain is document-specific.
2. **The learned writer beats random, norm and stride selection, but only just beats "keep the last 64 tokens"** (0.017 nats; 0.012–0.016 in the gap test). About half its slots come from the last 64 tokens, so it is mostly a recency cache with a modest learned ranking.
3. **It does not do what it was designed for.** The writer stores fewer rare tokens than the prefix contains (0.109 vs 0.361), favours newlines and punctuation, and the decoder's attention is negatively correlated with writer scores. The suggested next step from the notebook is the `log σ(score)` logit bias in cross-attention.
4. **Contextual slots do the work.** Neighbour slots recall as well as exact ones, so slots hold contextual summaries of nearby text and not copies of tokens.
5. **The benefit survives a gap (93% at G=512), but that is partly topic conditioning.** The tail-64 baseline survives the gap about as well.
6. **Exact recall of a novel planted fact fails** (0 exact matches, NLL not below no-memory).
7. **Only ~16–21 of 64 slots are effectively used.** M could probably be smaller.

## 5. Not yet done
- Baseline training runs (`suffix_only`, `lcmm/random`, `lcmm/norm`, `full_context`); only the zeroed-memory ablation stands in for `suffix_only`.
- Training was cut at 93% of the schedule. Resume from the checkpoint to finish the LR decay.
- The generation sample in the training notebook is weak (it invents an unrelated continuation), as expected for a 17.8M-parameter model.
