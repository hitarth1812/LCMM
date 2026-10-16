# Future upgrades

A roadmap of planned changes to LCMM, ordered by what each one would tell us and what it costs. Every item is tied to a measured result (v5 checkpoint `hybrid16_M32`, eval v5_2 unless noted) or to a paper in [literature_review_2025_2026.xlsx](literature_review_2025_2026.xlsx).

Config names in `code font` already exist in [`train_v5.ipynb`](../notebooks/training/train_v5.ipynb). Names marked **(new)** would have to be added.

---

## 0. Where the model stands

| Fact (v5_2) | Number | What it implies |
|---|---|---|
| Memory gain vs a fair no-memory baseline | 0.173 nats | The compressive memory works |
| Share of that gain recovered by a fixed last-32 memory | 98% | Most value is recency / continuity across the cut |
| Writer picks on top of the 16-slot tail | 0.023 nats overall, 0.100 on rare recall | Learned selection helps, but only a little |
| Writer picks within the last 64 prefix tokens | 80–81% | The writer is still short-sighted |
| Writer picks from the early / middle third | 0% / 0% | Long-range content is never stored |
| Score–attention Spearman (picks only) | ~0 | The decoder ignores writer scores |
| Effective slots used | ~7 of 32 | Memory is over-provisioned |
| Needle exact match | 0 at every depth | No exact long-range recall yet |
| Benefit kept at a 512-token gap | 74% | Some long-range value survives |

The main open question is **whether a learned writer can store useful content from far back in the prefix**, not whether memory helps. [Steele et al. 2026](https://arxiv.org/abs/2601.14279) found the same pattern in KV-cache compression ("first 4 + last N" matches a learned scorer), so a clear positive result here would count for something.

---

## 1. Ground rules for every upgrade

1. **Change one thing per run.** v4 → v5 changed data, M, writer and memory dropout at once, so the two runs can only be compared on patterns.
2. **Same data and step budget as v5** (500.1M tokens, ~86k steps, one T4, ≤12 h) unless the upgrade is about data or scale.
3. **Measure with eval v5_2 or later.** Report deltas with paired bootstrap 95% CIs on the same 1,024 held-out windows.
4. **Compare against trained controls (Phase 1), not swapped selections.** Swap tests put inputs into a decoder trained on something else.
5. **Two seeds for any result that will be claimed.** Every run so far has one seed.

---

## 2. Phase 1: trained controls (do first)

Nothing after this phase can be read properly without these runs. Every "writer value" number so far comes from swapping selections into a decoder trained on the hybrid memory.

| # | Run | Config | Question it answers |
|---|---|---|---|
| 1.1 | Tail-only control | `WRITER="tail"`, M=32 | Does a model *trained* on the fixed tail match the hybrid? This is the key control |
| 1.2 | Lower bound | `MODE="suffix_only"` | Trained no-prefix baseline (the memory-dropout baseline is an approximation) |
| 1.3 | Upper bound, matched size | `MODE="full_context"`, `DEC_LAYERS=12` | How far the 32-slot memory is from reading the whole prefix at ~17.8M parameters |
| 1.4 | Pure learned writer at M=32 | `WRITER="learned"`, M=32, memory dropout 0.1 | Separates "M=32 + dropout" from "hybrid" in the v4 → v5 change |
| 1.5 | Seed repeat | v5 hybrid, seed ≠ 1234 | Size of run-to-run noise |

Then run **Section E** of the eval suite across all of them.

**Decision point.** If 1.1 is within the noise of the hybrid (|Δ| < seed-to-seed spread), the writer as built adds nothing a trained model can't get from recency. Phases 2–3 then become the main line of work, not optional extras.

---

## 3. Phase 2: make the writer look further back

The writer picks rare tokens now (61% of picks, vs 36% in the prefix) but almost only near the end. These upgrades target *where* it picks and *what signal* it learns from.

### 2.1 Exclude the recent neighbourhood from picks
- **Why:** 80% of picks overlap the tail's neighbourhood, so the picks partly duplicate the tail.
- **Change:** writer candidates = positions `0 … P − WRITER_EXCLUDE_LAST` **(new)**, e.g. exclude the last 64 or 128 (today only the last 16 are excluded).
- **Variant:** a position quota **(new)**: e.g. at least 4 picks from each third of the prefix.
- **Success:** writer-pick hit rate in the early/middle third > 0%, and picks-over-tail value ≥ the current 0.023 nats.

### 2.2 Train with a gap
- **Why:** the decoder never sees the prefix, so the tail restores continuity across the cut. That inflates the tail's value. With a gap between prefix and suffix, recency is worth less and long-range content is worth more.
- **Change:** `GAP_MAX` > 0 (already implemented, off in every run so far), e.g. uniform 0–512.
- **Success:** the gap table in Section F shows own − tail growing with the gap, not shrinking to ±0.001 as in v5.

### 2.3 Supervise the writer with how the decoder uses slots
- **Why:** the writer gets only a weak straight-through gradient, and score–attention correlation is ~0. [LookaheadKV](https://arxiv.org/abs/2603.10899) and [KVpop](https://arxiv.org/abs/2607.05061) train the selector on future attention or future loss and work at scale.
- **Change (two options):**
  - *Attention target:* run the decoder over a larger candidate memory (e.g. 128 states) with no grad, take the attention mass each candidate receives, and add a ranking loss so writer scores predict it. `WRITER_AUX` **(new)**, weight ~0.1.
  - *Loss target:* score a candidate by how much the suffix loss rises when it is removed (estimated with a gradient, so no extra forward pass per candidate).
- **Success:** Spearman(score, attention) clearly > 0, and drop-top-k − drop-random-k grows from +0.001–0.002 val.

### 2.4 Let the decoder use writer scores
- **Why:** attention ignores scores. Giving it access is the cheapest fix and is already listed as the next step in the training notebook.
- **Change:** add `log σ(score)` as a per-slot bias on cross-attention logits, `SCORE_BIAS=True` **(new)**. Tail slots get bias 0.
- **Success:** attention share on writer picks rises above 18% / 28%, with no loss of overall val loss.

### 2.5 Surprise as a writer feature
- **Why:** rare tokens are what the writer should keep ([Hossain et al. 2025](https://arxiv.org/abs/2512.15653) show Mamba forgets them most). [Titans](https://arxiv.org/abs/2501.00663) uses surprise to decide what to store.
- **Change:** feed the writer each prefix token's loss under a causal encoder head (one extra linear head on the forward scan), in addition to the encoder state. `WRITER_SURPRISE=True` **(new)**.
- **Success:** more one-shot rare tokens from outside the last 32 recalled (today 0.49 nats of document-specific gain).

### 2.6 Don't throw away what isn't picked
- **Why:** unselected states are lost. [Meta-Soft](https://arxiv.org/abs/2605.22337) and [CaliDrop](https://arxiv.org/abs/2507.19906) redistribute or compensate for dropped tokens. [MemMamba](https://arxiv.org/abs/2510.03279) adds summaries.
- **Change:** add a few **summary slots (new)**: attention-pool the states of each prefix chunk (e.g. 4 chunks × 1 slot), weighted by `1 − σ(score)`, so they cover what the writer skipped. Keep the total at M=32 by reducing the tail.
- **Success:** the head and middle chunks' share of the gain (Section G: 9% and 48%) goes up.

---

## 4. Phase 3: memory and encoder

| # | Upgrade | Config | Why (evidence) | Success |
|---|---|---|---|---|
| 3.1 | Forward-only encoder | `ENC_BIDIR=False` | Head chunk carries only 9% of the gain, so the backward scan may add little. Halves encoder cost | Val loss within CI of the bidirectional run |
| 3.2 | Encoder final states as memory | `STATE_SLOTS=True` (+48 slots) | A compressed summary of the whole prefix, the natural complement to token picks | Gain at gap 512 rises above 74% |
| 3.3 | Smaller memory | M=16 (8 tail + 8 picks) | Only ~7 of 32 slots are effectively used. Tests how small the memory can get | Loss within 0.01 nats of M=32 |
| 3.4 | Larger memory for long prefixes | M=64 with P=4,096 | Pairs with 4.2: same 6.25% → 1.6% compression question at a harder setting | See 4.2 |
| 3.5 | Memory processor | `MEM_PROCESSOR` on | Lets slots exchange information before the decoder reads them (one self-attention layer over 32 slots is cheap) | Effective slots rise above ~7 |
| 3.6 | More cross-attention reads | `CROSS_EVERY=2` (3 blocks) | Only 2 reads per suffix today; the benefit fades fast along the suffix (0.52 → 0.09) | Benefit on suffix tokens 128–256 > 0.09 |
| 3.7 | Mamba-3 blocks | new SSD block | [Mamba-3](https://arxiv.org/abs/2603.15569): Mamba-2 perplexity with half the state size, better recall. Removes the "not Mamba-3" caveat | Same or better val loss at equal parameters; check speed on T4 |

Size the encoder state and slot count with the recall scaling laws in [Koren et al. 2026](https://arxiv.org/abs/2609.07681) before 3.3 and 3.4, so the slot-count sweep starts from a predicted value.

---

## 5. Phase 4: task and data

The current task gives the tail an advantage that has little to do with memory: the decoder starts cold at the cut, so the last few prefix tokens are needed to continue the sentence.

| # | Upgrade | Change | Why |
|---|---|---|---|
| 4.1 | Overlap window | Feed the last 32 prefix tokens directly to the decoder as well **(new `DEC_OVERLAP`)**, and keep them out of the memory | Removes the continuity confound. Then memory gain measures long-range value only |
| 4.2 | Longer prefixes | P=4,096 (and 8,192 if memory allows on a T4), same S=256 | At 1,024 tokens most useful context is recent. Compression only matters when the prefix is far longer than the memory |
| 4.3 | Recall-heavy data mix | Mix in ~10% synthetic windows with a fact early in the prefix and a question about it in the suffix | The writer never sees a training signal that rewards storing early content. Also gives a direct needle-style training target |
| 4.4 | Paraphrase augmentation | Restate prefix facts in the suffix in other words | [Lee et al. 2025](https://arxiv.org/abs/2510.26912): data changes beat architecture changes for recall in Mamba hybrids |
| 4.5 | Fix sampler bias | Weight articles uniformly, not by window count | Long articles are over-represented today |
| 4.6 | Finish the schedule | Resume to 100% of planned steps with full LR decay | v4 stopped at 93%. Final numbers should come from complete runs |

---

## 6. Phase 5: evaluation

| # | Upgrade | Why |
|---|---|---|
| 5.1 | Multi-seed reporting | Report mean ± spread over seeds next to bootstrap CIs. Bootstrap CIs cover window sampling, not training noise |
| 5.2 | Synthetic associative recall (MQAR) | Clean, controllable test of whether memory stores facts, independent of Wikipedia statistics |
| 5.3 | Graded needle test | Today: exact match 0. Add log-prob of the needle, partial-match, and needle-in-picks rate per depth to see progress before exact recall appears |
| 5.4 | External baselines | Compare with a [MemMamba](https://arxiv.org/abs/2510.03279)-style summary memory and the "first 4 + last N" heuristic from [Steele et al.](https://arxiv.org/abs/2601.14279) |
| 5.5 | Standard long-context benchmarks | PG19 perplexity and passkey retrieval at P=4,096+, once 4.2 is in |
| 5.6 | One-change diagnostics | Adopt the fixed-contract idea from [Zhang et al. 2026](https://arxiv.org/abs/2605.08234): vary one memory decision at a time and report the sign of the effect per cell |

---

## 7. Phase 6: engineering

| # | Upgrade | Why |
|---|---|---|
| 6.1 | Recurrent O(1)-per-token inference | Generation re-runs the parallel decoder every step. A recurrent step is the point of using an SSM |
| 6.2 | Fused kernels | Use `mamba_ssm` / Triton kernels where available; pure PyTorch limits steps per 12 h on a T4 |
| 6.3 | Config-driven runs | Move model code out of notebook cell 3 into one shared module so training and eval can't drift apart |
| 6.4 | Checkpoint registry | Record each checkpoint's config, data hash, step and eval JSON in one table. Store weights outside git (e.g. Kaggle dataset or HF Hub) |
| 6.5 | Resumable training | Save optimiser and data-sampler state so runs can go past the 12 h Kaggle session limit |

---

## 8. Suggested order

| Order | Item | Cost (T4 runs) | Depends on |
|---|---|---|---|
| 1 | 1.1 tail control, 1.2 suffix_only, 1.5 seed repeat | 3 × ~11 h | — |
| 2 | 2.4 score bias, 2.1 exclude recent neighbourhood | 2 × ~11 h | 1.1 |
| 3 | 2.2 gap training, 4.1 overlap window | 2 × ~11 h | 1.1 |
| 4 | 2.3 attention-supervised writer | ~13 h (extra no-grad decoder pass) | 2.4 |
| 5 | 3.1 forward-only encoder, 3.3 M=16 | 2 × ~9–11 h | 1.1 |
| 6 | 1.3 full_context (12 layers), 1.4 learned at M=32 | 2 × ~11 h | — |
| 7 | 2.5 surprise, 2.6 summary slots, 3.2 state slots | 3 × ~11 h | best of 2.x |
| 8 | 4.2 longer prefix, 4.3 recall data, 5.5 benchmarks | multi-session | 6.5 resumable training |
| 9 | 3.7 Mamba-3, 6.1 recurrent inference, 6.2 kernels | engineering time | 6.3 |

Evaluation upgrades 5.1–5.3 should go into the next eval notebook (v6) before step 2, so all later runs are measured the same way.

## 9. What would count as success

LCMM's claim becomes clearly stronger than "a recency cache with a small bonus" if a trained run shows all three:

1. **Learned beats trained tail:** hybrid (or its successor) beats the trained `WRITER="tail"` control by more than the seed-to-seed spread.
2. **Far-back storage:** writer picks come from the early and middle thirds, and the head chunk's share of the gain rises well above 9%.
3. **Recall:** needle exact match > 0 at depths outside the tail, and the gain at a 512-token gap stays at least at today's 74%.
