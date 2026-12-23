# Phase C results (30,000-step matched runs)

Verbatim copy of the summary printed by the executed Kaggle notebook
`notebooks/runs/train_v6_phaseC_queue_C5_C2_C3_C4partial_executed.ipynb` (its "Phase C summary (GATE 2)" output). The C0 and C1
rows come from `train_v6_C0_hybrid16_M32_p30k_executed.ipynb` and `train_v6_C1_tail_M32_p30k_executed.ipynb`.

**Do not use the "Differences" or "Reading rule" parts below for conclusions.** The notebook compared rows that were trained with
two different tokenizers:

| tokenizer | runs | training data |
|---|---|---|
| group A (tokenizer trained inside the C0 run) | C0, C1 | 168,794 articles, 1,687 validation articles, 500.1M tokens |
| group B (tokenizer from the 20M-token pilot) | C5, C2, C3 | 168,340 articles, 1,683 validation articles, 500.2M tokens |

Loss per token is not comparable across tokenizers, so `C5 - C0` (-0.0432) is NOT a seed-to-seed spread, and every difference that
mixes the groups (including the "headroom" rows against C4) is not valid. C4 stopped at step 16,401 of 30,000 (session limit) and
is unfinished. Valid comparisons inside one group: C1 - C0 = -0.0096 (group A); C5 - C2 = -0.0111 val loss, -0.0461 recall loss,
-0.0146 gap-512 loss, and C3 - C5 = +0.0808 (group B). One seed per row. Phase D (`train_v6_phaseD_queue.ipynb`) replaces this table
with three seeds per arm on ONE tokenizer.

---- verbatim notebook output follows ----

# Phase C summary (GATE 2)

All runs: 30,000 steps, same data and 200-batch final evaluation. One seed per row except C0/C5.

| preset | run | val loss | recall loss | gain vs no-mem | recall gain | gap-512 loss | gap-512 gain | gap-512 recall gain | slots in last 64 | writer rare frac | train h | params M | source |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| C0 | lcmm_hybrid16_M32_p30k | 3.8611 | 4.8486 | 0.1182 | 0.3110 | 3.9007 | 0.0993 | 0.3056 | 0.7830 | 0.4681 | 3.3814 | 17.7510 | built-in copy of the executed notebook output |
| C1 | lcmm_tail_M32_p30k | 3.8515 | 4.8120 | 0.1290 | 0.3645 | 3.8937 | 0.1048 | 0.3576 | 1.0000 | 0.3607 | 3.5948 | 17.7510 | built-in copy of the executed notebook output |
| C2 | lcmm_tail_M32_encwin32_p30k | 3.8290 | 4.7856 | 0.0664 | 0.1568 | 3.8363 | 0.0415 | 0.1335 | 1.0000 | 0.3576 | 1.2732 | 17.7510 | /kaggle/working/results_lcmm_tail_M32_encwin32_p30k.json |
| C3 | suffix_only_p30k | 3.8987 | 4.9471 | n/a | n/a | 3.8787 | n/a | n/a | n/a | n/a | 1.0546 | 11.9568 | /kaggle/working/results_suffix_only_p30k.json |
| C4 | full_context_p30k | 3.7443 | 4.1193 | n/a | n/a | 3.8501 | n/a | n/a | n/a | n/a | 4.6818 | 17.6218 | /kaggle/working/results_full_context_p30k.json  (NOT finished) |
| C5 | lcmm_hybrid16_M32_p30k_s4321 | 3.8179 | 4.7395 | 0.1115 | 0.2882 | 3.8217 | 0.0880 | 0.2777 | 0.8007 | 0.4617 | 3.3229 | 17.7510 | /kaggle/working/results_lcmm_hybrid16_M32_p30k_s4321.json |

## Differences (loss, nats/token; positive = first run is worse)

| comparison | val loss | recall loss | gap-512 loss | note |
|---|---|---|---|---|
| C1 - C0  (trained summary-tail minus learned writer) | -0.0096 | -0.0366 | -0.0070 | negative = tail better |
| C2 - C1  (true recency minus summary-tail) | -0.0225 | -0.0265 | -0.0573 | negative = recency better |
| C2 - C0  (true recency minus learned writer) | -0.0321 | -0.0630 | -0.0644 | negative = recency better |
| C5 - C0  (second seed minus first seed) | -0.0432 | -0.1091 | -0.0790 | seed-to-seed spread (only two seeds) |
| C1 - C4  (summary-tail minus full context) | +0.1072 | +0.6928 | +0.0436 | headroom left by tail memory |
| C0 - C4  (learned writer minus full context) | +0.1168 | +0.7293 | +0.0506 | headroom left by the learned writer |
| C3 - C1  (no prefix minus tail memory) | +0.0472 | +0.1351 | -0.0150 | value of a 32-slot prefix memory |

## Reading rule (no conclusion is drawn here)

A difference between two arms is interpretable only if it is larger than the seed-to-seed spread |C5 - C0| (two seeds only; this is a range, not a standard deviation).

* C1 vs C0, val_loss: |difference| 0.0096 vs spread 0.0432 -> NOT larger than the spread
* C1 vs C0, recall_loss: |difference| 0.0366 vs spread 0.1091 -> NOT larger than the spread
* C1 vs C0, gap512_loss: |difference| 0.0070 vs spread 0.0790 -> NOT larger than the spread
* C2 vs C1, val_loss: |difference| 0.0225 vs spread 0.0432 -> NOT larger than the spread
* C2 vs C1, recall_loss: |difference| 0.0265 vs spread 0.1091 -> NOT larger than the spread
* C2 vs C1, gap512_loss: |difference| 0.0573 vs spread 0.0790 -> NOT larger than the spread
* C2 vs C0, val_loss: |difference| 0.0321 vs spread 0.0432 -> NOT larger than the spread
* C2 vs C0, recall_loss: |difference| 0.0630 vs spread 0.1091 -> NOT larger than the spread
* C2 vs C0, gap512_loss: |difference| 0.0644 vs spread 0.0790 -> NOT larger than the spread
