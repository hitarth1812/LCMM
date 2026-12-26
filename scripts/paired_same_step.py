"""Recompute the comparison of the trained last-32 control with the original v5 hybrid (both at step 86,469).

Reads the per-window losses in data/ (no GPU, no checkpoint, no download). The difference is a ratio of sums over windows;
the 95% interval resamples whole articles (1,000 resamples, seed 0), as in the evaluation notebook.

    python scripts/paired_same_step.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parents[1] / "data"


def clustered(num, den, clusters, resamples=1000, seed=0):
    num, den = np.asarray(num, np.float64), np.asarray(den, np.float64)
    uniq, inv = np.unique(clusters, return_inverse=True)
    cn = np.bincount(inv, weights=num, minlength=len(uniq))
    cd = np.bincount(inv, weights=den, minlength=len(uniq))
    idx = np.random.default_rng(seed).integers(0, len(uniq), size=(resamples, len(uniq)))
    boot = cn[idx].sum(1) / np.maximum(cd[idx].sum(1), 1e-12)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return cn.sum() / cd.sum(), lo, hi, len(uniq)


def main():
    c = pd.read_csv(DATA / "v5_control_last32_per_window.csv")
    h = pd.read_csv(DATA / "v5_hybrid16_M32_per_window.csv")
    for col in ("doc_id", "wsum", "n_tokens", "n_recall"):
        assert (c[col].values == h[col].values).all(), f"the two files were not scored on identical windows ({col})"
    saved = pd.read_csv(DATA / "v5_control_last32_paired_vs_v5_original.csv")
    rows = [("loss", c.loss_own_sum - h.loss_own_sum, c.n_tokens),
            ("recall loss", c.recall_loss_own_sum - h.recall_loss_own_sum, c.n_recall),
            ("recall top-1", c.recall_top1_own - h.recall_top1_own, c.n_recall),
            ("loss without memory", c.loss_none_sum - h.loss_none_sum, c.n_tokens)]
    print(f"{len(c)} windows, {int(c.n_recall.sum()):,} recall tokens | control minus original hybrid, same 86,469 steps")
    ok = True
    for (name, num, den), (_, ref) in zip(rows, saved.iterrows()):
        mean, lo, hi, articles = clustered(num, den, c.doc_id.values)
        ok &= abs(mean - ref["mean difference"]) < 1e-6 and f"[{lo:+.4f}, {hi:+.4f}]" == ref["article-clustered CI (primary)"]
        print(f"{name:22s}{mean:+.4f}  95% article interval [{lo:+.4f}, {hi:+.4f}]")
    print(f"{articles} articles | matches the saved table: {ok}")


if __name__ == "__main__":
    main()
