"""Score several hand-written selection rules on a trained checkpoint (test-time exchange, no retraining).

    python scripts/rule_study.py CHECKPOINT DATA_DIR OUT.json

DATA_DIR holds tokens_hf.bin and docs_hf.npy of the training run. 1,024 held-out windows, seed 999.
Every rule keeps 32 states, as the models do; all but "last 32" keep the last 16 and choose the other 16.
The decoder is not retrained, so a row says how this decoder reads that memory, not how a model trained on it would do.
"""
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from custom_selection import evaluate_rule, load_setup, rare_tokens, token_counts  # noqa: E402

TAIL = 16


def with_tail(score):
    """Rule: the last TAIL states plus the best-scoring earlier positions. score(prefix) -> (B, P - TAIL)."""
    def rule(prefix, states, M):
        B, P = prefix.shape
        picks = score(prefix)[:, : P - TAIL].topk(M - TAIL, dim=1).indices
        tail = torch.arange(P - TAIL, P, device=picks.device).expand(B, TAIL)
        return torch.cat([picks, tail], 1).sort(1).values
    return rule


def make_rules(data_dir):
    counts = torch.from_numpy(token_counts(data_dir).astype(np.float32))
    rare = rare_tokens(data_dir)
    gen = torch.Generator().manual_seed(0)

    def position(x):
        return torch.arange(x.shape[1], device=x.device).float().expand_as(x)

    def last32(prefix, states, M):
        B, P = prefix.shape
        return torch.arange(P - M, P).expand(B, M)

    def spaced(prefix):
        P = prefix.shape[1]
        keep = torch.linspace(0, P - TAIL - 1, TAIL).round().long()
        s = torch.zeros(P, device=prefix.device)
        s[keep] = 1.0
        return s.expand(len(prefix), P)

    return {
        "last 32 states": last32,
        "tail + 16 most recent rare tokens": with_tail(lambda x: rare.to(x.device)[x].float() * 1e6 + position(x)),
        "tail + 16 rarest tokens": with_tail(lambda x: -counts.to(x.device)[x] + position(x) * 1e-6),
        "tail + 16 evenly spaced": with_tail(spaced),
        "tail + 16 random": with_tail(lambda x: torch.rand(x.shape, generator=gen).to(x.device)),
        "tail + first 16": with_tail(lambda x: -position(x)),
    }, rare


def main():
    ckpt, data_dir, out = sys.argv[1], sys.argv[2], sys.argv[3]
    model, windows, doc_ids = load_setup(ckpt, data_dir)
    rules, rare = make_rules(data_dir)
    rows = {}
    for name, rule in rules.items():
        print(f"== {name}")
        rows[name] = evaluate_rule(model, windows, doc_ids, rule, rare=rare)
    result = dict(checkpoint=os.path.basename(ckpt), windows=len(windows), articles=int(len(np.unique(doc_ids))),
                  torch=torch.__version__, rules=rows)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=1)
    print("saved", out)


if __name__ == "__main__":
    main()
