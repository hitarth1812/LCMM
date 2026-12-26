"""Worked examples for the research paper, taken from the evaluation windows of the two released models.

    python scripts/worked_example.py HYBRID_CKPT CONTROL_CKPT DATA_DIR OUT.json

A recall target here is a rare token of the suffix that occurs in the prefix and not earlier in the suffix, so the
decoder can only have met it through the memory. Each target is put in one group:
  picks   - the hybrid's scored picks hold a source position, and every source lies before the last 32 positions
  tail    - a source lies in the last 32 positions, so trained recency holds it
  neither - neither memory holds any source position
For every group the script reports the mean probability of the correct token and the mean loss under each model, with
and without memory, the article-clustered 95% interval of the loss difference recency - hybrid, and for "picks" and "neither" it shows the first readable case in evaluation order (a whole capitalised
word of four or more letters), so the examples are not hand-chosen.
"""
import json
import os
import re
import sys

import numpy as np
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from custom_selection import _G, load_setup, rare_tokens  # noqa: E402

GROUPS = ("picks", "tail", "neither")


@torch.no_grad()
def run(model, windows, batch=16):
    """Per-token loss with and without memory, and the stored positions."""
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(dev).eval()
    with_m, without, stored = [], [], []
    for i in range(0, len(windows), batch):
        w = windows[i:i + batch].to(dev)
        with _G["amp_ctx"](dev, dev.type == "cuda"):
            logits, tgt, idx = model(w, tau=0.0)
            none = model(w, tau=0.0, no_memory=True)[0]
        for lg, out in ((logits, with_m), (none, without)):
            out.append(F.cross_entropy(lg.float().transpose(1, 2), tgt, reduction="none").cpu())
        stored.append(idx.cpu())
    model.to("cpu")
    return torch.cat(with_m), torch.cat(without), torch.cat(stored)


def main():
    hybrid_path, control_path, data_dir, out_path = sys.argv[1:5]
    tok = Tokenizer.from_file(os.path.join(data_dir, "tokenizer_hf.json"))
    rare = rare_tokens(data_dir)
    models = {}
    for name, path in (("hybrid", hybrid_path), ("recency", control_path)):
        model, windows, doc_ids = load_setup(path, data_dir)
        P, S = model.P, model.S
        models[name] = run(model, windows)
    prefix, target = windows[:, :P], windows[:, P + 1:P + S + 1]
    k_tail = 16                                                       # the hybrid's fixed tail

    keys = ("hybrid", "hybrid_none", "recency", "recency_none")
    groups = {g: {k: [] for k in keys} for g in GROUPS}
    nll = {g: {k: np.zeros(len(windows)) for k in keys} for g in GROUPS}       # summed loss per window
    count = {g: np.zeros(len(windows)) for g in GROUPS}
    examples, n_recall, loss_sum = {}, 0, 0.0
    for w in range(len(windows)):
        picks = set(int(x) for x in models["hybrid"][2][w].tolist() if 0 <= x < P - k_tail)
        hyb_mem = set(int(x) for x in models["hybrid"][2][w].tolist())
        rec_mem = set(int(x) for x in models["recency"][2][w].tolist())
        seen = set()
        for t in range(S):
            token = int(target[w, t])
            in_suffix_before = token in seen or token == int(windows[w, P])
            seen.add(token)
            if not bool(rare[token]):
                continue
            sources = (prefix[w] == token).nonzero().flatten().tolist()
            if not sources:
                continue
            n_recall += 1
            loss_sum += float(models["hybrid"][0][w, t])
            if in_suffix_before:
                continue
            src = set(sources)
            if src & picks and max(sources) < P - 32:
                group = "picks"
            elif src & set(range(P - 32, P)):
                group = "tail"
            elif not (src & hyb_mem) and not (src & rec_mem):
                group = "neither"
            else:
                continue
            p = {"hybrid": models["hybrid"][0][w, t], "hybrid_none": models["hybrid"][1][w, t],
                 "recency": models["recency"][0][w, t], "recency_none": models["recency"][1][w, t]}
            count[group][w] += 1
            for k, v in p.items():
                nll[group][k][w] += float(v)
            p = {k: float(torch.exp(-v)) for k, v in p.items()}
            for k, v in p.items():
                groups[group][k].append(v)
            word = tok.decode([token])
            following = tok.decode([int(target[w, t + 1])]) if t + 1 < S else " "
            if group != "tail" and group not in examples and re.fullmatch(r" ?[A-Z][a-z]{3,}", word) \
                    and not following[:1].isalpha():
                source = max(src & picks) if group == "picks" else max(sources)
                ids = windows[w].tolist()
                examples[group] = dict(
                    window=w, article=int(doc_ids[w]), token=word.strip(), suffix_position=t + 1,
                    source_position=int(source), source_tokens_before_cut=int(P - source),
                    occurrences_in_prefix=len(sources), probability=p,
                    source_text=tok.decode(ids[max(source - 12, 0):source + 6]),
                    target_text=tok.decode(ids[P + max(t - 13, 0):P + t + 1]))

    summary = {}
    for g in GROUPS:
        n = count[g].sum()
        d, lo, hi = _G["boot_ci_cluster"](nll[g]["recency"] - nll[g]["hybrid"], count[g], doc_ids, 1000, 0)
        summary[g] = dict(targets=int(n), probability={k: float(np.mean(x)) for k, x in groups[g].items()},
                          loss={k: float(nll[g][k].sum() / n) for k in keys},
                          recency_minus_hybrid=[float(d), float(lo), float(hi)])
    result = dict(
        windows=len(windows), recall_tokens=n_recall, hybrid_recall_loss=loss_sum / n_recall,
        groups=summary,
        examples=examples)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=1, ensure_ascii=False)
    print(json.dumps(result, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
