"""Score your own memory selection rule with the LCMM diagnostic code.

A rule is a function

    rule(prefix, states, M) -> LongTensor (B, k) of prefix positions to keep

prefix : (B, P) token ids
states : (B, P, d) normalised encoder states
M      : the model's memory budget (keep k == M for a fair comparison)

The rule never sees the suffix, so it cannot use the tokens it is scored on. The encoder, slot-position embedding,
memory norm and decoder are the model's own (the code of notebooks/evaluation/eval_v5_control_last32.ipynb); only the
choice of positions changes. The decoder is NOT retrained, so this measures a swap, not a trained alternative.

    python scripts/custom_selection.py       # demo on a tiny untrained model, CPU, no download
"""
import glob, json, math, os, sys, tempfile, time, zipfile  # noqa: E401  (names the notebook cells expect)

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _nbutil import ROOT, TRAIN, dict_call, find_cell, load_cells

_SUITE = os.path.join(ROOT, "notebooks", "evaluation", "eval_v5_control_last32.ipynb")
_G = dict(globals())
_cells = load_cells(_SUITE)
for _marker in ("# ===== Model code: SSD", "# ===== Data code:", "# ===== Evaluation code"):
    exec(compile(_cells[find_cell(_cells, _marker)], _marker, "exec"), _G)


def tiny_setup(n_windows=32, seed=0):
    """A tiny untrained model and random tokens. Shows that a rule runs; the losses mean nothing."""
    torch.manual_seed(seed)
    cells = load_cells(os.path.join(TRAIN, "train_v6.ipynb"))
    cfg = dict_call(cells[find_cell(cells, "CFG = dict(")], "CFG")
    cfg.update(VOCAB=512, P=128, S=64, M=16, TAIL_SLOTS=8, D=64, ENC_LAYERS=1, DEC_LAYERS=2, CROSS_EVERY=1,
               D_STATE=16, HEADDIM=16, CHUNK=64, WRITER="tail")
    model = _G["LCMM"](cfg).eval()
    for ca in model.cross.values():                      # output projection starts at zero: make memory visible
        nn.init.normal_(ca.o.weight, std=0.2)
    windows = torch.randint(0, cfg["VOCAB"], (n_windows, cfg["P"] + cfg["S"] + 1))
    doc_ids = np.arange(n_windows) // 4                  # pretend 4 windows per article
    return model, windows, doc_ids


def load_setup(ckpt_path, data_dir, n_windows=1024, seed=999):
    """A trained checkpoint and held-out windows. data_dir holds tokens_hf.bin and docs_hf.npy of the training run.
    The defaults (1,024 windows, seed 999, batches of 16) are those of the reported evaluations."""
    model, cfg, _ = _G["load_model"](ckpt_path, device="cpu", repack_dir=tempfile.mkdtemp())
    tokens, docs = _G["load_tokens"](os.path.join(data_dir, "tokens_hf.bin"), os.path.join(data_dir, "docs_hf.npy"))
    _, val_docs = _G["split_docs"](docs)
    sampler = _G["WindowSamplerCore"](tokens, val_docs, cfg["P"] + cfg["S"] + 1, seed)
    batches = [sampler.batch(16, with_doc=True) for _ in range(n_windows // 16)]
    return model, torch.cat([w for w, _ in batches]), np.concatenate([d for _, d in batches])


def token_counts(data_dir, vocab=16384):
    """Token frequencies of the first 50M corpus tokens (the sample that defines 'rare' in the evaluations)."""
    tokens = np.memmap(os.path.join(data_dir, "tokens_hf.bin"), dtype=np.uint16, mode="r")
    return np.bincount(tokens[:50_000_000], minlength=vocab)[:vocab]


def rare_tokens(data_dir, vocab=16384, top=1000):
    """Boolean mask over the vocabulary: True outside the `top` most frequent ids. Pass it as evaluate_rule(rare=...)."""
    tokens = np.memmap(os.path.join(data_dir, "tokens_hf.bin"), dtype=np.uint16, mode="r")
    return torch.from_numpy(_G["build_rare_mask"](tokens, vocab, top))


@torch.no_grad()
def evaluate_rule(model, windows, doc_ids, rule, batch=16, device=None, boot=1000, rare=None):
    """Suffix loss (nats/token) with the model's own memory, without memory, and with your rule's slots.
    Returns (and prints) the three losses and rule - own with a 95% article-clustered bootstrap interval.
    With rare=rare_tokens(data_dir) it also reports recall loss: the loss on rare targets that occur in the prefix."""
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    assert not model.n_state_slots and not getattr(model, "enc_window", 0), "state-slot / windowed-encoder models are not supported"
    model = model.to(dev).eval()
    P, S, M = model.P, model.S, model.M
    sums = {"own memory": [], "no memory": [], "your rule": []}
    rsums, n_rec = {k: [] for k in sums}, []
    for i in range(0, len(windows), batch):
        w = windows[i:i + batch].to(dev)
        prefix, suffix, target = w[:, :P], w[:, P:P + S], w[:, P + 1:P + S + 1]
        with _G["amp_ctx"](dev, dev.type == "cuda"):
            h = model.emb(prefix)
            for layer in model.enc:
                h = layer(h)
            h = model.enc_norm(h)
            idx = rule(prefix, h.float(), M).to(dev).long()
            assert idx.ndim == 2 and len(idx) == len(w) and 0 <= int(idx.min()) and int(idx.max()) < P, \
                "the rule must return (B, k) positions inside 0 .. P-1"
            logits = {"own memory": model(w, tau=0.0)[0],
                      "no memory": model(w, tau=0.0, no_memory=True)[0],
                      "your rule": _G["decode"](model, suffix, _G["build_mem"](model, h, idx))}
        if rare is not None:
            recall = (target.unsqueeze(-1) == prefix.unsqueeze(1)).any(-1) & rare.to(dev)[target]
            n_rec.append(recall.sum(1).double().cpu().numpy())
        for name, lg in logits.items():
            nll = F.cross_entropy(lg.float().transpose(1, 2), target, reduction="none")   # (B, S)
            sums[name].append(nll.sum(1).double().cpu().numpy())
            if rare is not None:
                rsums[name].append((nll * recall).sum(1).double().cpu().numpy())
    sums = {k: np.concatenate(v) for k, v in sums.items()}
    n_tok = np.full(len(windows), S, dtype=float)
    loss = {k: float(v.sum() / n_tok.sum()) for k, v in sums.items()}
    diff, lo, hi = _G["boot_ci_cluster"](sums["your rule"] - sums["own memory"], n_tok, doc_ids, boot, 0)
    print(f"{len(windows)} windows | {idx.shape[1]} slots from your rule (model budget M={M})")
    for name, value in loss.items():
        print(f"  {name:<11} loss {value:.4f}")
    print(f"  your rule - own memory: {diff:+.4f} [95% article CI {lo:+.4f}, {hi:+.4f}]  (<0: rule better)")
    out = dict(loss=loss, delta=float(diff), ci=(float(lo), float(hi)))
    if rare is not None:
        rsums = {k: np.concatenate(v) for k, v in rsums.items()}
        n = np.concatenate(n_rec)
        d, a, b = _G["boot_ci_cluster"](rsums["your rule"] - rsums["own memory"], n, doc_ids, boot, 0)
        out.update(recall={k: float(v.sum() / n.sum()) for k, v in rsums.items()}, recall_tokens=int(n.sum()),
                   recall_delta=float(d), recall_ci=(float(a), float(b)))
        print(f"  recall loss ({int(n.sum()):,} rare tokens): own {out['recall']['own memory']:.4f} | "
              f"your rule - own: {d:+.4f} [{a:+.4f}, {b:+.4f}]")
    return out


if __name__ == "__main__":
    def every_other(prefix, states, M):
        B, P = prefix.shape
        return torch.arange(P - 2 * M + 1, P, 2).expand(B, M)

    print("Demo: untrained model, random tokens; the numbers only show that the code runs.")
    evaluate_rule(*tiny_setup(), every_other)
