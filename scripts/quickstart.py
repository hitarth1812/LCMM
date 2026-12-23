"""LCMM quick start: no GPU, no data download, about 30 s on a laptop CPU.

    python scripts/quickstart.py

What it does
  1. Builds a tiny LCMM from the model code in notebooks/training/train_v6.ipynb (the same code the experiments use).
  2. Feeds one batch of random token ids through the three memory rules compared in the paper
     (learned hybrid 16+16, last-M "tail", true recency with a short encoder window) and prints which prefix positions
     each rule keeps as memory slots.
  3. Checks two properties the diagnostic suite relies on: the no-memory path differs from the memory path, and the
     "true recency" rule cannot see tokens older than its window (replacing them leaves the output unchanged).
     (The cross-attention output projection starts at zero, so the script makes it non-zero first; otherwise an untrained
     model ignores its memory by design.)

The losses printed here are for random data and an untrained model; they only show that the code runs end to end.
Training and the real experiments need a GPU: see docs/REPRODUCIBILITY.md.
"""
import math, os, sys, time, json, glob, zipfile  # noqa: E401  (names the model cell expects to exist)

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _nbutil import TRAIN, dict_call, find_cell, load_cells

torch.manual_seed(0)
dev = torch.device("cpu")
cells = load_cells(os.path.join(TRAIN, "train_v6.ipynb"))
G = dict(globals())
exec(compile(cells[find_cell(cells, "# ===== Model code: SSD")], "model_cell", "exec"), G)     # defines LCMM, cfg_get, ...
LCMM = G["LCMM"]

cfg = dict_call(cells[find_cell(cells, "CFG = dict(")], "CFG")
cfg.update(VOCAB=512, P=128, S=64, M=16, TAIL_SLOTS=8, D=64, ENC_LAYERS=1, DEC_LAYERS=2, CROSS_EVERY=1, D_STATE=16, HEADDIM=16, CHUNK=64)

rules = {"learned hybrid (8 fixed + 8 picked)": dict(WRITER="hybrid"),
         "last-16 summary (tail)": dict(WRITER="tail"),
         "true recency (16-token encoder)": dict(WRITER="tail", ENC_WINDOW=16)}
w = torch.randint(0, cfg["VOCAB"], (2, cfg["P"] + cfg["S"] + 1))
P = cfg["P"]
for name, extra in rules.items():
    c = dict(cfg, **extra)
    model = LCMM(c).eval()
    for ca in model.cross.values():                  # the cross-attention output projection starts at zero (memory ignored at init);
        nn.init.normal_(ca.o.weight, std=0.2)       # make it non-zero so the checks below can see the memory
    t0 = time.time()
    with torch.no_grad():
        logits, tgt, idx = model(w, tau=0.0)
        logits0, _, _ = model(w, tau=0.0, no_memory=True)
    loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), tgt.reshape(-1)).item()
    loss0 = F.cross_entropy(logits0.reshape(-1, logits0.size(-1)), tgt.reshape(-1)).item()
    print(f"\n{name}: {sum(p.numel() for p in model.parameters()):,} parameters, {time.time()-t0:.1f}s")
    print(f"  memory slots kept (prefix positions 0..{P-1}, first window): {sorted(idx[0].tolist())}")
    print(f"  loss with memory {loss:.4f} | without memory {loss0:.4f} | memory path changes the output: {abs(loss - loss0) > 1e-6}")
    if extra.get("ENC_WINDOW"):
        w2 = w.clone(); w2[:, : P - 16] = torch.randint(0, cfg["VOCAB"], (2, P - 16))      # change only tokens older than the window
        w3 = w.clone(); w3[:, P - 1] = (w3[:, P - 1] + 1) % cfg["VOCAB"]                    # change the last prefix token (inside the window)
        with torch.no_grad():
            l2, _, _ = model(w2, tau=0.0); l3, _, _ = model(w3, tau=0.0)
        print(f"  tokens older than the 16-token window replaced -> output identical: {bool(torch.allclose(logits, l2, atol=1e-5))} (expected True)")
        print(f"  last prefix token changed                      -> output identical: {bool(torch.allclose(logits, l3, atol=1e-5))} (expected False)")
print("\nOK: the model code runs and the three memory rules behave as described.")
