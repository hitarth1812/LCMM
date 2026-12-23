"""Rebuild the Phase D tables (per-seed table, mean / SD / intervals, paired differences, writer diagnostics) from the saved
per-window results, on CPU, without retraining anything.

    python scripts/reproduce_phaseD_tables.py <folder with results_*.json, pw_*.npz, diag_*.json, data_fingerprint.json>

The folder is what `phaseD_bundle.zip` (output of notebooks/training/train_v6_phaseD_queue.ipynb) contains once unzipped.
The statistics are computed by the SAME code cell the Kaggle notebook uses (cell Q6), so the tables cannot drift from the
notebook. Output: <folder>/reproduced/PHASE_D_SUMMARY.md and .json. The input files are not modified.
"""
import glob, json, math, os, shutil, sys, time, zipfile  # noqa: E401  (names the notebook cells expect)

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _nbutil import TRAIN, find_cell, load_cells

if len(sys.argv) != 2 or not os.path.isdir(sys.argv[1]):
    sys.exit(__doc__)
src_dir = os.path.abspath(sys.argv[1])
work = os.path.join(src_dir, "reproduced")
os.makedirs(work, exist_ok=True)
for pat in ("results_*.json", "pw_*.npz", "diag_*.json", "data_fingerprint.json", "queue_log.json", "data_meta_*.json"):
    for f in glob.glob(os.path.join(src_dir, pat)):
        shutil.copy(f, work)

dev = torch.device("cpu")
cells = load_cells(os.path.join(TRAIN, "train_v6_phaseD_queue.ipynb"))
G = dict(globals())
G["QUEUE_WORK_OVERRIDE"] = work
G["CFG_OVERRIDE"] = dict(WORK=work)
order = ["# ===== Model code:", "# ===== Data code:", "# ===== Evaluation code", "# ===== Q1. Queue settings", "# ===== Q2. The run cells",
         "# ===== Q3. Preflight", "# ===== Q4. Helpers", "# ===== Q6. Statistics"]
ql = os.path.join(work, "queue_log.json")
G["queue_log"] = json.load(open(ql)) if os.path.exists(ql) else []       # only stored next to the statistics for reference
for marker in order:
    exec(compile(cells[find_cell(cells, marker)], marker, "exec"), G)
print(f"\nWrote {os.path.join(work, 'PHASE_D_SUMMARY.md')}")
