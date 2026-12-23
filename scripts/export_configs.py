"""Write the experiment settings that live inside the notebooks to configs/*.json (read-only; changes nothing).

    python scripts/export_configs.py

The notebooks stay the source of truth; the JSON files are a readable, diff-able copy for reviewers.
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _nbutil import ROOT, TRAIN, dict_call, find_cell, literal_assigns, load_cells

OUT = os.path.join(ROOT, "configs")
os.makedirs(OUT, exist_ok=True)


def plain(o):
    """JSON cannot have tuple keys (ADOPT is keyed by (arm, seed)); write them as 'arm_s<seed>'."""
    if isinstance(o, dict):
        return {(f"{k[0]}_s{k[1]}" if isinstance(k, tuple) else k): plain(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [plain(v) for v in o]
    return o


def dump(name, obj):
    obj = plain(obj)
    path = os.path.join(OUT, name)
    json.dump(obj, open(path, "w", encoding="utf-8"), indent=2, ensure_ascii=False, default=list)
    print("wrote", os.path.relpath(path, ROOT))


cells = load_cells(os.path.join(TRAIN, "train_v6.ipynb"))
cfg_src = cells[find_cell(cells, "CFG = dict(")]
cfg = dict_call(cfg_src, "CFG")
dump("model_and_training_defaults.json", dict(source="notebooks/training/train_v6.ipynb (config cell)", CFG=cfg,
                                              note="every v6 flag at its default reproduces the v5 run"))
presets = literal_assigns(cfg_src).get("PHASE_C_PRESETS")
dump("phase_c_presets.json", dict(source="notebooks/training/train_v6.ipynb", total_steps=30000, run_tag="_p30k", presets=presets,
                                  note="C4 (full context) stopped at step 16,401 of 30,000 and is not reported"))

dcells = load_cells(os.path.join(TRAIN, "train_v6_phaseD_queue.ipynb"))
q1 = literal_assigns(dcells[find_cell(dcells, "# ===== Q1. Queue settings")])
dump("phase_d_queue.json", dict(source="notebooks/training/train_v6_phaseD_queue.ipynb (cell Q1)", settings=q1))

ncells = load_cells(os.path.join(ROOT, "notebooks", "evaluation", "eval_needle_v6.ipynb"))
nsrc = ncells[find_cell(ncells, "# ===== N1. Needle evaluation settings")]
dump("needle_eval.json", dict(source="notebooks/evaluation/eval_needle_v6.ipynb (cell N1)", NEEDLE=dict_call(nsrc, "NEEDLE")))
