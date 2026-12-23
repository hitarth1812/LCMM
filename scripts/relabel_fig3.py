"""Rebuild the two panels of the paper's "writer and reader" figure with 1-based layer names.

The plotted arrays of these figures were not saved (and the original v5 checkpoint was not
retained), so the plots cannot be recomputed. This script takes the original plot images stored in
the executed evaluation notebooks, removes the title strip, and redraws only the legends, so that
"layer 2" / "layer 5" (zero-based code indices) read "after layer 3" / "after layer 6".
No plotted value changes.

    python scripts/relabel_fig3.py OUTPUT_FOLDER
"""
import base64
import io
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from PIL import Image

RUNS = Path(__file__).resolve().parent.parent / "notebooks" / "runs"
TITLE_STRIP = 30  # pixel rows of panel titles cut from the top (the paper uses a caption instead)
DPI = 100  # dpi of the inline plot stored in the notebook (keeps legend text at its original size)


def notebook_plot(name):
    """The attention plot (3 panels) stored as an output of an executed evaluation notebook."""
    nb = json.loads((RUNS / name).read_text(encoding="utf-8"))
    for cell in nb["cells"]:
        if "C5. Attention" not in "".join(cell["source"]):
            continue
        for out in cell.get("outputs", []):
            png = out.get("data", {}).get("image/png")
            if png:
                image = Image.open(io.BytesIO(base64.b64decode("".join(png)))).convert("RGB")
                return np.asarray(image)[TITLE_STRIP:]
    raise SystemExit(f"attention plot not found in {name}")


def layer_handles(marker):
    return [Line2D([], [], color=c, marker=marker, label=l)
            for c, l in (("C0", "after layer 3"), ("C1", "after layer 6"))]


def uniform_handle(label):
    return Line2D([], [], color="k", linestyle="--", label=label)


def redraw(pixels, legends, path):
    """legends: (handles, corner, x, y) with x, y = pixel position of that corner of the old box."""
    height, width = pixels.shape[:2]
    fig = plt.figure(figsize=(width / DPI, height / DPI), dpi=DPI)
    fig.figimage(pixels)
    for handles, corner, x, y in legends:
        fig.legend(handles=handles, loc=corner, bbox_to_anchor=(x / width, 1 - y / height),
                   bbox_transform=fig.transFigure, borderaxespad=0, framealpha=1.0)
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
    print("wrote", path)


def main(out_dir):
    out = Path(out_dir)
    redraw(notebook_plot("eval_suite_v4_executed.ipynb"),
           [(layer_handles(None) + [uniform_handle("uniform")], "upper left", 628, 9),
            (layer_handles("o"), "upper left", 1191, 9)],
           out / "fig3a_v4_writer_reader.png")
    v5 = notebook_plot("eval_suite_v5_2_hybrid16_M32_executed.ipynb").copy()
    # the new middle legend is a few pixels narrower than the old one: repeat the clean pixel column
    # left of the old box over the strip that would stay visible (no data is drawn there)
    v5[115:191, 946:962] = v5[115:191, 945:946]
    redraw(v5,
           [(layer_handles(None) + [uniform_handle("uniform (1/M)")], "upper right", 1098, 119),
            (layer_handles("o"), "upper left", 1191, 9)],
           out / "fig3b_v5_writer_reader.png")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else ".")
