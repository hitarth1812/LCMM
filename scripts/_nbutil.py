"""Small helpers shared by the scripts: read notebook cells and pull literal settings out of them (no GPU, no network)."""
import ast
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TRAIN = os.path.join(ROOT, "notebooks", "training")


def load_cells(path):
    nb = json.load(open(path, encoding="utf-8"))
    return [c["source"] if isinstance(c["source"], str) else "".join(c["source"]) for c in nb["cells"]]


def find_cell(cells, marker):
    hits = [i for i, s in enumerate(cells) if marker in s]
    if not hits:
        raise KeyError(f"no cell contains {marker!r}")
    return hits[0]


def lit(node):
    """ast.literal_eval that also understands dict(key=value) calls, dict/list/tuple displays nested inside each other."""
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "dict" and not node.args:
        return {k.arg: lit(k.value) for k in node.keywords}
    if isinstance(node, ast.Dict):
        return {lit(k): lit(v) for k, v in zip(node.keys, node.values)}
    if isinstance(node, (ast.List, ast.Tuple)):
        items = [lit(e) for e in node.elts]
        return tuple(items) if isinstance(node, ast.Tuple) else items
    return ast.literal_eval(node)


def literal_assigns(src):
    """Top-level `NAME = <literal>` assignments of a code cell; anything that is not a literal is skipped."""
    out = {}
    for node in ast.parse(src).body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            try:
                out[node.targets[0].id] = lit(node.value)
            except Exception:
                pass
    return out


def dict_call(src, name):
    """The keyword arguments of the top-level `name = dict(...)` call in a code cell, as a Python dict."""
    for node in ast.parse(src).body:
        if (isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name) and node.targets[0].id == name
                and isinstance(node.value, ast.Call)):
            return {k.arg: lit(k.value) for k in node.value.keywords}
    raise KeyError(name)
