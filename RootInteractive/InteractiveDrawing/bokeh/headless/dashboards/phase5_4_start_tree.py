"""PHASE_5_4: building a page with the start commit's production code, in the same run as the change (Claude10.RI,
2026-12-14; review of stage 1a, C03 and C08).

In plain words: the speed limit (T38) and the heights of the controls (T15) compare the change with the start commit
"in the same run". The start commit's code is a second copy of RootInteractive on disk (the start tree): at stage 1b a
STEP block checks out the merge d9e530c into its own folder (a git worktree) and names it in RI_PHASE5_4_START_TREE.
A page is then built twice with the same builder function of this folder: once by the code under test, in this
process, and once by the start tree, in a separate Python process that imports RootInteractive from the start tree
only (python -I: no PYTHONPATH, no current folder). Both pages are timed or measured in the same browser.

    start_tree()                         -> the start tree's folder, or None
    build_with(tree, file, function, kw) -> what `function` of the module `file` returns, run with the tree's code
    code_identity(tree)                  -> the SHA-256 of the tree's production files (what the page is built with)
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

ENV = "RI_PHASE5_4_START_TREE"
BOKEH = Path("RootInteractive/InteractiveDrawing/bokeh")
COMPILE_CACHE = Path(__file__).resolve().parents[1] / "engine" / "compile_cache.py"

RUNNER = r"""
import importlib.util, json, sys
tree, module_file, cache_file, function, kwargs = sys.argv[1:6]
sys.path.insert(0, tree)
def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m
load(cache_file, "phase5_4_compile_cache").install()
import RootInteractive
if not RootInteractive.__file__.startswith(tree):
    raise SystemExit("RootInteractive was imported from " + RootInteractive.__file__ + ", not from " + tree)
out = getattr(load(module_file, "phase5_4_builder"), function)(**json.loads(kwargs))
print("PHASE5_4_RESULT " + json.dumps(out))
"""


def start_tree() -> Path | None:
    """The start tree named in RI_PHASE5_4_START_TREE, checked to be a RootInteractive tree; None when not set."""
    v = os.environ.get(ENV)
    if not v:
        return None
    tree = Path(v).resolve()
    if not (tree / BOKEH / "bokehDrawSA.py").is_file():
        raise RuntimeError(f"{ENV}={v} is not a RootInteractive tree (no {BOKEH / 'bokehDrawSA.py'})")
    return tree


def build_with(tree: Path, module_file: Path, function: str, kwargs: dict, timeout: float = 3600):
    """Run `function(**kwargs)` of the module file `module_file` in a new Python process with the code of `tree` and
    return its result (JSON). The module may import only RootInteractive, numpy, pandas, bokeh and the standard
    library, and modules it loads by path."""
    r = subprocess.run([sys.executable, "-I", "-c", RUNNER, str(tree), str(module_file), str(COMPILE_CACHE), function,
                        json.dumps(kwargs)], capture_output=True, text=True, timeout=timeout, cwd=str(tree))
    for line in r.stdout.splitlines():
        if line.startswith("PHASE5_4_RESULT "):
            return json.loads(line[len("PHASE5_4_RESULT "):])
    raise RuntimeError(f"building with {tree} failed (exit {r.returncode}): {(r.stderr or r.stdout)[-2000:]}")


def code_identity(tree: Path) -> str:
    """The SHA-256 over the production files of a tree (the .py and .ts files of the bokeh folder, not the tests),
    in name order: which code built a page."""
    root = Path(tree) / BOKEH
    h = hashlib.sha256()
    for f in sorted(list(root.glob("*.py")) + list(root.glob("*.ts"))):
        h.update(f.name.encode())
        h.update(f.read_bytes())
    return h.hexdigest()
