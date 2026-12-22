"""PHASE_5_4: building a page with the start commit's production code, in the same run as the change (Claude10.RI,
2026-12-14; version 3 of 2026-12-15, after the review of stage 1a v0.2: the start tree is checked, D04).

In plain words: the speed limit (T38) and the heights of the controls (T15) compare the change with the start commit
"in the same run". The start commit's code is a second copy of RootInteractive on disk (the start tree): at stage 1b a
STEP block checks out the merge d9e530c into its own folder (a git worktree) and names it in RI_PHASE5_4_START_TREE.
A page is then built twice with the same builder function of this folder: once by the code under test, in this
process, and once by the start tree, in a separate Python process that imports RootInteractive from the start tree
only (python -I: no PYTHONPATH, no current folder). Both pages are timed or measured in the same browser.

The start tree is used only after it is checked (review D04): its git HEAD is the merge d9e530c, no tracked file is
changed (staged or not), and its production files have the fingerprint of the merge (START_PRODUCTION). A tree that
fails is refused before any page is built, with the reason.

    start_tree()                         -> the checked start tree's folder, or None when RI_PHASE5_4_START_TREE is
                                            not set (raises StartTreeRefused when it is set but fails the check)
    identity(tree)                       -> {"head", "clean", "production"}: what the check looks at
    problems(ident, commit, production)  -> the reasons a tree is refused (empty: accepted)
    build_with(tree, file, function, kw) -> what `function` of the module `file` returns, run with the tree's code
    code_identity(tree)                  -> the SHA-256 of a tree's production files (what a page is built with)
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
TOOLS = Path("RootInteractive/Tools")
COMPILE_CACHE = Path(__file__).resolve().parents[1] / "engine" / "compile_cache.py"
START_COMMIT = "d9e530c58a7be7d824e34e67647580169cbd7c46"
# code_identity() of the merge d9e530c (COMPUTED 2026-12-15 from `git archive d9e530c` of github.com/miranov25/rootinteractive)
START_PRODUCTION = "cea9be3658a36d9bf715fb7d61ba11720dacd5264b6ad7fb830c2c5a6f6f635b"


class StartTreeRefused(RuntimeError):
    """The start tree named in RI_PHASE5_4_START_TREE is not the clean merge d9e530c."""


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
import RootInteractive.InteractiveDrawing.bokeh.bokehDrawSA as sa
for m in (RootInteractive, sa):
    if not m.__file__.startswith(tree):
        raise SystemExit(m.__name__ + " was imported from " + m.__file__ + ", not from " + tree)
out = getattr(load(module_file, "phase5_4_builder"), function)(**json.loads(kwargs))
import bokeh, numpy, pandas, platform
out = {"result": out, "versions": {"python": platform.python_version(), "bokeh": bokeh.__version__,
                                   "numpy": numpy.__version__, "pandas": pandas.__version__},
       "imported_from": sa.__file__}
print("PHASE5_4_RESULT " + json.dumps(out))
"""


def _production_files(tree: Path) -> list:
    """The files a page is built with: the bokeh folder's own .py, .ts and .wasm files (not its tests, benchmarks,
    headless/ or doc/) and RootInteractive/Tools/*.py."""
    root = Path(tree)
    out = []
    for f in (root / BOKEH).iterdir():
        if f.is_file() and f.suffix in (".py", ".ts", ".wasm") and not f.name.startswith(("test_", "bench_", "conftest")):
            out.append(f)
    out += [f for f in (root / TOOLS).glob("*.py") if f.is_file()]
    return sorted(out, key=lambda f: f.relative_to(root).as_posix())


def code_identity(tree) -> str:
    """The SHA-256 over the production files of a tree (_production_files), each by its path and bytes, in path
    order: which code built a page."""
    root = Path(tree)
    h = hashlib.sha256()
    for f in _production_files(root):
        h.update(f.relative_to(root).as_posix().encode())
        h.update(b"\0")
        h.update(f.read_bytes())
    return h.hexdigest()


def _git(tree, *args) -> str:
    r = subprocess.run(["git", "-C", str(tree), *args], capture_output=True, text=True, timeout=60)
    return r.stdout.strip() if r.returncode == 0 else f"ERROR {r.returncode}: {r.stderr.strip()[:200]}"


def identity(tree) -> dict:
    """What the check looks at: the git HEAD, whether every tracked file is unchanged (staged and not staged; untracked
    files such as test logs do not count), and code_identity()."""
    status = _git(tree, "status", "--porcelain", "--untracked-files=no")
    return {"tree": str(Path(tree).resolve()), "head": _git(tree, "rev-parse", "HEAD"),
            "clean": status == "", "changed": status.splitlines()[:5], "production": code_identity(tree)}


def problems(ident: dict, commit: str = START_COMMIT, production: str = START_PRODUCTION) -> list:
    """The reasons a start tree is refused (empty: accepted)."""
    bad = []
    if ident.get("head") != commit:
        bad.append(f"its HEAD is {ident.get('head')!r}, not the merge {commit}")
    if ident.get("clean") is not True:
        bad.append(f"tracked files are changed: {ident.get('changed')}")
    if ident.get("production") != production:
        bad.append(f"its production files are not the merge's (fingerprint {str(ident.get('production'))[:12]}, "
                   f"expected {production[:12]})")
    return bad


_CHECKED = {}


def start_tree() -> Path | None:
    """The start tree named in RI_PHASE5_4_START_TREE, checked (problems() empty) - None when the variable is not set.
    A tree that fails the check raises StartTreeRefused before anything is built with it."""
    v = os.environ.get(ENV)
    if not v:
        return None
    tree = Path(v).resolve()
    if not (tree / BOKEH / "bokehDrawSA.py").is_file():
        raise StartTreeRefused(f"{ENV}={v} is not a RootInteractive tree (no {BOKEH / 'bokehDrawSA.py'})")
    if str(tree) not in _CHECKED:
        ident = identity(tree)
        bad = problems(ident)
        if bad:
            raise StartTreeRefused(f"{ENV}={v} is refused: " + "; ".join(bad))
        _CHECKED[str(tree)] = ident
    return tree


def checked_identity() -> dict | None:
    """The identity recorded when start_tree() checked the tree (None before)."""
    v = os.environ.get(ENV)
    return _CHECKED.get(str(Path(v).resolve())) if v else None


def build_with(tree: Path, module_file: Path, function: str, kwargs: dict, timeout: float = 3600, full=False):
    """Run `function(**kwargs)` of the module file `module_file` in a new Python process with the code of `tree` and
    return its result (JSON); full=True: {"result", "versions", "imported_from"}. The module may import only
    RootInteractive, numpy, pandas, bokeh and the standard library, and modules it loads by path."""
    r = subprocess.run([sys.executable, "-I", "-c", RUNNER, str(tree), str(module_file), str(COMPILE_CACHE), function,
                        json.dumps(kwargs)], capture_output=True, text=True, timeout=timeout, cwd=str(tree))
    for line in r.stdout.splitlines():
        if line.startswith("PHASE5_4_RESULT "):
            out = json.loads(line[len("PHASE5_4_RESULT "):])
            return out if full else out["result"]
    raise RuntimeError(f"building with {tree} failed (exit {r.returncode}): {(r.stderr or r.stdout)[-2000:]}")
