"""PHASE_5_4 stage 2: one page with a list control of each kind and the text query, for the browser tests (T37)
(Claude10.RI, 2026-12-17).

In plain words: a table of 400 rows with
- x: finite numbers (the figure);
- c: texts with None (a `select`, named 'sel');
- n: numbers on a grid with NaN and +inf (a `multiSelect`, named 'ms');
- flags: raw integer bit masks with 0 and -1 (a `multiSelectBitmask`, named 'bits');
- v: numbers with NaN (the text query 'q': "return v > 0.5"; the figure shows v, so the page loads it).
The page is built by RootInteractive's own builder; the same function builds it with the code of the start commit
(phase5_4_start_tree.build_with), so the heights of the controls can be compared in the same browser.

It imports only RootInteractive, numpy, pandas, bokeh and the standard library (a rule of build_with).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

MAPPING = {"a": 1, "b": 2, "c": 4}
QUERY = "return v > 0.5"
CONTROLS = {"sel": ("select", "c", "Select"), "ms": ("multiSelect", "n", "MultiSelect"),
            "bits": ("multiSelectBitmask", "flags", "MultiSelect"), "q": ("textQuery", None, "TextAreaInput")}


def table(rows: int = 400) -> pd.DataFrame:
    i = np.arange(rows)
    c = np.array(["pi", "K", "p", "e"], dtype=object)[i % 4]
    c[i % 9 == 2] = None
    n = np.array([0.5, 1.0, 1.5, 2.0])[i % 4].astype(np.float64)
    n[i % 11 == 3] = np.nan
    n[i % 13 == 4] = np.inf
    flags = np.array([0, 1, 2, 3, 4, 5, 6, 7, -1, 8])[i % 10].astype(np.int64)
    v = ((i * 0.37) % 1.0).astype(np.float64)
    v[i % 7 == 5] = np.nan
    return pd.DataFrame({"x": (i % 100) / 100.0, "c": c, "n": n, "flags": flags, "v": v})


def widgets() -> list:
    return [["select", ["c"], {"name": "sel"}], ["multiSelect", ["n"], {"name": "ms"}],
            ["multiSelectBitmask", ["flags"], {"mapping": MAPPING, "how": "any", "title": "flags", "name": "bits"}],
            ["textQuery", {"name": "q", "value": QUERY}]]


def build(path: str, rows: int = 400) -> dict:
    """Build the page into `path` (inline resources) with the code RootInteractive is imported from."""
    import RootInteractive.InteractiveDrawing.bokeh.bokehDrawSA as sa
    from bokeh.io import save
    from bokeh.plotting import output_file
    df = table(rows)
    output_file(str(path), mode="inline", title="PHASE_5_4 list controls")
    show, sa.show = sa.show, (lambda *a, **k: None)
    try:
        page = sa.bokehDrawSA.fromArray(df, None, [[["x"], ["v"]]], widgets(), layout=[[0]],
                                        widgetLayout=[["sel", "ms"], ["bits", "q"]])
    finally:
        sa.show = show
    save(page.pAll)
    return {"path": str(path)}
