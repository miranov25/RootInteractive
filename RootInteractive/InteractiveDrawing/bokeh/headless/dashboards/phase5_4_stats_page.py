"""PHASE_5_4 stage 3: a page with k range controls, a multiSelect and the text query, for the browser tests of the
statistics (T26) (Claude10.RI, 2026-12-18).

In plain words: a table of 2000 rows with
- x: finite numbers (the figure);
- r00 .. r<k-1>: numbers with NaN and +inf (k range controls, named after their columns);
- c: texts with None (a `multiSelect`, named 'ms');
- v: numbers with NaN (the text query 'q': "return v > 0.5"; the figure shows v, so the page loads it);
and a selection table. The same function builds the page with the code of the start commit
(phase5_4_start_tree.build_with), so the heights of the controls can be compared in the same browser.

It imports only RootInteractive, numpy, pandas, bokeh and the standard library (a rule of build_with).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

QUERY = "return v > 0.5"


def table(k: int, rows: int = 2000, missing: bool = True) -> pd.DataFrame:
    """With missing=False the range columns are finite: the start commit's sliders cannot show a column with
    infinities (a defect stage 1 corrected), so the page built for the height comparison has none."""
    i = np.arange(rows)
    cols = {}
    for j in range(k):
        r = ((i * 0.37 + j * 0.013) % 1.0).astype(np.float64)
        if missing:
            r[(i + j) % 17 == 3] = np.nan
            r[(i + j) % 29 == 4] = np.inf
        cols[f"r{j:02d}"] = r
    c = np.array(["pi", "K", "p", "e"], dtype=object)[i % 4]
    c[i % 9 == 2] = None
    v = ((i * 0.53) % 1.0).astype(np.float64)
    v[i % 13 == 6] = np.nan
    return pd.DataFrame({"x": (i % 100) / 100.0, "v": v, "c": c, **cols})


def controls(k: int) -> list:
    return [f"r{j:02d}" for j in range(k)] + ["ms", "q"]


def widgets(k: int) -> list:
    return ([["range", [f"r{j:02d}"]] for j in range(k)] + [["multiSelect", ["c"], {"name": "ms"}],
                                                          ["textQuery", {"name": "q", "value": QUERY}]])


def build(path: str, k: int = 5, columns: int = 3, table_rows: int = 2000, missing: bool = True) -> dict:
    """Build the page into `path` (inline resources) with the code RootInteractive is imported from; the controls in
    rows of `columns`."""
    import RootInteractive.InteractiveDrawing.bokeh.bokehDrawSA as sa
    from bokeh.io import save
    from bokeh.plotting import output_file
    n = len(controls(k))
    layout = [list(range(i, min(i + columns, n))) for i in range(0, n, columns)]
    output_file(str(path), mode="inline", title="PHASE_5_4 statistics")
    show, sa.show = sa.show, (lambda *a, **kw: None)
    try:
        page = sa.bokehDrawSA.fromArray(table(k, table_rows, missing), None,
                                        [[["x"], ["v"], {"size": 4}], ["selectionTable", {"name": "seltab"}]],
                                        widgets(k), layout=[[0], [1]], widgetLayout=layout)
    finally:
        sa.show = show
    save(page.pAll)
    return {"path": str(path)}
