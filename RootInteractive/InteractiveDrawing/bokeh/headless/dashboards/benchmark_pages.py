"""The pages of the interaction benchmark (PHASE_5_3 stage 0).

In plain words: the benchmark times how fast a page answers the user. These are its pages, built by RootInteractive's
own page builder (`bokehDrawSA.fromArray`) from one fixed-seed table:

- G, today's grid: a facet grid of 16 cells x 5 groups as the compiler writes it today: one histogram of (X, Y) per
  cell, its profile with the median, and 80 columns of 0/1 weights (one per cell and group) chosen as the profile's
  weights. Each of the 16 histograms runs over all rows.
- P, the plain profile: one histogram of (X, Y) and its profile, no grid.
- TXY and TXYZ, the template with weights: the dashboard D2 of the PHASE_5 Group 7 tests (`invariance_dashboards`),
  the main use case, shown on the template's own 2-D histogram tab "histoXY" and 3-D tab "histoXYZ" (decision D1a,
  2026-12-01). One page, built once; the benchmark shows the tab before it times. The page opens on the Group 7 tab
  "Invariances" (four ratio plots of one 1-D histogram), which is not timed.
- N, the new way: one 4-dimension histogram per grid (PHASE_5_3 stage 2). Not built here until stage 2 exists.

The column names of G and P are those of the Architect's call in dEdxCalibAI.py (qMaxExpR0 against fFt0Occ, facets
fHadronicRate and aTgl, groups mdEdxExp). G and P have one range slider on `fCutVar`, a column used only for the cut,
so a slider move changes the rows of every cell. The template has four range sliders (A, B, C, D); the benchmark
moves the first, A, which is also the x of the template's histograms.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 20261201
CELLS_X, CELLS_Y, GROUPS = 4, 4, 5
CELLS = CELLS_X * CELLS_Y
X_RANGE = (0.0, 200000.0)
NBINS_X, NBINS_Y = 10, 8
CUT = "fCutVar"
CASES = {"G": "today's grid, 16 cells x 5 groups, one histogram per cell",
         "P": "plain profile, one histogram",
         "T": "the template with weights (Group 7 dashboard D2)",
         "TXY": "the template with weights, its 2-D histogram tab histoXY",
         "TXYZ": "the template with weights, its 3-D histogram tab histoXYZ",
         "N": "the new way: one histogram for the whole grid (Y, X, two facet axes, one group axis), stage 2"}


def grid_table(rows: int, seed: int = SEED) -> pd.DataFrame:
    """The table of G and P: fixed seed, float32 values as the compiler sends them, the cell and group codes, and the
    80 weight columns w_<cell>_<group> of today's grid."""
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({
        "fFt0Occ": rng.uniform(*X_RANGE, rows).astype(np.float32),
        "qMaxExpR0": rng.normal(1.0, 0.1, rows).astype(np.float32),
        "fHadronicRate": rng.uniform(0.0, 50.0, rows).astype(np.float32),
        "aTgl": rng.uniform(0.0, 1.0, rows).astype(np.float32),
        "mdEdxExp": rng.uniform(40.0, 100.0, rows).astype(np.float32),
        CUT: rng.uniform(0.0, 1.0, rows).astype(np.float32),
    })
    fx = np.minimum((df["fHadronicRate"].to_numpy() / 50.0 * CELLS_X).astype(np.int64), CELLS_X - 1)
    fy = np.minimum((df["aTgl"].to_numpy() * CELLS_Y).astype(np.int64), CELLS_Y - 1)
    g = np.minimum(((df["mdEdxExp"].to_numpy() - 40.0) / 60.0 * GROUPS).astype(np.int64), GROUPS - 1)
    df["cell"] = (fx * CELLS_Y + fy).astype(np.uint8)
    df["group"] = g.astype(np.uint8)
    return df


def add_weights(df: pd.DataFrame) -> pd.DataFrame:
    """The 80 columns of 0/1 weights of today's grid, one per (cell, group)."""
    cell, group = df["cell"].to_numpy(), df["group"].to_numpy()
    for c in range(CELLS):
        for g in range(GROUPS):
            df[f"w_{c}_{g}"] = ((cell == c) & (group == g)).astype(np.uint8)
    return df


def table_digest(df: pd.DataFrame) -> str:
    """A short fingerprint of the table, written with every result (review condition 6)."""
    h = hashlib.sha256()
    for c in df.columns:
        h.update(c.encode())
        h.update(np.ascontiguousarray(df[c].to_numpy()).tobytes())
    return h.hexdigest()[:16]


def _profile_entry(name: str, weights=None) -> dict:
    entry = {"name": name, "variables": ["fFt0Occ", "qMaxExpR0"], "nbins": [NBINS_X, NBINS_Y],
             "range": [list(X_RANGE), None], "axis": [1], "quantiles": [0.5], "unbinned_projections": True}
    if weights:
        entry["weights"] = weights
    return entry


def _cut_widget():
    return [["range", [CUT], {"name": "cut"}]]


def grid_arrays():
    """G: 16 histograms and profiles, each with the 5 weight columns of its cell as a weight choice."""
    histograms = [_profile_entry(f"h{c}", f"wsel{c}") for c in range(CELLS)]
    params = [{"name": f"wsel{c}", "value": [f"w_{c}_{g}" for g in range(GROUPS)],
               "options": [f"w_{c}_{g}" for g in range(GROUPS)]} for c in range(CELLS)]
    figures = [[["bin_center_0"], ["mean"], {"source": f"h{c}_1"}] for c in range(CELLS)]
    layout = [list(range(r * CELLS_Y, (r + 1) * CELLS_Y)) for r in range(CELLS_X)] + [{"plot_height": 160}]
    return histograms, params, figures, layout


def plain_arrays():
    """P: one histogram and its profile."""
    return [_profile_entry("h")], [], [[["bin_center_0"], ["mean"], {"source": "h_1"}]], [[0], {"plot_height": 200}]


def build_page(case: str, output: Path, rows: int) -> dict:
    """Build the page of `case` into `output`; returns what the results record (rows, table digest, page size)."""
    from bokeh.plotting import output_file
    import RootInteractive.InteractiveDrawing.bokeh.bokehDrawSA as sa
    from ..engine import compile_cache
    compile_cache.install()
    output = Path(output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    if case in ("T", "TXY", "TXYZ"):
        from .invariance_dashboards import build_template_page
        manifest = build_template_page(output, rows=rows, weights=True)
        return {"rows": rows, "table": manifest["table_sha256"][:16], "page_bytes": output.stat().st_size}
    if case == "N":
        # PHASE_5_3 stage 2 (step 3): the native grid of the stage 1 tests, on G's table and with G's slider, drawing
        # the mean as G does, with dfdraw's statistics (its exact median is computed too, as on a real page)
        from . import facet_grid_native as F
        df = grid_table(rows)
        obj = F.from_array(df, F.native_arrays(F.GRIDS["16x5"], y_stat="mean"))
        F.write_html(obj, output, title=f"interaction benchmark {case}: {CASES[case]}")
        return {"rows": rows, "table": table_digest(df), "page_bytes": output.stat().st_size}
    if case not in ("G", "P"):
        raise ValueError(f"no page for case {case!r}")
    df = grid_table(rows)
    if case == "G":
        add_weights(df)
        histograms, params, figures, layout = grid_arrays()
    else:
        histograms, params, figures, layout = plain_arrays()
    output_file(str(output), mode="inline", title=f"interaction benchmark {case}: {CASES[case]}")
    sa.bokehDrawSA.fromArray(df, None, figures, _cut_widget(), layout=layout, widgetLayout=[[0]],
                             histogramArray=histograms, parameterArray=params)
    return {"rows": rows, "table": table_digest(df), "page_bytes": output.stat().st_size}


def expected_profiles(case: str, df: pd.DataFrame, cut) -> dict:
    """numpy's profile means of G, P or N (table `df` = grid_table(rows)) after the cut `cut` = (low, high) on fCutVar:
    {(cell, group): means by X bin} for G, {(None, None): means} for P, {("N", None): the whole mean column} for N. Mean over the selected float32 values in
    float64; NaN for an empty bin. The rule at the cut's ends is RootInteractive's range filter: low <= v <= high,
    compared in float64 as in the browser (numpy would round the bound to float32 against a float32 column)."""
    v = df[CUT].to_numpy().astype(np.float64)
    sel = (v >= cut[0]) & (v <= cut[1])
    if case == "N":
        # N: the one profile's mean column (X fastest, then the two facet axes, then the group axis), from the group 7
        # oracle on the selected rows; rows outside N's Y range [0.5, 1.5] are in no bin, as on the page
        from . import facet_grid_native as F
        return {("N", None): np.asarray(F.oracle(df, F.GRIDS["16x5"], mask=sel)["mean"], float)}
    x = df["fFt0Occ"].to_numpy()[sel].astype(np.float64)
    y = df["qMaxExpR0"].to_numpy()[sel].astype(np.float64)
    xb = np.clip(np.floor((x - X_RANGE[0]) / (X_RANGE[1] - X_RANGE[0]) * NBINS_X).astype(np.int64), 0, NBINS_X - 1)
    keys = [(None, None)] if case == "P" else [(c, g) for c in range(CELLS) for g in range(GROUPS)]
    cell, group = df["cell"].to_numpy()[sel], df["group"].to_numpy()[sel]
    out = {}
    for c, g in keys:
        m = np.ones(x.size, bool) if c is None else (cell == c) & (group == g)
        s = np.bincount(xb[m], weights=y[m], minlength=NBINS_X)
        n = np.bincount(xb[m], minlength=NBINS_X)
        with np.errstate(invalid="ignore", divide="ignore"):
            out[(c, g)] = np.where(n > 0, s / np.where(n > 0, n, 1), np.nan)
    return out
