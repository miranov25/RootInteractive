"""The facet grid drawn from one histogram (PHASE_5_3 stage 1): data, page descriptions, oracles and readers.

In plain words.
- A facet grid shows one profile (the median or mean of Y in bins of X) in many cells. A cell is one combination of
  bins of the facet variables; in each cell there is one line per group, a bin of the group variables.
- Today the compiler writes one histogram per cell and one column of 0/1 weights per cell and group ("the old way").
  PHASE_5_3 stage 2 adds the native way: ONE histogram over Y, X, the facet and the group variables, and ONE figure
  entry with the keys facet_by and group_by, which RootInteractive expands into the cells and their lines
  (proposal v0.4, section 3, approved 2026-12-05).
- This module gives the tests (test_headless_facet_grid_native.py) the same rows, the same page descriptions, the
  independent oracles and the JavaScript readers. It changes nothing in RootInteractive.

The naming contract (review of v0.4, C-V4-4: every line must be identifiable). Stage 2 names, for the entry named E:
- the figure of the cell in row r, column c: "E[r,c]" (one facet variable: row 0, column = its bin);
- the line of group k in that cell: "E[r,c]:k" (two group variables: k = k1 * n2 + k2);
- each line's source has the projection's columns of its rows: bin_index_j, bin_center_j, entries, mean, std,
  quantile_0, ...
Bin numbers keep the histogram's own axis numbering (C-V4-2): axis 0 is Y, so the profile along Y has bin_index_1 (X)
and bin_index_2 ... (the facet and group axes), never renumbered.
Author: Claude10.RI, 2026-12-05.
"""
from __future__ import annotations

import json
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

from . import benchmark_pages as bp
from . import invariance_oracle as io

ENTRY = "grid1"
HIST = "hGrid"
Y_RANGE = [0.5, 1.5]                         # qMaxExpR0 is normal(1, 0.1): 8 bins of 0.125, rows outside are in no bin
CATEGORY10 = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22",
              "#17becf"]                      # Bokeh's Category10, Matplotlib's tab10 (dfdraw's default)

# A grid: Y and X, then the facet variables and the group variables, each (column, number of bins, range).
GRIDS = {
    "16x5": {"facets": [("fHadronicRate", 4, [0, 50]), ("aTgl", 4, [0, 1])], "groups": [("mdEdxExp", 5, [40, 100])]},
    "4x3x5": {"facets": [("fHadronicRate", 4, [0, 50]), ("aTgl", 3, [0, 1])], "groups": [("mdEdxExp", 5, [40, 100])]},
    "4x5": {"facets": [("fHadronicRate", 4, [0, 50])], "groups": [("mdEdxExp", 5, [40, 100])]},
    "4x3x2": {"facets": [("fHadronicRate", 4, [0, 50])], "groups": [("aTgl", 3, [0, 1]), ("mdEdxExp", 2, [40, 100])]},
    "codes": {"facets": [("cell", 16, [-0.5, 15.5])], "groups": [("cat3", 3, [-0.5, 2.5])]},
    "12cells": {"facets": [("f12", 12, [0, 1.2])], "groups": [("mdEdxExp", 2, [40, 100])]},
    "2x2x2x2": {"facets": [("fHadronicRate", 2, [0, 50]), ("aTgl", 2, [0, 1])],
                "groups": [("mdEdxExp", 2, [40, 100]), ("cat3", 3, [-0.5, 2.5])]},
}
X_AXIS = ("fFt0Occ", bp.NBINS_X, list(bp.X_RANGE))
Y_AXIS = ("qMaxExpR0", bp.NBINS_Y, Y_RANGE)


def axes(grid: dict, x_bins: int = None) -> list:
    """The histogram's axes in order: Y, X, the facet variables, the group variables. x_bins: another number of X
    bins (B8)."""
    x = X_AXIS if x_bins is None else (X_AXIS[0], int(x_bins), X_AXIS[2])
    return [Y_AXIS, x] + list(grid["facets"]) + list(grid["groups"])


def n_cells(grid: dict) -> int:
    return int(np.prod([a[1] for a in grid["facets"]]))


def n_groups(grid: dict) -> int:
    return int(np.prod([a[1] for a in grid["groups"]]))


# ------------------------------------------------------------------------------------------------------- the rows
def table(rows: int, seed: int = bp.SEED, sparse: bool = False) -> pd.DataFrame:
    """The benchmark's table (fixed seed, float32 values as the compiler sends them, the uint8 codes cell and group),
    plus: cat3, a text category given as uint8 codes 0..2 (the group code modulo 3); f12, a facet value in [0, 1.2).
    sparse=True drops the rows of three cells and of group 4 in one more cell: empty cells and an empty group."""
    df = bp.grid_table(rows, seed)
    df["cat3"] = (df["group"].to_numpy() % 3).astype(np.uint8)
    rng = np.random.default_rng(seed + 12)
    df["f12"] = rng.uniform(0.0, 1.2, rows).astype(np.float32)
    w = rng.exponential(1.0, rows)
    w[rng.random(rows) < 0.05] = 0.0                              # some rows of weight 0 (they carry nothing)
    df["w"] = w.astype(np.float32)                                # a physical weight, as a weight column
    df["w2"] = rng.uniform(0.5, 2.0, rows).astype(np.float32)     # a second weight, for a weights vector
    df["side"] = (rng.random(rows) < 0.5).astype(np.uint8)        # 0 or 1, for a selection vector
    if sparse:
        cell, group = df["cell"].to_numpy(), df["group"].to_numpy()
        drop = np.isin(cell, [0, 5, 15]) | ((cell == 9) & (group == 4))
        df = df.loc[~drop].reset_index(drop=True)
    return df


def add_outside_rows(df: pd.DataFrame) -> pd.DataFrame:
    """N3: rows that belong to no bin of the grid, each kind several times: a facet value above and below its range,
    a group value NaN, and the category code's missing sentinel 255 (uint8). Their Y and X are inside."""
    base = df.iloc[:8].copy()
    kinds = []
    for col, value in (("fHadronicRate", 50.5), ("fHadronicRate", -0.5), ("mdEdxExp", np.nan), ("cat3", 255)):
        b = base.copy()
        b[col] = np.array([value] * len(b)).astype(df[col].dtype)
        kinds.append(b)
    return pd.concat([df] + kinds, ignore_index=True)


def edge_table() -> pd.DataFrame:
    """N15 (review C-V4-2): facet and group values ON the edges: the lower edge, an inner edge, the upper edge (the
    range maximum belongs to the last bin), just outside both ends, and NaN. Y and X inside their bins."""
    f = [0.0, 12.5, 25.0, 37.5, 50.0, 49.999996, -1e-6, 50.000004, np.nan, 3.0, 47.0, 25.0]
    g = [40.0, 52.0, 64.0, 76.0, 100.0, 88.0, 70.0, 70.0, 70.0, 39.99999, 100.00001, np.nan]
    n = len(f)
    rng = np.random.default_rng(15)
    return pd.DataFrame({"qMaxExpR0": rng.uniform(0.9, 1.1, n).astype(np.float32),
                         "fFt0Occ": (rng.uniform(0.1, 0.9, n) * 200000).astype(np.float32),
                         "fHadronicRate": np.array(f, np.float32), "mdEdxExp": np.array(g, np.float32),
                         "fCutVar": np.full(n, 0.5, np.float32)})


def signed_table(df: pd.DataFrame, grid: dict) -> pd.DataFrame:
    """W3 (decision F5, review C1): df plus wSigned, a weight column of either sign: w - 0.9 (negative in about 60 %
    of the rows), so that bins of positive, negative and positive-but-negative-variance sums all occur; and three
    bins set by hand, chosen by their bin number (the first three bins of X, cell 0, group 0):
    - bin 0: weights +0.5 and -0.5 in turn, a sum of exactly 0 (an odd last row gets 0, which is not a row of the
      curve);
    - bin 1: one row of weight -0.75, the others 0: one row with a negative sum (NaN, not the zero of one value);
    - bin 2: one row of weight +0.75, the others 0: one row with a positive sum (std 0 and sem 0, decision A1)."""
    df = df.copy()
    w = df["w"].to_numpy().astype(np.float64) - 0.9
    flat, _ = _flat_bins(df, grid)
    for b in (0, 1, 2):
        rows = np.flatnonzero(flat == b)
        assert rows.size >= 4, ("too few rows in bin", b, rows.size)
        if b == 0:
            w[rows] = np.where(np.arange(rows.size) % 2 == 0, 0.5, -0.5)
            if rows.size % 2:
                w[rows[-1]] = 0.0
        else:
            w[rows] = 0.0
            w[rows[0]] = -0.75 if b == 1 else 0.75
    df["wSigned"] = w.astype(np.float32)
    return df


# ----------------------------------------------------------------------------------- the native page (section 3.1)
# Curves (proposal v0.6, section 4.4): each is one weight series of the shared histogram, an alias computed in the
# browser, with its kind. The examples: dfdraw's selection_vector (0/1 weights) and weights_vector entries.
CURVES = {
    "cSide0": {"variables": ["side"], "func": "return side == 0 ? 1 : 0", "kind": "unweighted"},
    "cSide1": {"variables": ["side"], "func": "return side == 1 ? 1 : 0", "kind": "unweighted"},
    "cOne": {"variables": ["side"], "func": "return 1", "kind": "unweighted"},
    "cW": {"variables": ["w"], "func": "return w", "kind": "weighted"},
    "cWW2": {"variables": ["w", "w2"], "func": "return w * w2", "kind": "weighted"},
    "cSide1W": {"variables": ["side", "w"], "func": "return side == 1 ? w : 0", "kind": "weighted"},
    "cSide0W": {"variables": ["side", "w"], "func": "return side == 0 ? w : 0", "kind": "weighted"},
    "cW10": {"variables": ["w"], "func": "return 10 * w", "kind": "weighted"},
    # review C2: negative in about 1 % of the rows, so that some bins have a negative weight (median NaN) and the
    # others none (median finite), in every cell and group
    "cWNegSome": {"variables": ["w", "w2"], "func": "return w2 < 0.52 ? -w : w", "kind": "weighted"},
    # weights that are not finite (NaN, +inf, -inf): those rows are dropped, as dfdraw drops them
    "cWNotFinite": {"variables": ["side", "w", "w2"],
                    "func": "return side == 1 ? NaN : (w2 < 0.6 ? Infinity : (w2 > 1.9 ? -Infinity : w))",
                    "kind": "weighted"},
}


def curve_weights(df: pd.DataFrame, curve: str) -> np.ndarray:
    """The weight of each row for a curve of CURVES, computed in numpy as the alias computes it in the browser."""
    side = df["side"].to_numpy()
    w = df["w"].to_numpy().astype(np.float64)
    w2 = df["w2"].to_numpy().astype(np.float64)                  # compared in float64, as in the browser
    return {"cSide0": (side == 0).astype(float), "cSide1": (side == 1).astype(float), "cOne": np.ones(len(df)),
            "cW": w, "cWW2": w * df["w2"].to_numpy().astype(np.float64),
            "cSide1W": np.where(side == 1, w, 0.0), "cSide0W": np.where(side == 0, w, 0.0), "cW10": 10 * w,
            "cWNegSome": np.where(w2 < 0.52, -w, w),
            "cWNotFinite": np.where(side == 1, np.nan, np.where(w2 < 0.6, np.inf, np.where(w2 > 1.9, -np.inf, w)))
            }[curve]


def native_arrays(grid: dict, *, y_stat="quantile_0", min_entries=0, group_control=True, x_bins_parameter=False,
                  extra=None, name=ENTRY, hist=HIST, widgets=("fCutVar",), curves=None, weight=None,
                  statistics="dfdraw", quantile_method=None, curve_control=True, hist_extra=None) -> dict:
    """The arrays of the native page (proposal v0.6, section 4.1): one histogram, one figure entry with facet_by and
    group_by, the statistics of dfdraw. curves: names of CURVES, one weight series each (a weights or selection
    vector), listed once by the parameter "curves" (the fixed inventory, no control) and shown or hidden by the
    parameter "curvesShown" (proposal v0.8, section 4.5); weight: one weight column (kind "weighted"). The figure's
    filter is "count >= minEntries": dfdraw's minimum of rows, never the sum of weights (decision F2). `extra` updates
    the figure options and `hist_extra` the histogram (the refusal tests give wrong ones). x_bins_parameter: X's number
    of bins is the parameter nbinsX (B8)."""
    ax = axes(grid)
    h = {"name": hist, "variables": [a[0] for a in ax], "nbins": [a[1] for a in ax], "range": [list(a[2]) for a in ax],
         "quantiles": [0.5], "unbinned_projections": True, "statistics": statistics}
    aliases = []
    params = [{"name": "minEntries", "value": min_entries, "range": [0, 1000]}]
    if curves:
        h["weights"] = "curves"
        h["series_kind"] = {c: CURVES[c]["kind"] for c in curves}
        aliases = [{"name": c, "variables": list(CURVES[c]["variables"]), "func": CURVES[c]["func"]} for c in curves]
        params.append({"name": "curves", "value": list(curves), "options": list(curves)})
        params.append({"name": "curvesShown", "value": list(curves), "options": list(curves)})
    elif weight:
        h["weights"] = weight
        h["series_kind"] = {weight: "weighted"}
    if quantile_method is not None:
        h["quantile_method"] = quantile_method
    h.update(hist_extra or {})
    groups = list(range(n_groups(grid)))
    if group_control:
        params.append({"name": "groupsShown", "value": groups, "options": groups})
    if x_bins_parameter:
        params.append({"name": "nbinsX", "value": bp.NBINS_X, "options": [5, 10, 20]})
        h["nbins"][1] = "nbinsX"
    options = {"source": f"{hist}_0", "visualization_type": "line",
               "facet_by": [a[0] for a in grid["facets"]] if len(grid["facets"]) > 1 else grid["facets"][0][0],
               "group_by": [a[0] for a in grid["groups"]] if len(grid["groups"]) > 1 else grid["groups"][0][0],
               "filter": "count >= minEntries", "name": name,
               "facetGrid": {"xTitle": X_AXIS[0], "yTitle": f"{y_stat} {Y_AXIS[0]}", "legend": "top"}}
    if group_control:
        options["group_shown"] = "groupsShown"
    options.update(extra or {})
    figures = [[["bin_center_1"], [y_stat], options]]
    widget_params = [["range", [w]] for w in widgets]
    if group_control:
        widget_params.append(["multiSelect", ["groupsShown"], {"name": "groups"}])
    if curves and curve_control:
        options["curve_shown"] = "curvesShown"
        widget_params.append(["multiSelect", ["curvesShown"], {"name": "curves"}])
    if x_bins_parameter:
        widget_params.append(["select", ["nbinsX"], {"name": "nbinsX"}])
    return {"figures": figures, "widgets": widget_params, "histograms": [h], "parameters": params,
            "aliases": aliases, "layout": [[name]], "widgetLayout": [list(range(len(widget_params)))]}


def old_arrays(grid: dict, *, y_stat="quantile_0", widgets=("fCutVar",)) -> dict:
    """Today's way (what the compiler writes now), with the same given ranges as the native page: one histogram of
    (X, Y) per cell, its profile along Y, and the cell's group weight columns w_<cell>_<group> as its weight series,
    drawn as lines. Needs add_weights(df, grid). Cells in rows of the last facet variable's bins."""
    nc, ng = n_cells(grid), n_groups(grid)
    hists, params, figures = [], [], []
    for c in range(nc):
        hists.append({"name": f"h{c}", "variables": [X_AXIS[0], Y_AXIS[0]], "nbins": [X_AXIS[1], Y_AXIS[1]],
                      "range": [list(X_AXIS[2]), list(Y_AXIS[2])], "quantiles": [0.5], "unbinned_projections": True,
                      "quantile_method": "subbin", "weights": f"wsel{c}"})
        series = [f"w_{c}_{g}" for g in range(ng)]
        params.append({"name": f"wsel{c}", "value": series, "options": series})
        figures.append([["bin_center_0"], [y_stat], {"source": f"h{c}_1", "visualization_type": "line",
                                                     "name": f"old[{c}]"}])
    ncols = grid["facets"][-1][1]
    layout = [list(range(r * ncols, (r + 1) * ncols)) for r in range(nc // ncols)]
    return {"figures": figures, "widgets": [["range", [w]] for w in widgets], "histograms": hists,
            "parameters": params, "layout": layout, "widgetLayout": [list(range(len(widgets)))]}


def cell_group_codes(df: pd.DataFrame, grid: dict):
    """Each row's cell and group number by the page's bin rule (-1 outside), from the oracle's bin function."""
    def code(variables):
        cols = [df[v].to_numpy() for v, _, _ in variables]
        nb = [n for _, n, _ in variables]
        idx = io._bins(cols, nb, [tuple(r) for _, _, r in variables])
        out = np.zeros(len(df), np.int64)
        bad = np.zeros(len(df), bool)
        for i, (b, n) in enumerate(zip(idx, nb)):
            out = out * n + b if i else b.astype(np.int64)
            bad |= b < 0
        return np.where(bad, -1, out)
    return code(grid["facets"]), code(grid["groups"])


def add_weights(df: pd.DataFrame, grid: dict) -> pd.DataFrame:
    """The old way's C x G columns of 0/1 weights (uint8), from the same bin rule as the native histogram."""
    cell, group = cell_group_codes(df, grid)
    cols = {f"w_{c}_{g}": ((cell == c) & (group == g)).astype(np.uint8)
            for c in range(n_cells(grid)) for g in range(n_groups(grid))}
    return pd.concat([df, pd.DataFrame(cols)], axis=1)


COMPRESSIONS = ("none", "lossless")            # the two ways of sending the data (review C-S1-08)


def from_array(df: pd.DataFrame, arrays: dict, compression="none", array_compression=None):
    """RootInteractive's own page builder, bokehDrawSA.fromArray, with these arrays (review C-V4-5: the real call).
    compression: "none" (RootInteractive's default, as the stage 0 benchmark) or "lossless" (CDSCompress).
    array_compression: an `arrayCompression` given as is (the interaction benchmark's lossy rule, PHASE_5_3 step 3),
    only with compression "none"."""
    import RootInteractive.InteractiveDrawing.bokeh.bokehDrawSA as sa
    from RootInteractive.InteractiveDrawing.bokeh.headless.engine.scenario import LOSSLESS
    if compression not in COMPRESSIONS:
        raise ValueError(f"compression {compression!r}: one of {COMPRESSIONS}")
    kw = {}
    if compression == "lossless":
        kw["arrayCompression"] = [(p, list(a)) for p, a in LOSSLESS]
    if array_compression is not None:
        if compression != "none":
            raise ValueError(f"array_compression is given as is: compression must be 'none', not {compression!r}")
        kw["arrayCompression"] = array_compression
    if arrays.get("aliases"):
        kw["aliasArray"] = arrays["aliases"]
    before = sa.show
    sa.show = lambda *a, **k: None
    try:
        return sa.bokehDrawSA.fromArray(df, None, arrays["figures"], arrays["widgets"],
                                        histogramArray=arrays["histograms"], parameterArray=arrays["parameters"],
                                        layout=arrays["layout"], widgetLayout=arrays["widgetLayout"], **kw)
    finally:
        sa.show = before


def build_error(df, arrays, compression="none"):
    """None if the page builds, else (exception type, message, file:function where it was raised)."""
    try:
        from_array(df, arrays, compression)
        return None
    except Exception as exc:                                    # noqa: BLE001 - the signature names the exception
        last = traceback.extract_tb(exc.__traceback__)[-1]
        return type(exc).__name__, str(exc), f"{Path(last.filename).name}:{last.name}"


def write_json(obj, path: Path) -> Path:
    from bokeh.document import Document
    doc = Document()
    doc.add_root(obj.pAll)
    path.write_text(json.dumps(doc.to_json(deferred=False)), encoding="utf-8")
    return path


def write_html(obj, path: Path, title="facet grid") -> Path:
    from bokeh.io import save
    from bokeh.resources import INLINE
    save(obj.pAll, filename=str(path), resources=INLINE, title=title)
    return path


def figures_of(obj) -> list:
    from bokeh.models import Plot
    return list(obj.pAll.select({"type": Plot}))


def missing_native(obj, grid: dict, name=ENTRY):
    """The exact signature of the missing feature (today, before stage 2): the page builds, the keys facet_by and
    group_by are silently ignored, so the entry gives ONE figure and no figure named E[r,c]. Returns the message of
    the expected failure, or None when the grid exists."""
    figs = figures_of(obj)
    cells = [f for f in figs if (f.name or "").startswith(name + "[")]
    if len(figs) == 1 and not cells and n_cells(grid) > 1:
        return (f"the figure options facet_by / group_by are not implemented (PHASE_5_3 stage 2): the entry {name!r} "
                f"gives one figure, not {n_cells(grid)} cells")
    return None


# ------------------------------------------------------------------------------------------------------ the oracles
def oracle(df: pd.DataFrame, grid: dict, mask=None, x_bins: int = None) -> dict:
    """The group 7 oracle (invariance_oracle.profile): the page's unbinned profile along Y of the native histogram,
    one value per bin of X, the facet and the group axes, X fastest, on the rows' float32 values cast to float64."""
    ax = axes(grid, x_bins)
    cols = [df[a[0]].to_numpy().astype(np.float64) for a in ax]
    m = np.ones(len(df), bool) if mask is None else np.asarray(mask, bool)
    return io.profile(cols, [a[1] for a in ax], m, 0, [0.5], ranges=[tuple(a[2]) for a in ax])


def numpy_moments(df: pd.DataFrame, grid: dict, mask=None) -> dict:
    """An independent check of entries, mean and std (ddof=0) with numpy alone: bins of numpy.linspace edges, a value
    in the bin whose edges enclose it, the maximum in the last bin (decision L-46), plain sums."""
    ax = axes(grid)
    m = np.ones(len(df), bool) if mask is None else np.asarray(mask, bool)
    flat = np.zeros(len(df), np.int64)
    stride = 1
    inside = m.copy()
    for a in ax[1:]:
        v = df[a[0]].to_numpy().astype(np.float64)
        edges = np.linspace(a[2][0], a[2][1], a[1] + 1)
        b = np.searchsorted(edges, v, side="right") - 1
        b = np.where(v == edges[-1], a[1] - 1, b)
        ok = np.isfinite(v) & (b >= 0) & (b < a[1])
        inside &= ok
        flat += np.where(ok, b, 0) * stride
        stride *= a[1]
    y = df[ax[0][0]].to_numpy().astype(np.float64)
    inside &= np.isfinite(y) & (y >= ax[0][2][0]) & (y <= ax[0][2][1])
    n = np.bincount(flat[inside], minlength=stride).astype(float)
    s = np.bincount(flat[inside], weights=y[inside], minlength=stride)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = np.where(n > 0, s / np.where(n > 0, n, 1), np.nan)
        dev = (y[inside] - mean[flat[inside]]) ** 2
        std = np.where(n > 0, np.sqrt(np.bincount(flat[inside], weights=dev, minlength=stride) / np.where(n > 0, n, 1)),
                       np.nan)
    return {"entries": n, "mean": mean, "std": std}


def curve_lines(refs: dict, grid: dict, stat="quantile_0", min_entries=0) -> dict:
    """The lines of several curves: {(r, c, k, v): (x, y)}, v the curve's position in `refs` (an ordered dict of
    curve name to its oracle). One curve: the keys of oracle_lines, (r, c, k)."""
    if len(refs) == 1:
        return oracle_lines(next(iter(refs.values())), grid, stat, min_entries)
    out = {}
    for v, ref in enumerate(refs.values()):
        for (r, c, k), xy in oracle_lines(ref, grid, stat, min_entries).items():
            out[(r, c, k, v)] = xy
    return out


def oracle_lines(ref: dict, grid: dict, stat="quantile_0", min_entries=0, x_bins: int = None) -> dict:
    """What each line must draw: {(r, c, k): (x centres, y values)} from the oracle, rows with count >= min_entries
    (rows, decision F2), in X order. Facet bins: (r, c) = (first, second) variable; one facet variable: (0, its bin)."""
    nx = X_AXIS[1] if x_bins is None else int(x_bins)
    edges = np.linspace(X_AXIS[2][0], X_AXIS[2][1], nx + 1)
    centres = 0.5 * (edges[:-1] + edges[1:])
    fb = [a[1] for a in grid["facets"]]
    gb = [a[1] for a in grid["groups"]]
    out = {}
    block = 0
    # the projection's order: X fastest, then the facet axes (first fastest), then the group axes (first fastest)
    for gidx in np.ndindex(*reversed(gb)):
        g = tuple(reversed(gidx))
        for fidx in np.ndindex(*reversed(fb)):
            f = tuple(reversed(fidx))
            rows = slice(block * nx, (block + 1) * nx)
            block += 1
            r, c = (f[0], f[1]) if len(f) == 2 else (0, f[0])
            k = 0
            for gi, n in zip(g, gb):
                k = k * n + gi
            rows_of = ref["count"] if "count" in ref else ref["entries"]   # dfdraw's minimum is on rows (F2)
            keep = np.asarray(rows_of[rows]) >= min_entries
            out[(r, c, k)] = (centres[keep], np.asarray(ref[stat][rows], float)[keep])
    return out


def _flat_bins(df: pd.DataFrame, grid: dict, x_bins: int = None):
    """Each row's bin over X, the facet and the group axes (X fastest), -1 outside, by numpy.linspace edges with the
    maximum in the last bin (decision L-46); rows with Y outside its range or not finite are outside too."""
    ax = axes(grid, x_bins)
    flat = np.zeros(len(df), np.int64)
    inside = np.ones(len(df), bool)
    stride = 1
    for a in ax[1:]:
        v = df[a[0]].to_numpy().astype(np.float64)
        edges = np.linspace(a[2][0], a[2][1], a[1] + 1)
        b = np.searchsorted(edges, v, side="right") - 1
        b = np.where(v == edges[-1], a[1] - 1, b)
        ok = np.isfinite(v) & (b >= 0) & (b < a[1])
        inside &= ok
        flat += np.where(ok, b, 0) * stride
        stride *= a[1]
    y = df[ax[0][0]].to_numpy().astype(np.float64)
    inside &= np.isfinite(y) & (y >= ax[0][2][0]) & (y <= ax[0][2][1])
    return np.where(inside, flat, -1), stride


def dfdraw_weighted_median(x, w, method="inverted_cdf"):
    """dfdraw's weighted median of one curve (plots/_hist_quantiles.py, decision AD-2/13.107): rows of weight 0 are
    dropped, equal x ordered by weight; "inverted_cdf": the first x whose cumulative weight share is >= 0.5;
    "linear": h = 0.5 (W - w1) + w1, linear in (cumulative weight, x). Written again here; dfdraw is not imported."""
    keep = w > 0
    x, w = x[keep], w[keep]
    if x.size == 0:
        return np.nan
    order = np.lexsort((w, x))
    x, w = x[order], w[order]
    if method == "inverted_cdf":
        cdf = np.cumsum(w, dtype=np.float64)
        cdf /= cdf[-1]
        k = int(np.searchsorted(cdf, 0.5, side="left"))
        return float(x[min(k, x.size - 1)])
    if x.size == 1:
        return float(x[0])
    cum = np.cumsum(w)
    return float(np.interp(0.5 * (cum[-1] - w[0]) + w[0], cum, x))


def dfdraw_profile(df: pd.DataFrame, grid: dict, mask=None, weights=None, kind="unweighted", median=None,
                   x_bins: int = None, one_row: float = np.nan) -> dict:
    """The oracle of a curve with dfdraw's statistics (plots/profile.py; proposal v0.8, section 3.3), one value per
    bin of X, the facet and the group axes, X fastest. weights: the curve's weight per row (None: every row 1).
    - Rows of the curve: finite y in its range, finite weight, weight not 0 (decision F2: a row of weight 0 is not in
      the curve; rows of non-finite weight are dropped, as dfdraw drops them). count = their number, used by
      min_entries (dfdraw's n also counts rows of physical weight exactly 0; decision F2 accepts the difference).
    - kind "unweighted" (weights 0 or 1): std with n - 1, sem = std / sqrt(n), median numpy "linear".
    - kind "weighted": W = sum w; mean = sum w y / W, std = sqrt(sum w (y - mean)^2 / W), sem = std / sqrt(n_eff),
      n_eff = W^2 / sum w^2, as dfdraw, signed weights accepted (decision F5). The order of the rules (review C7):
      1. W <= 0: mean, std, sem NaN, as dfdraw, even for one row (a negative single weight gives NaN, not 0);
      2. one row (W > 0): std and sem are `one_row`: NaN as in dfdraw (the Architect, 2027-01-01), 0 with one_row_std "zero";
      3. two or more rows: the formulas, even when n_eff rounds to 1 (review F7); a negative sum w (y - mean)^2
         (possible with signed weights) gives std and sem NaN, not clipped to 0.
      Median by dfdraw's weighted rule (`median`, default "inverted_cdf"); NaN in a bin with a negative weight
      (decision F5: a weighted median needs weights >= 0).
    - kind "unweighted", one row: the same.
    Columns: entries (n, or W), count, mean, std, sem, sum_w2, quantile_0."""
    flat, nbin = _flat_bins(df, grid, x_bins)
    y = df[Y_AXIS[0]].to_numpy().astype(np.float64)
    w = np.ones(len(df)) if weights is None else np.asarray(weights, np.float64)
    take = flat >= 0
    if mask is not None:
        take &= np.asarray(mask, bool)
    take &= np.isfinite(w) & (w != 0)
    out = {k: np.full(nbin, np.nan) for k in ("mean", "std", "sem", "quantile_0")}
    out["entries"] = np.zeros(nbin)
    out["count"] = np.zeros(nbin)
    out["sum_w2"] = np.zeros(nbin)
    rows = np.flatnonzero(take)
    order = np.argsort(flat[rows], kind="stable")
    rows = rows[order]
    bounds = np.searchsorted(flat[rows], np.arange(nbin + 1))
    for b in range(nbin):
        r = rows[bounds[b]:bounds[b + 1]]
        if r.size == 0:
            continue
        yb, wb = y[r], w[r]
        n = r.size
        out["count"][b] = n
        out["sum_w2"][b] = float(np.sum(wb * wb))
        if kind == "unweighted":
            out["entries"][b] = n
            out["mean"][b] = float(np.mean(yb))
            sd = float(np.std(yb, ddof=1)) if n > 1 else one_row
            out["std"][b] = sd
            out["sem"][b] = sd / np.sqrt(n) if n > 1 else one_row
            out["quantile_0"][b] = float(np.quantile(yb, 0.5, method="linear"))
            continue
        sw = float(np.sum(wb))
        out["entries"][b] = sw
        if sw > 0:
            m = float(np.sum(wb * yb) / sw)
            out["mean"][b] = m
            if n > 1:
                var = float(np.sum(wb * (yb - m) ** 2) / sw)
                sd = np.sqrt(var) if var >= 0 else np.nan             # review C7: not clipped
                out["std"][b] = sd
                out["sem"][b] = sd / np.sqrt(sw * sw / out["sum_w2"][b])
            else:
                out["std"][b] = out["sem"][b] = one_row
        if not (wb < 0).any():
            out["quantile_0"][b] = dfdraw_weighted_median(yb, wb, median or "inverted_cdf")
    return out


def exact_medians(df: pd.DataFrame, grid: dict, mask=None) -> dict:
    """numpy's exact median of Y (rows inside the Y range) per (cell, group) and X bin, as dfdraw computes a median:
    {(cell, group): array by X bin}. A reference for reports only: the page's rule is the oracle's (subbin)."""
    cell, group = cell_group_codes(df, grid)
    nx = X_AXIS[1]
    x = df[X_AXIS[0]].to_numpy().astype(np.float64)
    y = df[Y_AXIS[0]].to_numpy().astype(np.float64)
    xb = io._bins([x], [nx], [tuple(X_AXIS[2])])[0]
    ok = (cell >= 0) & (group >= 0) & (xb >= 0) & (y >= Y_AXIS[2][0]) & (y <= Y_AXIS[2][1])
    if mask is not None:
        ok &= np.asarray(mask, bool)
    out = {}
    for c in range(n_cells(grid)):
        for g in range(n_groups(grid)):
            m = ok & (cell == c) & (group == g)
            out[(c, g)] = np.array([np.median(y[m & (xb == i)]) if (m & (xb == i)).any() else np.nan
                                    for i in range(nx)])
    return out


def assert_close(got, ref, what, rtol=1e-9):
    """Equal within rtol plus an atol scaled to the data (1e-12 of the largest value); NaN only where NaN."""
    got = np.asarray(got, float)
    ref = np.asarray(ref, float)
    assert got.shape == ref.shape, (what, got.shape, ref.shape)
    scale = np.nanmax(np.abs(ref)) if np.isfinite(ref).any() else 1.0
    np.testing.assert_allclose(got, ref, rtol=rtol, atol=1e-12 * scale, equal_nan=True, err_msg=what)


# ------------------------------------------------------------------------------------------ JavaScript readers
COUNT_JS = r"""() => { const r = {};
  for (const m of window.__riH.models()) r[m.type] = (r[m.type] || 0) + 1; return r; }"""

# the projection (HistoNdProfile) named `name`: the asked columns; a missing column is reported, not thrown
PROJECTION_JS = r"""([name, columns]) => {
  const ms = window.__riH.models().filter(m => m.type === 'HistoNdProfile' && m.name === name);
  if (ms.length !== 1) throw Error('expected one HistoNdProfile named ' + name + ', found ' + ms.length);
  const r = {};
  for (const k of columns) { const v = ms[0].get_column(k); r[k] = v == null ? null : Array.from(v); }
  return window.__riH.encode(r); }"""

# the lines of the entry `name`, by the naming contract: {"r,c:k" or "r,c:k:v": {x, y, visible, color, dash}}, read from
# each line's own source (Node: no drawing; the source's rows are what the line draws)
LINES_JS = r"""([name]) => {
  const out = {}, names = [];
  for (const m of window.__riH.models()) {
    if (m.type !== 'GlyphRenderer' || !m.name || !m.name.startsWith(name + '[')) continue;
    const g = m.glyph, s = m.data_source;
    if (s.update && s._needs_update) s.update();
    const col = spec => spec.field != null ? Array.from(s.get_column(spec.field) || []) : null;
    const key = m.name.slice(name.length + 1).replace(']', '');
    names.push(key);                              // every name, so that a duplicate is seen (review F8)
    out[key] = {x: col(g.x), y: col(g.y), visible: m.visible,
      color: g.line_color && g.line_color.value != null ? g.line_color.value : null,
      dash: g.line_dash && g.line_dash.value != null ? String(g.line_dash.value) : null};
  }
  return window.__riH.encode({names: names, lines: out}); }"""

# the histograms' work: how often the bins, the sorted rows and the profile are computed (probes on the instances)
PROBE_JS = r"""() => {
  const c = {compute_bins: 0, compute_sorted_indices: 0, profile: 0};
  for (const m of window.__riH.models()) {
    if (m.type === 'HistoNdCDS') {
      for (const f of ['compute_bins', 'compute_sorted_indices']) {
        const orig = m[f].bind(m);
        m[f] = (...a) => { c[f]++; return orig(...a); };
      }
    }
    if (m.type === 'HistoNdProfile') {
      const orig = m.update.bind(m);
      m.update = (...a) => { c.profile++; return orig(...a); };
    }
  }
  window.__riProbe = c; return true; }"""
PROBE_READ_JS = "() => Object.assign({}, window.__riProbe)"


def node_eval(session, code, arg=None):
    """Evaluate in the Node page: the decoded result; the page must have no error."""
    from RootInteractive.InteractiveDrawing.bokeh.headless.engine.node_session import decode
    r = session.request("eval", code=code, arg=arg) if arg is not None else session.request("eval", code=code)
    assert r.get("ok") and not r.get("page_errors") and not r.get("console_errors"), r
    v = decode(r["result"])
    return json.loads(v, parse_constant=float) if isinstance(v, str) and v[:1] in "{[" else v


def node_open(session, path):
    r = session.request("new_doc", path=str(path))
    assert r.get("ok") and not r.get("page_errors") and not r.get("console_errors"), r


def decode_numbers(values) -> np.ndarray:
    """Numbers from the encoder of the harness ('NaN', 'Infinity', '-0' come as text)."""
    return np.array([float(v) if isinstance(v, str) else (np.nan if v is None else v) for v in values], float)
