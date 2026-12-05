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


# ----------------------------------------------------------------------------------- the native page (section 3.1)
def native_arrays(grid: dict, *, y_stat="quantile_0", min_entries=0, group_control=True, x_bins_parameter=False,
                  extra=None, name=ENTRY, hist=HIST, widgets=("fCutVar",)) -> dict:
    """The arrays of the native page: one histogram, one figure entry with facet_by and group_by. `extra` updates the
    figure options (the refusal tests of N14 give wrong ones). x_bins_parameter: X's number of bins is the parameter
    nbinsX (B8)."""
    ax = axes(grid)
    h = {"name": hist, "variables": [a[0] for a in ax], "nbins": [a[1] for a in ax], "range": [list(a[2]) for a in ax],
         "quantiles": [0.5], "unbinned_projections": True, "quantile_method": "subbin"}
    params = [{"name": "minEntries", "value": min_entries, "range": [0, 1000]}]
    groups = list(range(n_groups(grid)))
    if group_control:
        params.append({"name": "groupsShown", "value": groups, "options": groups})
    if x_bins_parameter:
        params.append({"name": "nbinsX", "value": bp.NBINS_X, "options": [5, 10, 20]})
        h["nbins"][1] = "nbinsX"
    options = {"source": f"{hist}_0", "visualization_type": "line",
               "facet_by": [a[0] for a in grid["facets"]] if len(grid["facets"]) > 1 else grid["facets"][0][0],
               "group_by": [a[0] for a in grid["groups"]] if len(grid["groups"]) > 1 else grid["groups"][0][0],
               "filter": "entries >= minEntries", "name": name,
               "facetGrid": {"xTitle": X_AXIS[0], "yTitle": f"{y_stat} {Y_AXIS[0]}", "legend": "top"}}
    if group_control:
        options["group_shown"] = "groupsShown"
    options.update(extra or {})
    figures = [[["bin_center_1"], [y_stat], options]]
    widget_params = [["range", [w]] for w in widgets]
    if group_control:
        widget_params.append(["multiSelect", ["groupsShown"], {"name": "groups"}])
    if x_bins_parameter:
        widget_params.append(["select", ["nbinsX"], {"name": "nbinsX"}])
    return {"figures": figures, "widgets": widget_params, "histograms": [h], "parameters": params,
            "layout": [[name]], "widgetLayout": [list(range(len(widget_params)))]}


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


def from_array(df: pd.DataFrame, arrays: dict, compression="lossless"):
    """RootInteractive's own page builder, bokehDrawSA.fromArray, with these arrays (review C-V4-5: the real call)."""
    import RootInteractive.InteractiveDrawing.bokeh.bokehDrawSA as sa
    from RootInteractive.InteractiveDrawing.bokeh.headless.engine.scenario import LOSSLESS
    kw = {}
    if compression == "lossless":
        kw["arrayCompression"] = [(p, list(a)) for p, a in LOSSLESS]
    before = sa.show
    sa.show = lambda *a, **k: None
    try:
        return sa.bokehDrawSA.fromArray(df, None, arrays["figures"], arrays["widgets"],
                                        histogramArray=arrays["histograms"], parameterArray=arrays["parameters"],
                                        layout=arrays["layout"], widgetLayout=arrays["widgetLayout"], **kw)
    finally:
        sa.show = before


def build_error(df, arrays):
    """None if the page builds, else (exception type, message, file:function where it was raised)."""
    try:
        from_array(df, arrays)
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


def oracle_lines(ref: dict, grid: dict, stat="quantile_0", min_entries=0, x_bins: int = None) -> dict:
    """What each line must draw: {(r, c, k): (x centres, y values)} from the oracle, rows with entries >= min_entries,
    in X order. Facet bins: (r, c) = (first, second) variable; one facet variable: (0, its bin)."""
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
            keep = ref["entries"][rows] >= min_entries
            out[(r, c, k)] = (centres[keep], np.asarray(ref[stat][rows], float)[keep])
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

# the lines of the entry `name`, by the naming contract: {"r,c:k": {x: [...], y: [...], visible, color}}, read from
# each line's own source (Node: no drawing; the source's rows are what the line draws)
LINES_JS = r"""([name]) => {
  const out = {};
  for (const m of window.__riH.models()) {
    if (m.type !== 'GlyphRenderer' || !m.name || !m.name.startsWith(name + '[')) continue;
    const g = m.glyph, s = m.data_source;
    if (s.update && s._needs_update) s.update();
    const col = spec => spec.field != null ? Array.from(s.get_column(spec.field) || []) : null;
    out[m.name.slice(name.length + 1).replace(']', '')] = {x: col(g.x), y: col(g.y), visible: m.visible,
      color: g.line_color && g.line_color.value != null ? g.line_color.value : null};
  }
  return window.__riH.encode(out); }"""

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
