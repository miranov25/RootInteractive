"""PHASE_5_6, the memory work: the memory of the histograms, and the ways to find a median.

In plain words.
- Before, each Y of a drawing had a histogram that kept 4 numbers per row for itself: the bin, the order of the rows, a sorted
  copy of Y and of the weight, also when only a mean was drawn. Now all histograms of a table with the same X, facets and
  groups share one array: the cell of each row, 2 bytes per row. A median uses a temporary buffer, or counts.
- The tests, by number:
  - m1: the numbers: mean, deviation, error and three quantiles equal numpy's, for ordinary and whole numbers, with
    selections and weights, after cuts; "automatic" and "exact" give the same numbers, bit by bit;
  - m2: "counted": less than one step from the exact number; exact for whole numbers; exact where counting needs more memory;
    the menu on the page changes between them and back;
  - m3: sharing: one array for all Y, two drawings and all selections; a cut does not calculate it again; other X bins make
    a new one and free the old one; a changed table is read again; more than 65534 cells;
  - m4: the columns that are calculated only when they are read (cumulative, cdf, sums over ranges) equal the classic ones;
  - m5: wrong options are refused by name;
  - m6: Chromium: the memory per row, for 1 and 8 Y; 20 cuts and back; a closed tab calculates nothing;
  - m7: Chromium: the first cell says when a median is counted;
  - m8: the memory logger for any page (dashboards/page_memory.py);
  - m9: a selection is sent with 1 byte per row, a selection with a weight of 32 bits with 4.
- Before the code, each test marked in KNOWN_WRONG fails with KnownDefect.
Author: Claude10.RI, 2026-12-27; proposal of the limit (12 bytes per row): Claude3.RI.
"""
from __future__ import annotations

from fractions import Fraction

import numpy as np
import pandas as pd
import pytest

from .dashboards import facet_grid_native as F
from .dashboards import page_memory as P
from .test_headless_facet_grid_native import _set_range
from .test_headless_facet_grid_native_drawing import KnownDefect, _node, _python

GRID = pytest.mark.feature("DISPLAY.nd_grid_drawing")
_OPTION = "the option quantile_algorithm does not exist yet"
_ARRAYS = "each histogram keeps its own arrays"
KNOWN_WRONG = {"test_m2_counted_with_very_large_whole_weights": "sums above 2^53 round"}                          # the code commit empties it
LEVELS = [.1, .5, .75]
COLUMNS = ["count", "entries", "sum_w2", "mean", "std", "sem"]
LIMIT = 12.0                              # bytes per row that the histograms may keep


def _known(f):
    if f.__name__ in KNOWN_WRONG:
        return pytest.mark.xfail(strict=True, raises=KnownDefect, reason=KNOWN_WRONG[f.__name__])(f)
    return f


def _needs_the_option():
    from RootInteractive.InteractiveDrawing.bokeh.HistoNdProfile import HistoNdProfile
    if "quantile_algorithm" not in HistoNdProfile.properties():
        raise KnownDefect(_OPTION)


# ============================================================================================ the table, page, reference
def _table(rows=6000):
    """The table of the standard pages; y1 misses values, y2 and y3 hold whole numbers."""
    df = P.table(rows)
    rng = np.random.default_rng(8)
    df.loc[rng.random(rows) < .2, "y1"] = np.nan
    df["y2"] = rng.integers(0, 160, rows).astype(np.uint8)
    df["y3"] = rng.integers(-300, 300, rows).astype(np.int16)
    df["u"] = rng.integers(0, 4, rows).astype(np.float32)          # weights with many equal values, and 0
    return df


RANGES = {"y0": [0, 2.5], "y1": [0, 2.5], "y2": [10, 140], "y3": [-250.5, 249.5]}


def _page(ys=("y0", "y1", "y2", "y3"), histogram=None, entry=None, **kw):
    out = P.arrays(ys=len(ys), median=True, histogram={"quantiles": LEVELS, **(histogram or {})}, entry=entry, **kw)
    for h in out["histograms"]:
        i = int(h["variables"][0][1:])
        h["variables"][0] = ys[i]
        h["range"][0] = RANGES[ys[i]]
    return out


def _open(session, df, arrays, tmp_path):
    F.node_open(session, F.write_json(F.from_array(df, arrays), tmp_path / "page.json"))


def _read(session, name, columns):
    return {k: F.decode_numbers(v) for k, v in F.node_eval(session, F.PROJECTION_JS, [name, list(columns)]).items()}


def _names(session):
    return F.node_eval(session, "() => window.__riH.models().filter(m => m.type === 'HistoNdProfile').map(m => m.name)")


def _cut(session, low, high):
    _set_range(session, "z", (low, high), [[n, "entries", ["HistoNdProfile"]] for n in _names(session)])


def _codes(df, nx=10):
    x = np.floor(df["x"].to_numpy(float) / 10 * nx).astype(int)
    return x + nx * df["f"].to_numpy(int) + 2 * nx * df["g"].to_numpy(int)


def _weighted_quantile(y, w, q):
    """dfdraw's rule: the first value, ordered by value and weight, whose share of the weight is at least q."""
    order = np.lexsort((w, y))
    share = np.cumsum(w[order], dtype=np.float64)
    share /= share[-1]
    return y[order][min(int(np.searchsorted(share, q, side="left")), len(y) - 1)]


def _want(df, y, mask=None, weight=None, select=None):
    """numpy's numbers for each cell."""
    values, code = df[y].to_numpy(float), _codes(df)
    keep = (values >= RANGES[y][0]) & (values <= RANGES[y][1])
    for m in (mask, select):
        keep = keep if m is None else keep & m
    w = None if weight is None else np.asarray(weight, float)
    if w is not None:
        keep = keep & (w != 0)
    out = {k: np.full(60, np.nan) for k in COLUMNS + [f"quantile_{i}" for i in range(len(LEVELS))]}
    for c in range(60):
        rows = keep & (code == c)
        v, n = values[rows], int(rows.sum())
        u = np.ones(n) if w is None else w[rows]
        out["count"][c], out["entries"][c], out["sum_w2"][c] = n, u.sum(), (u * u).sum()
        if n == 0:
            continue
        mean = (u * v).sum() / u.sum()
        out["mean"][c] = mean
        out["std"][c] = 0 if n == 1 else v.std(ddof=1) if w is None else np.sqrt((u * (v - mean) ** 2).sum() / u.sum())
        out["sem"][c] = 0 if n == 1 else out["std"][c] / np.sqrt(u.sum() ** 2 / (u * u).sum())
        for i, q in enumerate(LEVELS):
            out[f"quantile_{i}"][c] = np.quantile(v, q) if w is None else _weighted_quantile(v, u, q)
    return out


def _check(got, want, what, columns=None, part=slice(None)):
    for k in columns or want:
        a, b = got[k][part], want[k]
        assert a.shape == b.shape, (what, k, a.shape, b.shape)
        np.testing.assert_allclose(a, b, rtol=1e-11, atol=1e-12, equal_nan=True, err_msg=f"{what}: {k}")


ALL = COLUMNS + [f"quantile_{i}" for i in range(len(LEVELS))]


# ============================================================================================ m1: the numbers
@_node()
@GRID
def test_m1_the_numbers_are_those_of_numpy(node_session, tmp_path):
    """Four Y: ordinary numbers, with missing values, whole numbers of 8 and 16 bits; at the start and after two cuts."""
    df = _table()
    _open(node_session, df, _page(), tmp_path)
    z = df["z"].to_numpy(float)
    for low, high in ((None, None), (.2, .7), (.55, .56)):
        mask = None
        if low is not None:
            _cut(node_session, low, high)
            mask = (z >= low) & (z <= high)
        for i in range(4):
            _check(_read(node_session, f"h0_y{i}_0", ALL), _want(df, f"y{i}", mask), f"y{i}, cut {low} to {high}")


@_node()
@GRID
def test_m1_selections_and_weights(node_session, tmp_path):
    """Selections and weights as series of one histogram: a selection has the statistics without a weight. The weight u has
    many equal values and zeros."""
    df = _table()
    entry = {"selection_vector": [None, "q > 0.5"], "weights_vector": [None, "w", "u"], "vector_compose": "outer",
             "vector_style": "marker+linestyle"}
    _open(node_session, df, _page(ys=("y0",), entry=entry), tmp_path)
    (name,) = [n for n in _names(node_session) if n != "h0_y0_0"]
    q, z = df["q"].to_numpy(float), df["z"].to_numpy(float)
    for mask in (None, (z >= .1) & (z <= .8)):
        if mask is not None:
            _cut(node_session, .1, .8)
        got, i = _read(node_session, name, ALL), 0
        for select in (None, q > .5):
            for weight in (None, "w", "u"):
                want = _want(df, "y0", mask, None if weight is None else df[weight].to_numpy(float), select)
                _check(got, want, f"selection {i // 3}, weight {weight}", part=slice(60 * i, 60 * (i + 1)))
                i += 1


@_node()
@GRID
@_known
@pytest.mark.parametrize("weights", [None, "w", "u"])
def test_m1_automatic_and_exact_are_the_same_numbers(node_session, tmp_path, weights):
    """The two ways give the same numbers, not only nearly; the page says that they are exact (quantile_step 0)."""
    _needs_the_option()
    df, seen = _table(), {}
    for algorithm in ("automatic", "exact"):
        _open(node_session, df, _page(histogram={"quantile_algorithm": algorithm, "weights": weights}), tmp_path)
        _cut(node_session, .1, .9)
        seen[algorithm] = {(i, k): v for i in range(4) for k, v in _read(node_session, f"h0_y{i}_0", ALL).items()}
        assert _steps(node_session) == [0, 0, 0, 0], algorithm
    for key, a in seen["automatic"].items():
        assert np.array_equal(a, seen["exact"][key], equal_nan=True), key


def _steps(session):
    return F.node_eval(session, "() => window.__riH.models().filter(m => m.type === 'HistoNdProfile')"
                                ".sort((a, b) => a.name < b.name ? -1 : 1).map(m => m.quantile_step)")


# ============================================================================================ m2: counted
@_node()
@GRID
@_known
@pytest.mark.parametrize("weights", [None, "w"])
def test_m2_counted_is_less_than_a_step_away(node_session, tmp_path, weights):
    """50 steps of the range of Y: every quantile is less than one step away from the exact one, and not equal to it; the
    profile gives the width of the step. Empty cells stay empty; the other numbers do not change."""
    _needs_the_option()
    df = _table()
    _open(node_session, df, _page(ys=("y0", "y1"), histogram={"quantile_algorithm": "counted", "quantile_steps": 50,
                                                              "weights": weights}), tmp_path)
    z = df["z"].to_numpy(float)
    _cut(node_session, .05, .95)
    mask = (z >= .05) & (z <= .95)
    for y in ("y0", "y1"):
        got = _read(node_session, f"h0_{y}_0", ALL)
        want = _want(df, y, mask, None if weights is None else df[weights].to_numpy(float))
        _check(got, want, y, COLUMNS)
        for i in range(len(LEVELS)):
            off = np.abs(got[f"quantile_{i}"] - want[f"quantile_{i}"])
            assert np.isfinite(off).all() and off.max() <= .05 * (1 + 1e-9) and off.max() > 1e-6, (y, i, off.max())
    np.testing.assert_allclose(_steps(node_session), [.05, .05], rtol=1e-12)


@_node()
@GRID
@_known
@pytest.mark.parametrize("whole", [False, True])
def test_m2_counted_where_the_weights_meet_the_level_exactly(node_session, tmp_path, whole):
    """Review of GPT43.RI and GPT44.RI: weights such as 0.5, 0.6 and 0.1, where the lower rows have exactly half of all
    weight. The sums in the order of the rows and in the order of Y differ in the last digit; the result must still be less
    than one step from the exact one (whole numbers: the exact one), also with the rows in another order."""
    rng = np.random.default_rng(11)
    few = [([0, 100, 0], [.5, .6, .1]), ([0, 0, 100], [.5, .1, .6]), ([100, 0, 0], [.6, .1, .5])]
    few = few if not whole else [([y for w in (.2, .1) for _ in range(5) for y in (0, 1)], [w for w in (.2, .1) for _ in range(10)])]
    rows = []
    for cell in range(60):
        if cell % 2 == 0:
            y, w = few[cell // 2 % len(few)]
        else:                                                  # weights 0.1 to 1.0 in steps of 0.1
            n = 60 if whole else 9
            y, w = rng.integers(0, 2 if whole else 101, n), rng.integers(1, 11, n) / 10
        rows += [(cell, a, b) for a, b in zip(y, w)]
    cell, y, w = (np.array(v) for v in zip(*rows))
    df = pd.DataFrame({"x": cell % 10 + .5, "f": cell // 10 % 2, "g": cell // 20, "z": .5, "w": w.astype(float),
                       "y0": y.astype(np.uint8 if whole else float)})
    steps, high, wrong = 6, 1 if whole else 100, []
    for order in (np.arange(len(df)), rng.permutation(len(df))):
        table = df.iloc[order].reset_index(drop=True)
        got = {}
        for algorithm in ("exact", "counted"):
            arrays = _page(ys=("y0",), histogram={"quantile_algorithm": algorithm, "quantile_steps": steps, "weights": "w"})
            arrays["histograms"][0]["range"][0] = [0, high]
            _open(node_session, table, arrays, tmp_path)
            got[algorithm] = _read(node_session, "h0_y0_0", ALL)
        assert _steps(node_session) == [0 if whole else high / steps]
        for i in range(len(LEVELS)):
            a, b = (got[k][f"quantile_{i}"] for k in ("exact", "counted"))
            assert np.isfinite(a).all() and np.isfinite(b).all()
            off = np.abs(a - b) > (0 if whole else high / steps * (1 + 1e-9))
            wrong += [(LEVELS[i], a[off][:3], b[off][:3])] if off.any() else []
    if wrong:
        raise KnownDefect(str(wrong)[:200])


@_node()
@GRID
@_known
def test_m2_counted_with_very_large_whole_weights(node_session, tmp_path):
    """Second review of GPT43.RI and GPT44.RI: whole weights whose sum is above 2^53. A computer number holds not every whole
    number there, so the sums round although no weight has a fraction. The truth here is calculated with Python's whole numbers,
    which never round. A sum just below 2^53 stays right."""
    big = 2 ** 53
    cells = [([0, 100, 0], [big - 4, big - 1, 3]), ([0, 100, 0], [big - 1, 2, 1]), ([0, 0, 100, 100], [2 ** 52, 3, 2 ** 52, 3]),
             ([0, 100, 0], [2 ** 51, 2 ** 51, 3])]
    rows = [(c, a, b) for c in range(60) for a, b in zip(*cells[c % len(cells)])]
    cell, y, w = (np.array(v) for v in zip(*rows))
    df = pd.DataFrame({"x": cell % 10 + .5, "f": cell // 10 % 2, "g": cell // 20, "z": .5, "w": w.astype(float), "y0": y.astype(float)})
    truth = []
    for ys, ws in cells:
        order, total = sorted(zip(ys, ws)), sum(ws)
        truth.append([next(v for k, (v, _) in enumerate(order) if sum(x for _, x in order[:k + 1]) >= Fraction(q) * total)
                      for q in LEVELS])
    got, steps = {}, 6
    for algorithm in ("exact", "counted"):
        arrays = _page(ys=("y0",), histogram={"quantile_algorithm": algorithm, "quantile_steps": steps, "weights": "w"})
        arrays["histograms"][0]["range"][0] = [0, 100]
        _open(node_session, df, arrays, tmp_path)
        got[algorithm] = _read(node_session, "h0_y0_0", ALL)
    order = [int(c) for c in range(60)]                                  # cell = X + 10 * (facet + 2 * group), as the bins
    for i, q in enumerate(LEVELS):
        want = np.array([truth[c % len(cells)][i] for c in order], float)
        assert np.array_equal(got["exact"][f"quantile_{i}"], want), (q, "exact")
        off = np.abs(got["counted"][f"quantile_{i}"] - want)
        if (off > 100 / steps * (1 + 1e-9)).any():
            raise KnownDefect(f"level {q}: counted is {off.max():.1f} away, the limit is {100 / steps:.1f}")


@_node()
@GRID
@_known
def test_m2_counted_is_exact_where_it_can_be(node_session, tmp_path):
    """Whole numbers are counted one by one (y2: 131 values). With so many steps that the counts need more memory than the
    buffer, the quantiles of ordinary numbers are exact too, and the page says so."""
    _needs_the_option()
    df = _table()
    _open(node_session, df, _page(ys=("y0", "y2"), histogram={"quantile_algorithm": "counted", "quantile_steps": 100000}), tmp_path)
    for i, y in enumerate(("y0", "y2")):
        _check(_read(node_session, f"h0_y{i}_0", ALL), _want(df, y), y)
    assert _steps(node_session) == [0, 0]


@_node()
@GRID
@_known
def test_m2_the_menu_on_the_page(node_session, tmp_path):
    """A parameter with the options: from automatic to counted, to exact and back; the mean stays, the quantiles change only
    for "counted"; after a cut the chosen way is still used."""
    _needs_the_option()
    df = _table()
    arrays = _page(ys=("y0",), histogram={"quantile_algorithm": "howMedian", "quantile_steps": 50})
    arrays["parameters"].append({"name": "howMedian", "value": "automatic", "options": ["automatic", "exact", "counted"]})
    arrays["widgets"].append(["select", ["howMedian"], {"name": "howMedian"}])
    arrays["widgetLayout"] = [[0, 1]]
    _open(node_session, df, arrays, tmp_path)
    before = _read(node_session, "h0_y0_0", ALL)
    _check(before, _want(df, "y0"), "at the start")
    for value in ("counted", "exact", "counted", "automatic"):
        F.node_eval(node_session, """([v]) => { const m = window.__riH.models().find(m => m.type === 'Select'
          && m.options.map(String).join('|').includes('counted')); m.value = v; return v }""", [value])
        now = _read(node_session, "h0_y0_0", ALL)
        assert _steps(node_session) == ([.05] if value == "counted" else [0]), value
        for k in ALL:
            same = np.array_equal(now[k], before[k], equal_nan=True)
            assert same != (value == "counted" and k.startswith("quantile")), (value, k)
    _cut(node_session, .3, .9)
    z = df["z"].to_numpy(float)
    _check(_read(node_session, "h0_y0_0", ALL), _want(df, "y0", (z >= .3) & (z <= .9)), "after a cut")


# ============================================================================================ m3: sharing
SHARED_JS = """() => { const seen = new Map(), out = []
  for (const h of window.__riH.models().filter(m => m.type === 'HistoNdCDS')) {
    if (h._bin_indices != null || h._sorted_indices != null) return 'own arrays'
    for (const {cells} of (h._row_cells ?? new Map()).values()) {
      if (!seen.has(cells.cells)) seen.set(cells.cells, seen.size)
      out.push([seen.get(cells.cells), cells.cells.length, cells.cells.BYTES_PER_ELEMENT])
    }
  }
  window.__riCells = window.__riCells ?? []; window.__riCells.push([...seen.keys()])
  return out }"""
SAME_AS_BEFORE_JS = """() => { const [a, b] = window.__riCells.slice(-2); return a.length === b.length && a.every((x, i) => x === b[i]) }"""


def _shared(session):
    out = F.node_eval(session, SHARED_JS)
    if out == "own arrays":
        raise KnownDefect(_ARRAYS)
    return out


def _numbers(session):
    return {n: _read(session, n, ALL) for n in _names(session)}


@_node()
@GRID
@_known
def test_m3_all_histograms_share_one_array(node_session, tmp_path):
    """Four Y, two drawings and a selection: one array with 2 bytes per row for all of them; after a cut it is the same."""
    df = _table()
    _open(node_session, df, _page(drawings=2, entry={"selection_vector": ["q > 0", None], "vector_compose": "outer",
                                                     "vector_style": "marker+linestyle"}), tmp_path)
    _numbers(node_session)
    arrays = _shared(node_session)
    assert len(arrays) >= 8 and all(a == [0, len(df), 2] for a in arrays), arrays
    _cut(node_session, .2, .4)
    _numbers(node_session)
    assert _shared(node_session) == arrays and F.node_eval(node_session, SAME_AS_BEFORE_JS) is True


@_node()
@GRID
@_known
def test_m3_other_x_bins_make_one_new_array(node_session, tmp_path):
    """Another number of X bins: one new array for all Y, the old one is free. The numbers are those of a page built with this
    number of bins."""
    df = _table()

    def page(nx):
        arrays = _page()
        for h in arrays["histograms"]:
            h["nbins"][1] = nx
        return arrays
    _open(node_session, df, page(5), tmp_path)
    want = _numbers(node_session)
    arrays = page("nbinsX")
    arrays["parameters"].append({"name": "nbinsX", "value": 10, "options": [5, 10, 20]})
    arrays["widgets"].append(["select", ["nbinsX"], {"name": "nbinsX"}])
    arrays["widgetLayout"] = [[0, 1]]
    _open(node_session, df, arrays, tmp_path)
    _numbers(node_session)
    assert _shared(node_session) == [[0, len(df), 2]] * 4
    F.node_eval(node_session, "() => { window.__riH.models().find(m => m.type === 'Select').value = '5'; return true }")
    got = _numbers(node_session)
    assert _shared(node_session) == [[0, len(df), 2]] * 4 and F.node_eval(node_session, SAME_AS_BEFORE_JS) is False
    for name, columns in want.items():
        for k, v in columns.items():
            assert np.array_equal(got[name][k], v, equal_nan=True), (name, k)


@_node()
@GRID
def test_m3_other_axes_have_their_own_cells(node_session, tmp_path):
    """Six profiles of y0 on one page, over x, over x with another range, over x with other bins, over another column with the
    same bins, over z, and over x and f: each has its own cells and the numbers of numpy. (Only equal axes share.)"""
    df = _table()
    df["x2"] = (9.99 - df["x"].astype(float) * .99).astype(np.float32)
    axes = {"a": [("x", 10, 0, 10)], "b": [("x", 10, 0, 5)], "c": [("x", 20, 0, 10)], "d": [("z", 10, 0, 1)], "f": [("x2", 10, 0, 10)],
            "e": [("x", 10, 0, 10), ("f", 2, -.5, 1.5)]}
    histograms = [{"name": f"h{k}", "variables": ["y0"] + [a[0] for a in v], "nbins": [4] + [a[1] for a in v],
                   "range": [[0, 2.5]] + [list(a[2:]) for a in v], "unbinned_projections": True, "statistics": "dfdraw"}
                  for k, v in axes.items()]
    arrays = {"figures": [[["bin_center_1"], ["mean"], {"source": f"h{k}_0"}] for k in axes], "histograms": histograms,
              "layout": [list(range(6))], "widgets": [["range", ["z"]]], "widgetLayout": [[0]], "parameters": []}
    _open(node_session, df, arrays, tmp_path)
    y = df["y0"].to_numpy(float)
    for k, v in axes.items():
        # the values are never on an edge; the last edge belongs to the last bin
        sample, bins = np.stack([df[a[0]].to_numpy(float) for a in v[::-1]], 1), [np.linspace(a[2], a[3], a[1] + 1) for a in v[::-1]]
        n, total = (np.histogramdd(sample, bins, weights=w)[0].ravel() for w in (None, y))
        got = _read(node_session, f"h{k}_0", ["count", "mean"])
        np.testing.assert_array_equal(got["count"], n, err_msg=k)
        F.assert_close(got["mean"], total / n, k)


@_node()
@GRID
def test_m3_a_changed_table_is_read_again(node_session, tmp_path):
    """The table's columns are changed on the page and the change is told: every Y uses the new X and the new Y."""
    df = _table()
    _open(node_session, df, _page(), tmp_path)
    _numbers(node_session)
    F.node_eval(node_session, """() => { const t = window.__riH.models().find(m => m.type === 'ColumnDataSource' && m.data.y0 != null)
      const [x, y] = [t.data.x, t.data.y0]
      for (let i = 0; i < x.length; i++) { x[i] = 9.99 - x[i] * .999; y[i] = 2 - y[i] / 2 }
      t.change.emit(); return true }""")
    new = df.copy()
    new["x"] = (9.99 - df["x"].astype(float) * .999).astype(np.float32)
    new["y0"] = (2 - df["y0"].astype(float) / 2).astype(np.float32)
    for i in range(4):
        _check(_read(node_session, f"h0_y{i}_0", ALL), _want(new, f"y{i}"), f"y{i}")


@_node()
@GRID
def test_m3_more_cells_than_two_bytes_can_number(node_session, tmp_path):
    """12000 X bins x 6 = 72000 cells: the numbers of rows and the means equal numpy's."""
    df = _table()
    arrays = _page(ys=("y0",))
    arrays["histograms"][0]["nbins"] = [4, 12000, 2, 3]
    _open(node_session, df, arrays, tmp_path)
    got, code = _read(node_session, "h0_y0_0", ["count", "mean"]), _codes(df, 12000)
    # the bin of a 32-bit number is that of its exact value; none is within a rounding of an edge here
    n = np.bincount(code, minlength=72000)
    np.testing.assert_array_equal(got["count"], n)
    with np.errstate(invalid="ignore"):
        F.assert_close(got["mean"], np.bincount(code, df["y0"].to_numpy(float), 72000) / n, "mean")


# ============================================================================================ m4: calculated when read
@_node()
@GRID
@pytest.mark.parametrize("weights", [None, "w"])
def test_m4_columns_of_the_bins_equal_the_classic_ones(node_session, tmp_path, weights):
    """cumulative, cdf and the sums over ranges of Y: with dfdraw's statistics the same as with the classic ones."""
    df = _table()
    columns, seen = ["cumulative", "cdf", "sum_0", "sum_normed_0", "sum_1", "sum_normed_1"], {}
    for statistics in ("dfdraw", "classic"):
        h = {"name": "hs", "variables": ["y0", "x"], "nbins": [25, 10], "range": [[0, 2.5], [0, 10]], "weights": weights,
             "unbinned_projections": True, "statistics": statistics, "sum_range": [[.5, 1.05], [-1, 1.13]]}
        arrays = {"figures": [[["bin_center_1"], ["mean"], {"source": "hs_0"}]], "histograms": [h], "layout": [[0]],
                  "widgets": [["range", ["z"]]], "widgetLayout": [[0]], "parameters": []}
        _open(node_session, df, arrays, tmp_path)
        _cut(node_session, .1, .6)
        seen[statistics] = _read(node_session, "hs_0", columns)
    for k in columns:
        F.assert_close(seen["dfdraw"][k], seen["classic"][k], k)
        assert np.isfinite(seen["dfdraw"][k]).all(), k


# ============================================================================================ m5: wrong options
@_python
@GRID
@_known
def test_m5_wrong_options_are_refused_by_name():
    _needs_the_option()
    df = _table(200)
    menu = {"name": "how", "value": "exact", "options": ["exact", "fast"]}
    for histogram, parameters, texts in (
            ({"quantile_algorithm": "fast"}, [], ("quantile_algorithm 'fast'", "'automatic', 'exact', 'counted'")),
            ({"quantile_algorithm": "how"}, [menu], ("'fast' of the parameter 'how'",)),
            ({"quantile_steps": 1}, [], ("quantile_steps 1", "whole number")),
            ({"quantile_steps": 10.5}, [], ("quantile_steps 10.5",)),
            ({"quantile_algorithm": "counted", "statistics": "classic"}, [], ("belong to the statistics 'dfdraw'",))):
        arrays = _page(ys=("y0",), histogram=histogram, entry={"error": "none"})
        arrays["parameters"] = parameters
        err = F.build_error(df, arrays)
        assert err is not None and err[0] == "ValueError" and all(t in err[1] for t in texts), (histogram, err)


# ============================================================================================ m6: Chromium, the memory
def _browser(*marks):
    def wrap(f):
        for m in (pytest.mark.browser_display, GRID) + marks:
            f = m(f)
        return f
    return wrap


def _browser_page(session, path):
    from .test_headless_display import _open_browser_page
    ctx, page, errors = _open_browser_page(session, path)
    P.wait(page)
    return ctx, page, errors


PLAIN_JS = "() => { for (const m of Bokeh.documents[0]._all_models.values()) if (m.type === 'HistoNdProfile') " \
           "for (const k of ['mean', 'quantile_0']) m.get_column(k); return true }"


@_browser()
@_known
def test_m6_memory_per_row(headless_session, tmp_path):
    """Pages with 100,000 and 400,000 rows, 1 and 8 Y, each with mean, error and median, after a cut: the memory per added row
    without the page's own columns is at most 12 bytes, and what the histograms keep is 2 bytes, for 1 and for 8 Y."""
    small, large, seen = 100_000, 400_000, {}
    for ys in (1, 8):
        for rows in (small, large):
            path = P.build(tmp_path / f"memory_{ys}_{rows}.html", rows, ys=ys, median=True)
            ctx, page, errors = _browser_page(headless_session, path)
            try:
                P.cut(page, 0, .1, .9)
                P.wait(page)
                page.evaluate(PLAIN_JS)
                page.wait_for_timeout(100)
                kept = sum(P.kept(page, rows).values())
                seen[ys, rows] = P.heap(page.context.new_cdp_session(page)), kept
                assert not errors, errors
            finally:
                ctx.close()
        # the columns that the page uses: x, z and each Y with 4 bytes, f and g with 1. The page's own list of the selected rows
        # (about 5 bytes) stays in the difference
        columns = 2 * 4 + 2 + 4 * ys
        added = (seen[ys, large][0] - seen[ys, small][0]) / (large - small)
        kept = (seen[ys, large][1] - seen[ys, small][1]) / (large - small)
        print(f"{ys} Y: {added:.1f} bytes per added row, the columns {columns}; the histograms keep {kept:.2f}")
        seen[ys] = added - columns, kept
    if seen[8][1] > LIMIT:
        raise KnownDefect(f"{_ARRAYS}: {seen[8][1]:.1f} bytes per row with 8 Y")
    for ys in (1, 8):
        assert seen[ys][1] == pytest.approx(2, abs=.01) and seen[ys][0] <= LIMIT, (ys, seen[ys])
    assert abs(seen[8][0] - seen[1][0]) <= 1, "the memory grows with the number of Y"


@_browser()
def test_m6_cuts_and_back_leave_the_memory_as_it_was(headless_session, tmp_path):
    """20 cuts, then all rows again; 5 times the other tab and back; 8 other numbers of X bins and back: at most 1 MB more. One array of 2 bytes per
    row that stays after each cut would be 8 MB. (The page itself grows by about 0.6 MB, the same with 20,000 rows.)"""
    rows = 200_000
    df, arrays = P.table(rows), P.arrays(ys=4, median=True, drawings=2)
    arrays["parameters"].append({"name": "nbinsX", "value": 10, "options": list(range(6, 14))})
    arrays["widgets"].append(["select", ["nbinsX"], {"name": "nbinsX"}])
    arrays["widgetLayout"] = [[0, 1]]
    for h in arrays["histograms"]:
        h["nbins"][1] = "nbinsX"
    path = F.write_html(F.from_array(df[["x", "z", "f", "g", "y0", "y1", "y2", "y3"]], arrays), tmp_path / "again.html")
    ctx, page, errors = _browser_page(headless_session, path)
    try:
        cdp, tabs = page.context.new_cdp_session(page), page.locator(".bk-tab")

        def both_tabs():
            for i in (1, 0):
                tabs.nth(i).click()
                P.wait(page)

        def cuts(n):
            for i in range(n):
                P.cut(page, 0, .02 * i, 1 - .02 * i)
            P.cut(page, 0, 0, 1)
            P.wait(page)
        both_tabs()
        cuts(3)
        both_tabs()
        start = P.heap(cdp)
        cuts(20)
        both_tabs()
        after_cuts = P.heap(cdp)
        for _ in range(5):
            both_tabs()
        after_tabs = P.heap(cdp)
        for n in [*range(6, 14), 10]:            # an old array of cells that is not given back: 0.4 MB each
            page.evaluate("""n => { [...Bokeh.documents[0]._all_models.values()].find(m => m.type === 'Select').value = String(n) }""", n)
            P.wait(page)
        both_tabs()
        after_bins = P.heap(cdp)
        print(f"MB more: after 20 cuts {(after_cuts - start) / 1e6:.2f}, after the tabs {(after_tabs - start) / 1e6:.2f}, "
              f"after the X bins {(after_bins - start) / 1e6:.2f}")
        assert after_cuts - start <= 1e6 and after_tabs - start <= 1e6 and after_bins - after_tabs <= 1e6, (
            start, after_cuts, after_tabs, after_bins)
        assert not errors, errors
    finally:
        ctx.close()


CALCULATED_JS = """() => { const p = [...Bokeh.documents[0]._all_models.values()].filter(m => m.type === 'HistoNdProfile')
  return p.sort((a, b) => a.name < b.name ? -1 : 1).map(m => (m.data.mean ?? []).length > 0 && !m._stale) }"""
DRAWN_JS = """() => { const out = {}
  for (const m of Bokeh.documents[0]._all_models.values())
    if (m.type === 'GlyphRenderer' && /^G\\d\\[/.test(m.name ?? '') && m.data_source.watched)
      out[m.name] = Array.from(m.data_source.get_column(m.glyph.y?.field ?? m.glyph.y1.field), v => Number.isFinite(v) ? v : null)
  return out }"""


@_browser()
@_known
def test_m6_a_closed_tab_calculates_nothing(headless_session, tmp_path):
    """The page opens with a small figure; the two grids are in closed tabs: nothing is calculated, also after a cut. An opened
    tab is calculated and draws the numbers of a page on which it was open from the start."""
    pages = {}
    for closed in (True, False):
        path = P.build(tmp_path / f"closed_{closed}.html", 20_000, ys=2, median=True, drawings=2, closed=closed)
        pages[closed] = _browser_page(headless_session, path)
    try:
        page, other = pages[True][1], pages[False][1]
        calculated = page.evaluate(CALCULATED_JS)
        if any(calculated):
            raise KnownDefect("the numbers of closed tabs are calculated when the page opens")
        for g in (page, other):
            P.cut(g, 0, .2, .7)
            P.wait(g)
        assert page.evaluate(CALCULATED_JS) == [False] * 4
        page.locator(".bk-tab").nth(1).click()
        P.wait(page)
        assert page.evaluate(CALCULATED_JS) == [True, True, False, False]
        drawn = page.evaluate(DRAWN_JS)
        drawn = {k: v for k, v in drawn.items() if k.startswith("G0")}
        want = {k: v for k, v in other.evaluate(DRAWN_JS).items() if k.startswith("G0")}
        assert drawn == want and len(want) >= 24 and all(any(x is not None for x in v) for v in want.values())
        # the plots have an axis that holds the points, as on the other page
        ranges = "() => Bokeh.documents[0].get_model_by_name('G0[0,0]').y_range"
        a, b = (g.evaluate(f"() => {{ const r = ({ranges})(); return [r.start, r.end] }}") for g in (page, other))
        assert a == pytest.approx(b, rel=1e-6), (a, b)
        assert not pages[True][2] and not pages[False][2]
    finally:
        for ctx, _, _ in pages.values():
            ctx.close()


# ============================================================================================ m7, m8
TEXT_JS = """() => [...Bokeh.documents[0]._all_models.values()].filter(m => m.name === 'facet_counted_text')
  .map(m => [m.text, m.visible])"""


@_browser()
@_known
def test_m7_the_page_says_when_a_median_is_counted(headless_session, tmp_path):
    """Counted in 1000 steps of 2.5: the first cell says "counted, exact to 0.0025"; the menu takes the text away; a page
    without this choice has no such text."""
    _needs_the_option()
    df = P.table(100_000)[["x", "z", "f", "g", "y0"]]
    arrays = P.arrays(median=True, histogram={"quantile_algorithm": "how"})
    arrays["parameters"].append({"name": "how", "value": "counted", "options": ["automatic", "counted"]})
    arrays["widgets"].append(["select", ["how"], {"name": "how"}])
    arrays["widgetLayout"] = [[0, 1]]
    ctx, page, errors = _browser_page(headless_session, F.write_html(F.from_array(df, arrays), tmp_path / "counted.html"))
    try:
        assert page.evaluate(TEXT_JS) == [["counted, exact to 0.0025", True]]
        # review of GPT43.RI: 2.5 / 700 = 0.0035714: the text must not promise 0.0036 rounded down for another number
        for steps, text in ((700, "0.0036"), (740, "0.0034"), (1000, "0.0025"), (2499, "0.0011"), (3, "0.84")):
            page.evaluate("n => { for (const m of Bokeh.documents[0]._all_models.values()) if (m.type === 'HistoNdProfile') "
                          "m.quantile_steps = n }", steps)
            P.wait(page)
            shown = page.evaluate(TEXT_JS)[0][0]
            if float(shown.split()[-1]) < 2.5 / steps * (1 - 1e-12):
                raise KnownDefect(f"{shown}, but the step is {2.5 / steps}")
            assert shown == f"counted, exact to {text}", steps
        page.evaluate("() => { [...Bokeh.documents[0]._all_models.values()].find(m => m.type === 'Select').value = 'automatic' }")
        P.wait(page)
        assert page.evaluate(TEXT_JS) == [["", False]]
        assert not errors, errors
    finally:
        ctx.close()
    page = F.from_array(df, P.arrays(median=True))
    assert not [m for m in page.pAll.references() if m.name == "facet_counted_text"]


@_browser()
def test_m8_the_memory_logger(headless_session, tmp_path):
    """The logger measures a page: the rows, the memory after each step, what the histograms keep and the time of a cut."""
    rows = 50_000
    path = P.build(tmp_path / "logged.html", rows, ys=2, drawings=2)
    ctx, page, errors = _browser_page(headless_session, path)
    try:
        m = P.measure(page, cuts=3)
        assert m["rows"] == rows and m["cut_ms"] > 0 and m["kept"], m
        # each of 6 columns with 4 bytes and 2 with 1 is on the page at least once
        assert all(20 * rows < m[k] < 1e9 for k in ("opened", "tabs", "cuts", "back")), m
        text = P.text("page", path.stat().st_size, m)
        assert all(t in text for t in (f"{rows} rows", "opened", "after the cuts", "the histograms keep", "one cut")), text
        assert not errors, errors
    finally:
        ctx.close()


@_node()
@GRID
@_known
def test_m9_selections_and_weights_are_sent_small(node_session, tmp_path):
    """The columns of the series on the page: 1 byte per row for a selection and for the small whole weight, 4 for a weight of
    32 bits, 8 where fewer bytes would change a number. (m1 checks the numbers that are drawn.)"""
    df = _table()
    df["d"] = np.random.default_rng(4).random(len(df))             # 64 bits, not exact in 32
    entry = {"selection_vector": ["q > 0", "q > 0", "q > 0", None], "weights_vector": [None, "w", "u", "d"], "vector_style": "marker"}
    _open(node_session, df, _page(ys=("y0",), entry=entry), tmp_path)
    got = F.node_eval(node_session, """() => { const p = window.__riH.models().find(m => m.type === 'HistoNdProfile' && Array.isArray(m.weights))
      return p.weights.map(w => p.source.source.get_column(w).BYTES_PER_ELEMENT ?? 0) }""")
    if got == [4, 8, 8, 8]:
        raise KnownDefect("the series are sent with 4 and 8 bytes per row")
    assert got == [1, 4, 1, 8], got
