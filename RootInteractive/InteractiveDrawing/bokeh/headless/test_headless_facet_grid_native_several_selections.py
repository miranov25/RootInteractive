"""PHASE_5_6 delivery 2, group 2: several selections and several weights in one plot of the native grid.

In plain words.
- One grid entry draws the same quantity for several conditions on the rows (selection_vector) and for several weights
  (weights_vector), in the same cells and groups, with dfdraw's parameter names. Curve number i takes the i-th Y, selection
  and weight ("inner", the default); vector_compose="outer" draws every combination.
- The tests, by number:
  - s1: Node: every point, line and error bar of each curve equals the independent result for the rows of that curve alone
    (dfdraw's statistics written again in numpy), in four grids; also after a cut;
  - s2: Node: the statistics that depend on the kind of the curve (median, standard deviation), min_entries, the control
    that hides a curve, and a histogram with a weight of its own;
  - s3: Node: how a selection may be written: a column of true and false, an alias, dfdraw's (pandas') "and", "&", "or",
    "not", "0 < a < 1", and a slider in the expression;
  - s4: what tells the curves apart: colour for the groups, line style for the Y, marker for the selection and the weight;
    without groups the colour;
  - s5: names, legends and the Y title;
  - s6: wrong descriptions are refused by name, and what dfdraw refuses without need is drawn;
  - s7: against dfdraw itself, where it is installed;
  - s8: Chromium: the page with its legends and a cut; no error in the browser.
- Before the code, each test marked in KNOWN_WRONG fails with KnownDefect, raised only for today's refusal by name.
Author: Claude10.RI, 2026-12-26.
"""
from __future__ import annotations

import html
import itertools

import numpy as np
import pytest

from .dashboards import facet_grid_native as F
from .dashboards import facet_grid_one_side as ONE_SIDE
from .test_headless_facet_grid_native import _set_range
from .test_headless_facet_grid_native_drawing import GRID, KnownDefect, _models, _node, _python
from .test_headless_facet_grid_native_several_y import (CIRCLE, DIAMOND, GRIDS, GROUP_MARKS, PAGE_JS, SQUARE, UP, Y1, Y2,
                                                        _data, _drawn, _several, _texts)

FEATURE = pytest.mark.feature("DISPLAY.nd_grid_drawing")
KNOWN_WRONG = {}                          # the code commit empties it
SIDE0, SIDE1 = "side == 0", "side == 1"


def _known(f):
    if f.__name__ in KNOWN_WRONG:
        return pytest.mark.xfail(strict=True, raises=KnownDefect,
                                 reason=f"NOT YET DRAWN (PHASE_5_6 delivery 2): {KNOWN_WRONG[f.__name__]}")(f)
    return f


def _vectors(grid=GRID, ys=(Y1,), extra=None, **kw):
    """The page's arrays; `extra` holds selection_vector, weights_vector and what goes with them."""
    out = _several(grid, ys, extra={"error": "sem", **(extra or {})}, **kw)
    if len(ys) == 1:
        out["figures"][0][2]["source"] = f"h_{ys[0]}_0"
    return out


def _missing(df, arrays):
    """Today the grid refuses the new options by name: the known defect."""
    err = F.build_error(df, arrays)
    if err is not None and any(t in err[1] for t in ("the grid does not use the option(s)",
                                                     "are used with several Y (a list of sources or of Y columns)")):
        raise KnownDefect(f"not drawn yet: {err[1][:110]}")
    return err


def _curve(df, y=Y1, select=None, weight=None):
    """One curve for the oracle: (table with this Y, rows taken, weight per row or None)."""
    return df.assign(**{Y1: df[y].to_numpy(float)}), None if select is None else np.asarray(select, bool), \
        None if weight is None else np.asarray(weight, np.float64)


def _want(curve, grid, stat="mean", mask=None, min_entries=0, error="sem"):
    df, select, weight = curve
    take = np.ones(len(df), bool) if select is None else select
    take = take if mask is None else take & mask
    kind = "unweighted" if weight is None else "weighted"
    ref = F.dfdraw_profile(df, grid, take, weight, kind)
    lines, errors, rows = (ONE_SIDE.oracle_lines(ref, grid, stat=s, min_entries=min_entries) for s in (stat, error, "count"))
    out = {}
    for key, (x, y) in lines.items():
        e = np.where(np.asarray(rows[key][1], float) < 2, np.nan, errors[key][1])
        out[key] = (x, y, y - e, y + e)
    return out


def _check(session, curves, grid, what, stats=None, **kw):
    """Each curve in each cell and group: the line, the markers and the error bars at the oracle's points, and nothing
    else is drawn. Returns the number of points per curve."""
    drawn, want, points = _drawn(session), set(), []
    for v, curve in enumerate(curves):
        n = 0
        for (r, c, k), (x, y, lo, up) in _want(curve, grid, stat=stats[v] if stats else "mean", **kw).items():
            for part in ("", "/markers", "/errors"):
                key = f"{r},{c}:{k}" + (f":{v}" if len(curves) > 1 else "") + part
                want.add(key)
                got = drawn.get(key)
                assert got is not None, (what, key, sorted(drawn)[:5])
                F.assert_close(got["x"], x, f"{what} {key} x", rtol=1e-12)
                for name, values in ((("lower", lo), ("upper", up)) if part == "/errors" else (("y", y),)):
                    F.assert_close(got[name], values, f"{what} {key} {name}")
            n += int(np.isfinite(np.asarray(y, float)).sum())
        points.append(n)
    assert set(drawn) == want, (what, sorted(set(drawn) ^ want)[:6])
    return points


def _open(session, df, arrays, tmp_path):
    page = F.from_array(df, arrays)
    F.node_open(session, F.write_json(page, tmp_path / "page.json"))
    return page


def _combined(df, ys, selections, weights, compose):
    """The curves in the order the entry must draw them: pairs, or every combination with Y outermost."""
    lists = [list(ys), list(selections), list(weights)]
    if compose == "outer":
        rows = list(itertools.product(*lists))
    else:
        n = max(map(len, lists))
        rows = list(zip(*[v * n if len(v) == 1 else v for v in lists]))
    side, w = df["side"].to_numpy(), df["w"].to_numpy(np.float64)
    return [_curve(df, y, {None: None, SIDE0: side == 0, SIDE1: side == 1}[s],
                   {None: None, "w": w, "w * w2": (df["w"] * df["w2"]).to_numpy(np.float64)}[t]) for y, s, t in rows]


# ========================================================================= s1: the numbers
CASES = {
    "two selections": ((Y1,), (SIDE0, SIDE1), (None,), "inner"),
    "all rows and a selection": ((Y1,), (None, SIDE1), (None,), "inner"),
    "three weights": ((Y1,), (None,), (None, "w", "w * w2"), "inner"),
    "selection and weight in pairs": ((Y1,), (None, SIDE1), ("w", None), "inner"),
    "all combinations": ((Y1,), (SIDE0, SIDE1), (None, "w"), "outer"),
    "Y, selection and weight in pairs": ((Y1, Y2), (SIDE0, SIDE1), ("w", None), "inner"),
    "two Y with one selection": ((Y1, Y2), (SIDE1,), (None,), "inner"),
    "two Y and two selections, all": ((Y1, Y2), (SIDE0, None), (None,), "outer"),
}


@_node()
@FEATURE
@_known
@pytest.mark.parametrize("case", list(CASES))
def test_s1_each_curve_draws_the_result_of_its_own_rows(node_session, tmp_path, case):
    (ys, selections, weights, compose), df = CASES[case], _data()
    extra = {"vector_compose": compose} if compose != "inner" else {}
    if selections != (None,):
        extra["selection_vector"] = list(selections)
    if weights != (None,):
        extra["weights_vector"] = list(weights)
    arrays = _vectors(GRID, ys, extra)
    _missing(df, arrays)
    _open(node_session, df, arrays, tmp_path)
    curves = _combined(df, ys, selections, weights, compose)
    n = _check(node_session, curves, GRID, case)
    assert len({str(_want(c, GRID)[(0, 0, 0)][1]) for c in curves}) == len(curves)          # no two curves are the same
    assert min(n) > 100, n
    v = df["fCutVar"].to_numpy(float)
    low, high = (float(q) for q in np.quantile(v, [.2, .55]))
    names = [m["name"] for m in F.node_eval(node_session, """() => window.__riH.models().filter(m => m.type ===
      'HistoNdProfile').map(m => ({name: m.name}))""")]
    _set_range(node_session, "fCutVar", (low, high), [[name, "entries", ["HistoNdProfile"]] for name in names])
    _check(node_session, curves, GRID, f"{case} after a cut", mask=(v >= low) & (v <= high))


@_node()
@FEATURE
@_known
@pytest.mark.parametrize("grid", ["4x3x5", "facets only", "groups only"])
def test_s1_in_every_kind_of_grid(node_session, tmp_path, grid):
    df, g = _data(), GRIDS[grid]
    arrays = _vectors(g, extra={"selection_vector": [SIDE0, SIDE1], "weights_vector": [None, "w"]})
    _missing(df, arrays)
    _open(node_session, df, arrays, tmp_path)
    _check(node_session, _combined(df, (Y1,), (SIDE0, SIDE1), (None, "w"), "inner"), g, grid)


@_node()
@FEATURE
@_known
def test_s1_rows_are_sorted_into_bins_once(node_session, tmp_path):
    """The curves of one Y are series of one profile: one histogram more than the page has without them, not one each."""
    df = _data(2000)
    arrays = _vectors(extra={"selection_vector": [SIDE0, SIDE1, None], "weights_vector": ["w", None], "vector_compose": "outer"})
    _missing(df, arrays)
    page = _open(node_session, df, arrays, tmp_path)
    profiles = [m for m in page.pAll.references() if type(m).__name__ == "HistoNdProfile"]
    assert len(profiles) == 1 and len(profiles[0].weights) == 6, [(m.name, m.weights) for m in profiles]


# ========================================================================= s2: kinds, minimum, control, own weight
@_node()
@FEATURE
@_known
@pytest.mark.parametrize("stat", ["quantile_0", "std"])
def test_s2_a_selection_is_not_a_weight(node_session, tmp_path, stat):
    """The median and the standard deviation of a selection are those of its rows (numpy's median, n - 1), not those of rows
    with weight 1; of a weight they are dfdraw's weighted ones."""
    df = _data(4000)
    arrays = _vectors(extra={"selection_vector": [SIDE1, SIDE1, None], "weights_vector": [None, "w", "w"]})
    arrays["figures"][0][1] = [stat]
    _missing(df, arrays)
    _open(node_session, df, arrays, tmp_path)
    side, w = df["side"].to_numpy(), df["w"].to_numpy(np.float64)
    curves = [_curve(df, Y1, side == 1), _curve(df, Y1, side == 1, w), _curve(df, Y1, None, w)]
    _check(node_session, curves, GRID, stat, stats=[stat] * 3)
    a, b = (_want(c, GRID, stat=stat) for c in (curves[0], _curve(df, Y1, side == 1, np.ones(len(df)))))
    assert max(np.nanmax(np.abs(a[k][1] - b[k][1])) for k in a) > 1e-4                      # the two rules do differ


@_node()
@FEATURE
@_known
def test_s2_min_entries_and_the_control(node_session, tmp_path):
    df = _data(2000)
    arrays = _vectors(extra={"selection_vector": [SIDE0, None], "min_entries": 9, "selection_labels": ["side 0", "all"],
                             "curve_shown": "curvesOn"})
    arrays["parameters"].append({"name": "curvesOn", "value": ["side 0"], "options": ["side 0", "all"]})
    arrays["widgets"].append(["multiSelect", ["curvesOn"], {"name": "curves"}])
    arrays["widgetLayout"] = [list(range(len(arrays["widgets"])))]
    _missing(df, arrays)
    _open(node_session, df, arrays, tmp_path)
    few = _check(node_session, _combined(df, (Y1,), (SIDE0, None), (None,), "inner"), GRID, "min_entries 9", min_entries=9)
    assert 0 < few[0] < few[1], few
    seen = """() => window.__riH.models().filter(m => /^grid1\\[.*:\\d+:\\d+/.test(m.name ?? '') && 'visible' in m)
      .map(m => [m.name.replace(/.*:(\\d+)(\\/.*)?$/, '$1'), m.visible])"""
    assert {tuple(s) for s in F.node_eval(node_session, seen)} == {("0", True), ("1", False)}       # hidden at the start
    F.node_eval(node_session, """() => { const m = window.__riH.models().find(m => m.type === 'MultiSelect'
      && m.options.length === 2); m.value = ['all']; return m.value }""")
    assert {tuple(s) for s in F.node_eval(node_session, seen)} == {("0", False), ("1", True)}


@_node()
@FEATURE
@_known
@pytest.mark.parametrize("own", ["w", "only"])
def test_s2_the_histograms_own_weight_stays(node_session, tmp_path, own):
    """A histogram with a weight (or a selection) of its own: it is multiplied with each selection and weight."""
    df = _data(5000)
    df["only"] = (df["w2"] > 1.2).astype(np.uint8)
    arrays = _vectors(extra={"selection_vector": [None, SIDE1], "weights_vector": [None, "w2"]})
    arrays["histograms"][0].update(weights=own, series_kind={own: "weighted" if own == "w" else "unweighted"})
    _missing(df, arrays)
    _open(node_session, df, arrays, tmp_path)
    side, w2 = df["side"].to_numpy(), df["w2"].to_numpy(np.float64)
    if own == "w":
        curves = [_curve(df, Y1, None, df["w"]), _curve(df, Y1, side == 1, w2 * df["w"].to_numpy(np.float64))]
    else:
        only = df["only"].to_numpy() == 1
        curves = [_curve(df, Y1, only), _curve(df, Y1, only & (side == 1), w2)]
    _check(node_session, curves, GRID, own)


@_node()
@FEATURE
@_known
def test_s2_one_column_as_selection_and_as_weight_and_live_bins(node_session, tmp_path):
    """The same column as a selection (n - 1) and as a weight (dfdraw's weighted standard deviation) are two curves; a live
    number of X bins changes both."""
    df = _data(4000)
    arrays = _vectors(extra={"selection_vector": ["side", None], "weights_vector": [None, "side"], "error": "std"},
                      x_bins_parameter=True)
    _missing(df, arrays)
    _open(node_session, df, arrays, tmp_path)
    side = df["side"].to_numpy()
    curves = [_curve(df, Y1, side == 1), _curve(df, Y1, None, side)]
    _check(node_session, curves, GRID, "one column twice", error="std")
    F.node_eval(node_session, """() => { const m = window.__riH.models().find(m => m.type === 'Select'
      && m.options.map(String).includes('20')); m.value = '5'; return m.value }""")
    drawn = _drawn(node_session)
    for v, (_, select, weight) in enumerate(curves):
        ref = F.dfdraw_profile(df, GRID, select, weight, "unweighted" if weight is None else "weighted", x_bins=5)
        for (r, c, k), (x, y) in F.oracle_lines(ref, GRID, stat="mean", x_bins=5).items():
            F.assert_close(drawn[f"{r},{c}:{k}:{v}"]["x"], x, f"5 bins, {v}, x", rtol=1e-12)
            F.assert_close(drawn[f"{r},{c}:{k}:{v}"]["y"], y, f"5 bins, {v}")


# ========================================================================= s3: how a selection is written
@_node()
@FEATURE
@_known
def test_s3_a_selection_as_dfdraw_writes_it(node_session, tmp_path):
    df = _data(6000)
    df["good"] = df["side"].to_numpy() == 1
    a, b = df["w"].to_numpy(float), df["w2"].to_numpy(float)
    written = {"good": df["good"], "not good": ~df["good"], "~good": ~df["good"], "w > 1 & w2 < 1.5": (a > 1) & (b < 1.5),
               "w > 1 and w2 < 1.5": (a > 1) & (b < 1.5), "w > 1.5 | not (w2 < 1.5)": (a > 1.5) | (b >= 1.5),
               "0.5 < w <= 1": (a > .5) & (a <= 1), "(side == 1)*1": df["good"], "abs(w2 - 1) < 0.2": np.abs(b - 1) < .2}
    for part in (list(written)[:5], list(written)[5:]):
        arrays = _vectors(extra={"selection_vector": part, "vector_style": "marker", "curve_labels": [f"c{i}" for i in
                                                                                                      range(len(part))]})
        _missing(df, arrays)
        _open(node_session, df, arrays, tmp_path)
        n = _check(node_session, [_curve(df, Y1, written[t]) for t in part], GRID, str(part))
        assert min(n) > 50, dict(zip(part, n))


@_node()
@FEATURE
@_known
def test_s3_aliases_and_a_slider(node_session, tmp_path):
    """Selections and weights that the browser calculates: aliases (their values are true/false or 1/0), joined by dfdraw's
    words, and an expression with a slider's parameter, which follows the slider."""
    df = _data(6000)
    arrays = _vectors(extra={"selection_vector": ["cSide1", "flag and not cSide1", "w2 > cut", "w2 > cut & flag", "w2 > cut"],
                             "weights_vector": [None, None, "cW", None, None], "vector_style": "marker"})
    arrays["aliases"] += [{"name": "cSide1", "variables": ["side"], "func": "return side == 1 ? 1 : 0"},
                          {"name": "flag", "variables": ["w"], "func": "return w > 0.8"},
                          {"name": "cW", "variables": ["w"], "func": "return 2 * w"}]
    arrays["parameters"].append({"name": "cut", "value": 1.2, "range": [0.5, 2]})
    arrays["widgets"].append(["slider", ["cut"], {"name": "cut"}])
    arrays["widgetLayout"] = [list(range(len(arrays["widgets"])))]
    _missing(df, arrays)
    _open(node_session, df, arrays, tmp_path)
    side, w, w2 = (df[c].to_numpy(np.float64) for c in ("side", "w", "w2"))

    def curves(cut):
        return [_curve(df, Y1, side == 1), _curve(df, Y1, (w > .8) & (side != 1)), _curve(df, Y1, w2 > cut, 2 * w),
                _curve(df, Y1, (w2 > cut) & (w > .8)), _curve(df, Y1, w2 > cut)]
    first = _check(node_session, curves(1.2), GRID, "at the start")
    F.node_eval(node_session, """() => { const m = window.__riH.models().find(m => m.type === 'Slider');
      m.value = 1.7; return m.value }""")
    second = _check(node_session, curves(1.7), GRID, "after the slider")
    assert min(second) > 0, (first, second)


@_node()
@FEATURE
@_known
def test_s3_a_menu_of_selections_and_missing_values(node_session, tmp_path):
    """A parameter whose options are columns is a selection that the user changes on the page. A row without a value in the
    selection's column is in no selection, also not in "not"."""
    df = _data(6000)
    df["good"], df["heavy"] = df["side"] == 1, df["w"] > 1
    df["flag"] = df["side"].astype(float)
    df.loc[::5, "flag"] = np.nan
    arrays = _vectors(extra={"selection_vector": ["which", "flag", "not flag"]})
    arrays["parameters"].append({"name": "which", "value": "good", "options": ["good", "heavy"]})
    arrays["widgets"].append(["select", ["which"], {"name": "which"}])
    arrays["widgetLayout"] = [list(range(len(arrays["widgets"])))]
    _missing(df, arrays)
    _open(node_session, df, arrays, tmp_path)
    fixed = [_curve(df, Y1, df["flag"] == 1), _curve(df, Y1, df["flag"] == 0)]
    _check(node_session, [_curve(df, Y1, df["good"])] + fixed, GRID, "good")
    F.node_eval(node_session, """() => { const m = window.__riH.models().find(m => m.type === 'Select'
      && m.options.map(String).join().includes('heavy')); m.value = 'heavy'; return m.value }""")
    _check(node_session, [_curve(df, Y1, df["heavy"])] + fixed, GRID, "heavy")


# ========================================================================= s4: what tells the curves apart
DASHES = [[], [7, 3], [13, 3, 2, 3], [2, 3]]


def _looks(df, arrays, n, groups=5):
    """Per curve (colours per group, dash, marker per group) as drawn in one cell."""
    m, out = _models(df, arrays), []
    vtype = arrays["figures"][0][2]["visualization_type"]
    for v in range(n):
        colours, dashes, markers = [], [], []
        for k in range(groups):
            name = f"{F.ENTRY}[0,1]:{k}" + (f":{v}" if n > 1 else "")
            if vtype != "scatter":
                g = m[name].glyph
                colours.append(g.line_color)
                dashes.append([] if g.line_dash in ("solid", []) else list(g.line_dash))
            if vtype != "line":
                g = m[name + ("/markers" if vtype == "scatter+line" else "")].glyph
                assert g.line_color == g.fill_color and (not colours or len(colours) <= k or colours[k] == g.fill_color)
                colours += [g.fill_color] if vtype == "scatter" else []
                markers.append((g.marker, g.angle))
        out.append((colours, dashes, markers))
    return out


def _curve_names(df, arrays):
    """The names of the curves, as the second legend has them."""
    return [e[0] for e in _texts(F.from_array(df, arrays))[0][-1][1]]


@_python
@FEATURE
@_known
def test_s4_the_marker_shows_the_selection_and_the_line_style_the_y():
    df = _data(500)

    def shaded(half):
        """The groups' colours; half: dfdraw's shade of the second selection (or weight), half of it white (PHASE_5_7)."""
        return ["#" + "".join(f"{round((int(c[i:i + 2], 16) + 255) / 2):02x}" for i in (1, 3, 5)) if half else c for c in F.CATEGORY10[:5]]
    two, both = [SIDE0, SIDE1], {"selection_vector": [SIDE0, SIDE1], "weights_vector": [None, "w"], "vector_compose": "outer"}
    for what, ys, extra, dash, mark in (
            ("selections", (Y1,), {"selection_vector": two}, [0, 0], [0, 1]),
            ("weights", (Y1,), {"weights_vector": [None, "w"]}, [0, 0], [0, 1]),
            ("selection and weight in pairs", (Y1,), {"selection_vector": two, "weights_vector": ["w", None]}, [0, 0], [0, 1]),
            ("selection and weight, all", (Y1,), both, [0] * 4, [0, 1, 2, 3]),
            ("Y and selection in pairs", (Y1, Y2), {"selection_vector": two}, [0, 1], [0, 1]),
            ("Y and selection, all", (Y1, Y2), {"selection_vector": two, "vector_compose": "outer"}, [0, 0, 1, 1], [0, 1, 0, 1]),
            ("all three", (Y1, Y2), both, [0] * 4 + [1] * 4, [0, 1, 2, 3] * 2)):
        arrays = _vectors(GRID, ys, extra)
        _missing(df, arrays)
        for v, (c, d, m) in enumerate(_looks(df, arrays, len(dash))):
            names = [str(t) for t in _curve_names(df, arrays)]
            second = SIDE1 in names[v] if any(SIDE1 in t for t in names) else "w" in names[v].split(", ")
            assert c == shaded(second) and d == [DASHES[dash[v]]] * 5, (what, v, c, d)
            assert m == [[CIRCLE, SQUARE, UP, DIAMOND][mark[v]]] * 5, (what, v, m)
    # one selection for the two Y: the marker stays with the groups
    for v, (_, d, m) in enumerate(_looks(df, _vectors(GRID, (Y1, Y2), {"selection_vector": [SIDE1]}), 2)):
        assert d == [DASHES[v]] * 5 and m == GROUP_MARKS, (v, d, m)
    _, d, m = _looks(df, _vectors(extra={"selection_vector": [SIDE1]}), 1)[0]
    assert d == [[]] * 5 and m == GROUP_MARKS
    # one look for all curves where asked for, or where only lines or only markers are drawn
    for extra, dash, mark in (({"vector_style": "linestyle"}, True, False), ({"vector_style": "marker"}, False, True),
                              ({"visualization_type": "line", "error": "none"}, True, None),
                              ({"visualization_type": "scatter", "error": "none"}, None, True)):
        for v, (c, d, m) in enumerate(_looks(df, _vectors(extra={**both, **extra}), 4)):
            assert c == shaded(SIDE1 in _curve_names(df, _vectors(extra={**both, **extra}))[v]), (extra, v, c)
            assert dash is None or d == [DASHES[v if dash else 0]] * 5, (extra, v, d)
            assert mark is None or m == ([[CIRCLE, SQUARE, UP, DIAMOND][v]] * 5 if mark else GROUP_MARKS), (extra, v, m)


@_python
@FEATURE
@_known
def test_s4_without_groups_the_colour():
    df, grid, c = _data(500), GRIDS["facets only"], F.CATEGORY10
    for what, ys, extra, dash, mark in (
            ("selections", (Y1,), {"selection_vector": [SIDE0, SIDE1, None]}, [0] * 3, [0] * 3),
            ("Y and selection, all", (Y1, Y2), {"selection_vector": [SIDE0, SIDE1], "vector_compose": "outer"},
             [0, 0, 1, 1], [0, 1, 0, 1]),
            ("selection and weight, all", (Y1,), {"selection_vector": [SIDE0, SIDE1], "weights_vector": [None, "w"],
                                                  "vector_compose": "outer"}, [0, 0, 1, 1], [0, 1, 0, 1])):
        arrays = _vectors(grid, ys, extra)
        _missing(df, arrays)
        for v, (colour, d, m) in enumerate(_looks(df, arrays, len(dash), groups=1)):
            assert colour == [c[v]] and d == [DASHES[dash[v]]] and m == [[CIRCLE, SQUARE][mark[v]]], (what, v, colour, d, m)
    # more selections than line styles: the colour alone tells them apart
    many = [f"w > {i / 10}" for i in range(6)]
    looks = _looks(df, _vectors(grid, extra={"selection_vector": many, "weights_vector": ["w"] + [None] * 5}), 6, groups=1)
    assert [colour for colour, _, _ in looks] == [[v] for v in c[:6]] and all(d == [[]] for _, d, _ in looks)


# ========================================================================= s5: names, legends, Y title
@_python
@FEATURE
@_known
def test_s5_names_legends_and_the_y_title():
    df = _data(500)

    def texts(ys=(Y1,), grid=GRID, **extra):
        arrays = _vectors(grid, ys, extra)
        _missing(df, arrays)
        return _texts(F.from_array(df, arrays))
    above, inside = texts(selection_vector=[SIDE0, None])
    c = F.CATEGORY10
    assert [t for t, _ in above] == ["Colors: mdEdxExp (5 global bins)", "Selection"] and inside == {}
    assert above[0][1][0][1:] == (c[0], True, None)                    # the marker is not the groups'
    assert above[1][1] == [(SIDE0, "black", True, "circle"), ("all rows", "#808080", True, "square")]      # its shade, as in the plots
    both = {"selection_vector": [SIDE0, SIDE1], "weights_vector": [None, "w"]}
    for extra, title, names in (
            ({"weights_vector": ["w", None]}, "Weight", ["w", "no weight"]),
            (both, "Selection, weight", [f"{SIDE0}, no weight", f"{SIDE1}, w"]),
            ({**both, "selection_labels": ["A", "C"], "weights_labels": ["n", "mass"]}, "Selection, weight", ["A, n", "C, mass"]),
            ({**both, "curve_labels": ["one", "two"]}, "Selection, weight", ["one", "two"]),
            ({"selection_vector": [SIDE0, SIDE1], "weights_vector": "w"}, "Selection", [SIDE0, SIDE1])):
        above, _ = texts(**extra)
        assert above[1][0] == title and [e[0] for e in above[1][1]] == names, (extra, above[1])
    above, _ = texts((Y1, Y2), selection_vector=[SIDE0, SIDE1], vector_compose="outer")
    assert above[1][0] == "Variable, selection"
    assert [e[0] for e in above[1][1]] == [f"{y}, {s}" for y in (Y1, Y2) for s in (SIDE0, SIDE1)]
    assert [e[2:] for e in above[1][1]] == [(True, "circle"), (True, "square")] * 2
    # one selection needs no legend of its own; without groups one legend without a heading
    assert [t for t, _ in texts(selection_vector=[SIDE1])[0]] == ["Colors: mdEdxExp (5 global bins)"]
    above, _ = texts(grid=GRIDS["facets only"], selection_vector=[SIDE0, SIDE1])
    assert [(t, [e[:2] for e in entries]) for t, entries in above] == [(None, [(SIDE0, c[0]), (SIDE1, c[1])])]
    # legends inside the cells: the groups, then the curves
    _, inside = texts(selection_vector=[SIDE0, SIDE1], legend="all")
    assert len(inside) == 4 and all(len(t) == 7 and t[5:] == [SIDE0, SIDE1] for t in inside.values())

    def y_title(ys, **extra):
        page = F.from_array(df, _vectors(GRID, ys, extra))
        return {html.unescape(str(v).replace("<br>", "\n")) for m in page.pAll.references() for v in m.properties_with_values().values()
                if isinstance(v, str)}
    # the Y axis names the Y, never the selections
    assert f"<{Y1}>" in y_title((Y1,), selection_vector=[SIDE0, SIDE1])
    assert f"[{Y1}, {Y2}]" in y_title((Y1, Y2), selection_vector=[SIDE0, SIDE1])


# ========================================================================= s6: refusals, and what is not refused
S = {"selection_vector": [SIDE0, SIDE1]}
REFUSED = {
    "lengths": ({**S, "weights_vector": [None, "w", "w2"]}, ["1 Y, 2 selections and 3 weights", "vector_compose 'outer'"]),
    "compose": ({**S, "vector_compose": "all"}, ["vector_compose 'all'", "inner"]),
    "empty": ({"selection_vector": []}, ["selection_vector is an empty list"]),
    "not a text": ({"selection_vector": [1, 2]}, ["selection_vector: 1"]),
    "not an expression": ({"selection_vector": ["side ==", SIDE1]}, ["'side =='", "is not an expression"]),
    "unknown column": ({"selection_vector": ["sidde == 1", SIDE1]}, ["selection_vector", "sidde"]),
    "unknown weight": ({"weights_vector": ["wrong", None]}, ["weights_vector", "wrong"]),
    "not a condition": ({"selection_vector": ["w", SIDE1]}, ["'w'", "values other than true and false"]),
    "negative weight with a median": ({"weights_vector": ["w - 1", None]}, ["'w - 1'", "negative"]),
    "selection labels": ({**S, "selection_labels": ["a"]}, ["selection_labels", "one name per value"]),
    "weights labels": ({**S, "weights_labels": ["a", "b"]}, ["weights_labels", "weights_vector"]),
    "names twice": ({"selection_vector": [SIDE0, SIDE1], "selection_labels": ["a", "a"]}, ["curve_labels", "different names"]),
    "curve labels": ({**S, "curve_labels": ["a"]}, ["curve_labels", "2 different names"]),
    "group markers": ({**S, "group_markers": ["o"] * 5}, ["group_markers", "vector_style"]),
    "colour": ({**S, "vector_style": "color"}, ["belongs to the groups"]),
    "too many": ({"selection_vector": [f"w > {i}" for i in range(9)]}, ["9 curves", "need 9 markers", "has 8"]),
    "labels alone": ({"selection_labels": ["a", "b"]}, ["selection_labels", "selection_vector"]),
}


@_python
@FEATURE
@_known
@pytest.mark.parametrize("case", list(REFUSED))
def test_s6_wrong_descriptions_are_refused_by_name(case):
    extra, words = REFUSED[case]
    df = _data(500)
    _missing(df, _vectors(extra=S))
    err = F.build_error(df, _vectors(extra=extra))
    assert err is not None and err[0] == "ValueError" and all(w in err[1] for w in words), err


@_python
@FEATURE
@_known
def test_s6_a_list_of_weights_in_the_histogram_is_not_combined():
    df = _data(500)
    _missing(df, _vectors(extra=S))
    arrays = _vectors(extra=S, curves=["cW", "cWW2"], curve_control=False)
    err = F.build_error(df, arrays)
    assert err is not None and err[0] == "ValueError" and "several weights" in err[1] and "weights_vector" in err[1], err


@_python
@FEATURE
@_known
def test_s6_what_dfdraw_refuses_without_need_is_drawn():
    """dfdraw refuses one Y with two selections in pairs, and groups with selections and weights; here both are drawn."""
    df = _data(500)
    for extra in (S, {**S, "weights_vector": [None, "w"]}, {**S, "weights_vector": [None, "w"], "vector_compose": "outer"},
                  {"selection_vector": [SIDE0, "none"]}, {"selection_vector": SIDE0}, {"selection_vector": (SIDE0, SIDE1)}):
        arrays = _vectors(extra=extra)
        _missing(df, arrays)
        assert F.build_error(df, arrays) is None, extra


# ========================================================================= s7: dfdraw itself
@_node()
@FEATURE
@_known
@pytest.mark.parametrize("which", ["selections", "weights"])
def test_s7_the_points_are_dfdraws(node_session, tmp_path, which):
    """dfdraw's profile("y:x", group_by=..., selection_vector or weights_vector, vector_compose="outer") with the same bins:
    the same points for every curve and group, the same colour by group and the same marker by selection or weight."""
    dfdraw = pytest.importorskip("dfextensions.dfdraw", reason="dfdraw is not installed here")
    import matplotlib
    matplotlib.use("Agg")
    df, grid = _data(), GRIDS["groups only"]
    name, n, (lo, hi) = grid["groups"][0]
    take = df[(df[name] >= lo) & (df[name] < hi) & (df[Y1] >= F.Y_RANGE[0]) & (df[Y1] < F.Y_RANGE[1])]
    take = take.assign(code=np.floor((take[name].to_numpy(float) - lo) / (hi - lo) * n).astype(int)).reset_index(drop=True)
    given = {"selection_vector": [SIDE0, "w > 1 and w2 < 1.5"]} if which == "selections" else {"weights_vector": ["w", "w*w2"]}
    arrays = _vectors(grid, extra=given)
    _missing(df, arrays)
    drawer = next(c for c in vars(dfdraw).values() if isinstance(c, type) and hasattr(c, "profile"))(take)
    _, ax, _ = drawer.profile(f"{Y1}:{F.X_AXIS[0]}", group_by="code", bins=F.X_AXIS[1], range=tuple(F.X_AXIS[2]),
                              min_entries=1, vector_compose="outer", **given)
    theirs = {}
    for line in ax.lines:
        x, y = (np.asarray(v, float) for v in line.get_data())
        ok = np.isfinite(y)
        if len(x) > 2 and ok.any() and line.get_marker() in ("o", "s"):
            theirs[(matplotlib.colors.to_hex(line.get_color()), line.get_marker())] = (x[ok], y[ok])
    assert len(theirs) == 2 * n, sorted(theirs)
    page = _open(node_session, take, arrays, tmp_path)
    models = {m.name: m for m in page.pAll.references() if getattr(m, "name", None)}
    drawn, compared = _drawn(node_session), 0
    from dfextensions.dfdraw import style as dfdraw_style
    shades = "colors.shades" in dfdraw_style.DEFAULT_STYLE                 # dfdraw since 2026-12-28; before, the marker alone
    print(f"DFDRAW_SHADES {shades}")
    for v, mark in enumerate(("o", "s")):
        for k in range(n):
            got = drawn[f"0,0:{k}:{v}"]
            glyph = models[f"{F.ENTRY}[0,0]:{k}:{v}/markers"].glyph
            colour = glyph.fill_color if shades else F.CATEGORY10[k]
            key = min((c for c in theirs if c[1] == mark), key=lambda c: max(abs(int(c[0][i:i + 2], 16) - int(colour[i:i + 2], 16)) for i in (1, 3, 5)))
            assert max(abs(int(key[0][i:i + 2], 16) - int(colour[i:i + 2], 16)) for i in (1, 3, 5)) <= 1, (key, colour)
            x, y = theirs[key]
            ok = np.isfinite(got["y"])
            order = np.argsort(got["x"][ok])
            assert np.allclose(got["x"][ok][order], x) and np.allclose(got["y"][ok][order], y, rtol=1e-6), (v, k)
            assert glyph.marker == ["circle", "square"][v] and (v or glyph.fill_color == F.CATEGORY10[k])
            compared += len(x)
    print(f"DFDRAW_POINTS_COMPARED {compared}")
    assert compared > 50


# ========================================================================= s8: the page in Chromium
@pytest.mark.browser_display
@FEATURE
@_known
def test_s8_the_page_with_several_selections(headless_session, tmp_path):
    """Two legends above the cells within the page's width; a cut that leaves no row of one selection keeps the cells
    without "(no data)", a cut that leaves none of both shows it; no error in the browser."""
    from .test_headless_facet_grid_native_description import _open as open_page
    df = _data()
    df["part"] = (np.arange(len(df)) % 3).astype(float)
    arrays = _vectors(extra={"selection_vector": ["part == 0", "part == 1"], "weights_vector": [None, "w"]}, widgets=("part",))
    _missing(df, arrays)
    ctx, page, errors = open_page(headless_session, F.from_array(df, arrays), tmp_path)
    try:
        page.set_viewport_size({"width": 1300, "height": 900})
        page.wait_for_timeout(700)
        s = page.evaluate(PAGE_JS)
        assert len(s["legends"]) == 2 and "Selection, weight" in s["legends"][1]["text"], s
        assert all(e["left"] >= -1 and e["right"] >= -1 for e in s["legends"]) and s["none"] == [False] * 4, s
        for part, empty in ((1, False), (2, True), (0, False)):
            page.evaluate("""v => { const m = [...Bokeh.documents[0]._all_models.values()].find(m => /RangeSlider$/.test(m.type));
                m.value = [v - .2, v + .2] }""", part)
            page.wait_for_timeout(600)
            s = page.evaluate(PAGE_JS)
            assert s["none"] == [empty] * 4 and not errors, (part, s["none"], errors)
    finally:
        ctx.close()
