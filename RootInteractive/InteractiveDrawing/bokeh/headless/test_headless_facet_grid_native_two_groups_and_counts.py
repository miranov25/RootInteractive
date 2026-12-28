"""PHASE_5_6 delivery 2, the last group: two group variables, and the counts of a histogram, on the native facet and group grid.

In plain words.
- Two group variables, group_by=["a", "b"]: every combination is a curve, also with one or two facet variables. The colour is
  the first variable, the marker and the line style together are the second one; two legends name them (dfdraw's rule of
  PHASE_13_120, there without facets). With several Y the line style is theirs, with several selections or weights the marker.
- Counts: the source of the grid is a histogram without a Y axis. Y is bin_count (the sum of the weights) or count (the rows).
  It is drawn as dfdraw draws a histogram (histtype "step", "stepfilled", "bar"), or with lines and markers.
- The tests, by number:
  - g1: Node: each pair of groups has the numbers of the same plot with the second variable as a facet, and of numpy; the pairs
    add up to the plot with one group variable; exchanged variables give the same curves; also after cuts;
  - g2: colours, markers, line styles and legends; with several Y, selections; older grids keep one colour for each pair;
  - g3: wrong or impossible requests are refused by name;
  - g4: against dfdraw's own two group variables;
  - h1: Node: counts, weighted counts and errors equal numpy's histogram, with selections, weights, cuts, rows outside;
  - h2: Node: facets and groups add up; a selection and its opposite are all rows; two fine bins are one coarse bin; the rows of
    a profile are the counts; drawings with the same axes share one array of 2 bytes per row;
  - h3: the drawn line is matplotlib's own outline, for the three kinds; gaps, bars and a logarithmic axis;
  - h4: against dfdraw's histogram with groups: heights, colours, errors;
  - h5: wrong requests are refused by name;
  - h6: Chromium: the pages open without an error, the axis begins at 0, an empty cell says "(no data)";
  - h7: Chromium: weights that cancel: a bin with rows and the height 0 is not empty.
- Before the code, each test in KNOWN_WRONG fails with KnownDefect, raised only for today's refusal by name or today's look.
Author: Claude10.RI, 2026-12-28.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from .dashboards import facet_grid_native as F
from .test_headless_facet_grid_native_drawing import KnownDefect, _node, _python
from .test_headless_facet_grid_native_selection_corrections import _table
from .test_headless_invariance_facet_grid import _cut, _limits, _read, _same

FEATURE = pytest.mark.feature("DISPLAY.nd_grid_drawing")
_ALL = "NOT YET DRAWN (PHASE_5_6 delivery 2)"
KNOWN_WRONG = {"test_h7_weights_that_cancel": "a height of 0 is taken as no rows"}      # the code commit empties it

Y, Y_2 = ("qMaxExpR0", 8, [.5, 1.5]), ("yThree", 8, [.5, 1.5])
X = ("fFt0Occ", 10, [0, 200000])
RATE, TGL = ("fHadronicRate", 3, [0, 50]), ("aTgl", 2, [0, 1])
A, B = ("mdEdxExp", 3, [40, 100]), ("cat3", 3, [-.5, 2.5])
MARKS = [("circle", 0.0), ("square", 0.0), ("triangle", 0.0)]


def _known(f):
    if f.__name__ in KNOWN_WRONG:
        return pytest.mark.xfail(strict=True, raises=KnownDefect, reason=f"{_ALL}: {KNOWN_WRONG[f.__name__]}")(f)
    return f


def _rows(n=6000):
    df = _table(n)
    rng = np.random.default_rng(4)
    df["wa"] = rng.integers(1, 11, len(df)) / 10
    df["all1"] = 1.0
    return df


def _hist(axes, name="h", **kw):
    return {"name": name, "variables": [a[0] for a in axes], "nbins": [a[1] for a in axes], "range": [list(a[2]) for a in axes], **kw}


def _page(histograms, y, entry, x="bin_center_1", parameters=(), widgets=()):
    """One grid and a range slider."""
    return {"histograms": histograms if isinstance(histograms, list) else [histograms], "parameters": list(parameters),
            "figures": [[[x], [y] if isinstance(y, str) else y, {"name": F.ENTRY, **entry}]], "layout": [[F.ENTRY]],
            "widgets": [["range", ["fCutVar"]], *widgets], "widgetLayout": [list(range(1 + len(widgets)))]}


def _by(facets, groups):
    names = {k: [a[0] for a in v] for k, v in (("facet_by", facets), ("group_by", groups)) if v}
    return {k: v if len(v) > 1 else v[0] for k, v in names.items()}


def _profile(facets, groups, y="mean", **entry):
    h = _hist([Y, X, *facets, *groups], unbinned_projections=True, statistics="dfdraw", quantiles=[.5])
    return _page(h, y, {"source": "h_0", "visualization_type": "scatter+line", "error": "sem", **_by(facets, groups), **entry})


def _counts(facets, groups, y="bin_count", hist=None, **entry):
    return _page(_hist([X, *facets, *groups], **(hist or {})), y, {"source": "h", **_by(facets, groups), **entry}, "bin_center_0")


def _build(df, arrays):
    """The page; today's refusal by name is the known defect."""
    err = F.build_error(df, arrays)
    if err is not None and any(t in err[1] for t in ("is not a histogram projection", "the grid does not use the option(s)",
                                                     "group_colors has", "group_labels has", "group_markers has")):
        raise KnownDefect(f"not drawn yet: {err[1][:120]}")
    assert err is None, err
    return F.from_array(df, arrays)


def _open(session, df, arrays, tmp_path):
    page = _build(df, arrays)
    F.node_open(session, F.write_json(page, tmp_path / "page.json"))
    return page


LINES_JS = """([name, columns]) => { const out = {}
  for (const m of window.__riH.models()) {
    const k = /^(.*)\\[(\\d+),(\\d+)\\]:(\\d+)(?::(\\d+))?$/.exec(m.name ?? '')
    if (m.type !== 'GlyphRenderer' || k == null || k[1] !== name) continue
    let s = m.data_source; if (s.type === 'HistogramOutline') s = s.source
    out[k.slice(2).map(v => v ?? 0).join(',')] = columns.map(c => Array.from(s.get_column(c) ?? []))
  }
  return window.__riH.encode(out) }"""


def _heights(session, columns=("entries", "count", "sum_w2")):
    """{column: array(curve, row, column, group, X bin)} of the drawn counts."""
    raw = {tuple(int(i) for i in k.split(",")): [F.decode_numbers(c) for c in v]
           for k, v in F.node_eval(session, LINES_JS, [F.ENTRY, list(columns)]).items()}
    shape = tuple(max(k[i] for k in raw) + 1 for i in range(4))
    return {c: np.array([[[[raw[(r, k, g, v)][i] for g in range(shape[2])] for k in range(shape[1])] for r in range(shape[0])]
                         for v in range(shape[3])]) for i, c in enumerate(columns)}


def _numpy(df, axes, mask=None, weights=None):
    """numpy's own histogram of the rows: (sum of the weights, rows, sum of the squared weights), X last."""
    mask = np.ones(len(df), bool) if mask is None else np.asarray(mask, bool)
    w = np.ones(len(df)) if weights is None else np.asarray(weights, float)
    take = mask & (w != 0) & np.isfinite(w)
    values = [df[a[0]].to_numpy(float)[take] for a in axes]
    kw = {"bins": [a[1] for a in axes], "range": [a[2] for a in axes]}
    out = [np.histogramdd(values, weights=v[take], **kw)[0] for v in (w, np.ones(len(df)), w * w)]
    return [np.moveaxis(h, 0, -1) for h in out]


# ================================================================================== g1: two group variables, the numbers
@_node()
@FEATURE
@_known
@pytest.mark.parametrize("facets", [[], [RATE], [RATE, TGL]], ids=["no facet", "one facet", "two facets"])
def test_g1_every_pair_has_its_own_numbers(node_session, tmp_path, facets):
    df = _rows()
    low, high = _limits(df, .1, .6)
    pages = {"both": _profile(facets, [A, B]), "exchanged": _profile(facets, [B, A]), "first only": _profile(facets, [A])}
    if len(facets) < 2:                                              # the second group variable as the last facet variable
        pages["as facet"] = _profile([*facets, B], [A])
    c = {}
    for name, arrays in pages.items():
        page = _open(node_session, df, arrays, tmp_path)
        if name == "both" and not _dashes(page):
            raise KnownDefect("each pair has a colour of its own")
        c[name] = [_read(node_session)[0]]
        _cut(node_session, low, high)
        c[name].append(_read(node_session)[0])
    n = A[1] * B[1]
    for state in range(2):
        both = c["both"][state]
        assert both["count"].shape[2] == n and both["count"].sum() > 500
        pairs = {k: v.reshape(*v.shape[:2], A[1], B[1], -1) for k, v in both.items()}
        turned = {k: v.reshape(*v.shape[:2], B[1], A[1], -1).swapaxes(2, 3) for k, v in c["exchanged"][state].items()}
        _same(pairs, turned, "the two variables exchanged")
        assert np.array_equal(pairs["count"].sum(axis=3), c["first only"][state]["count"])
        if "as facet" in c:
            other = c["as facet"][state]                              # (facet, second, first, X), or (0, second, first, X)
            other = {k: (v if facets else v)[..., None].reshape(1, v.shape[0], B[1], A[1], -1).swapaxes(2, 3) for k, v in other.items()}
            _same(pairs, other, "the second variable as a facet variable")
    code = [np.floor((df[a[0]].to_numpy(float) - a[2][0]) / (a[2][1] - a[2][0]) * a[1]) for a in (A, B, X)]
    y = df[Y[0]].to_numpy(float)
    inside = (y >= .5) & (y <= 1.5)
    for a in facets:
        v = df[a[0]].to_numpy(float)
        inside &= (v >= a[2][0]) & (v < a[2][0] + (a[2][1] - a[2][0]) / a[1])            # the first cell
    want = y[inside & (code[0] == 1) & (code[1] == 2) & (code[2] == 4)]
    got = c["both"][0]
    assert got["count"][0, 0, 1 * B[1] + 2, 4] == len(want) > 3
    assert np.allclose([got[k][0, 0, 5, 4] for k in ("mean", "std", "quantile_0")], [want.mean(), want.std(ddof=1), np.median(want)])


# ================================================================================== g2: how they look
def _glyphs(page):
    """{(group, curve): (colour, marker, angle, dash)} of the first cell."""
    import re
    out = {}
    for m in page.pAll.references():
        k = re.fullmatch(re.escape(F.ENTRY) + r"\[0,0\]:(\d+)(?::(\d+))?(/markers)?", getattr(m, "name", None) or "")
        if k is None or type(m).__name__ != "GlyphRenderer":
            continue
        one = out.setdefault((int(k[1]), int(k[2] or 0)), [None] * 4)
        g = m.glyph
        one[0] = getattr(g, "line_color", None)
        if type(g).__name__ == "Scatter":
            one[1:3] = [g.marker, round(float(g.angle), 6)]
        else:
            one[3] = "solid" if len(g.line_dash) == 0 else tuple(g.line_dash)
    return {k: tuple(v) for k, v in out.items()}


def _dashes(page):
    return len({v[3] for v in _glyphs(page).values()}) > 1


def _legends(page):
    d = next((m for m in page.pAll.references() if type(m).__name__ == "GridDescription"), None)
    return [] if d is None else [(g["title"], [(e["label"], e["color"], e["marker"], e["dash"] not in ("solid", "none"))
                                               for e in g["entries"]]) for g in d.legends]


@_python
@FEATURE
@_known
def test_g2_colour_for_the_first_marker_and_line_for_the_second():
    df = _rows(600)
    page = _build(df, _profile([RATE], [A, B], group_labels=[["a0", "a1", "a2"], None]))
    g = _glyphs(page)
    if len({v[0] for v in g.values()}) > 3:
        raise KnownDefect("each pair has a colour of its own")
    assert len(g) == 9 and len(set(g.values())) == 9
    for (k, _), (color, marker, angle, dash) in g.items():
        assert color == F.CATEGORY10[k // 3] and (marker, angle) == MARKS[k % 3], k
        assert (dash == "solid") == (k % 3 == 0) and dash == g[(k % 3, 0)][3], k
    first, second = _legends(page)
    assert first == ("Colors: mdEdxExp", [(f"a{i}", F.CATEGORY10[i], None, False) for i in range(3)])
    assert second[0] == "Markers and line styles: cat3 (3 bins)"
    assert [e[1:] for e in second[1]] == [("black", "circle", False), ("black", "square", True), ("black", "triangle", True)]
    # only lines, only markers; and each look given by hand
    assert _legends(_build(df, _profile([RATE], [A, B], visualization_type="line")))[1][0] == "Line styles: cat3 (3 bins)"
    assert _legends(_build(df, _profile([RATE], [A, B], visualization_type="scatter")))[1][0] == "Markers: cat3 (3 bins)"
    given = _glyphs(_build(df, _profile([], [A, B], group_colors=["red", "green", "blue"], group_markers=["D", "o", "star"])))
    assert [given[(k, 0)][0] for k in (0, 3, 6)] == ["red", "green", "blue"]
    assert [given[(k, 0)][1] for k in (0, 1, 2)] == ["square", "circle", "star"]


@_python
@FEATURE
@_known
def test_g2_with_several_curves_the_second_variable_takes_what_is_left():
    df = _rows(600)
    ys = _build(df, _profile([RATE], [A, B], y=["mean", "quantile_0"]))
    g = _glyphs(ys)
    if len({v[0] for v in g.values()}) > 3:
        raise KnownDefect("each pair has a colour of its own")
    assert len(g) == 18 == len(set(g.values()))
    for (k, v), (color, marker, angle, dash) in g.items():
        assert color == F.CATEGORY10[k // 3] and (marker, angle) == MARKS[k % 3] and dash == g[(0, v)][3], (k, v)
    assert [t for t, _ in _legends(ys)] == ["Colors: mdEdxExp (3 bins)", "Markers: cat3 (3 bins)", "Variable"]
    selections = _build(df, _profile([RATE], [A, B], selection_vector=["side == 0", "side == 1"], weights_vector=[None, "w"]))
    g = _glyphs(selections)
    assert len(g) == 18 == len(set(g.values()))
    for (k, v), (color, marker, angle, dash) in g.items():
        assert color == F.CATEGORY10[k // 3] and (marker, angle) == MARKS[v] and dash == g[(k % 3, 0)][3], (k, v)
    assert [t for t, _ in _legends(selections)] == ["Colors: mdEdxExp (3 bins)", "Line styles: cat3 (3 bins)", "Selection, weight"]


@_python
@FEATURE
def test_g2_older_grids_and_a_look_for_each_pair_stay():
    """Lines without error bars, as in PHASE_5_3, and a page that gives a name or a colour for each pair."""
    df = _rows(600)
    old = _glyphs(_build(df, _profile([RATE], [A, B], visualization_type="line", error="none")))
    assert [old[(k, 0)][0] for k in range(9)] == F.CATEGORY10[:9] and {v[3] for v in old.values()} == {"solid"}
    colors = ["#%02x0000" % (20 * k) for k in range(9)]
    given = _glyphs(_build(df, _profile([RATE], [A, B], group_colors=colors)))
    assert [given[(k, 0)][0] for k in range(9)] == colors


# ================================================================================== g3: refusals
@_python
@FEATURE
@_known
@pytest.mark.parametrize("what", ["several Y and selections", "too many markers", "too many colours", "labels", "colours", "markers"])
def test_g3_refused_by_name(what):
    df = _rows(300)
    many = ("mdEdxExp", 9, [40, 100])
    entry, words = {
        "several Y and selections": ({"y": ["mean", "quantile_0"], "selection_vector": ["side == 0", "side == 1"]},
                                     ["two group variables", "nothing is left for 'cat3'"]),
        "too many markers": ({"groups": [B, many]}, ["'mdEdxExp' has 9 bins", "8 markers", "Exchange the two variables"]),
        "too many colours": ({"groups": [("mdEdxExp", 21, [40, 100]), B]}, ["21 bins", "20 colours"]),
        "labels": ({"group_labels": [["a", "b"], None]}, ["group_labels", "3 names for 'mdEdxExp'"]),
        "colours": ({"group_colors": ["red"] * 4}, ["group_colors has 4 entries", "3 bins", "9 pairs"]),
        "markers": ({"group_markers": ["o"] * 2}, ["group_markers has 2 entries", "3 bins", "9 pairs"])}[what]
    entry = dict(entry)
    arrays = _profile([RATE], entry.pop("groups", [A, B]), **entry)
    err = F.build_error(df, arrays)
    if err is None or not all(w in err[1] for w in words):
        raise KnownDefect(f"{what}: {err}")
    assert err[0] == "ValueError"


# ================================================================================== g4 and h4: dfdraw itself
def _dfdraw(df):
    dfdraw = pytest.importorskip("dfextensions.dfdraw", reason="dfdraw is not installed here")
    import matplotlib
    matplotlib.use("Agg")
    return next(c for c in vars(dfdraw).values() if isinstance(c, type) and hasattr(c, "profile"))(df)


def _inside(df, axes):
    ok = np.ones(len(df), bool)
    for name, _, (lo, hi) in axes:
        v = df[name].to_numpy(float)
        ok &= (v >= lo) & (v < hi)
    out = df[ok].reset_index(drop=True)
    return out.assign(**{f"code{i}": np.floor((out[a[0]].to_numpy(float) - a[2][0]) / (a[2][1] - a[2][0]) * a[1]).astype(int)
                         for i, a in enumerate(axes[2:])})


@_node()
@FEATURE
@_known
def test_g4_the_points_and_looks_are_dfdraws(node_session, tmp_path):
    """profile("y:x", group_by=[a, b]): every point, its colour and its marker, for each pair."""
    import matplotlib
    df = _inside(_rows(), [Y, X, A, B])
    codes = [("code0", 3, [-.5, 2.5]), ("code1", 3, [-.5, 2.5])]
    page = _open(node_session, df, _profile([], codes), tmp_path)
    got, looks = _read(node_session)[0], _glyphs(page)
    if len({v[0] for v in looks.values()}) > 3:
        raise KnownDefect("each pair has a colour of its own")
    _, ax, _ = _dfdraw(df).profile(f"{Y[0]}:{X[0]}", group_by=["code0", "code1"], bins=X[1], range=tuple(X[2]), min_entries=3)
    marks = {"circle": "o", "square": "s", "triangle": "^"}
    theirs = {}
    for line in ax.lines:
        y = np.asarray(line.get_ydata(), float)
        if len(y) > 2 and line.get_marker() in marks.values():
            theirs[(matplotlib.colors.to_hex(line.get_color()), line.get_marker())] = y[np.isfinite(y)]
    drawn = 0
    for (k, _), (color, marker, _, _) in looks.items():
        mean, count = got["mean"][0, 0, k], got["count"][0, 0, k]
        if (count >= 3).any():                                        # dfdraw leaves out a pair without rows
            assert np.allclose(mean[count >= 3], theirs[(color, marks[marker])], rtol=1e-6), k
            drawn += 1
    assert drawn == len(theirs) >= 5


@_node()
@FEATURE
@_known
@pytest.mark.parametrize("weight", [None, "wa"])
def test_h4_the_histogram_is_dfdraws(node_session, tmp_path, weight):
    """hist("x", group_by=..., histtype="step", hist_errors=True): heights, colours and error bars of every group.
    Two bins have no row, and so no error bar."""
    import matplotlib
    df = _rows()
    x = df[X[0]].to_numpy(float)
    df = _inside(df[(x < 60000) | (x > 100000)], [Y, X, A])
    arrays = _counts([], [("code0", 3, [-.5, 2.5])], histtype="step", hist_errors=True, hist={"weights": weight} if weight else None)
    page = _open(node_session, df, arrays, tmp_path)
    got = _heights(node_session)
    kw = {"weights": weight} if weight else {}
    _, ax, _ = _dfdraw(df).hist(X[0], group_by="code0", bins=X[1], range=tuple(X[2]), histtype="step", hist_errors=True, **kw)
    looks = _glyphs(page)
    shapes = {matplotlib.colors.to_hex(p.get_edgecolor()): p.get_xy() for p in ax.patches}
    drawn = F.node_eval(node_session, """() => { const out = {}; for (const m of window.__riH.models())
      if (m.type === 'Whisker' && /\\]:\\d+\\/errors$/.test(m.name ?? ''))
        out[m.name.split(':')[1].split('/')[0]] = [m.lower.field, m.upper.field].map(c => Array.from(m.source.get_column(c)))
      return window.__riH.encode(out) }""")
    bars = {matplotlib.colors.to_hex(c.get_color()[0]): np.array([s[:, 1] for s in c.get_segments()]) for c in ax.collections}
    assert len(shapes) == len(bars) == 3 and ax.get_ylabel() == "Count"
    for k in range(3):
        color = looks[(k, 0)][0]
        n = got["entries"][0, 0, 0, k]
        assert np.allclose(shapes[color][1:-1:2, 1], n) and n.sum() > 100, k
        ends = np.stack([F.decode_numbers(c) for c in drawn[str(k)]], 1)
        rows = got["count"][0, 0, 0, k] > 0
        assert np.allclose(bars[color], ends[rows]) and np.isnan(ends[~rows]).all() and (~rows).sum() == 2, k


# ================================================================================== h1: counts against numpy
@_node()
@FEATURE
@_known
@pytest.mark.parametrize("facets,groups", [([RATE], [A]), ([RATE, TGL], [A, B]), ([RATE], []), ([], [A, B])],
                         ids=["facet and group", "two of each", "facet only", "two groups"])
@pytest.mark.parametrize("weight", [None, "wa"])
def test_h1_counts_are_numpys(node_session, tmp_path, facets, groups, weight):
    """Rows outside the axes and missing values are in the table; a cut and back."""
    df = F.add_outside_rows(_rows())
    df.loc[df.index[:20], X[0]] = np.nan
    _open(node_session, df, _counts(facets, groups, hist={"weights": weight} if weight else None), tmp_path)
    low, high = _limits(df, .1, .6)
    cut = df["fCutVar"].to_numpy(float)
    for state, mask in (("start", None), ("cut", (cut >= low) & (cut <= high))):
        if mask is not None:
            _cut(node_session, low, high)
        got = _heights(node_session)
        want = _numpy(df, [X, *facets, *groups], mask, None if weight is None else df[weight])
        for k, w in zip(("entries", "count", "sum_w2"), want):
            assert np.allclose(got[k][0].reshape(w.shape), w, rtol=1e-12, atol=1e-9), (state, k)
        assert want[1].sum() > 1000


@_node()
@FEATURE
@_known
def test_h1_selections_and_weights(node_session, tmp_path):
    """Several selections and weights, one of them with a slider; the histogram has a weight of its own."""
    df = _rows()
    arrays = _counts([RATE], [A], selection_vector=["side == 0", "w > cut", None], weights_vector=[None, "w", "w * w2"],
                     hist={"weights": "wa"}, histtype="step")
    arrays["parameters"].append({"name": "cut", "value": 1.1, "range": [0, 2]})
    arrays["widgets"].append(["slider", ["cut"], {"name": "cut"}])
    arrays["widgetLayout"] = [[0, 1]]
    _open(node_session, df, arrays, tmp_path)
    w, w2, own = (df[k].to_numpy(float) for k in ("w", "w2", "wa"))
    for cut in (1.1, .5):
        F.node_eval(node_session, """([v]) => { const m = window.__riH.models().find(m => m.type === 'Slider'); m.value = v; return v }""", [cut])
        got = _heights(node_session)
        for v, (mask, weight) in enumerate(((df["side"] == 0, own), (w > cut, w * own), (None, w * w2 * own))):
            for k, want in zip(("entries", "count", "sum_w2"), _numpy(df, [X, RATE, A], mask, weight)):
                assert np.allclose(got[k][v].reshape(want.shape), want, rtol=1e-6), (cut, v, k)               # w * w2 has 32 bits


@_node()
@FEATURE
@_known
def test_h1_what_is_no_condition_is_not_counted(node_session, tmp_path):
    """A selection that the page finds to be no condition (0, 1, 2) draws nothing; it does not look like "0 rows"."""
    arrays = _counts([RATE], [A], selection_vector=["side", "side * factor"], visualization_type="scatter+line")
    arrays["parameters"].append({"name": "factor", "value": 2, "range": [0, 3]})
    _open(node_session, _rows(), arrays, tmp_path)
    got = _heights(node_session)["entries"]
    assert got[0].sum() > 1000 and np.isnan(got[1]).all()


# ================================================================================== h2: counts, invariances
@_node()
@FEATURE
@_known
def test_h2_parts_add_up(node_session, tmp_path):
    df = _rows()
    halves = ["side == 0", "not (side == 0)", None]
    c = {}
    for name, facets, groups in (("both", [RATE], [A, B]), ("no second", [RATE], [A]), ("no facet", [], [A, B]), ("facet only", [RATE], [])):
        _open(node_session, df, _counts(facets, groups, selection_vector=halves, visualization_type="scatter+line"), tmp_path)
        c[name] = _heights(node_session)["count"]
        assert np.array_equal(c[name][0] + c[name][1], c[name][2]) and 0 < c[name][0].sum() < c[name][2].sum()
    both = c["both"].reshape(3, 1, RATE[1], A[1], B[1], X[1])
    assert np.array_equal(both.sum(4), c["no second"])
    assert np.array_equal(both.sum(2).reshape(c["no facet"].shape), c["no facet"])
    assert np.array_equal(both.sum((3, 4)), c["facet only"][:, :, :, 0])
    fine = _counts([RATE], [A])
    fine["histograms"][0]["nbins"][0] = 2 * X[1]
    _open(node_session, df, fine, tmp_path)
    n = _heights(node_session)["count"][0]
    assert np.array_equal(n.reshape(*n.shape[:-1], X[1], 2).sum(-1), c["no second"][2])
    # the rows of a profile whose Y is always inside its range
    arrays = _profile([RATE], [A])
    arrays["histograms"][0]["variables"][0], arrays["histograms"][0]["range"][0] = "all1", [0, 2]
    _open(node_session, df, arrays, tmp_path)
    assert np.array_equal(_read(node_session)[0]["count"], c["no second"][2])


@_node()
@FEATURE
@_known
def test_h2_drawings_with_the_same_axes_share_one_array(node_session, tmp_path):
    """A profile of Y over X, facets and groups and the counts over the same axes: one array of cells, 2 bytes per row."""
    df = _rows()
    arrays = _profile([RATE], [A])
    arrays["histograms"].append(_hist([X, RATE, A], "n"))
    arrays["figures"].append([["bin_center_0"], ["bin_count"], {"name": "counts", "source": "n", **_by([RATE], [A])}])
    arrays["layout"] = [[F.ENTRY], ["counts"]]
    _open(node_session, df, arrays, tmp_path)
    got = F.node_eval(node_session, """() => { const M = window.__riH.models()
      for (const p of M.filter(m => m.type === 'HistoNdProfile')) p.get_column('count')
      const seen = new Set(), own = M.filter(m => m.type === 'HistoNdCDS' && (m._bin_indices != null || m._sorted_indices != null)).length
      for (const h of M.filter(m => m.type === 'HistoNdCDS')) for (const c of (h._row_cells ?? new Map()).values()) seen.add(c.cells.cells)
      return [own, seen.size, ...[...seen].map(c => c.BYTES_PER_ELEMENT * c.length)] }""")
    assert got == [0, 1, 2 * len(df)], got


# ================================================================================== h3: the outline
@_node()
@FEATURE
@_known
@pytest.mark.parametrize("histtype", ["step", "stepfilled", "bar"])
def test_h3_the_line_is_matplotlibs(node_session, tmp_path, histtype):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    df = _inside(_rows(), [Y, X, A])
    page = _open(node_session, df, _counts([], [A], histtype=histtype), tmp_path)
    kinds = {type(m.glyph).__name__ for m in page.pAll.references() if type(m).__name__ == "GlyphRenderer"
             and (m.name or "").startswith(F.ENTRY)}
    assert kinds == ({"Line"} if histtype == "step" else {"Line", "VArea"})
    lines = F.node_eval(node_session, """() => { const out = {}; for (const m of window.__riH.models())
      if (m.type === 'GlyphRenderer' && /\\]:\\d+$/.test(m.name ?? '') && m.data_source.type === 'HistogramOutline')
        out[m.name.split(':')[1]] = ['x', 'y', 'base'].map(c => Array.from(m.data_source.get_column(c)))
      return window.__riH.encode(out) }""")
    for k in range(3):
        x, y, base = (F.decode_numbers(c) for c in lines[str(k)])
        fig, ax = plt.subplots()
        _, _, patches = ax.hist(df[X[0]][df["code0"] == k], bins=X[1], range=X[2], histtype=histtype)
        if histtype == "bar":
            want = np.concatenate([[(p.get_x(), 0), (p.get_x(), p.get_height()), (p.get_x() + p.get_width(), p.get_height()),
                                    (p.get_x() + p.get_width(), 0)] for p in patches])
        else:                                     # a filled outline goes back along the base: only its upper part here
            want = patches[0].get_xy()[:2 * X[1] + 2]
        plt.close(fig)
        assert np.allclose(np.stack([x, y], 1), want) and (base == 0).all(), (k, histtype)


@_node()
@FEATURE
@_known
def test_h3_empty_bins_and_a_logarithmic_axis(node_session, tmp_path):
    """Bins without rows are at 0; on a logarithmic axis, which has no 0, the base is half of the smallest height."""
    df = _rows()
    x = df[X[0]].to_numpy(float)
    df = df[(x < 60000) | (x > 120000)].reset_index(drop=True)                    # 3 of the 10 bins are empty
    for scale in ("linear", "log"):
        _open(node_session, df, _counts([RATE], [A], histtype="step", y_axis_type=scale), tmp_path)
        n = _heights(node_session)["count"][0, 0, 0, 0]
        x, y = (F.decode_numbers(c) for c in F.node_eval(node_session, """() => { const m = window.__riH.models().find(m => m.name === '%s[0,0]:0')
          return window.__riH.encode(['x', 'y'].map(c => Array.from(m.data_source.get_column(c)))) }""" % F.ENTRY))
        low = 0 if scale == "linear" else n[n > 0].min() / 2
        assert (n == 0).sum() == 3 and np.isfinite(y).all()
        assert np.allclose(y[1:-1:2], np.where(n > 0, n, low)) and y[0] == y[-1] == low, (scale, y)
    # the bins with few rows taken out by the entry's filter: two pieces, each closed at the base
    _open(node_session, df, _counts([RATE], [A], histtype="step", filter="count > 0"), tmp_path)
    y = F.decode_numbers(F.node_eval(node_session, """() => { const m = window.__riH.models().find(m => m.name === '%s[0,0]:0')
      return window.__riH.encode({y: Array.from(m.data_source.get_column('y'))}) }""" % F.ENTRY)["y"])
    gap = np.flatnonzero(np.isnan(y))
    assert len(gap) == 1 and y[0] == y[gap[0] - 1] == y[gap[0] + 1] == y[-1] == 0 and len(y) == 2 * 7 + 4 + 1, y


# ================================================================================== h5: refusals
@_python
@FEATURE
@_known
@pytest.mark.parametrize("entry,words", [
    ({"y": "mean"}, ["'h' is a histogram", "bin_count", "'h_0'"]),
    ({"histtype": "steps"}, ["histtype 'steps'", "'stepfilled'"]),
    ({"histtype": "step", "visualization_type": "line"}, ["histtype 'step'", "visualization_type 'line'", "give one of them"]),
    ({"error": "sem"}, ["error 'sem'", "hist_errors=True"]),
    ({"hist_errors": 3}, ["hist_errors must be True or False"]),
    ({"min_entries": 5}, ["min_entries 5", "draws every bin"]),
])
def test_h5_refused_by_name(entry, words):
    err = F.build_error(_rows(300), _counts([RATE], [A], **entry))
    if err is None or not all(w in err[1] for w in words):
        raise KnownDefect(f"{entry}: {err}")
    assert err[0] == "ValueError"


@_python
@FEATURE
@_known
def test_h5_options_of_a_histogram_do_not_fit_a_profile():
    err = F.build_error(_rows(300), _profile([RATE], [A], hist_errors=True))
    if err is None or "is used with the counts of a histogram" not in err[1]:
        raise KnownDefect(str(err))


# ================================================================================== h6: the pages in Chromium
PAGE_JS = """() => { const M = [...Bokeh.documents[0]._all_models.values()], f = M.filter(m => m.type === 'Figure' && /\\[\\d+,\\d+\\]$/.test(m.name ?? ''))
  return {y: f.map(m => [m.y_range.start, m.y_range.end]), none: M.filter(m => m.type === 'Label' && m.text === '(no data)').map(m => m.visible)} }"""


@pytest.mark.browser_display
@FEATURE
@_known
@pytest.mark.parametrize("which", ["two groups", "filled", "steps with two groups", "logarithmic", "legend inside"])
def test_h6_the_pages_open(headless_session, tmp_path, which):
    from .test_headless_facet_grid_native_description import _open as open_page
    df = _rows()
    arrays = {"two groups": lambda: _profile([RATE], [A, B]), "filled": lambda: _counts([RATE], [A]),
              "steps with two groups": lambda: _counts([RATE, TGL], [A, B], histtype="step", hist_errors=True),
              "logarithmic": lambda: _counts([RATE], [A], y_axis_type="log"),
              "legend inside": lambda: _counts([RATE], [A, B], histtype="step", legend="inside")}[which]()
    page_model = _build(df, arrays)
    if which == "two groups" and not _dashes(page_model):
        raise KnownDefect("each pair has a colour of its own")
    ctx, page, errors = open_page(headless_session, page_model, tmp_path)
    try:
        page.wait_for_timeout(500)
        first = page.evaluate(PAGE_JS)
        assert first["y"] and not any(first["none"]) and not errors, (first, errors)
        if which in ("filled", "steps with two groups", "legend inside"):
            assert all(lo == 0 < hi for lo, hi in first["y"]), first
        slide = """v => { const s = [...Bokeh.documents[0]._all_models.values()].find(m => m.type === 'RangeSlider'); s.value = v ?? [s.start, s.end] }"""
        page.evaluate(slide, [-9.0, -8.0])
        page.wait_for_timeout(500)
        empty = page.evaluate(PAGE_JS)
        assert all(empty["none"]) and empty["y"] == first["y"], empty
        page.evaluate(slide, None)
        page.wait_for_timeout(500)
        assert page.evaluate(PAGE_JS) == first and not errors, errors
    finally:
        ctx.close()


@pytest.mark.browser_display
@FEATURE
@_known
@pytest.mark.parametrize("look", [{"histtype": "step"}, {"visualization_type": "scatter+line"}], ids=["step", "lines"])
def test_h7_weights_that_cancel(headless_session, tmp_path, look):
    """Second review of GPT44.RI: in each bin one row of weight +3 and one of -3, as in a background subtraction. The height is
    0, the error is sqrt(18). The left cell has these rows and does not say "(no data)"; the right cell has no row and says it.
    A slider multiplies the weights by 100: the common Y axis follows the error bars. A cut that leaves no row: both cells say
    it, and the axis stays; then back."""
    from .test_headless_facet_grid_native_description import _open as open_page
    df = pd.DataFrame([(x + .5, 0, g, w, .5) for x in range(4) for g in range(2) for w in (3., -3.)], columns=["x", "f", "g", "w", "fCutVar"])
    df = pd.concat([df, df.assign(fCutVar=1.5, x=-5.)], ignore_index=True)                        # outside X: for the slider only
    arrays = _counts([("f", 2, [-.5, 1.5])], [("g", 2, [-.5, 1.5])], hist={"variables": ["x", "f", "g"], "nbins": [4, 2, 2],
                     "range": [[0, 4], [-.5, 1.5], [-.5, 1.5]]}, hist_errors=True, weights_vector=["w * factor", "w"], **look)
    arrays["parameters"].append({"name": "factor", "value": 1., "range": [1, 100]})
    arrays["widgets"].append(["slider", ["factor"], {"name": "factor"}])
    arrays["widgetLayout"] = [[0, 1]]
    ctx, page, errors = open_page(headless_session, _build(df, arrays), tmp_path)
    try:
        def do(js=""):
            page.evaluate("() => { const M = [...Bokeh.documents[0]._all_models.values()]; " + js + " }")
            page.wait_for_timeout(500)
            return page.evaluate(PAGE_JS)
        error = np.sqrt(18)
        first = do()
        if first["none"] == [True, True]:
            raise KnownDefect("a cell with rows says (no data)")
        assert first["none"] == [False, True], first
        assert all(lo <= -error and hi >= error and hi < 2 * error for lo, hi in first["y"]), first
        large = do("M.find(m => m.type === 'Slider').value = 100")
        assert large["none"] == [False, True] and all(lo <= -100 * error and hi >= 100 * error for lo, hi in large["y"]), large
        empty = do("const s = M.find(m => m.type === 'RangeSlider'); s.value = [1.2, s.end]")
        assert empty["none"] == [True, True] and empty["y"] == large["y"], empty
        do("const s = M.find(m => m.type === 'RangeSlider'); s.value = [s.start, s.end]")
        assert do("M.find(m => m.type === 'Slider').value = 1") == first and not errors, errors
    finally:
        ctx.close()
