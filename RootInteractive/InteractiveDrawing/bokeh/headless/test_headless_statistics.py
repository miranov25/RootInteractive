"""PHASE_5_7: the statistics box and the control tab "Statistics" (proposal v0.3 of Claude20.RI, chapters 4 and 6; official review summary,
chapter 3).

In plain words.
- s1: the numbers of the box are those of pandas for the same rows: after cuts, with hidden groups, overlapping selections, weights with 0,
  missing values, rows outside the drawn range, one row, no row. Where dfdraw is installed: the same text as in dfdraw's box;
- s2: mean or median and the kind of the error bars, chosen on the page, give the picture of the same choice in Python;
- s3: the box stands in its plot, beside a legend, also in small plots; nothing is left out without a sign;
- s4: a hidden box and a closed tab calculate nothing;
- s5: the tab: its controls, Reset, "Apply to all tabs", snapshots and log;
- q1 to q9: the quantiles (form, picture, numbers, legend, range of Y, nothing calculated without a level), the minimum of entries, exact or
  counted, typed texts and wrong values;
- r1 to r6: the corrections after the review of 2027-01-01 and the tests that GPT43.RI, GPT44.RI and Claude3.RI asked for. Claude3's own
  tests are in test_headless_demo59_claude3.py.
Author: Claude10.RI, 2026-12-31 and 2027-01-01.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from RootInteractive.InteractiveDrawing.bokeh.styleSettings import STATS_FIELDS

from .test_headless_display import template_page_file  # noqa: F401  (a fixture)
from .test_headless_style_tab import StylePage, _differ

pytestmark = [pytest.mark.browser_display, pytest.mark.feature("DISPLAY.nd_grid_style")]
ROWS = 5000
ALL = ["n", "mean", "std", "median", "mad", "min", "max", "mean_x", "std_x", "corr"]


def _table():
    r = np.random.default_rng(11)
    d = pd.DataFrame({"x": r.uniform(-1.3, 1.3, ROWS), "q": r.uniform(-3, 3, ROWS), "side": r.integers(0, 4, ROWS).astype(float), "cut": r.uniform(0, 1, ROWS)})
    d["y"] = 1 + .3 * d.x + .1 * d.q + r.normal(0, .3, ROWS)
    d["z"] = 10 * d.y ** 2
    d["w"] = np.where(r.uniform(0, 1, ROWS) < .2, 0., r.uniform(.5, 2, ROWS))
    d["low"], d["high"] = (d.x < .5).astype(np.int8), (d.x > -.5).astype(np.int8)          # two selections with common rows
    d.loc[::17, "y"] = np.nan
    d.loc[::23, "x"] = np.nan
    d.loc[::29, "z"] = np.nan
    d.loc[5, "y"] = 40.                                         # outside the drawn range of Y, and the same for X
    d["cut"] = np.where(d.side == 3, .95, d["cut"])             # a plot that a cut empties
    d.loc[d.side == 2, "side"] = 0.
    one = d.index[(d.side == 3) & d.x.notna() & d.y.notna()][:1]
    d.loc[one, "side"] = 2.                                     # a plot with one row
    return d


TABLE = _table()
X, Q, SIDE = ("x", 8, [-1, 1]), ("q", 3, [-3, 3]), ("side", 4, [-.5, 3.5])


def _histogram(name, y, *axes, **more):
    axes = ([(y, 5, [0, 2])] if y else []) + list(axes)
    return {"name": name, "variables": [a[0] for a in axes], "nbins": [a[1] for a in axes], "range": [a[2] for a in axes],
            **({"axis": [0], "unbinned_projections": True, "statistics": "dfdraw"} if y else {}), **more}


HISTOGRAMS = [_histogram("hy", "y", X, SIDE, Q), _histogram("hz", "z", X, SIDE, Q), _histogram("hm", "y", X, SIDE, Q, quantiles=[.25, .5]),
              _histogram("hc", None, X, SIDE, Q), _histogram("hw", "y", X, SIDE, Q, weights="w"), _histogram("h2", "y", X, SIDE, ("low", 2, [-.5, 1.5]), Q),
              _histogram("hg", "y", X, SIDE), _histogram("hs", "y", X, SIDE, Q, quantile_steps=50)]
GRID = {"facet_by": "side", "ncols": 4, "group_by": "q", "visualization_type": "scatter+line", "error": "sem", "group_shown": "groups"}
BOX = {"stats.show": True, "stats.fields": ALL}


def _figure(name, source="hy_0", y="mean", x=0, style=BOX, **more):
    grid = {k: v for k, v in GRID.items() if source != "hc" or k not in ("visualization_type", "error")}
    return [[f"bin_center_{x if source == 'hc' else x + 1}"], [y] if isinstance(y, str) else y, {**grid, "source": source, "name": name, **({"style": style} if style else {}), **more}]


def _write(path, tabs, height=200, more=(), widgets=(), **options):
    import RootInteractive.InteractiveDrawing.bokeh.bokehDrawSA as sa
    from bokeh.io import save
    from bokeh.plotting import output_file
    from bokeh.resources import INLINE
    show, sa.show = sa.show, lambda *a, **k: None
    used = {s for t in tabs.values() for f in t for s in np.atleast_1d(f[2]["source"])}
    try:
        output_file(str(path))
        out = sa.bokehDrawSA.fromArray(
            TABLE, None, [f for t in tabs.values() for f in t], [["range", ["cut"]], ["multiSelect", ["groups"]], *widgets],
            layout={t: [[f[2]["name"] for f in row]] for t, row in tabs.items()}, widgetLayout={"Selection": [[*range(2 + len(widgets))]]},
            histogramArray=[dict(h) for h in HISTOGRAMS if {h["name"], h["name"] + "_0"} & used],
            parameterArray=[{"name": "groups", "value": ["0", "1", "2"], "options": ["0", "1", "2"]}, *more],
            **{"page_layout": {"max_plot_height": height}, "snapshots": True, "style_controls": True, **options})
        save(out.pAll, filename=str(path), resources=INLINE, title="statistics")
    finally:
        sa.show = show
    return out


@pytest.fixture(scope="module")
def folder(tmp_path_factory):
    return tmp_path_factory.mktemp("statistics")


@pytest.fixture(scope="module")
def pages(headless_session, folder):
    opened = {}

    def get(name, tabs, height=200, **options):
        if name not in opened:
            _write(folder / f"{name}.html", tabs, height, **options)
            opened[name] = StylePage(headless_session, folder / f"{name}.html")
        return opened[name]
    yield get
    for p in opened.values():
        p.ctx.close()


BOXES = r"""() => { const out = {}, seen = v => { if (v.model.type == "StatisticsBox") (out[v.model.statistics.name.split("/")[0]] ??= [])[v.model.cell] = v.drawn
    for (const w of [...(v.child_views ?? []), ...(v.renderer_views?.values() ?? [])]) seen(w) }
  Object.values(Bokeh.index).forEach(seen); return out }"""


def _boxes(p, name):
    """The drawn lines of each plot, without the font."""
    return [None if b is None else b["lines"] for b in p.js(BOXES)[name]]


def _lines(p, name):
    """All lines of each plot, also those that did not fit."""
    return p.js("n => { const s = Y.figure(n).statistics; return Y.figure(n).boxes.map((b, i) => s.lines(i)) }", name)


def _expected(d, y, x="x", fields=ALL):
    """pandas and numpy: the rows with a valid X and Y."""
    d = d[np.isfinite(d[x]) & np.isfinite(d[y])]
    v, u, n = d[y].to_numpy(), d[x].to_numpy(), len(d)
    if n == 0:
        out = {"n": 0}
    else:
        out = {"n": n, "mean": v.mean(), "std": v.std(), "median": np.median(v), "mad": np.median(np.abs(v - np.median(v))), "min": v.min(), "max": v.max(),
               "mean_x": u.mean(), "std_x": u.std(), "corr": np.corrcoef(u, v)[0, 1] if n > 1 else np.nan}
    if x == y:
        out = {k: v for k, v in out.items() if k not in ("mean_x", "std_x", "corr")}
        fields = [f for f in fields if f not in ("mean_x", "std_x", "corr")]
    name = lambda f: f if x == y or "_" in f or f == "corr" else f"{f}_y"
    text = lambda f: "N/A" if not np.isfinite(out.get(f, np.nan)) else f"{out[f]:.4g}"
    return [f"N = {n:,}"] + [f"{name(f)} = {text(f)}" for f in fields if f != "n"]


def _plots(d):
    return [d[d.side == s] for s in range(4)]


def _cut(p, high):
    p.js("v => { const s = T.M().find(m => m.type == 'RangeSlider'); s.value = [s.start, v] }", high)
    p.settle()


def _groups(p, shown):
    p.js("v => { T.M().find(m => m.type == 'MultiSelect').value = v }", [str(k) for k in shown])
    p.settle()


# ------------------------------------------------------------------ s1: the numbers

KINDS = {"profile": _figure("profile"), "histogram": _figure("histogram", "hc", "bin_count"),
         "weights": _figure("weights", "hw_0"),
         "selections": _figure("selections", selection_vector=["low", "high"], selection_labels=["low x", "high x"]),
         "several Y": _figure("several Y", ["hy_0", "hz_0"], style={**BOX, "stats.fields": ["n", "mean", "std"]}),
         "vectors": _figure("vectors", selection_vector=[None, "low"], weights_vector=[None, "w"], style={**BOX, "stats.fields": ["n", "std"]})}


def _of_kind(kind, d):
    """What the boxes of the page must say for these rows."""
    if kind == "selections":
        return [["low x:", *_expected(e[e.low == 1], "y"), "high x:", *_expected(e[e.high == 1], "y")] for e in _plots(d)]
    if kind == "several Y":
        return [["y:", *_expected(e, "y", fields=["n", "mean", "std"]), "z:", *_expected(e, "z", fields=["n", "mean", "std"])] for e in _plots(d)]
    if kind == "vectors":
        return [["all rows, no weight:", *_expected(e, "y", fields=["n", "std"]), "low, w:", *_expected(e[(e.low == 1) & (e.w != 0)], "y", fields=["n", "std"]),
                 "without weights"] for e in _plots(d)]
    if kind == "weights":
        return [[*_expected(e[e.w != 0], "y"), "without weights"] for e in _plots(d)]
    return [_expected(e, "x" if kind == "histogram" else "y") for e in _plots(d)]


@pytest.fixture(scope="module")
def kinds(pages):
    return pages("kinds", {k: [v] for k, v in KINDS.items()})


@pytest.mark.parametrize("kind", list(KINDS))
def test_s1_the_numbers_are_those_of_pandas(kinds, kind):
    """All rows; a cut that empties one plot; one group; no group."""
    p = kinds
    p.open(list(KINDS).index(kind))
    try:
        assert _lines(p, kind) == _of_kind(kind, TABLE)
        _cut(p, .8)
        d = TABLE[TABLE["cut"] <= .8]
        assert _lines(p, kind) == _of_kind(kind, d) and len(_plots(d)[3]) == 0
        _groups(p, [0, 2])
        kept = d[(d.q < -1) | (d.q >= 1)]
        assert _lines(p, kind) == _of_kind(kind, kept)
        _groups(p, [])
        assert _lines(p, kind) in ([], [[]] * 4), "nothing is drawn, so there is no box"
    finally:
        _groups(p, [0, 1, 2]), _cut(p, 1)
    assert _lines(p, kind) == _of_kind(kind, TABLE) and p.errors == []


def test_s1_a_menu_of_weights(pages):
    """The menu's entry "None" is no weight: all rows count, and the box does not speak of weights."""
    p = pages("menu", {"0": [_figure("a", weights_vector=["menu"], style={"stats.show": True})]}, more=[{"name": "menu", "value": "w", "options": ["None", "w"]}],
              widgets=[["select", ["menu"]]])
    fields = ["n", "mean", "std"]
    choose = "v => { T.M().find(m => m.type == 'Select' && m.options.length == 2).value = v }"
    for value in ("w", "None", "w"):
        p.js(choose, value), p.settle()
        want = [[*_expected(e[e.w != 0], "y", fields=fields), "without weights"] if value == "w" else _expected(e, "y", fields=fields) for e in _plots(TABLE)]
        assert _lines(p, "a") == _boxes(p, "a") == want, value
    assert p.errors == []


def test_s1_every_number_has_its_name(kinds):
    """Each name of dfdraw that the style accepts gives a line; one that a histogram does not have is left out, as in dfdraw."""
    kinds.open(0)
    try:
        kinds.js("f => { Y.figure('profile').statistics.fields = f; Y.figure('histogram').statistics.fields = f }", list(STATS_FIELDS))
        first = [line.split(" = ")[0] for line in _lines(kinds, "profile")[0]]
        assert first == ["N", *[f"{f}_y" for f in STATS_FIELDS[1:7]], *STATS_FIELDS[7:]]
        assert [line.split(" = ")[0] for line in _lines(kinds, "histogram")[0]] == ["N", *STATS_FIELDS[1:7]]
    finally:
        kinds.js("f => { Y.figure('profile').statistics.fields = f; Y.figure('histogram').statistics.fields = f }", ALL)


@pytest.mark.parametrize("value", [0., 3., -12345.678, 1234.5, 9999.6, 99995., 1e-3, 1.23456e-4, 9.9996e-5, 1e-7, 5e8, 1e100, .1, 100., 120., 2.5, -7.00049])
def test_s1_the_numbers_are_written_as_in_python(kinds, value):
    """The format .4g of dfdraw."""
    got = kinds.js("v => { const s = Y.figure('profile').statistics; return s.constructor.g4(v) }", value)
    assert got == f"{value:.4g}"


@pytest.mark.parametrize("kind", ["profile", "histogram", "selections"])
def test_s1_the_text_is_that_of_dfdraw(kinds, kind):
    """dfdraw's own boxes for the same rows. It writes only N of a profile with the start values (it knows mean_y, not mean), so its own names
    are asked here."""
    dfdraw = pytest.importorskip("dfextensions.dfdraw")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    kinds.open(list(KINDS).index(kind))
    fields = ["n", "mean", "std", "min", "max"] if kind == "histogram" else ["n", "mean_x", "mean_y", "std_x", "std_y", "corr"]
    page = kinds.js("([n, f]) => { const s = Y.figure(n).statistics, was = s.fields; s.fields = f; const out = [0, 1, 2, 3].map(i => s.lines(i)); s.fields = was; return out }",
                    [kind, fields])
    for side, lines in zip(range(4), page):
        rows = TABLE[TABLE.side == side].reset_index(drop=True)
        draw = dfdraw.DFDraw(rows)
        many = {"selection_vector": ["low==1", "high==1"]} if kind == "selections" else {}
        try:
            draw.hist("x", stats=fields, **many) if kind == "histogram" else draw.profile("y:x", stats=fields, **many)
            texts = [t.get_text() for t in plt.gcf().axes[0].texts if t.get_text().startswith("N = ")]
        finally:
            plt.close("all")
        got = [line for line in lines if not line.endswith(":")]
        assert "\n".join(got).replace("N/A", "nan") == "\n".join(texts).replace("N/A", "nan"), side


# ------------------------------------------------------------------ s2: mean or median, and the error bars

CHOICES = [("mean", "std"), ("median", "sem"), ("median", "std"), ("mean", "sem")]


def _python(name, central, error, **more):
    return _figure(name, "hm_0", "quantile_1" if central == "median" else "mean", style=None, error=error, **more)


@pytest.mark.parametrize("more", [{}, {"selection_vector": ["low", "high"], "weights_vector": [None, "w"]}, {"visualization_type": "line"}])
def test_s2_the_choice_is_the_same_as_in_python(pages, more):
    """From each of the four choices in Python to each other one. The profile hy has no median in Python: the page adds it."""
    key = " ".join(more) or "plain"
    q = pages(f"python {key}", {f"{c} {e}": [_python(f"{c} {e}", c, e, **more)] for c, e in CHOICES}, 300, snapshots=None)
    p = pages(f"without a median {key}", {"0": [_figure("a", style=None, **more)]}, 300, snapshots=None)
    wanted = []
    for i in range(4):
        q.open(i)
        wanted.append(q.picture())
    assert min(_differ(a, b) for i, a in enumerate(wanted) for b in wanted[:i]) > 100
    for page, start in [(p, 0)] + [(q, i) for i in range(4)]:
        page.open(start)
        for i, (central, error) in enumerate(CHOICES):
            page.choose("statistics.central", central), page.choose("statistics.error", error)
            assert _differ(page.picture(), wanted[i]) <= 20, (page is p, start, central, error)
        page.js("() => Y.tab.reset()"), page.settle()
        assert _differ(page.picture(), wanted[3 if page is p else start]) <= 20
    assert p.errors == q.errors == []


def test_s2_what_a_figure_does_not_have_is_grey(pages):
    """A histogram has no mean per bin, a profile with the statistics of RootInteractive no error of the mean; a figure without error bars has
    no kind of them. The box works for all."""
    old = {**_histogram("old", "y", X, SIDE, Q), "statistics": "classic"}
    HISTOGRAMS.append(old)
    try:
        p = pages("grey", {"0": [_figure("h", "hc", "bin_count")], "1": [_figure("c", "old_0", error="std")], "2": [_figure("n", error="none")]})
    finally:
        HISTOGRAMS.remove(old)
    used = []
    for i in range(3):
        p.open(i)
        used.append(p.js("() => ['statistics.central', 'statistics.error', 'profile.error_bars', 'stats.show', 'stats.fields'].map(n => Y.tab.look_up(n).used)"))
        assert _lines(p, "hcn"[i]) == _of_kind("histogram" if i == 0 else "profile", TABLE)
    assert used == [[False, False, False, True, True], [False, False, True, True, True], [True, False, False, True, True]]


def test_s2_negative_weights_have_no_median(pages, monkeypatch):
    """dfdraw refuses such a median; the control is grey and the page is made."""
    monkeypatch.setitem(TABLE, "w", np.where(np.arange(ROWS) % 5 == 0, -1., 1.))
    p = pages("negative", {"0": [_figure("a", "hw_0")]})
    assert p.js("() => Y.tab.look_up('statistics.central').used") is False and p.errors == []


def test_s2_the_title_of_y_and_a_text_of_the_user(pages):
    """<y> becomes median(y); a text of the tab "Labels" stays; Reset brings the old one."""
    p = pages("title", {"0": [_figure("a", style=None)]})
    title = "() => Y.figure('a').labels.models.filter(m => m[1] == 'ylabel').map(m => m[0].axis_label ?? m[0].text)[0]"
    assert p.js(title) == "&lt;y&gt;"
    p.choose("statistics.central", "median")
    assert p.js(title) == "median(y)"
    p.js("() => Y.tab.set_labels('a', {ylabel: 'mine'})")
    p.choose("statistics.central", "mean")
    assert p.js(title) == "mine"
    p.js("() => Y.tab.set_labels('a', {})")
    assert p.js(title) == "&lt;y&gt;"


# ------------------------------------------------------------------ s3: the place of the box

def _inside(p, name):
    """Every box is inside its plot; returns what was drawn."""
    drawn = p.js(BOXES)[name]
    size = p.js("n => Y.figure(n).grid.look.cells.flat().map(c => [c.inner_width, c.inner_height])", name)
    for b, (w, h) in zip(drawn, size):
        assert b["left"] >= 0 and b["top"] >= 0 and b["left"] + b["width"] <= w + 1 and b["top"] + b["height"] <= h + 1, (b, w, h)
    return drawn


def test_s3_corners_and_small_plots(pages):
    p = pages("place", {"0": [_figure("a", style={"stats.show": True})]}, 300)
    w, h = p.js("() => { const c = Y.figure('a').grid.look.cells[0][0]; return [c.inner_width, c.inner_height] }")
    assert h > 200
    for place in ("upper left", "upper right", "lower left", "lower right"):
        p.choose("stats.position", place)
        b = _inside(p, "a")[0]
        assert b["pt"] == 10 and b["lines"] == _of_kind("profile", TABLE)[0][:3]
        assert abs((b["top"] if "upper" in place else h - b["top"] - b["height"]) + .3 * b["pt"] * 4 / 3 - .05 * h) < 1.5
        assert (b["left"] < w / 4) == ("left" in place)
    for height in (100, 50, 30):
        p.choose("page.max_plot_height", height)
        b = _inside(p, "a")[0]
        assert b["pt"] >= 7
    assert b["lines"] == ["N = " + b["lines"][0][4:]] or b["lines"][-1] == "...", "what does not fit is said"
    p.choose("stats.fields", ["n", "mean_x", "mean_y", "std_x", "std_y", "corr"])
    assert _inside(p, "a")[0]["lines"][0].startswith("N = ") and p.errors == []


@pytest.mark.parametrize("place", ["upper right", "lower left"])
def test_s3_a_legend_in_the_same_corner(pages, place):
    """The box stands beside the legend, not on it."""
    p = pages(f"legend {place}", {"0": [_figure("a", style={"stats.show": True, "stats.position": place, "legend.loc": place}, legend="inside")]}, 300)
    legend = p.js("""() => { let out = null; const seen = v => { if (v.model.type == "Legend" && v.bbox.height > 0 && out == null) { const f = v.plot_view.frame.bbox
            out = [v.bbox.top - f.top, v.bbox.bottom - f.top] }
        for (const w of [...(v.child_views ?? []), ...(v.renderer_views?.values() ?? [])]) seen(w) }
      Object.values(Bokeh.index).forEach(seen); return out }""")
    b = _inside(p, "a")[0]
    assert b["top"] >= legend[1] if place == "upper right" else b["top"] + b["height"] <= legend[0]
    p.choose("legend.position", "above")
    c = _inside(p, "a")[0]
    assert c["top"] < b["top"] - 5 if place == "upper right" else c["top"] > b["top"] + 5


def test_s3_a_legend_that_comes_and_changes(pages):
    """The page puts the legend inside, moves it and changes fonts and height: no box gets lost."""
    p = pages("legend later", {"0": [_figure("a", style={"stats.show": True, "stats.fields": ["n"]})]}, 300)
    top = _inside(p, "a")[0]["top"]
    changes = [("legend.position", "inside"), ("legend.loc", "lower left"), ("stats.position", "lower left"), ("legend.facet_fontsize", 12), ("page.max_plot_height", 200),
               ("legend.facet_fontsize", 6), ("page.max_plot_height", 320), ("legend.loc", "upper left"), ("stats.position", "upper left"), ("legend.position", "above")]
    for name, value in changes:
        p.choose(name, value)
        drawn = _inside(p, "a")
        assert len(drawn) == 4 and all(b["lines"][0].startswith("N = ") for b in drawn), (name, value)
        if name == "stats.position":
            assert (b := drawn[0])["top"] > 50 and b["left"] < 60, (name, value)
    assert abs(drawn[0]["top"] - top) < 3 and p.errors == []


def test_s3_a_long_name_ends_with_dots(pages):
    long = "a very long name of a selection that is much wider than its plot"
    p = pages("long", {"0": [_figure("a", selection_vector=["low", "high"], selection_labels=[long, "b"], style={"stats.show": True, "stats.fields": ["n"]})]})
    lines = _inside(p, "a")[0]["lines"]
    assert lines[0].endswith("...") and lines[0][:10] == long[:10] and lines[2] == "b:"


# ------------------------------------------------------------------ s4: nothing is calculated that is not seen

def test_s4_hidden_boxes_and_closed_tabs_calculate_nothing(pages):
    p = pages("idle", {"0": [_figure("a", style=None)], "1": [_figure("b", "hz_0")]})
    count = "() => ['a', 'b'].map(n => Y.figure(n).statistics.calculated)"
    assert p.js(count) == [0, 0], "a hidden box; a closed tab"
    _cut(p, .7)
    assert p.js(count) == [0, 0]
    p.choose("stats.show", True)
    assert p.js(count) == [1, 0], "once for all plots of the grid"
    for name, value in (("stats.fontsize", 12), ("stats.position", "lower left"), ("profile.markersize", 9), ("stats.alpha", .5)):
        p.choose(name, value)
    assert p.js(count) == [1, 0], "a change of the look is no new calculation"
    p.open(1)
    assert p.js(count) == [1, 1]
    _cut(p, .6)
    assert p.js(count) == [1, 2], "one for a cut"
    p.open(0)
    assert p.js(count) == [2, 2] and _lines(p, "a") == [_expected(e, "y", fields=["n", "mean", "std"]) for e in _plots(TABLE[TABLE["cut"] <= .6])]
    cells = "() => [...Y.figure('a').statistics.curves[0].profile.source._row_cells.keys()].length"
    before = p.js(cells)
    p.choose("stats.show", False)
    assert p.js(cells) == before - 1, "the memory of a hidden box is given back"
    _cut(p, 1)
    assert p.js(count) == [2, 2] and p.errors == []


def test_s4_the_numbers_follow_the_plots_not_the_bins(pages):
    """The box starts no calculation of a histogram."""
    p = pages("bins", {"0": [_figure("a", style=None)]})
    p.js("() => { const h = Y.figure('a').statistics.curves[0].profile; window.n = 0; const f = h.update.bind(h); h.update = () => { window.n++; return f() } }")
    p.choose("stats.show", True), p.choose("stats.fields", ALL[:5])
    assert p.js("() => window.n") == 0


# ------------------------------------------------------------------ s5: the tab

@pytest.fixture
def demo(pages):
    p = pages("demo", {"1": [_figure("a", style=None)], "2": [_figure("b", "hz_0", style=None)], "3": [_figure("c", "hc", "bin_count", style=None)]})
    yield p
    p.js("() => { Y.tab.value = '{}' }")
    p.open(0)


def _tab(p, title):
    p.page.locator(".bk-tab", has_text=title).first.click()
    p.settle()


def test_s5_as_a_user(demo):
    """The controls of the tab; the two tabs show the same value of a setting that both have."""
    _tab(demo, "Statistics")
    page = demo.page
    names = page.locator(".ri-control:visible").evaluate_all("l => l.map(e => e.dataset.name)")
    assert names == ["statistics.central", "statistics.error", "profile.error_bars", "statistics.quantiles", "quantile.mode", "statistics.min_entries", "stats.show"]
    page.get_by_role("tab", name="Statistics box").click()
    assert page.locator("[data-name='stats.fields']:visible select").is_disabled(), "no box, no numbers of it"
    page.get_by_role("tab", name="Main").click()
    page.locator("[data-name='statistics.central']:visible select").select_option(label="median")
    page.locator("[data-name='stats.show']:visible select").select_option(label="shown")
    demo.settle()
    assert demo.state() == {"a": {"stats.show": True, "statistics.central": "median"}} and _boxes(demo, "a")[0][0].startswith("N = ")
    _tab(demo, "Style")
    page.get_by_role("tab", name="Statistics box").click()
    assert page.locator("[data-name='stats.show']:visible select").evaluate("e => e.selectedOptions[0].text") == "shown"
    page.get_by_role("button", name="Reset").locator("visible=true").click()
    demo.settle()
    assert demo.state() == {"a": {"statistics.central": "median"}}, "Reset of the style leaves the statistics"
    _tab(demo, "Statistics")
    page.locator("[data-name='profile.error_bars']:visible select").select_option(label="hidden")
    demo.settle()
    assert page.locator("[data-name='statistics.error']:visible select").is_disabled(), "no error bars, no kind of them"
    page.get_by_role("button", name="Apply to all tabs").locator("visible=true").click()
    demo.settle()
    assert demo.state() == {n: {"profile.error_bars": False, "statistics.central": "median"} for n in "ab"}
    page.get_by_role("button", name="Reset").locator("visible=true").click()
    demo.settle()
    assert demo.state() == {"b": {"profile.error_bars": False, "statistics.central": "median"}} and demo.errors == []


def test_s5_a_small_window(demo):
    """At 800 px all controls stay in the window and do not cover each other."""
    page = demo.page
    _tab(demo, "Statistics")
    page.set_viewport_size({"width": 800, "height": 600})
    try:
        demo.settle()
        boxes = page.locator(".ri-statistics select, .ri-statistics input, .ri-statistics .ri-right button").evaluate_all(
            "x => x.map(e => { const b = e.getBoundingClientRect(); return [b.left, b.right, b.bottom] })")
        assert len(boxes) == 9 and all(0 <= b[0] and b[1] <= 800 and b[2] <= 600 for b in boxes), boxes
        row = sorted(b[:2] for b in boxes[:7])
        assert all(a[1] <= b[0] + .5 for a, b in zip(row, row[1:])), row
    finally:
        page.set_viewport_size({"width": 1300, "height": 900})
        demo.settle()


def test_s5_a_state_comes_back_and_wrong_values_are_told(demo):
    demo.choose("statistics.central", "median"), demo.choose("statistics.error", "std"), demo.choose("stats.show", True)
    demo.choose("stats.fields", ["n", "median", "mad"])
    picture, saved = demo.picture(), demo.js("() => Y.tab.complete()")
    assert {"statistics.central", "statistics.error", "stats.show", "stats.alpha"} <= set(json.loads(saved)["a"])
    demo.restore({})
    assert _differ(demo.picture(), picture) > 500
    demo.restore(saved)
    assert _differ(demo.picture(), picture) == 0 and demo.message() == ""
    demo.restore({"a": {"statistics.central": "mode", "stats.show": "hidden", "statistics.error": "std"}, "c": {"statistics.central": "median"}})
    assert demo.state() == {"a": {"statistics.error": "std"}}
    assert all(w in demo.message() for w in ("statistics.central", "stats.show", "c: this figure does not use"))


def test_s5_a_wrong_name_is_refused_in_python(tmp_path):
    with pytest.raises(ValueError, match="stats.fields"):
        _write(tmp_path / "x.html", {"0": [_figure("a", style={"stats.fields": ["n", "mode"]})]})


def test_s5_without_the_tab(pages):
    """The style alone draws the box; without it no model is made."""
    p = pages("style only", {"0": [_figure("a")], "1": [_figure("b", "hz_0", style=None)]}, style_controls=False)
    got = p.js("() => T.M().filter(m => m.type == 'PlotStatistics').map(s => [s.name, [0, 1, 2, 3].map(i => s.lines(i))])")
    assert got == [["a/statistics", _of_kind("profile", TABLE)]] and p.errors == []


def test_s5_the_time_of_a_million_rows(pages, monkeypatch):
    """The box of one million rows: a small part of the time of a cut. Measured here; the limit is ten times larger."""
    big = pd.concat([TABLE] * 200, ignore_index=True)
    monkeypatch.setattr(f"{__name__}.TABLE", big)
    p = pages("big", {"0": [_figure("a", style={"stats.show": True})]}, snapshots=None)
    time = "() => { const s = Y.figure('a').statistics; s.lines(0); s._texts = null; const t = performance.now(); s.lines(0); return performance.now() - t }"
    times = [p.js(time)]
    p.choose("stats.fields", ["n", "median", "mad"])
    times.append(p.js(time))
    print("STATISTICS_1M_ROWS_MS mean and spread, median and MAD:", [round(t) for t in times])
    assert times[0] < 400 and times[1] < 1500
    p.choose("stats.show", False), p.choose("statistics.quantiles", [.16, .5, .84])
    time = "a => { const q = Y.figure('a').quantiles.profiles[0]; q.quantile_algorithm = a; q._forget_quantiles(); const t = performance.now(); q.get_column('quantile_0'); return performance.now() - t }"
    p.js(time, "exact")
    times = [p.js(time, "exact"), p.js(time, "counted")]
    print("QUANTILES_1M_ROWS_MS three levels, exact and counted:", [round(t) for t in times])
    assert max(times) < 3000


# ------------------------------------------------------------------ q: quantiles, minimum of entries, exact or counted

LEVELS = {1: [.5], 2: [.16, .84], 3: [.16, .5, .84], 4: [.025, .16, .84, .975]}
UNEVEN = [.1, .5, .7, .8]
FOUR_PAIRS = [.05, .15, .25, .35, .5, .65, .75, .85, .95]
NEAR = [.3, .3000000001, .6999999999, .7]                     # two levels that are not one, with texts of their own


@pytest.mark.parametrize("grouped", [True, False])
@pytest.mark.parametrize("mode", ["auto", "band", "nested_band", "discrete", "error_bars"])
@pytest.mark.parametrize("levels", [*LEVELS.values(), UNEVEN, [.1, .8], [.2], FOUR_PAIRS, NEAR])
def test_q1_the_form_of_the_quantiles(kinds, levels, mode, grouped):
    """Python and the page decide the same; "auto" is dfdraw's rule; a form that does not fit is drawn as "auto"."""
    from RootInteractive.InteractiveDrawing.bokeh.GridQuantiles import quantileEntries, quantileLayout
    dashes = [[3.7, 1.6], [6.4, 1.6, 1, 1.6], [1, 1.65]]
    python = [quantileLayout(levels, mode, grouped), quantileEntries(levels, mode, grouped, dashes, 2.5)]
    page = kinds.js("([l, m, g, d]) => { const Q = Y.figure('profile').quantiles.constructor; return [Q.layout_of(l, m, g), Q.entries_of(l, m, g, d, 2.5)] }",
                    [levels, mode, grouped, dashes])
    assert page == python
    out, auto = python[0], quantileLayout(levels, "auto", grouped)
    assert out["fits"] or {**out, "fits": True} == auto
    assert bool(out["lines"]) != bool(out["pairs"]), "something is always drawn"
    shown = [*out["lines"], *(q for pair in out["pairs"] + out["left_out"] for q in pair)]
    assert set(shown) == set(levels) - ({.5} if out["pairs"] else set()), "every level is drawn or named as left out"
    assert len({e["label"] for e in python[1]}) == len(python[1]), "two levels, two names"
    if mode == "auto":
        dfdraw = pytest.importorskip("dfextensions.dfdraw.plots.profile")
        want = dfdraw._detect_quantile_mode(levels)
        assert out["form"] == {"nested_band": "band", "error_bars": "band" if grouped else "error_bars"}.get(want, want)


QUANTILES = {"lines": ([.16, .5, .84], "discrete"), "one line": ([.3], "discrete"), "area": ([.16, .84], "band"), "areas": ([.025, .16, .5, .84, .975], "band"),
             "auto": ([.1, .5, .9], "auto")}


def test_q2_the_choice_is_the_same_as_in_python(pages):
    """Levels and form chosen on the page: the picture of the same options in Python. From no quantiles, and from other ones."""
    q = pages("quantiles in python", {k: [_figure(k, style=None, quantiles=v, quantile_mode=m)] for k, (v, m) in QUANTILES.items()}, 300, snapshots=None)
    p = pages("quantiles on the page", {"0": [_figure("a", style=None)]}, 300, snapshots=None)
    wanted = []
    for i in range(len(QUANTILES)):
        q.open(i)
        wanted.append(q.picture())
    assert min(_differ(a, b) for i, a in enumerate(wanted) for b in wanted[:i]) > 100
    plain = p.picture()
    for (levels, mode), want in zip(QUANTILES.values(), wanted):
        p.choose("statistics.quantiles", levels), p.choose("quantile.mode", mode)
        assert _differ(p.picture(), want) <= 20, (levels, mode)
        assert _differ(p.picture(), plain) > 100
    q.open(0)
    q.choose("statistics.quantiles", [.025, .16, .5, .84, .975]), q.choose("quantile.mode", "band")
    assert _differ(q.picture(), wanted[3]) <= 20
    q.js("() => Y.tab.reset()"), q.settle()
    assert _differ(q.picture(), wanted[0]) <= 20
    p.js("() => Y.tab.reset()"), p.settle()
    assert _differ(p.picture(), plain) == 0
    assert p.errors == q.errors == []


def test_q2_without_groups_and_with_a_legend_inside(pages):
    """Error bars from one level to the other; the legend of the levels is above the plots, also where that of the groups is inside."""
    more = {"group_by": None, "group_shown": None, "source": "hg_0"}
    tabs = {"0": [_figure("bars", style=None, quantiles=[.16, .84], quantile_mode="error_bars", **more)], "1": [_figure("a", style=None, **more)],
            "2": [_figure("in", style=None, quantiles=[.16, .84], legend="inside")], "3": [_figure("b", style=None, legend="inside")]}
    p = pages("quantiles without groups", tabs, 300, snapshots=None)
    for i, levels in ((0, None), (2, None)):
        p.open(i)
        want = p.picture()
        p.open(i + 1)
        assert _differ(p.picture(), want) > 100
        p.choose("statistics.quantiles", [.16, .84])
        if i == 0:
            p.choose("quantile.mode", "error_bars")
        assert _differ(p.picture(), want) <= 20, i
        titles = [g["title"] for g in p.js("n => Y.figure(n).description.legends", "a" if i == 0 else "b")]
        assert titles == ["Quantiles"]
    p.choose("legend.position", "none")
    assert p.js("() => Y.figure('b').description.legends") == []
    p.choose("legend.position", "above")
    assert len(p.js("() => Y.figure('b').description.legends")) == 2 and p.errors == []


@pytest.mark.parametrize("groups", [{}, {"group_by": None, "group_shown": None, "source": "hg_0"}])
def test_q2_the_opacity_and_the_line_width(pages, groups):
    """The settings of the style act on the quantiles as in Python."""
    name = "quantile.band.alpha" + ("" if groups else "_grouped")
    tabs = {"0": [_figure("a", style={name: .7, "lines.linewidth": 4}, quantiles=[.16, .84], quantile_mode="band", **groups)],
            "1": [_figure("b", style={"lines.linewidth": 4}, quantiles=[.3, .84], **groups)],
            "2": [_figure("c", style=None, quantiles=[.16, .84], quantile_mode="band", **groups)]}
    p = pages(f"quantile style {len(groups)}", tabs, 300, snapshots=None)
    wanted = []
    for i in range(2):
        p.open(i)
        wanted.append(p.picture())
    p.open(2)
    p.choose(name, .7), p.choose("lines.linewidth", 4)
    assert _differ(p.picture(), wanted[0]) <= 20
    p.choose("statistics.quantiles", [.3, .84]), p.choose("quantile.mode", "discrete")
    assert _differ(p.picture(), wanted[1]) <= 20
    assert p.errors == []


def _quantiles(p, name, cell=0):
    """What is drawn in one plot: {level: [curve][group][bins]}."""
    return p.js("""([n, i]) => { const f = Y.figure(n), q = f.quantiles, m = [...T.M()].filter(m => m.type == 'QuantileCurves' && m.quantiles === q)[i]
      return q.levels.map(l => m.curves.map(c => Array.from(c.source.get_column('quantile_' + q.profiles[c.curve].quantiles.indexOf(l)), v => Number.isFinite(v) ? v : null))) }""", [name, cell])


def test_q3_the_numbers_are_those_of_numpy(pages):
    """After cuts, for each group and selection; the range of Y contains all that is drawn."""
    p = pages("quantile numbers", {"0": [_figure("a", style=None, selection_vector=["low", None], quantiles=[.05, .95])], "1": [_figure("b", style=None)]})
    edges = np.linspace(-1, 1, 9)
    for high in (1, .5):
        _cut(p, high)
        p.choose("statistics.quantiles", [.01, .3, .99])
        got = _quantiles(p, "a", 1)
        d = TABLE[(TABLE.side == 1) & (TABLE["cut"] <= high) & (TABLE.y >= 0) & (TABLE.y <= 2)]
        for level, of_level in zip([.01, .3, .99], got):
            for n, values in enumerate(of_level):
                k, v = divmod(n, 2)
                e = d[(d.q >= -3 + 2 * k) & (d.q < -1 + 2 * k)]
                e = e if v else e[e.low == 1]
                want = [e.y[(e.x >= a) & (e.x < b)].quantile(level) for a, b in zip(edges, edges[1:])]
                assert np.allclose([np.nan if x is None else x for x in values], want, equal_nan=True, rtol=1e-12), (high, level, k, v)
        low, high_ = p.js("() => { const r = Y.figure('a').grid.look.cells[0][0].y_range; return [r.start, r.end] }")
        shown = [x for c in range(4) for l in _quantiles(p, "a", c) for of in l for x in of if x is not None]
        assert low <= min(shown) and max(shown) <= high_
    _cut(p, 1)
    p.choose("statistics.quantiles", [])
    assert p.js("() => { const r = Y.figure('a').grid.look.cells[0][0].y_range; return r.end - r.start }") < high_ - low, "without quantiles the range is that of the points"
    assert p.errors == []


def test_q3_a_hidden_group_has_no_quantiles(pages):
    """Without a shown group nothing of the quantiles is drawn: the picture is that without levels (the legends are hidden for it)."""
    p = pages("hidden groups", {"0": [_figure("a", style=None)]}, snapshots=None)
    p.choose("legend.position", "none")
    _groups(p, [])
    empty = p.picture()
    for mode in ("discrete", "band"):
        p.choose("statistics.quantiles", [.16, .84]), p.choose("quantile.mode", mode)
        assert _differ(p.picture(), empty) == 0, mode
    _groups(p, [1])
    assert _differ(p.picture(), empty) > 100 and p.errors == []


def test_q4_nothing_is_calculated_without_a_level(pages):
    """No level, or a closed tab: no quantile is calculated. A level that no figure asks for goes; the columns of Python keep their numbers."""
    p = pages("quantiles idle", {"0": [_figure("a", "hm_0", "quantile_1", style=None)], "1": [_figure("b", style=None)], "2": [_figure("c", "hm_0", style=None)]}, snapshots=None)
    count = """() => { if (window.calls == null) { window.calls = {}; for (const n of ['a', 'b']) { const h = Y.figure(n).quantiles.profiles[0], f = h.update_quantiles.bind(h)
        window.calls[n] = 0; h.update_quantiles = () => { window.calls[n]++; return f() } } } return [window.calls.a, window.calls.b] }"""
    p.js(count)
    p.open(1)
    _cut(p, .9)
    assert p.js(count)[1] == 0, "the mean needs no quantile"
    p.choose("statistics.quantiles", [.2, .8])
    assert p.js(count)[1] == 1
    p.open(2)
    _cut(p, .8)
    assert p.js(count)[1] == 1, "its tab is closed"
    of = "() => Y.figure('a').quantiles.profiles[0].quantiles"
    assert p.js(of) == [.25, .5]
    p.choose("statistics.quantiles", [.1, .5, .9])
    assert p.js(of) == [.25, .5, .1, .9]
    p.choose("statistics.quantiles", [.3])
    assert p.js(of) == [.25, .5, .3]
    _cut(p, 1)
    assert p.errors == []


def test_q5_minimum_of_entries(pages):
    """The same as min_entries in Python, for several numbers; together with the figure's own filter; a parameter keeps its own control."""
    more = [{"name": "least", "value": 3, "range": [0, 10]}]
    q = pages("least in python", {str(n): [_figure(f"m{n}", style=None, min_entries=n)] for n in (0, 30, 60)}, 300, snapshots=None)
    p = pages("least on the page", {"0": [_figure("a", style=None)], "1": [_figure("b", style=None, min_entries="least", filter="count > 40")],
                                    "2": [_figure("c", style=None, filter="count > 40", min_entries=5)]}, 300, more=more, widgets=[["slider", ["least"]]], snapshots=None)
    wanted = []
    for i in range(3):
        q.open(i)
        wanted.append(q.picture())
    assert _differ(wanted[0], wanted[1]) > 100 and _differ(wanted[1], wanted[2]) > 100
    for n, want in zip((0, 30, 60), wanted):
        p.choose("statistics.min_entries", n)
        assert _differ(p.picture(), want) <= 20, n
    p.open(1)
    shown = p.js("() => [Y.tab.look_up('statistics.min_entries').used, Y.figure('b').hints]")
    assert shown == [False, {"statistics.min_entries": "parameter least"}]
    p.open(2)
    rows = "() => [...T.M()].find(m => m.type == 'DownsamplerCDS' && m.name == 'c rows of hy_0').get_column('count')"
    assert min(p.js(rows)) > 40
    p.choose("statistics.min_entries", 60)
    least = min(p.js(rows))
    assert least >= 60
    p.choose("statistics.min_entries", int(least))
    assert min(p.js(rows)) == least, "a point with exactly so many rows is drawn"
    assert p.errors == []


def test_q6_exact_or_counted(pages):
    """Counted: the first plot says how exact it is; figures with the same profile change together."""
    p = pages("counted", {"0": [_figure("a", "hs_0", style=None, quantiles=[.1, .9])], "1": [_figure("b", "hs_0", style=None)], "2": [_figure("c", "hz_0", style=None)]})
    text = "() => T.M().filter(m => m.type == 'QuantileCurves' && m.first && m.name.startsWith('a/')).map(m => m.counted_text)[0]"
    exact = _quantiles(p, "a")
    assert p.js(text) == ""
    p.choose("statistics.algorithm", "counted")
    counted = _quantiles(p, "a")
    assert p.js(text) == "counted, exact to 0.04"
    away = [abs(a - b) for x, y in zip(exact, counted) for u, v in zip(x, y) for a, b in zip(u, v) if a is not None]
    assert 0 < max(away) <= .04
    assert p.state() == {n: {"statistics.algorithm": "counted"} for n in "ab"}, "b reads the same profile, c another one"
    p.restore({"a": {"statistics.algorithm": "exact"}, "b": {"statistics.algorithm": "counted"}})
    assert p.state() == {n: {"statistics.algorithm": "exact"} for n in "ab"} and "b: exact, as a, because they have common histograms" in p.message()
    assert _quantiles(p, "a") == exact and p.js(text) == ""
    p.open(1)
    assert p.js("() => Y.tab.look_up('statistics.algorithm').used") is False, "no quantile is drawn"
    assert p.errors == []


def test_q7_typed_text(demo):
    """The fields of the tab: any order and separator; a wrong text is told and changes nothing; a form that does not fit is told."""
    _tab(demo, "Statistics")
    field = demo.page.locator("[data-name='statistics.quantiles']:visible input")

    def type_(text, at=None):
        (at or field).fill(text)
        (at or field).press("Enter")
        demo.settle()
    type_("0.84; .16 0.5")
    assert demo.state() == {"a": {"statistics.quantiles": [.16, .5, .84]}} and field.input_value() == "0.16, 0.5, 0.84"
    for wrong in ("0.5, 1", "16, 84", "a", "0", ", ".join(f"0.{i}1" for i in range(1, 10)) + ", 0.99"):
        type_(wrong)
        assert demo.state() == {"a": {"statistics.quantiles": [.16, .5, .84]}} and "numbers between 0 and 1" in demo.page.locator(".ri-statistics .ri-message:visible").inner_text()
    type_("0.2")
    demo.page.locator("[data-name='quantile.mode']:visible select").select_option(label="areas")
    demo.settle()
    assert "drawn as lines" in demo.page.locator(".ri-statistics .ri-message:visible").inner_text()
    type_("")
    assert demo.state() == {"a": {"quantile.mode": "band"}}
    least = demo.page.locator("[data-name='statistics.min_entries']:visible input")
    type_("7", least)
    assert demo.state()["a"]["statistics.min_entries"] == 7
    type_("2.5", least)
    assert demo.state()["a"]["statistics.min_entries"] == 7 and demo.errors == []


def test_q8_a_state_and_wrong_values(demo):
    demo.choose("statistics.quantiles", [.16, .84]), demo.choose("quantile.mode", "band"), demo.choose("quantile.band.alpha_grouped", .5)
    demo.choose("statistics.min_entries", 12)
    picture, saved = demo.picture(), demo.js("() => Y.tab.complete()")
    demo.restore({})
    assert _differ(demo.picture(), picture) > 500
    demo.restore(saved)
    assert _differ(demo.picture(), picture) == 0 and demo.message() == ""
    demo.restore({"a": {"statistics.quantiles": [.84, .16], "statistics.min_entries": -1, "quantile.mode": "lines"}, "b": {"statistics.quantiles": [.5]}})
    assert demo.state() == {"b": {"statistics.quantiles": [.5]}}
    assert all(w in demo.message() for w in ("statistics.quantiles", "statistics.min_entries", "quantile.mode"))


@pytest.mark.parametrize("options, words", [({"quantiles": [16, 84]}, "between 0 and 1"), ({"quantiles": .5}, "a list"), ({"quantiles": [.5], "quantile_mode": "lines"}, "quantile_mode"),
                                            ({"quantiles": [.5], "source": "hc"}, "need a profile")])
def test_q9_wrong_options_are_refused_in_python(tmp_path, options, words):
    figure = _figure("a", options.get("source", "hy_0"), "bin_count" if "source" in options else "mean", style=None)
    figure[2].update(options)
    with pytest.raises(ValueError, match=words):
        _write(tmp_path / "x.html", {"0": [figure]})


def test_q9_without_the_tab(pages):
    """The options alone draw the quantiles, as with the tab."""
    a, b = [pages(f"only quantiles {on}", {"0": [_figure("a", style=None, quantiles=[.16, .5, .84])]}, 300, snapshots=None, style_controls=on) for on in (False, True)]
    first = "() => T.M().filter(m => m.type == 'QuantileCurves').length"
    assert a.js(first) == b.js(first) == 4
    crop = lambda p: p.page.locator(".bk-Figure").first.screenshot()
    import io
    from PIL import Image, ImageChops
    x, y = (Image.open(io.BytesIO(crop(p))).convert("RGB") for p in (a, b))
    assert x.size == y.size and ImageChops.difference(x, y).getbbox() is None and a.errors == []


# ------------------------------------------------------------------ r: the corrections after the review

def test_r1_the_box_with_facets_and_groups_exchanged(pages, monkeypatch):
    """Each curve is counted with the axes of its own histogram: all numbers, also those of X and the correlation; after a cut and with a hidden group.
    Another axis as X of the second histogram is refused in Python."""
    import sys
    side = ("side", 4, [-.5, 3.5])
    monkeypatch.setattr(sys.modules[__name__], "HISTOGRAMS", [_histogram("hy", "y", X, side, Q), _histogram("hp", "z", X, Q, side), _histogram("hx", "z", side, X, Q)])
    p = pages("exchanged", {"0": [_figure("a", ["hy_0", "hp_0"])]}, 300)
    want = lambda d: [["y:", *_expected(e, "y"), "z:", *_expected(e, "z")] for e in _plots(d)]
    assert _lines(p, "a") == want(TABLE)
    _cut(p, .8), _groups(p, [0, 2])
    assert _lines(p, "a") == want(TABLE[(TABLE["cut"] <= .8) & ((TABLE.q < -1) | (TABLE.q >= 1))]) and p.errors == []
    with pytest.raises(ValueError, match="X axis|one X"):
        pages("another X", {"0": [_figure("a", ["hy_0", "hx_0"])]})


EXACT = "statistics.algorithm"
USED = "() => Object.fromEntries(Y.tab.figures.map(f => [f.name, [Y.tab.style_of(f.name)['statistics.algorithm'], ...f.quantiles.profiles.map(p => p.quantile_algorithm)]]))"
SAVE = "() => JSON.parse(JSON.stringify(T.M().find(m => m.type == 'PageStates').capture()))"
BACK = "async c => { const r = await T.M().find(m => m.type == 'PageStates').restore({name: 'x', controls: c.controls ?? c}); return {failed: r.failed, problems: r.problems} }"


@pytest.mark.parametrize("order", ["acb", "bca", "cab"])
def test_r2_figures_connected_by_histograms(pages, order):
    """a reads y, c reads z, b reads both: always one way of calculation for all three. For every state: what is stored is what is used; whoever gets
    another value than the state says is named; the same state again changes nothing; a snapshot gives it back without a word. d is alone."""
    figures = {"a": _figure("a", quantiles=[.2, .8], style=None), "b": _figure("b", ["hy_0", "hz_0"], quantiles=[.2, .8], style=None), "c": _figure("c", "hz_0", quantiles=[.2, .8], style=None),
               "d": _figure("d", "hs_0", quantiles=[.2, .8], style=None)}
    p = pages(f"connected {order}", {k: [figures[k]] for k in order + "d"})
    for given in ({"a": "counted"}, {"b": "counted"}, {"c": "counted"}, {"a": "counted", "b": "exact", "c": "exact"}, {"c": "exact", "a": "automatic"}, {k: "counted" for k in "abc"},
                  {k: "exact" for k in "abcd"}, {"d": "counted"}, {}):
        p.restore({k: {EXACT: v} for k, v in given.items()})
        value = next((given[k] for k in order if k in given), "automatic")
        used = {**{k: value for k in "abc"}, "d": given.get("d", "automatic")}
        assert p.js(USED) == {k: [v] * (3 if k == "b" else 2) for k, v in used.items()}, given
        assert p.state() == {k: {EXACT: v} for k, v in used.items() if v != "automatic"}
        told = {k for k in "abc" if given.get(k, "automatic") != value}
        message = p.message()
        assert (message == "") == (not told) and all(k in message.split(":")[1] for k in told), (given, message)
        saved = p.js(SAVE)
        for _ in range(2):
            p.restore({})
            assert p.js(BACK, saved) == {"failed": False, "problems": []}
            p.settle()
            assert p.js(USED) == {k: [v] * (3 if k == "b" else 2) for k, v in used.items()} and p.js(SAVE)["controls"]["styles"] == saved["controls"]["styles"]
    assert p.errors == []


def _near(got, want):
    return np.allclose([[np.nan if x is None else x for x in row] for row in got], want, equal_nan=True, rtol=1e-12, atol=1e-12)


def _numpy(d, levels, side=1):
    """[level][group][bin of X] of one plot."""
    d, edges = d[(d.side == side) & (d.y >= 0) & (d.y <= 2)], np.linspace(-1, 1, 9)
    return [[[d.y[(d.q >= -3 + 2 * k) & (d.q < -1 + 2 * k) & (d.x >= a) & (d.x < b)].quantile(q) for a, b in zip(edges, edges[1:])] for k in range(3)] for q in levels]


def test_r3_two_figures_with_other_levels_on_one_profile(pages):
    """Each figure draws its own levels after every action: changes while the other tab is closed, a cut, Reset, "Apply to all tabs", a snapshot, the replay
    of the log. The numbers are those of pandas."""
    p = pages("two with other levels", {k: [_figure(k, style=None)] for k in "ab"})
    levels, high = {"a": [], "b": []}, 1

    def check(what):
        for i, k in enumerate("ab"):
            p.open(i)
            assert p.js("n => Y.figure(n).quantiles.levels", k) == levels[k], (what, k)
            assert all(_near(g, w) for g, w in zip(_quantiles(p, k, 1), _numpy(TABLE[TABLE["cut"] <= high], levels[k]))), (what, k)

    def act(what, tab, given):
        p.open(tab)
        p.choose("statistics.quantiles", given)
        levels["ab"[tab]] = given
        check(what)
    act("a", 0, [.2, .8]), act("b, a is closed", 1, [.1, .5])
    _cut(p, .5)
    high = .5
    check("a cut")
    act("a again", 0, [.3])
    saved = p.js(SAVE)
    p.open(1), p.js("() => Y.tab.reset()"), p.settle()
    levels["b"] = []
    check("Reset of b")
    p.open(0), p.js("() => Y.tab.apply_to_all()"), p.settle()
    levels["b"] = [.3]
    check("Apply to all tabs")
    assert p.js(BACK, saved) == {"failed": False, "problems": []}
    p.settle()
    levels["b"] = [.1, .5]
    check("the snapshot")
    p.page.wait_for_timeout(450)
    log = p.js("() => JSON.stringify(T.M().find(m => m.type == 'PagePerformance').log.file())")
    act("later", 1, [.9])
    out = p.js("async t => { const L = T.M().find(m => m.type == 'PagePerformance').log; L.load(t); const o = await L.replay(0); return o.differs }", log)
    p.settle()
    levels["b"] = [.1, .5]
    assert out == []
    check("the replay")
    assert p.errors == []


def _weighted(v, w, q):
    """The smallest value with at least the part q of the weights at or below it, counted by hand."""
    order = np.argsort(v, kind="stable")
    v, w = np.asarray(v)[order], np.asarray(w)[order]
    return next(float(x) for x, below in zip(v, np.cumsum(w)) if below >= q * w.sum() - 1e-12)


def test_r4_weights_and_the_minimum_of_entries(pages, monkeypatch):
    """One X bin with one row of weight 100, one with two rows of unequal weights, one with rows of weight 0, missing and infinite: only the last have no rows.
    The minimum counts rows, not weights: point and quantiles go together and come back; the box stays. A weighted histogram has a box too."""
    import sys
    rows = [(-.9, 1., 100.), (-.6, .5, 1.), (-.6, 1.5, 3.), (-.4, .2, 0.), (-.4, .4, np.nan), (-.4, .6, np.inf), (.1, .3, 2.), (.1, .9, 1.), (.1, 1.2, 2.), (.1, 1.9, np.nan)]
    d = pd.DataFrame(rows, columns=["x", "y", "w"]).assign(q=0., side=0., cut=.5, z=1.)
    here = sys.modules[__name__]
    monkeypatch.setattr(here, "TABLE", d)
    monkeypatch.setattr(here, "HISTOGRAMS", [_histogram("hw", "y", X, SIDE, Q, weights="w"), _histogram("hcw", None, X, SIDE, Q, weights="w")])
    levels, grid = [.16, .5, .84], {k: v for k, v in GRID.items() if k not in ("visualization_type", "error")}
    p = pages("unequal weights", {"0": [_figure("a", "hw_0", quantiles=levels)],
                                  "1": [[["bin_center_0"], ["bin_count"], {**grid, "source": "hcw", "name": "h", "style": BOX}]]}, 300)
    good = d[np.isfinite(d.w) & (d.w != 0)]
    box = [*_expected(good, "y"), "without weights"]
    edges = np.linspace(-1, 1, 9)
    bins = [good[(good.x >= a) & (good.x < b)] for a, b in zip(edges, edges[1:])]
    drawn = """() => { const m = T.M().find(m => m.type == 'QuantileCurves' && m.quantiles === Y.figure('a').quantiles && m.name.endsWith('/0')), c = m.curves[1], get = n => Array.from(c.source.get_column(n))
      const at = get(c.x), q = [0.16, 0.5, 0.84].map(l => get('quantile_' + m.quantiles.profiles[0].quantiles.indexOf(l)))
      return at.map((x, i) => [x, get('mean')[i], ...q.map(v => v[i])]).filter(l => l.every(Number.isFinite)) }"""

    def want(least):
        return [[(a + b) / 2, np.average(e.y, weights=e.w), *(_weighted(e.y, e.w, q) for q in levels)] for e, a, b in zip(bins, edges, edges[1:]) if len(e) >= max(least, 1)]
    assert [len(want(n)) for n in (0, 1, 2, 3, 4)] == [3, 3, 2, 1, 0]
    pictures = []
    for least in (0, 1, 2, 3, 4, 1):
        p.choose("statistics.min_entries", least)
        assert np.allclose(np.reshape(p.js(drawn), (-1, 5)), np.reshape(want(least), (-1, 5)), rtol=1e-12), least
        assert _lines(p, "a")[0] == box, least
        pictures.append(p.picture())
    assert _differ(pictures[1], pictures[5]) == 0 and min(_differ(a, b) for a, b in zip(pictures[1:], pictures[2:5])) > 20, "all comes back"
    p.choose("statistics.algorithm", "counted")
    step, counted = p.js("() => Y.figure('a').quantiles.profiles[0].quantile_step"), p.js(drawn)
    assert np.abs(np.array(counted)[:, 2:] - np.array(want(1))[:, 2:]).max() <= step * (1 + 1e-9) or step == 0
    p.open(1)
    assert _lines(p, "h")[0] == [*_expected(good, "x", "x"), "without weights"] and p.errors == []


def test_r5_what_is_left_out_is_told(demo):
    """Four pairs as areas: three are drawn, and the tab names the fourth; as lines all are drawn. Levels that are almost equal are one."""
    _tab(demo, "Statistics")
    told = lambda: " ".join(demo.page.locator(".ri-statistics .ri-message:visible").all_inner_texts())
    demo.choose("statistics.quantiles", FOUR_PAIRS), demo.choose("quantile.mode", "band")
    assert "only the three outer areas are drawn, not 0.35 to 0.65" in told()
    demo.choose("quantile.mode", "discrete")
    assert "only the three" not in told()
    demo.choose("quantile.mode", "error_bars")
    assert "drawn as areas" in told() and "only the three outer areas are drawn, not 0.35 to 0.65" in told()
    demo.choose("quantile.mode", "discrete")
    assert "only the three" not in told() and len(demo.js("() => Y.figure('a').description.legends").pop()["entries"]) == 9
    near = [.3, .3 + 5e-13, .5, .5 + 5e-13]
    demo.restore({"a": {"statistics.quantiles": near}})
    assert demo.state() == {"a": {"statistics.quantiles": [.3, .5]}} and demo.message() == ""
    demo.restore({})
    demo.choose("statistics.quantiles", near)
    assert demo.state() == {"a": {"statistics.quantiles": [.3, .5]}}
    from RootInteractive.InteractiveDrawing.bokeh.GridQuantiles import checkLevels
    beside = [.3, .5 - 7.5e-13, .5 + 7.5e-13, .7]            # both are the median, although they are not near to each other
    demo.restore({"a": {"statistics.quantiles": beside}})
    assert demo.state() == {"a": {"statistics.quantiles": [.3, .5, .7]}} and checkLevels(beside) == [.3, .5, .7]
    assert checkLevels(near) == [.3, .5] and checkLevels(NEAR) == NEAR and demo.errors == []


def test_r5_python_tells_it_too(tmp_path, caplog):
    for levels, mode, told in ((FOUR_PAIRS, "band", True), (FOUR_PAIRS, "error_bars", True), (FOUR_PAIRS, "discrete", False), (LEVELS[4], "band", False)):
        caplog.clear()
        _write(tmp_path / "x.html", {"0": [_figure("a", style=None, quantiles=levels, quantile_mode=mode)]})
        assert ("only the three outer areas" in caplog.text) == told, (levels, mode)


def test_r6_the_numbers_of_the_box_from_another_page(demo):
    """Every list of known numbers is accepted and is an entry of the menu; a list with an unknown name is refused and named."""
    _tab(demo, "Statistics")
    demo.page.get_by_role("tab", name="Statistics box").click()
    own = ["n", "max", "min"]
    demo.restore({"a": {"stats.show": True, "stats.fields": own}})
    assert demo.message() == "" and [line.split(" = ")[0] for line in _lines(demo, "a")[0]] == ["N", "max_y", "min_y"]
    select = demo.page.locator("[data-name='stats.fields']:visible select")
    assert select.evaluate("e => [e.selectedOptions[0].text, e.options.length]") == ["n max min", 6]
    select.select_option(label="N")
    demo.settle()
    assert demo.state()["a"]["stats.fields"] == ["n"] and select.evaluate("e => e.options.length") == 5
    for wrong in (["n", "mode"], [], "n"):
        demo.restore({"a": {"stats.show": True, "stats.fields": wrong}})
        assert demo.state() == {"a": {"stats.show": True}} and "stats.fields" in demo.message(), wrong
    demo.page.get_by_role("tab", name="Main").click()


def test_r7_one_row_std_is_checked_in_python(tmp_path, monkeypatch):
    import sys
    for given, words in (({"one_row_std": "nan"}, "'missing', 'zero'"), ({"one_row_std": "zero", "statistics": "classic"}, "belongs to the statistics 'dfdraw'")):
        monkeypatch.setattr(sys.modules[__name__], "HISTOGRAMS", [_histogram("hy", "y", X, SIDE, Q) | given])
        with pytest.raises(ValueError, match=words):
            _write(tmp_path / "x.html", {"0": [_figure("a", style=None, error="std")]})
