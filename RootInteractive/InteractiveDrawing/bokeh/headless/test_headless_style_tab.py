"""PHASE_5_7: the control tab "Style" (proposal v0.3 of Claude20.RI, chapters 3 and 6).

In plain words. The tab changes the look of the figures on the open page. Most tests compare the page with itself:
- g1: a setting chosen on the page gives the same picture, pixel by pixel, as the same setting given in Python. Every setting, for a
  profile, a histogram, a legend inside, two facet variables, several Y, selections; then all settings together;
- g2: opening the tab changes nothing; Reset and choosing the old value give the first picture; no style changes a number or a row;
- g3: what the controls show: a factor for different sizes, "different", grey for settings that are not used;
- g4: Apply to all tabs: only settings that both use; a factor acts on Python's sizes; nothing is lost in silence;
- g5: the state: in the snapshots, after Save page, in the log; for another page; a wrong text changes nothing;
- g6: as a user: a slider, a menu, the keyboard, a small window; the time of a change with 100 plots.
Author: Claude10.RI, 2026-12-30.
"""
from __future__ import annotations

import copy
import io
import json

import numpy as np
import pandas as pd
import pytest

from RootInteractive.InteractiveDrawing.bokeh.StyleTab import CONTROLS, SUBTABS

from .test_headless_display import template_page_file  # noqa: F401  (a fixture)
from .test_headless_snapshots import Page

pytestmark = pytest.mark.feature("DISPLAY.nd_grid_style")
ROWS = 8000


# ------------------------------------------------------------------ the pages

def _table():
    r = np.random.default_rng(3)
    d = pd.DataFrame({"tgl": r.uniform(-1, 1, ROWS), "q": r.uniform(-3, 3, ROWS), "side": r.integers(0, 2, ROWS), "run": r.integers(0, 2, ROWS),
                      "w": r.uniform(.2, 1, ROWS), "many": r.integers(0, 100, ROWS)})
    d["y"] = 1.2 + .17 * d.tgl ** 2 + .045 * d.q + .03 * d.side + r.normal(0, .12, ROWS)
    d["z"] = d.y + .1 + .1 * d.tgl
    return d


SIDE, RUN, Q, TGL = ("side", 2, [-.5, 1.5]), ("run", 2, [-.5, 1.5]), ("q", 3, [-3, 3]), ("tgl", 10, [-1, 1])


def _histogram(name, *axes, profile=True):
    out = {"name": name, "variables": [a[0] for a in axes], "nbins": [a[1] for a in axes], "range": [a[2] for a in axes]}
    return {**out, "axis": [0], "unbinned_projections": True, "statistics": "dfdraw"} if profile else out


HISTOGRAMS = [_histogram("hp", ("y", 6, [0, 3]), TGL, SIDE, Q), _histogram("hz", ("z", 6, [0, 3]), TGL, SIDE, Q),
              _histogram("h2", ("y", 6, [0, 3]), TGL, SIDE, RUN, Q), _histogram("hc", ("y", 30, [.5, 2.2]), SIDE, Q, profile=False),
              _histogram("h100", ("y", 6, [0, 3]), ("tgl", 5, [-1, 1]), ("many", 100, [-.5, 99.5]), Q)]
PROFILE = {"source": "hp_0", "facet_by": "side", "ncols": 2, "group_by": "q", "visualization_type": "scatter+line", "error": "sem",
           "min_entries": 3, "title": "y vs tgl  group:q"}
GRIDS = {
    "profile": PROFILE,
    "inside": {**PROFILE, "legend": "inside", "selection": "y > 0"},
    "two facets": {**{k: v for k, v in PROFILE.items() if k != "ncols"}, "source": "h2_0", "facet_by": ["side", "run"]},
    "several Y": {**PROFILE, "source": ["hp_0", "hz_0"]},
    "selections": {**PROFILE, "selection_vector": [None, "tgl > 0"], "weights_vector": [None, "w"]},
    "histogram": {"source": "hc", "facet_by": "side", "ncols": 2, "group_by": "q", "histtype": "stepfilled", "title": "y  group:q"},
    "steps": {"source": "hc", "facet_by": "side", "ncols": 2, "group_by": "q", "histtype": "step", "title": "y  group:q"},
    "100 plots": {**PROFILE, "source": "h100_0", "facet_by": "many", "ncols": 10, "title": "y vs tgl"},
}


def _figure(kind, name, style=None, **options):
    counts = kind in ("histogram", "steps")
    grid = {k: v for k, v in copy.deepcopy(GRIDS[kind]).items() if k != "histtype" or "hist.histtype" not in (style or {})}     # the parameter wins
    return [["bin_center_0"] if counts else ["bin_center_1"], ["bin_count"] if counts else ["mean"],
            {**grid, "name": name, **({"style": style} if style else {}), **options}]


def _write(path, tabs, **options):
    """A page with the tabs {title: [figure, ...]}; the figures of one tab side by side."""
    import RootInteractive.InteractiveDrawing.bokeh.bokehDrawSA as sa
    from bokeh.io import save
    from bokeh.plotting import output_file
    from bokeh.resources import INLINE
    show, sa.show = sa.show, lambda *a, **k: None
    figures = [f for row in tabs.values() for f in row]
    used = {s if isinstance(s, str) else s for f in figures for s in np.atleast_1d(f[2]["source"])}
    try:
        output_file(str(path))
        out = sa.bokehDrawSA.fromArray(
            _table(), None, copy.deepcopy(figures), [["range", ["tgl"]], ["range", ["y"]]],
            layout={t: [[f[2]["name"] for f in row]] for t, row in tabs.items()}, widgetLayout={"Ranges": [[0, 1]]},
            histogramArray=[h for h in HISTOGRAMS if {h["name"], h["name"] + "_0"} & used],
            **{"page_layout": "window", "snapshots": True, "style_controls": True, **options})
        save(out.pAll, filename=str(path), resources=INLINE, title="style")
    finally:
        sa.show = show
    return out


JS = r"""() => { const M = T.M(), tab = M.find(m => m.type === "StyleTab")
  window.Y = {tab, figure: n => tab.figures.find(f => f.name === n), rest: () => new Promise(r => setTimeout(r, 60)),
    // as the widgets do it; the state is written at once
    choose: (name, value) => { tab.choose(name, value, tab.look_up(name)); tab.finish(); tab.write_now() },
    state: () => JSON.parse(tab.value)} }"""


class StylePage(Page):
    def ready(self):
        super().ready()
        self.page.evaluate(JS)
        self.settle()

    def settle(self):
        self.js("async () => { await T.idle(); await Y.rest(); await T.idle(); await document.fonts.ready; await new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r))) }")

    def open(self, i):
        self.js("i => T.open(i)", i)
        self.settle()

    def choose(self, name, value):
        self.js("([n, v]) => Y.choose(n, v)", [name, value])
        self.settle()

    def state(self):
        return self.js("() => { Y.tab.write_now(); return Y.state() }")

    def restore(self, content):
        self.js("v => { Y.tab.value = v }", content if isinstance(content, str) else json.dumps(content))
        self.settle()

    def message(self):
        return self.js("() => Y.tab.message")

    def picture(self):
        """The figures of the open tab as they are drawn: everything between the tabs of the figures and the controls."""
        from PIL import Image
        self.page.mouse.move(1, 1)
        box = self.js("() => { const v = Object.values(Bokeh.index)[0], find = w => w.model === Y.tab.tabs ? w : (w.child_views ?? []).map(find).find(x => x), "
                      "b = find(v).el.getBoundingClientRect(); return [b.x, b.y, b.right, b.bottom] }")
        image = Image.open(io.BytesIO(self.page.screenshot())).convert("RGB")
        return np.asarray(image.crop([round(box[0]), round(box[1]) + 32, round(box[2]), round(box[3])])).astype(int)


def _differ(a, b):
    """How many pixels differ visibly."""
    return -1 if a.shape != b.shape else int((np.abs(a - b).max(axis=2) > 8).sum())


# a value for each setting that is neither dfdraw's nor RootInteractive's start
OTHER = {
    "auto_title": False, "auto_title.facet_fontsize": 20, "legend.position": "inside", "legend.loc": "lower left", "legend.facet_fontsize": 13,
    "legend.title_fontsize": 14, "legend.ncol": 2, "legend.frameon": False, "font.size": 17, "axes.labelsize": 16, "axes.titlesize": 19, "xtick.labelsize": 15,
    "ytick.labelsize": 16, "page.min_fontsize": 5, "axes.grid": False, "grid.alpha": .9, "grid.linestyle": "-", "colors.palette": "Dark2",
    "profile.markersize": 12, "lines.linewidth": 4, "markers.cycle": ["D", "v", "s", "^", "o"], "profile.error_bars": False,
    "profile.capsize": 9, "hist.histtype": "step", "hist.alpha": .9, "hist.edgecolor": "gray", "hist.linewidth": 3,
    "figure.facecolor": "#fffbe6", "page.max_plot_height": 150,
}
assert set(OTHER) == set(CONTROLS)
WINDOW = {"max_plot_height": 800}            # the figures then use the whole room of the window, on every page the same


def _python_style(name, value):
    """The style in Python that is the same as this choice on the page. Without a size of its own the title has in Python the size of the
    plot headings, and the heading of the legend that of its names; on the page each has its own control."""
    return {name: value, **{"axes.titlesize": {"auto_title.facet_fontsize": 14}, "legend.facet_fontsize": {"legend.title_fontsize": 9}}.get(name, {})}


# two sets of values that show all settings at work: a hidden title or legend has no size to compare
SETS = [{k: v for k, v in OTHER.items() if k not in ("auto_title", "legend.position", "legend.loc", "legend.ncol", "legend.frameon", "profile.error_bars", "axes.grid",
                                                     "hist.histtype", "page.max_plot_height")},
        {"legend.position": "inside", "legend.loc": "lower left", "legend.ncol": 2, "legend.frameon": False, "legend.facet_fontsize": 7, "legend.title_fontsize": 9, "profile.error_bars": False,
         "axes.grid": False, "hist.histtype": "step", "hist.linewidth": 2.5, "colors.palette": "viridis", "lines.linewidth": .75,
         "markers.cycle": ["o"], "page.min_fontsize": 12}]


@pytest.fixture(scope="module")
def folder(tmp_path_factory):
    return tmp_path_factory.mktemp("style_tab")


@pytest.fixture(scope="module")
def pages(headless_session, folder):
    """Opens a page once for the tests of this file: pages(name, tabs, options)."""
    opened = {}

    def get(name, tabs, **options):
        if name not in opened:
            _write(folder / f"{name}.html", tabs, **options)
            opened[name] = StylePage(headless_session, folder / f"{name}.html")
        return opened[name]
    yield get
    for p in opened.values():
        p.ctx.close()


def _back(p):
    """Every figure as Python made it."""
    p.restore({})
    assert p.state() == {} and p.errors == []


# ------------------------------------------------------------------ g1: the page and Python give the same picture

@pytest.mark.parametrize("kind", ["profile", "histogram"])
def test_g1_each_setting_is_the_same_as_in_python(pages, kind):
    """One page has the figure once; the other one has a tab for each setting, given in Python."""
    p = pages(f"one {kind}", {"0": [_figure(kind, "a")]}, page_layout=WINDOW, snapshots=None)
    used = [n for n in p.js("() => Y.tab.figures[0].used.filter(n => Y.tab.look_up(n).used)") if n not in ("auto_title", "page.max_plot_height")]
    assert len(used) > 15
    q = pages(f"settings {kind}", {str(i): [_figure(kind, f"b{i}", _python_style(n, OTHER[n]))] for i, n in enumerate(used)}, page_layout=WINDOW,
              snapshots=None)
    start, same = p.picture(), []
    for i, name in enumerate(used):
        p.choose(name, OTHER[name])
        page = p.picture()
        q.open(i)
        assert _differ(page, q.picture()) <= 20, name
        if _differ(page, start) == 0:
            same.append(name)
        _back(p)
        assert _differ(p.picture(), start) == 0, f"{name}: back to the old value is another picture"
    assert same in ([], ["page.min_fontsize"]), "every control that is not grey changes the picture; this one in small plots"
    assert p.errors == q.errors == []


def test_g1_many_settings_together_are_the_same_as_in_python(pages):
    """All kinds of figures, each with two sets of values."""
    kinds = [k for k in GRIDS if k != "100 plots"]
    p = pages("kinds", {str(i): [_figure(k, f"a{i}")] for i, k in enumerate(kinds)}, page_layout=WINDOW, snapshots=None)
    for number, values in enumerate(SETS):
        q = pages(f"kinds {number}", {str(i): [_figure(k, f"a{i}", values, **({"legend": None} if k == "inside" and number == 0 else {}))]
                                      for i, k in enumerate(kinds)}, page_layout=WINDOW, snapshots=None)
        for i, kind in enumerate(kinds):
            p.open(i)
            if number == 0 and kind == "inside":
                p.choose("legend.position", "above")
            used = p.js("i => Y.tab.figures[i].used", i)
            for name, value in values.items():
                if name in used:
                    p.choose(name, value)
            q.open(i)
            assert _differ(p.picture(), q.picture()) <= 20, (kind, number)
        _back(p)
        assert p.errors == q.errors == []


def test_g1_title_and_height(pages):
    """The two settings that Python gives in another way: no title; the largest height of the plots of the page."""
    p = pages("one profile", {"0": [_figure("profile", "a")]}, page_layout=WINDOW, snapshots=None)
    p.choose("auto_title", False)
    bare = _figure("profile", "a")
    del bare[2]["title"]
    q = pages("no title", {"0": [bare]}, page_layout=WINDOW, snapshots=None)
    assert _differ(p.picture(), q.picture()) == 0
    _back(p)
    start = p.picture()
    p.choose("page.max_plot_height", 150)
    low = pages("low", {"0": [_figure("profile", "a")]}, page_layout={"max_plot_height": 150}, snapshots=None)
    height = "() => Y.tab.figures[0].description.heights().plot"
    assert p.js(height) == low.js(height) == 150
    _back(p)
    assert _differ(p.picture(), start) == 0


# ------------------------------------------------------------------ g2: nothing else changes

DEMO = {"1": [_figure("profile", "one", {"colors.palette": "tab20", "profile.markersize": 8})],
        "2": [_figure("profile", "left", {"profile.markersize": 5}), _figure("several Y", "right", {"profile.markersize": 10})],
        "3": [_figure("histogram", "hist")]}


@pytest.fixture
def demo(pages):
    p = pages("demo", DEMO)
    yield p
    p.js("() => { Y.tab.value = '{}' }")
    p.open(0)


def test_g2_the_tab_changes_nothing_by_itself(pages):
    """The same page without the tab."""
    # plots of 250 px: without the tab the controls are lower, and higher plots would take that room
    p = pages("with", DEMO, page_layout={"max_plot_height": 250}, snapshots=None)
    q = pages("without", DEMO, page_layout={"max_plot_height": 250}, snapshots=None, style_controls=False)
    q.js("() => { Y.tab = {tabs: T.M().find(m => m.type === 'LazyTabs' && m.tabs.length === 3)} }")
    for i in range(3):
        p.open(i), q.open(i)
        assert _differ(p.picture(), q.picture()) <= 20, i
    assert q.js("() => T.M().filter(m => m.type === 'StyleTab').length") == 0


def test_g2_the_tab_changes_no_kind_of_figure(pages):
    """Every kind, also with a parameter that wins over the style, such as histtype="step"."""
    tabs = {str(i): [_figure(k, f"a{i}")] for i, k in enumerate(GRIDS) if k != "100 plots"}
    tabs["bar"] = [_figure("steps", "bar", histtype="bar")]
    p = pages("kinds with", tabs, page_layout={"max_plot_height": 250}, snapshots=None)
    q = pages("kinds without", tabs, page_layout={"max_plot_height": 250}, snapshots=None, style_controls=False)
    q.js("n => { Y.tab = {tabs: T.M().find(m => m.type === 'LazyTabs' && m.tabs.length === n)} }", len(tabs))
    wrong = []
    for i, kind in enumerate(tabs):
        p.open(i), q.open(i)
        if _differ(p.picture(), q.picture()) > 20:
            wrong.append(tabs[kind][0][2]["name"])
    assert wrong == [] and p.errors == q.errors == []


def test_g2_no_number_and_no_row_changes(demo):
    """A style changes how something is drawn, not what; hidden error bars do not count for the range of Y."""
    before = demo.js("() => T.all()")
    ranges = "() => Y.figure('left').grid.look.cells.flat().map(c => [c.y_range.start, c.y_range.end])"
    demo.open(1)
    first = demo.js(ranges)
    for i, values in ((0, SETS[0]), (1, SETS[1]), (2, SETS[1])):
        demo.open(i)
        for name, value in values.items():
            demo.choose(name, value)
        if i == 1:
            narrow = demo.js(ranges)
            assert all(a[0] < b[0] and b[1] < a[1] for a, b in zip(first, narrow)), "the range still has the ends of the hidden error bars"
    after = demo.js("() => T.all()")
    assert after["rows"] == before["rows"] and after["controls"].pop("styles") != before["controls"].pop("styles")
    assert after["controls"] == before["controls"]
    ends = lambda tab: {k: v for k, v in tab.items() if k.split()[-1] not in ("y0", "y1")}
    assert [ends(t) for t in after["drawn"]] == [ends(t) for t in before["drawn"]]
    demo.open(0), demo.js("() => Y.tab.reset()"), demo.open(1), demo.js("() => Y.tab.reset()"), demo.open(2), demo.js("() => Y.tab.reset()")
    assert demo.state() == {} and demo.js("() => T.all()")["drawn"] == before["drawn"]
    demo.open(1)
    assert demo.js(ranges) == first


def test_g2_other_controls_and_the_style_do_not_disturb_each_other(demo):
    """A cut after a style is the cut without it, and the style stays."""
    cut = "v => { T.M().find(m => m.type === 'RangeSlider' && m.title === 'tgl').value = v }"
    whole = demo.js("() => T.M().find(m => m.type === 'RangeSlider' && m.title === 'tgl').value")
    demo.js(cut, [0, 1])
    want = demo.all()["drawn"]
    demo.js(cut, whole)
    demo.settle()
    demo.choose("profile.markersize", 13), demo.choose("colors.palette", "Dark2")
    demo.js(cut, [0, 1])
    assert demo.all()["drawn"] == want
    assert demo.state() == {"one": {"profile.markersize": 13, "colors.palette": "Dark2"}}
    demo.js(cut, whole)
    demo.settle()


# ------------------------------------------------------------------ g3: what the controls show

def _shown(p, name):
    return p.js("n => Y.tab.look_up(n)", name)


def test_g3_a_factor_for_different_sizes(demo):
    demo.open(1)
    assert _shown(demo, "profile.markersize") == {"used": True, "value": None, "factor": 1, "different": False}
    assert _shown(demo, "lines.linewidth")["value"] == 1.5
    demo.choose("profile.markersize", 1.5)
    assert demo.state() == {"left": {"profile.markersize": 7.5}, "right": {"profile.markersize": 15}}
    assert _shown(demo, "profile.markersize")["factor"] == 1.5
    demo.choose("profile.markersize", 1)
    assert demo.state() == {}
    # a slider sends many values while it moves: each acts on the sizes at its start, not on the last ones
    demo.js("() => { const s = Y.tab.look_up('profile.markersize'); for (const x of [1.1, 1.7, 3, 2]) Y.tab.choose('profile.markersize', x, s); Y.tab.finish() }")
    assert demo.state() == {"left": {"profile.markersize": 10}, "right": {"profile.markersize": 20}}


def test_g3_different_values(demo):
    """After a saved state the two figures of a tab can differ without a common factor."""
    demo.open(1)
    demo.restore({"left": {"profile.markersize": 10, "colors.palette": "Set1"}})
    assert _shown(demo, "profile.markersize") == {"used": True, "value": 10, "factor": None, "different": False}     # both have 10 now
    assert _shown(demo, "colors.palette")["different"]
    demo.restore({"left": {"profile.markersize": 6}, "right": {"profile.markersize": 18}})
    assert _shown(demo, "profile.markersize") == {"used": True, "value": None, "factor": 1, "different": True}
    demo.choose("profile.markersize", .5)
    assert demo.state() == {"left": {"profile.markersize": 3}, "right": {"profile.markersize": 9}}
    demo.choose("colors.palette", "Dark2")
    assert not _shown(demo, "colors.palette")["different"]


def test_g3_a_setting_without_an_effect_now_is_grey(demo):
    """Report of Claude20.RI, 2026-12-31: place, columns and frame of the legend act only while it is inside; a hidden legend has no font."""
    place, fonts = ["legend.loc", "legend.ncol", "legend.frameon"], ["legend.facet_fontsize", "legend.title_fontsize"]
    used = lambda names: [_shown(demo, n)["used"] for n in names]
    assert used(place) == [False] * 3 and used(fonts) == [True] * 2
    demo.choose("legend.loc", "lower left")
    assert demo.state() == {}, "a grey control changes nothing"
    demo.choose("legend.position", "inside")
    assert used(place + fonts) == [True] * 5
    demo.choose("legend.position", "none")
    assert used(place + fonts) == [False] * 5
    assert used(["auto_title", "auto_title.facet_fontsize"]) == [True] * 2
    demo.choose("auto_title", False)
    assert used(["auto_title", "auto_title.facet_fontsize"]) == [True, False]


def test_g3_lists_of_markers_have_their_own_names(pages):
    """Report of Claude20.RI, 2026-12-31: two figures with own markers gave two entries "from Python"."""
    p = pages("markers", {"0": [_figure("profile", "a", {"markers.cycle": ["v", "D"]})], "1": [_figure("profile", "b", {"markers.cycle": ["s", "^"]})]})
    names = [o[0] for o in p.js("() => Y.tab.controls['markers.cycle'].options")]
    assert "v D" in names and "s ^" in names and len(set(names)) == len(names)


def test_g3_settings_that_are_not_used_are_grey(demo):
    page = demo.page
    page.locator(".bk-tab", has_text="Style").first.click()
    try:
        for i, subtab, grey in ((0, "Curves", set()), (2, "Curves", set(SUBTABS["Curves"]) - {"colors.palette"}), (2, "Histogram", set()),
                                (0, "Histogram", set(SUBTABS["Histogram"]))):
            demo.open(i)
            page.locator(".ri-bar button", has_text=subtab).click()
            assert set(page.locator(".ri-style:not(.ri-labels) .ri-control.ri-off").evaluate_all("x => x.map(e => e.dataset.name)")) == grey, (i, subtab)
            assert page.locator(".ri-style:not(.ri-labels) input:enabled, .ri-style:not(.ri-labels) select:enabled").count() == len(SUBTABS[subtab]) - len(grey)
    finally:
        page.locator(".ri-bar button", has_text="Main").click()
        page.locator(".bk-tab", has_text="Ranges").first.click()


# ------------------------------------------------------------------ g4: Apply to all tabs

def test_g4_apply_to_all_tabs(demo):
    """A histogram gets the colours and the legend, not the marker size; the profile gets nothing from the histogram's own settings."""
    demo.choose("profile.markersize", 14), demo.choose("legend.position", "inside")
    demo.js("() => Y.tab.apply_to_all()")
    state = demo.state()
    assert state["one"] == {"profile.markersize": 14, "legend.position": "inside"}
    assert state["left"] == {"profile.markersize": 14, "legend.position": "inside", "colors.palette": "tab20"} == state["right"]
    assert state["hist"] == {"legend.position": "inside", "colors.palette": "tab20"} and demo.message() == ""
    demo.open(2)
    demo.choose("hist.alpha", .9), demo.choose("colors.palette", "Set1")
    demo.js("() => Y.tab.apply_to_all()")
    assert demo.state()["one"] == {"profile.markersize": 14, "legend.position": "inside", "colors.palette": "Set1"}
    assert all("hist.alpha" not in demo.state()[n] for n in ("one", "left", "right"))


def test_g4_a_factor_acts_on_pythons_sizes_and_different_is_told(demo):
    demo.open(1)
    demo.choose("profile.markersize", 1.5)
    demo.js("() => Y.tab.apply_to_all()")
    demo.js("() => Y.tab.apply_to_all()")                  # twice is the same as once
    assert demo.state()["one"]["profile.markersize"] == 12
    demo.restore({"left": {"profile.markersize": 6, "colors.palette": "Set1"}, "right": {"profile.markersize": 18}})
    demo.js("() => Y.tab.apply_to_all()")
    assert "one" not in demo.state() or not {"profile.markersize", "colors.palette"} & set(demo.state()["one"])
    assert "marker size" in demo.message() and "colours" in demo.message()


def test_g4_reset_is_for_the_open_tab(demo):
    demo.choose("grid.alpha", .9), demo.open(1), demo.choose("grid.alpha", .8)
    demo.js("() => Y.tab.reset()")
    assert demo.state() == {"one": {"grid.alpha": .9}}


# ------------------------------------------------------------------ g5: the state

def test_g5_a_snapshot_keeps_the_style(demo):
    demo.choose("profile.markersize", 13), demo.open(2), demo.choose("hist.histtype", "step")
    want, pictures = demo.state(), []
    demo.click_tab = demo.page.locator(".bk-tab", has_text="Snapshots").first
    demo.click_tab.click()
    demo.page.locator("input[placeholder='name of the state']").fill("mine")
    demo.click("Save")
    demo.settle()
    for i in range(3):
        demo.open(i)
        pictures.append(demo.picture())
    demo.click("start (default)")
    demo.settle()
    assert demo.state() == {}
    demo.click("mine")
    demo.settle()
    assert demo.state() == want
    for i in range(3):
        demo.open(i)
        assert _differ(demo.picture(), pictures[i]) == 0
    demo.page.locator(".bk-tab", has_text="Ranges").first.click()


def test_g5_a_state_written_in_python(pages, headless_session, folder):
    """The option snapshots can hold a style: the page opens with it, or shows it after a click."""
    style = {"one": {"profile.markersize": 13, "legend.position": "inside"}}
    p = pages("written", {"1": DEMO["1"]}, snapshots={"states": {"for a talk": {"styles": json.dumps(style)}}, "default": "for a talk"})
    assert p.state() == style and p.errors == []


@pytest.mark.parametrize("wrong,why", [
    ("{", "no JSON"), ("[]", "no list of figures"), ('{"one": 3}', "no list of figures"), ('{"one": {"no.such": 3}}', "no setting no.such"),
    ('{"one": {"profile.markersize": "13"}}', "no size"), ('{"one": {"profile.markersize": -1}}', "no size"),
    ('{"one": {"grid.alpha": 1000}}', "no size"), ('{"one": {"colors.palette": "blue"}}', "not among"), ('{"one": {"axes.grid": 1}}', "not among"),
    ('{"left": {"lines.linewidth": 4}, "one": {"lines.linewidth": null}}', "no size")])
def test_g5_a_wrong_state_changes_nothing(demo, wrong, why):
    demo.choose("profile.markersize", 11)
    before, picture = demo.js("() => Y.tab.state()"), demo.picture()
    demo.restore(wrong)
    assert why in demo.message() and "nothing was changed" in demo.message()
    assert demo.js("() => Y.tab.state()") == before and _differ(demo.picture(), picture) == 0


def test_g5_a_figure_of_another_page_is_told(demo):
    demo.restore({"other": {"profile.markersize": 3}, "one": {"profile.markersize": 9}})
    assert demo.js("() => Y.tab.state()") == {"one": {"profile.markersize": 9}} and "other" in demo.message()


def test_g5_a_long_sequence_comes_back(demo):
    """Settings, tabs, Reset, Apply and states in a random order; at the end the start gives the first picture."""
    first = []
    for i in range(3):
        demo.open(i)
        first.append(demo.picture())
    r, names, states = np.random.default_rng(5), sorted(CONTROLS), []
    for step in range(60):
        k = r.integers(0, 10)
        if k < 2:
            demo.js("i => T.open(i)", int(r.integers(0, 3)))
        elif k == 2:
            demo.js("() => Y.tab.reset()")
        elif k == 3:
            demo.js("() => Y.tab.apply_to_all()")
        elif k == 4 and states:
            state = states[r.integers(0, len(states))]
            demo.js("v => { Y.tab.value = v }", json.dumps(state))
            assert demo.js("() => Y.tab.state()") == state
        else:
            name = names[r.integers(0, len(names))]
            if _shown(demo, name)["used"]:
                demo.js("([n, v]) => Y.choose(n, v)", [name, OTHER[name] if _shown(demo, name)["factor"] is None else 1.4])
        states.append(demo.state())
    demo.restore({})
    for i in range(3):
        demo.open(i)
        assert _differ(demo.picture(), first[i]) == 0
    assert demo.errors == []


# ------------------------------------------------------------------ g6: as a user

def test_g6_a_slider_a_menu_and_the_keyboard(demo):
    page = demo.page
    page.locator(".bk-tab", has_text="Style").first.click()
    size = page.locator('.ri-control[data-name="profile.markersize"] input')
    size.focus()
    for _ in range(4):
        page.keyboard.press("ArrowRight")
    assert demo.state() == {"one": {"profile.markersize": 10}}, "four steps of half a point; the control keeps the focus"
    page.locator('.ri-control[data-name="colors.palette"] select').select_option(label="Dark2")
    page.locator(".ri-bar button", has_text="Legend").click()
    page.locator('.ri-control[data-name="legend.position"] select').select_option(label="hidden")
    demo.settle()
    assert demo.state() == {"one": {"profile.markersize": 10, "colors.palette": "Dark2", "legend.position": "none"}}
    assert demo.js("() => Y.figure('one').description.legends") == []
    page.locator(".ri-right button", has_text="Apply").click()
    assert set(demo.state()) == {"one", "left", "right", "hist"}
    page.locator('[data-key="Reset"]').click()
    assert set(demo.state()) == {"left", "right", "hist"}
    page.locator(".ri-bar button", has_text="Main").click()
    page.locator(".bk-tab", has_text="Ranges").first.click()


def test_g6_a_small_window(demo):
    """At 800 px all controls stay in the window and do not cover each other."""
    page = demo.page
    page.locator(".bk-tab", has_text="Style").first.click()
    page.set_viewport_size({"width": 800, "height": 600})
    try:
        for subtab in SUBTABS:
            page.locator(".ri-bar button", has_text=subtab).first.click()
            boxes = page.locator(".ri-style:not(.ri-labels) input, .ri-style:not(.ri-labels) select, .ri-style:not(.ri-labels) .ri-right button").evaluate_all(
                "x => x.map(e => { const b = e.getBoundingClientRect(); return [b.left, b.right, b.top, b.bottom] })")
            assert all(0 <= b[0] and b[1] <= 800 and b[3] <= 600 for b in boxes), (subtab, boxes)
            row = sorted(b[:2] for b in boxes[:-2])
            assert all(a[1] <= b[0] + .5 for a, b in zip(row, row[1:])), (subtab, row)
    finally:
        page.set_viewport_size({"width": 1300, "height": 900})
        page.locator(".ri-bar button", has_text="Main").click()
        page.locator(".bk-tab", has_text="Ranges").first.click()
        demo.settle()


def test_g6_the_time_with_100_plots(pages):
    """A change of the style draws 100 plots again; no histogram is calculated."""
    p = pages("hundred", {"0": [_figure("100 plots", "a")]})
    times = p.js("""async () => { const out = []
      for (const [n, v] of [["profile.markersize", 9], ["colors.palette", "Dark2"], ["lines.linewidth", 3], ["xtick.labelsize", 12]]) {
        const t = performance.now(); Y.choose(n, v); await new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r))); out.push(performance.now() - t) }
      return out }""")
    print("STYLE_TIMES_100_PLOTS_MS", [round(t) for t in times])
    assert max(times) < 5000 and p.errors == []


# ------------------------------------------------------------------ g7: the option

def test_g7_the_option_is_checked(tmp_path):
    tabs = {"0": [_figure("profile", "a")]}
    with pytest.raises(ValueError, match="style_controls must be True or False"):
        _write(tmp_path / "x.html", tabs, style_controls="yes")
    with pytest.raises(ValueError, match="style_controls is used with page_layout"):
        _write(tmp_path / "x.html", tabs, page_layout=None)


def test_g7_every_control_is_a_setting_with_allowed_values():
    from RootInteractive.InteractiveDrawing.bokeh.StyleTab import checkStyles
    from RootInteractive.InteractiveDrawing.bokeh.styleSettings import SETTINGS
    assert {n for names in SUBTABS.values() for n in names} == set(CONTROLS) <= set(SETTINGS)
    for name, c in CONTROLS.items():
        for value in ([o[1] for o in c["options"]] if c["kind"] == "menu" else c["range"][:2]):
            checkStyles({"a": {name: value}}, None)
    with pytest.raises(ValueError, match="does not have"):
        checkStyles({"a": {"fit.fontsize": 3}}, None)
