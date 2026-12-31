"""PHASE_5_6_1, part 1 (proposal v0.4 of Claude3.RI, chapters 2, 4 and 5): save the state of a page and continue from it.

In plain words. A snapshot is the values of all controls and parameters of a page, never a picture. These tests change
controls, save, restore and compare: every control, which rows are selected, and every drawn number of every tab.
- names (test_s1_...): each control has one fixed name; two equal ones are refused; every parameter is known;
- restore (test_s2_...): each control alone; other orders and tabs opened before or after; continue in another browser;
  what does not fit is reported; after an error the state before comes back; the page agrees with numpy;
- the tab (test_s3_...): with real clicks: Save, Delete, Make default, Save page, files, two windows, texts of a file.
Most tests play a sequence on one open page: this is faster, and it shows whether the history changes a result.
Author: Claude10.RI, 2026-12-28. Several attacks were made by GPT44.RI on the prototype of Claude3.RI.
"""
from __future__ import annotations

import copy
import json
import re

import numpy as np
import pandas as pd
import pytest

from .test_headless_display import template_page_file  # noqa: F401  (a fixture)
from .test_headless_facet_grid_native_drawing import KnownDefect

FEATURE = pytest.mark.feature("DISPLAY.page_states")
KNOWN_WRONG = False                       # True before the code commit of "one calculation"
ROWS = 6000


def _module():
    try:
        from RootInteractive.InteractiveDrawing.bokeh import PageStates
        return PageStates
    except ImportError:
        raise KnownDefect("a page cannot save its state")


def _known(f):
    """Before the code of the snapshots, every test here is an expected failure."""
    try:
        _module()
        return f
    except KnownDefect:
        return pytest.mark.xfail(strict=True, raises=KnownDefect, reason="a page cannot save its state")(f)


def _known_wrong(why):
    return pytest.mark.xfail(strict=True, raises=AssertionError, reason=why) if KNOWN_WRONG else lambda f: f


# ------------------------------------------------------------------ the pages

def _data(seed=1, parts=("K", "p", "pi"), low=-1.):
    r = np.random.default_rng(seed)
    d = pd.DataFrame({"tgl": r.uniform(low, 1, ROWS), "mult": r.exponential(1, ROWS), "chi2": r.uniform(0, 4, ROWS),
                      "side": r.integers(0, 3, ROWS)})
    d["dEdx"] = 1 + .1 * d.tgl ** 2 - .02 * d.mult + r.normal(0, .1, ROWS)
    d["part"] = r.choice(parts, ROWS)
    d.loc[r.random(ROWS) < .1, "mult"] = np.nan
    return d


WIDGETS = [["range", ["tgl"]], ["range", ["mult"]], ["slider", ["side", 0, 2, 1, 1], {"toggleable": True}],
           ["multiSelect", ["part"]], ["spinnerRange", ["chi2"]], ["spinner", ["nBins"]], ["select", ["yv"]],
           ["textQuery", {"name": "query"}], ["slider", ["shift"]]]
PARAMETERS = [{"name": "nBins", "value": 20}, {"name": "yv", "value": "dEdx", "options": ["dEdx", "chi2"]},
              {"name": "shift", "value": 0., "range": [0, 1]}, {"name": "minEntries", "value": 3}]
LAYOUT = {"Selection": [[0, 1, 2], [3, 4, 7]], "Parameters": [[5, 6, 8]]}


def _write(path, df=None, snapshots=True, widgets=None, parameters=None, widget_layout=None, **options):
    import RootInteractive.InteractiveDrawing.bokeh.bokehDrawSA as sa
    from bokeh.io import save
    from bokeh.plotting import output_file
    from bokeh.resources import INLINE
    _module()
    figures = [[["bin_center"], ["bin_count"], {"source": "h1"}], [["bin_center"], ["bin_count"], {"source": "h2"}],
               [["tgl"], ["yv"], {"visualization_type": "scatter"}], {"size": 3}]
    histograms = [{"name": "h1", "variables": ["dEdx+shift"], "nbins": "nBins", "range": [0, 2]},
                  {"name": "h2", "variables": ["tgl"], "nbins": "nBins", "range": [-1, 1]}]
    options = {"layout": {"histograms": [[0, 1]], "scatter": [[2]]}, "nPointRender": 500, **options}
    show, sa.show = sa.show, lambda *a, **k: None
    try:
        output_file(str(path))
        out = sa.bokehDrawSA.fromArray(
            _data() if df is None else df, None, figures, copy.deepcopy(WIDGETS if widgets is None else widgets),
            widgetLayout=copy.deepcopy(LAYOUT if widget_layout is None else widget_layout), histogramArray=histograms,
            parameterArray=copy.deepcopy(PARAMETERS if parameters is None else parameters), snapshots=snapshots, **options)
        save(out.pAll, filename=str(path), resources=INLINE, title="page")
    finally:
        sa.show = show
    return out


JS = r"""() => {
  const D = Bokeh.documents[0], M = () => [...D._all_models.values()], S = M().find(m => m.type === "PageStates")
  const figures = v => { if (v.model?.type === "Figure") return [v]
    const kids = typeof v.model?.active === "number" ? [v.child_views[v.model.active]] : v.child_views ?? []
    return kids.filter(x => x != null).flatMap(figures) }
  const tabs = M().filter(m => m.type === "LazyTabs" && m.renderers.some(r => r.length > 0))
  const T = window.T = {S, M, get: n => S.resolve().find(c => c.spec.name === n), idle: () => S.idle(),
    // every number of the drawn series of the open tab, also the hidden columns of a mark
    drawn: (needed = true) => { const o = {}; Object.values(Bokeh.index).flatMap(figures).forEach((f, i) => f.model.renderers.forEach((r, j) => {
      if (r.type !== "GlyphRenderer" || !r.visible) return
      for (const c of ["x", "y", "upper", "lower", "x0", "x1", "y0", "y1", "top", "bottom", "left", "right"]) {
        const field = r.glyph[c]?.field; if (field == null) continue
        const a = r.data_source.get_column(field); if (a != null) o[`${i} ${j} ${r.glyph.type} ${c}`] = Array.from(a, x => typeof x === "number" && !Number.isFinite(x) ? String(x) : x) } }))
      if (needed && Object.keys(o).length === 0) throw new Error("no drawn series is found: this comparison would compare nothing"); return o },
    open: async i => { for (const t of tabs) if (i < t.tabs.length) t.active = i; await S.idle(); await new Promise(r => setTimeout(r, 30)); await S.idle() },
    // the rows that all controls keep, of the main table
    rows: () => { const o = {}; M().filter(m => m.type === "LazyIntersectionFilter").forEach((m, i) => { const b = m.v_compute(); let h = 2166136261, n = 0
      for (let j = 0; j < b.length; j++) if (b[j]) { n++; h = Math.imul(h ^ j, 16777619) } o[i] = [n, h >>> 0] }); return o },
    all: async () => { await S.idle(); const o = {controls: S.capture().controls, rows: T.rows(), drawn: []}, n = Math.max(1, ...tabs.map(t => t.tabs.length)), was = tabs.map(t => t.active)
      for (let i = 0; i < n; i++) { await T.open(i); o.drawn.push(T.drawn(false)) }
      if (o.drawn.every(x => Object.keys(x).length === 0)) throw new Error("no drawn series is found: this comparison would compare nothing")
      tabs.forEach((t, i) => { t.active = was[i] }); await S.idle(); return o },
    // as a user: the models of the controls are changed, the small buttons are pressed
    set: async (controls) => { const r = await S.restore({controls: {...S.capture().controls, ...controls}, parameters: S.parameters}); await S.idle(); return r }}
}"""


class Page:
    def __init__(self, session, path, ctx=None):
        from .test_headless_display import _open_browser_page
        self.session, self.path, self.own = session, path, ctx is None
        if ctx is None:
            self.ctx, self.page, self.errors = _open_browser_page(session, path)
        else:
            self.ctx, self.page, self.errors = ctx, ctx.new_page(), []
            self.page.on("pageerror", lambda x: self.errors.append(str(x)))
            self.page.goto(path.resolve().as_uri())
        self.page.set_viewport_size({"width": 1300, "height": 900})
        self.ready()

    def ready(self):
        self.page.wait_for_function("window.Bokeh && Bokeh.documents.length > 0 && Bokeh.documents[0].is_idle")
        self.page.evaluate(JS)
        self.page.wait_for_function("() => !T.S.active || T.S.opened")

    def js(self, code, arg=None):
        return self.page.evaluate(code, arg)

    def all(self):
        return self.js("() => T.all()")

    def set(self, controls):
        out = self.js("c => T.set(c)", controls)
        assert not out["problems"] and not out["failed"], out
        return out

    def go(self, name):
        out = self.js("n => T.S.go(n)", name)
        self.js("() => T.idle()")
        return out

    def save(self, name):
        assert self.js("n => T.S.save(n)", name) == name

    def controls(self):
        return self.js("() => T.S.capture().controls")

    def names(self):
        return self.js("() => [...T.S.snapshots.keys()]")

    def message(self):
        return self.js("() => T.S.message")

    def tab(self):
        self.page.locator(".bk-tab", has_text="Snapshots").click()
        self.page.wait_for_timeout(50)

    def click(self, text):
        self.page.locator(".ri-snap button", has_text=re.compile(f"^{re.escape(text)}$")).click()
        self.js("() => T.idle()")
        self.page.wait_for_timeout(150)

    def text(self):
        return self.page.locator(".ri-snap").inner_text()

    def close(self, errors=()):
        found = [e for e in self.errors if not any(x in e for x in errors)]
        if self.own:
            self.ctx.close()
        assert not found, found


@pytest.fixture(scope="module")
def pages(headless_session, tmp_path_factory):
    """The page of these tests, built once, and a function that opens it."""
    try:
        folder = tmp_path_factory.mktemp("snapshots")
        path = folder / "first page.html"
        out = _write(path)
    except KnownDefect:
        yield None
        return

    class Pages:
        states = out.pageStates

        @staticmethod
        def open(p=path, ctx=None):
            return Page(headless_session, p, ctx)

        @staticmethod
        def write(name, **k):
            _write(folder / name, **k)
            return folder / name
    Pages.path, Pages.folder = path, folder
    yield Pages


def _pages(pages):
    _module()
    return pages


def _same(a, b, where=""):
    """The first difference between two results of T.all()."""
    assert a["controls"] == b["controls"], (where, a["controls"], b["controls"])
    assert a["rows"] == b["rows"], (where, a["rows"], b["rows"])
    assert len(a["drawn"]) == len(b["drawn"])
    for i, (x, y) in enumerate(zip(a["drawn"], b["drawn"])):
        assert x.keys() == y.keys(), (where, i)
        for k in x:
            assert x[k] == y[k], (where, "tab", i, k, [z for z in zip(x[k], y[k]) if z[0] != z[1]][:3])


def _keep(df, controls):
    """The rows that a state keeps, calculated with pandas from the form of the file."""
    keep = np.ones(len(df), bool)
    for c in ("tgl", "mult", "chi2"):
        (a, b), state = controls[c]["value"], controls[c]["state"]
        x = df[c].to_numpy()
        ok, inside = np.isfinite(x), np.ones(len(df), bool)
        with np.errstate(invalid="ignore"):
            if a != "min":
                inside &= x >= a
            if b != "max":
                inside &= x <= b
        keep &= {"off": ~np.zeros(len(df), bool), "on": ok & inside, "¬": ok & ~inside, "+∅": inside | ~ok, "−∅": ok & inside,
                 "¬+∅": ~inside | ~ok, "¬−∅": ok & ~inside, "∅": ~ok}[state]
    v, state = controls["side"]["value"], controls["side"]["state"]
    if state != "off":
        keep &= (np.abs(df.side - v) <= .5) ^ (state == "¬")
    v, state = controls["part"]["value"], controls["part"]["state"]
    if state != "off" and not (v == "all" and state == "on"):
        keep &= df.part.isin(["K", "p", "pi"] if v == "all" else v) ^ (state == "¬")
    if controls["query"]["value"] == "return tgl > mult":
        keep &= (df.tgl > df.mult).to_numpy()
    return np.asarray(keep)


def _check_numpy(df, result):
    controls = result["controls"]
    keep = _keep(df, controls)
    n = controls["nBins"]["value"]
    for i, (x, low, high) in enumerate([(df.dEdx + (0 if controls["shift"]["value"] == "min" else controls["shift"]["value"]), 0, 2), (df.tgl, -1, 1)]):
        y = np.array(result["drawn"][0][f"{i} 0 Scatter y"])
        assert len(y) == n
        assert np.array_equal(y, np.histogram(x[keep], bins=n, range=(low, high))[0]), (i, controls)
    # the points of the scatter figure are selected rows
    drawn = result["drawn"][1]
    points = set(zip(drawn["0 0 Scatter x"], drawn["0 0 Scatter y"]))
    assert points <= set(zip(df.tgl[keep], df[controls["yv"]["value"]][keep]))
    assert len(points) == min(500, keep.sum())


A = {"tgl": {"value": [0, .5], "state": "on"}, "mult": {"value": [.25, 1], "state": "¬−∅"}, "part": {"value": ["p", "pi"], "state": "on"},
     "nBins": {"value": 10}, "yv": {"value": "chi2"}}
B = {"tgl": {"value": ["min", .3], "state": "¬"}, "mult": {"value": ["min", 2], "state": "+∅"}, "part": {"value": "all", "state": "on"},
     "chi2": {"value": [1, "max"], "state": "on"}, "side": {"value": 1, "state": "on"}, "nBins": {"value": 40}, "shift": {"value": .25},
     "query": {"value": "return tgl > mult", "state": "on"}}


# ------------------------------------------------------------------ 1. names and parameters

@pytest.mark.browser_display
@FEATURE
@_known
def test_s1_every_control_has_a_fixed_name(pages, tmp_path):
    states = _pages(pages).states
    names = [c["name"] for c in states.controls]
    assert names == ["tgl", "mult", "side", "part", "chi2", "nBins", "yv", "query", "shift"]
    assert states.parameters == {"minEntries": 3} and states.not_saved == []
    assert states.data["rows"] == ROWS and states.data["sum of tgl"] == pytest.approx(_data().tgl.sum(), rel=1e-8)
    assert states.page == "first page" and states.named
    # another order of the controls and one more control: the same names, the same state in the code
    other = _write(tmp_path / "b.html", widgets=[["range", ["dEdx"]], *WIDGETS[::-1]], widget_layout=[list(range(10))]).pageStates
    assert {c["name"] for c in other.controls} == {*names, "dEdx"}
    assert {k: v for k, v in other.start.items() if k != "dEdx"} == states.start


@pytest.mark.browser_display
@FEATURE
@_known
def test_s1_equal_names_are_refused(tmp_path):
    _module()
    twice = [*WIDGETS, ["spinnerRange", ["tgl"]]]
    layout = [list(range(len(twice)))]
    with pytest.raises(ValueError, match=r"two controls have the name 'tgl' \(range and spinnerRange\).*'name'"):
        _write(tmp_path / "a.html", widgets=twice, widget_layout=layout)
    twice[-1].append({"name": "tgl fields"})
    assert _write(tmp_path / "b.html", widgets=twice, widget_layout=layout).pageStates.controls[-1]["name"] == "tgl fields"
    # a page without snapshots stays as it is; the later control gets a number
    del twice[-1][-1]
    out = _write(tmp_path / "c.html", widgets=twice, widget_layout=layout, snapshots=None)
    assert [c["name"] for c in out.pageStates.controls if "tgl" in c["name"]] == ["tgl", "tgl (2)"] and not out.pageStates.active


@pytest.mark.browser_display
@FEATURE
@_known
def test_s1_a_parameter_that_cannot_be_saved_is_named(tmp_path, headless_session):
    _module()
    parameters = [*PARAMETERS, {"name": "function", "value": len}, {"name": "limits", "value": np.array([1., 2.])}]
    path = tmp_path / "a.html"
    out = _write(path, parameters=parameters, widgets=[w for w in WIDGETS if w[0] != "textQuery"], widget_layout=[list(range(8))])
    assert out.pageStates.not_saved == ["function"] and out.pageStates.parameters == {"minEntries": 3, "limits": [1., 2.]}
    page = Page(headless_session, path)
    page.save("x")
    assert "cannot be saved: function" in page.message()
    page.close()


@pytest.mark.browser_display
@FEATURE
@_known
@pytest.mark.parametrize("option,words", [
    (3, "snapshots must be True, a path or a dictionary"), ({"state": 1}, "unknown ['state']"), ({"default": "a"}, "'default' needs 'states'"),
    ({"states": {"a": {"tlg": [0, 1]}}}, "'tlg', which is not on this page"), ({"states": {"start": {}}}, "belongs to the state in the code"),
    ({"states": {"a": {}}, "default": "b"}, "the default 'b' is none of the states ['a']"), ({"name": 4}, "name must be a text"),
    ({"states": {"a": {"tgl": {"valeu": 1}}}}, "'value'"), ({"states": {"a": 5}}, "must be a dictionary"),
    ({"states": {"format": "other"}}, "is no file with RootInteractive snapshots")])
def test_s1_wrong_options_are_refused_by_name(tmp_path, option, words):
    _module()
    with pytest.raises(ValueError, match=re.escape(words)):
        _write(tmp_path / "a.html", snapshots=option)


# ------------------------------------------------------------------ 2. save, restore, continue

@pytest.mark.browser_display
@FEATURE
@_known
def test_s2_each_control_alone(pages):
    """One page, one control after the other: saved, back to start, restored. The numbers are numpy's."""
    df = _data()
    page = _pages(pages).open()
    start = page.all()
    _check_numpy(df, start)
    assert start["controls"] == dict(pages.states.start)
    cases = [("tgl", [-.5, .25], s) for s in ("on", "¬", "off")]
    cases += [("mult", [.5, "max"], s) for s in ("+∅", "−∅", "¬+∅", "¬−∅", "∅", "off")]
    cases += [("side", 2, s) for s in ("on", "¬", "off")] + [("part", ["K"], "on"), ("part", ["K", "pi"], "¬"), ("part", [], "on")]
    cases += [("chi2", [1, 3], "on"), ("chi2", ["min", 3], "¬"), ("chi2", [3, 1], "on"), ("nBins", 7, None), ("yv", "chi2", None),
              ("shift", .5, None), ("query", "return tgl > mult", "on")]
    for name, value, state in cases:
        wanted = {"value": value, **({"state": state} if state else {})}
        page.set({name: wanted})
        there = page.all()
        assert there["controls"] == {**start["controls"], name: wanted}
        _check_numpy(df, there)
        page.save("one")
        assert page.go("start")["problems"] == []
        _same(start, page.all(), f"start after {name}")
        assert page.go("one")["problems"] == []
        _same(there, page.all(), f"{name} = {value} {state}")
        page.go("start")
    page.close()


@pytest.mark.browser_display
@FEATURE
@_known
def test_s2_the_history_does_not_count(pages):
    """The same state after other states, forwards and backwards, and on a fresh page whose tabs were never opened."""
    df, seen = _data(), {}
    page = _pages(pages).open()
    seen["start"] = page.all()
    for name, controls in (("A", A), ("B", B)):
        page.go("start")
        page.set(controls)
        seen[name] = page.all()
        _check_numpy(df, seen[name])
        page.save(name)
    for name in ("start", "A", "B", "A", "start", "B", "start", "A", "A"):
        out = page.go(name)
        assert not out["problems"] and not out["missing"] and not out["failed"], out
        _same(seen[name], page.all(), name)
    file = page.js("() => T.S.file()")
    page.close()
    for name in ("B", "A"):
        fresh = pages.open()
        assert fresh.js("t => T.S.load(t)", file)
        fresh.js("async n => { await T.S.go(n, true) }", name)      # the second tab was never opened; true: as "Use text"
        _same(seen[name], fresh.all(), f"{name} on a fresh page")
        fresh.go("start")
        _same(seen["start"], fresh.all(), f"start after {name} on a fresh page")
        fresh.close()


@pytest.mark.browser_display
@FEATURE
@_known
def test_s2_continue_in_another_browser(pages):
    """The main requirement: save, load the file in another browser, restore, go on. Then all is as if it was done on one page."""
    page = _pages(pages).open()
    page.set(A)
    page.save("A")
    file = page.js("() => T.S.file()")
    more = {"tgl": {"value": [-.75, .75], "state": "on"}, "chi2": {"value": ["min", 2], "state": "on"}, "nBins": {"value": 16},
            "mult": {"value": [.25, 1], "state": "off"}}
    page.set(more)
    wanted = page.all()
    page.close()
    other = pages.open()
    other.js("t => T.S.load(t)", file)
    assert other.go("A")["problems"] == []
    other.set(more)
    result = other.all()
    _same(wanted, result)
    _check_numpy(_data(), result)
    content = json.loads(file)
    assert content["format"] == "RootInteractive snapshots" and content["version"] == 1 and content["data"]["rows"] == ROWS
    assert content["snapshots"][0]["controls"]["tgl"] == {"value": [0, .5], "state": "on"}
    assert content["snapshots"][0]["parameters"] == {"minEntries": 3}
    assert content["definition"]["controls"]["tgl"]["kind"] == "range"
    other.close()


WRONG = [("tgl", {"value": [0]}, None, "is no range"), ("tgl", {"value": "0"}, None, "is no range"), ("tgl", {"value": ["max", "min"]}, None, "is no range"),
         ("tgl", {"value": [None, 1]}, None, "is no range"), ("tgl", {"value": [.5, 0]}, None, "is empty"), ("tgl", {"value": [2, 3]}, None, "is empty"),
         ("tgl", {"value": [-2, .5]}, ["min", .5], "-2 is below the control"), ("tgl", {"value": [0, 9]}, [0, "max"], "9 is above the control"),
         ("tgl", {"value": [0, .5], "state": "on?"}, [0, .5], "no state \"on?\""), ("nBins", {"value": 7.5}, None, "no whole number"),
         ("nBins", {"value": 0}, None, "is not between 1"), ("nBins", {"value": "20"}, None, "is no number"), ("nBins", {"value": None}, None, "is no number"),
         ("shift", {"value": 3}, None, "is not between 0 and 1"), ("part", {"value": "pi"}, None, "is no list"),
         ("part", {"value": ["d"]}, None, "no entry d"), ("part", {"value": ["pi", "d"]}, ["pi"], "no entry d here, used pi"),
         ("yv", {"value": "tgl"}, None, "no entry tgl"), ("yv", {"value": ["chi2"]}, None, "is no entry"), ("query", {"value": 1}, None, "is no text"),
         ("chi2", {"value": [1]}, None, "is no range"), ("other", {"value": 1}, None, "other: not on this page"),
         ("minEntries", {"value": 5}, None, "minEntries has no control: it is 3 here and 5")]


@pytest.mark.browser_display
@FEATURE
@_known
def test_s2_what_does_not_fit_is_reported(pages):
    """Every wrong value goes to the value in the code, or to what is possible, with a message; the other controls are restored."""
    page = _pages(pages).open()
    start = page.controls()
    page.set({"chi2": {"value": [1, 2], "state": "on"}})
    for name, entry, used, words in WRONG:
        rest = {"mult": {"value": [.5, 1], "state": "−∅"}}
        state = {**start, name: {**({"state": start[name]["state"]} if "state" in start.get(name, {}) else {}), **entry}, **rest}
        out = page.js("c => T.S.restore({controls: c})", state)
        assert len(out["problems"]) == 1 and words in out["problems"][0], (name, entry, out)
        assert not out["failed"]
        expected = {**start, **rest}
        if used is not None:
            expected[name] = {**start[name], "value": used}
        assert page.controls() == expected, (name, entry)
    # what is missing in the state goes to the value in the code, and the page names it
    page.set(A)
    out = page.js("() => T.S.restore({controls: {tgl: {value: [0, .5]}, nBins: {value: 5}}})")
    assert set(out["missing"]) == {"tgl (button)", *start} - {"tgl", "nBins"} and out["problems"] == []
    assert page.controls() == {**start, "tgl": {"value": [0, .5], "state": "on"}, "nBins": {"value": 5}}
    page.close()


@pytest.mark.browser_display
@FEATURE
@_known
def test_s2_after_an_error_the_state_before_is_back(pages):
    page = _pages(pages).open()
    page.set(B)
    before = page.all()
    page.js("""() => { const m = T.get("yv").models[0], real = Object.getOwnPropertyDescriptor(Object.getPrototypeOf(m), "value") ?? Object.getOwnPropertyDescriptor(m, "value")
        Object.defineProperty(m, "value", {configurable: true, get: () => m.properties.value.get_value(), set: () => { throw new Error("broken control") }}); window.back = () => { delete m.value; if (real) Object.defineProperty(m, "value", real) } }""")
    out = page.js("c => T.S.restore({controls: {...T.S.start, ...c}})", A)
    assert out["failed"] and "the state before is back: broken control" in out["problems"][0]
    page.js("() => back()")
    _same(before, page.all())
    # a small button that does not react is reported
    page.js("() => { const p = T.get('tgl').popup; window.was = p.js_event_callbacks; p.js_event_callbacks = {} }")
    out = page.js("() => T.S.restore({controls: {...T.S.start, tgl: {value: ['min', 'max'], state: 'off'}}})")
    assert out["failed"] and out["problems"] == ["stopped, the state before is back: tgl: its button is ¬, not off"], out
    _same(before, page.all(), "a button that does not react")
    # the state that was marked stays marked, and the page says that nothing is restored
    page.save("B")
    page.save("other")
    page.go("B")
    page.js("() => { T.S.snapshots.get('other').controls = {...T.S.start, tgl: {value: ['min', 'max'], state: 'off'}} }")
    assert page.go("other")["failed"] and page.js("() => [T.S.chosen, T.S.changed]") == ["B", False]
    assert page.message().startswith("Not restored: stopped, the state before is back")
    page.close()


@pytest.mark.browser_display
@FEATURE
@_known
def test_s2_an_error_in_one_figure_does_not_stop_the_others(pages):
    """One histogram fails while the page calculates: it is reported, all other figures and tables calculate, and nothing stays held."""
    page = _pages(pages).open()
    page.js(COUNT)                                       # the page also writes the error to the console
    kinds = ["LazyIntersectionFilter", "HistogramCDS"]
    for kind in kinds:
        page.go("start")
        page.js("""k => { const m = T.M().find(m => m.type === k), f = m.release.bind(m); window.calculated = {}
            m.release = () => { m.release = f; f(); throw new Error('broken figure') } }""", kind)
        out = page.js("c => T.S.restore({controls: {...T.S.start, ...c}})", A)
        page.js("() => T.idle()")
        assert out["problems"] == ["a calculation stopped with an error: broken figure"] and not out["failed"], out
        assert page.js("() => T.M().filter(m => m._held).map(m => m.type)") == [], kind
        assert sum(k.startswith("HistogramCDS") for k in page.js("() => calculated")) == 2
        _check_numpy(_data(), page.all())
    page.close(errors=["broken figure"])


@pytest.mark.browser_display
@FEATURE
@_known
def test_s2_a_query_with_an_error(pages):
    """A text that cannot be used: the page says so, when it is saved and when it is restored, and takes the query of the code: the same
    rows, whatever was on the page before."""
    page, df = _pages(pages).open(), _data()
    for text, words in (("return tgl > ", "SyntaxError"), ("return tgl > nothing", "nothing is not defined")):
        page.go("start")
        page.set({"nBins": {"value": 12}, "tgl": {"value": [-.5, "max"], "state": "on"}, "query": {"value": "return tgl > .25"}})
        page.js("t => { T.get('query').models[0].value = t }", text)
        page.js("() => T.idle()")
        assert page.js("() => T.rows()")["0"][0] == int((df.tgl > .25).sum())            # the page keeps the query before
        page.save("wrong")
        assert "the text of query has an error" in page.message()
        for before in ({}, {"query": {"value": "return tgl < 0"}}, {"query": {"value": "return tgl > .9"}}):
            page.go("start")
            if before:
                page.set(before)
            out = page.go("wrong")
            assert len(out["problems"]) == 1 and not out["failed"], out
            assert words in out["problems"][0] and f"the text of the code is used, not {text}" in out["problems"][0]
            assert out["problems"][0] in page.message()
            now = page.all()
            assert now["controls"]["query"]["value"] == "return true" and now["controls"]["nBins"]["value"] == 12
            assert now["rows"]["0"][0] == int((df.tgl >= -.5).sum())
            _check_numpy(df, now)
    page.close(errors=["cannot be built", "nothing is not defined"])


def _computed(path):
    """A range on the column scaled = scale * tgl, whose ends follow the parameter scale."""
    aliases = [{"name": "scaled", "variables": ["tgl"], "parameters": ["scale"], "func": "return scale*tgl"}]
    widgets = [["range", ["scaled"]], ["slider", ["scale"]], *WIDGETS]
    return path.write("scaled.html", aliasArray=aliases, widgets=widgets, widget_layout=[list(range(len(widgets)))],
                      parameters=[{"name": "scale", "value": 1., "range": [1, 4]}, *PARAMETERS])


COMPUTED = {"parameter, then range": ([("scale", 3), ("scaled", [-2, 2.5])], lambda t: (3 * t >= -2) & (3 * t <= 2.5), [-2, 2.5]),
            "only the parameter": ([("scale", 3)], lambda t: t < 9, ["min", "max"]),
            "one end": ([("scale", 3), ("scaled", [-2, 3])], lambda t: 3 * t >= -2, [-2, "max"]),
            "a cut at the first ends": ([("scale", 3), ("scaled", [-2, 2]), ("scaled", "first")], lambda t: (3 * t >= t.min()) & (3 * t <= t.max()), "first"),
            "range, then parameter": ([("scaled", [-.5, .5]), ("scale", 3)], lambda t: abs(3 * t) <= .5, [-.5, .5]),
            "outside of the ends": ([("scale", 3), ("scaled", [.5, 2]), ("scale", 1)], lambda t: t >= .5, [.5, 2]),
            "all outside": ([("scale", 3), ("scaled", [1.5, 2]), ("scale", 1)], lambda t: t > 9, [1.5, 2])}


def _same_rows(a, b, where):
    """As _same; an end of the range outside of the values may be written as "max", because all rows up to there are kept."""
    a, b = copy.deepcopy(a), copy.deepcopy(b)
    if "outside" in where:
        for x in (a, b):
            assert x["controls"]["scaled"]["value"][1] in (2, "max"), (where, x["controls"]["scaled"])
            x["controls"]["scaled"]["value"][1] = None
    _same(a, b, where)


@pytest.mark.browser_display
@FEATURE
@_known
def test_s2_a_range_on_a_column_that_follows_a_parameter(pages):
    """The same rows at the first click, in another browser and at the second click, compared with numpy, without a message (only a range that keeps no
    row is named)."""
    path, tgl = _computed(_pages(pages)), _data().tgl
    page = pages.open(path)
    seen, first = {}, [tgl.min(), tgl.max()]
    assert page.js("() => T.get('scaled').models[0].value") == first
    for name, (steps, keep, value) in COMPUTED.items():
        page.go("start")
        value = first if value == "first" else value            # the slider already stands there on a new page, but keeps every row
        for control, x in steps:
            x = first if x == "first" else x
            page.js("([k, x]) => { T.get(k).models[0].value = x }", [control, x])
            page.js("() => T.idle()")
        seen[name] = page.all()
        assert seen[name]["rows"]["0"][0] == int(keep(tgl).sum()) and seen[name]["controls"]["scaled"]["value"] == value, (name, seen[name]["controls"]["scaled"])
        page.save(name)
    file = page.js("() => T.S.file()")
    for name in ("start", *COMPUTED, *reversed(COMPUTED)):
        out = page.go(name)
        assert [x for x in out["problems"] if "outside of the values here" not in x] == [] and len(out["problems"]) == (name == "all outside"), (name, out)
        if name in seen:
            _same_rows(seen[name], page.all(), name)
            page.save(name)                            # saved again, it is still the same
    page.close()
    for name in COMPUTED:
        fresh = pages.open(path)
        assert fresh.js("t => T.S.load(t)", file)
        for turn in (1, 2):
            assert len(fresh.go(name)["problems"]) == (name == "all outside"), (name, turn)
            _same_rows(seen[name], fresh.all(), f"{name}, another browser, click {turn}")
        fresh.close()


@pytest.mark.browser_display
@FEATURE
@_known
def test_s2_a_value_of_the_code_outside_its_control_and_an_empty_field(pages):
    """A parameter that starts outside of its slider: a value that does not fit goes to the value of the code, not to the one before. An
    empty number field changes nothing on the page, so its last number is saved."""
    path = _pages(pages).write("outside.html", parameters=[{"name": "nBins", "value": 20}, *PARAMETERS[1:2], {"name": "shift", "value": 2., "range": [0, 1]}, PARAMETERS[3]])
    page = pages.open(path)
    for before in (.25, .75):
        page.set({"shift": {"value": before}})
        out = page.js("() => T.S.restore({controls: {...T.S.start, shift: {value: 3}}})")
        assert page.controls()["shift"]["value"] == 2 and len(out["problems"]) == 1 and "the value of the code is used" in out["problems"][0], out
        page.set({"shift": {"value": before}})
        assert page.go("start")["problems"] == [] and page.controls()["shift"]["value"] == 2
    page.set({"nBins": {"value": 35}, "shift": {"value": 0}})
    before = page.all()
    field = page.page.locator("input.bk-input[type=text]:visible, input.bk-input[type=number]:visible")
    page.page.locator(".bk-tab", has_text="Parameters").click()
    field.first.fill("")
    field.first.press("Tab")
    page.js("() => T.idle()")
    assert page.js("() => T.get('nBins').models[0].value") is None
    page.save("empty")
    assert page.js("() => T.S.snapshots.get('empty').controls.nBins.value") == 35
    page.go("start")
    assert page.go("empty")["problems"] == []
    _same(before, page.all(), "an empty field")
    page.close()


@pytest.mark.browser_display
@FEATURE
@_known
def test_s2_other_data(pages):
    """Limits at the end of a control and lists with all entries keep everything there also with other data (rules S2, S3)."""
    page = _pages(pages).open()
    page.set({"tgl": {"value": ["min", .5], "state": "on"}, "part": {"value": ["K", "p"], "state": "on"}})
    page.save("cut")
    page.set({"part": {"value": ["K", "p", "pi"], "state": "on"}})
    assert page.controls()["part"]["value"] == "all"
    page.save("all")
    file = page.js("() => T.S.file()")
    page.close()
    df = _data(5, parts=("K", "d", "e"), low=-3)
    other = pages.open(pages.write("other.html", df=df))
    other.js("t => T.S.load(t)", file)
    for _ in range(2):                                      # the message comes at each click
        assert other.go("all")["problems"] == []
        assert "made with other data: 6000 rows" in other.message()
        result = other.js("() => T.rows()")
        assert result["0"][0] == int((df.tgl <= .5).sum())                   # d, e and tgl < -1 are kept
    out = other.go("cut")
    assert out["problems"] == ["part: no entry p here, used K"]
    assert other.js("() => T.rows()")["0"][0] == int(((df.tgl <= .5) & (df.part == "K")).sum())
    other.go("start")
    assert other.message() == ""
    other.close()


def _file(**k):
    return {"format": "RootInteractive snapshots", "version": 1, "snapshots": [{"name": "a", "controls": {}}], **k}


@pytest.mark.browser_display
@FEATURE
@_known
def test_s2_wrong_files_are_refused_in_python_and_in_the_page(pages):
    checkFile = _module().checkFile
    s = {"name": "a", "controls": {}}
    wrong = [[], 3, {}, {"format": "x", "version": 1, "snapshots": []}, _file(version=0), _file(version="1"), _file(version=2), _file(version=None),
             _file(version=True), _file(snapshots=None), _file(snapshots=[s, s]), _file(snapshots=[{**s, "name": "start"}]),
             _file(snapshots=[{**s, "name": " "}]), _file(snapshots=[{**s, "name": 1}]), _file(snapshots=[{"name": "a"}]),
             _file(snapshots=[{**s, "controls": []}]), _file(snapshots=[{**s, "controls": {"tgl": 3}}]), _file(snapshots=[{**s, "controls": {"tgl": None}}]),
             _file(snapshots=[{**s, "parameters": 2}]), _file(snapshots=["a"])]
    page = _pages(pages).open()
    page.set(A)
    before = page.controls()
    for content in wrong:
        with pytest.raises(ValueError):
            checkFile(content, "file")
        assert page.js("t => T.S.load(t)", json.dumps(content)) is False, content
        assert "Not loaded" in page.message()
    assert page.js("t => T.S.load(t)", "{") is False and "no JSON file" in page.message()
    assert page.names() == [] and page.controls() == before
    checkFile(_file(), "file")
    assert page.js("t => T.S.load(t)", json.dumps(_file())) and page.names() == ["a"]
    page.close()


@pytest.mark.browser_display
@FEATURE
@_known
def test_s2_an_older_page_without_the_tab(pages, tmp_path):
    """No option: no tab, nothing kept in the browser; but the same function restores a state."""
    page = _pages(pages).open(pages.write("old.html", snapshots=None))
    assert page.page.locator(".bk-tab", has_text="Snapshots").count() == 0
    start = page.all()
    page.set(B)
    there = page.all()
    page.js("s => T.S.restore({controls: s})", start["controls"])
    _same(start, page.all())
    page.js("s => T.S.restore({controls: s})", there["controls"])
    _same(there, page.all())
    assert page.js("() => localStorage.length") == 0
    page.close()


@pytest.mark.browser_display
@FEATURE
@_known
def test_s2_a_column_computed_in_the_browser(pages):
    """The ends of its control are known only in the browser: the page opens in a cut, and "min" and "max" are the real ends."""
    aliases = [{"name": "twice", "variables": ["tgl"], "func": "return 2*tgl"}]
    widgets = [["range", ["twice"]], ["spinnerRange", ["twice"], {"name": "fields"}], ["slider", ["twice"], {"name": "one", "toggleable": True}], *WIDGETS]
    path = _pages(pages).write("alias.html", aliasArray=aliases, widgets=widgets, widget_layout=[list(range(len(widgets)))],
                               snapshots={"states": {"cut": {"twice": [-1, "max"]}, "pair": {"fields": ["min", .5]}}, "default": "cut"})
    page, df = pages.open(path), _data()
    assert page.message() == "" and page.controls()["twice"]["value"] == [-1, "max"]
    assert page.js("() => T.rows()")["0"][0] == int((2 * df.tgl >= -1).sum())
    page.go("pair")
    assert page.controls()["fields"]["value"] == ["min", .5] and page.js("() => T.rows()")["0"][0] == int((2 * df.tgl <= .5).sum())
    page.go("start")
    assert page.js("() => T.rows()")["0"][0] == ROWS and page.controls() == page.js("() => T.S.start")
    page.close()


COUNT = r"""() => { window.calculated = {}; window.told = {}
  for (const m of T.M()) {
    for (const k of ({HistoNdCDS: ['histogram', 'row_cells'], HistogramCDS: ['histogram'], HistoNdProfile: ['update', 'update_dfdraw'], DownsamplerCDS: ['update'],
                      LazyIntersectionFilter: ['v_compute']})[m.type] ?? []) {
      if (typeof m[k] !== 'function') continue
      const f = m[k].bind(m), name = `${m.type} ${m.name ?? m.id} ${k}`
      m[k] = (...a) => { const work = m.type !== 'LazyIntersectionFilter' || m.changed_booleans; if (work) calculated[name] = (calculated[name] ?? 0) + 1; return f(...a) } }
    if (m.type === 'DownsamplerCDS') m.change.connect(() => { told[m.id] = (told[m.id] ?? 0) + 1 }) } }"""


def _calculations(page, name):
    page.js("() => { window.calculated = {}; window.told = {} }")
    out = page.go(name)
    assert not out["problems"] and not out["failed"], out
    return page.js("() => calculated"), page.js("() => told")


@pytest.mark.browser_display
@FEATURE
@_known
@_known_wrong("each changed control calculates the figures again")
def test_s2_one_calculation_for_each_restore(pages):
    """Rule 7: first all controls, then one calculation of what the open tab shows; the result is the same (the tests above)."""
    page = _pages(pages).open()
    for name, controls in (("A", A), ("B", B)):
        page.go("start")
        page.set(controls)
        page.save(name)
    page.js(COUNT)
    for tab, histograms in ((0, 2), (1, 0)):
        page.js("i => T.open(i)", tab)
        for name in ("A", "B", "A", "start"):
            calculated, told = _calculations(page, name)
            assert max(calculated.values()) == 1 and max(told.values()) <= 1, (tab, name, calculated, told)
            assert sum(v for k, v in calculated.items() if k.startswith("HistogramCDS")) == histograms, (tab, name, calculated)
    # nothing changes: nothing is calculated
    assert _calculations(page, "start") == ({}, {})
    # after a restore a control works as before: one change, one calculation
    page.js("() => T.open(0)")
    page.js("() => { window.calculated = {} }")
    page.js("async () => { T.get('tgl').models[0].value = [0, .5]; await T.idle() }")
    assert set(page.js("() => Object.values(calculated)")) == {1}
    _check_numpy(_data(), page.all())
    page.close()


@pytest.mark.browser_display
@FEATURE
@_known
def test_s2_a_tab_opened_during_a_restore(pages):
    """The user opens another tab while a state is restored: the numbers of both tabs are right, and the tab that he left stays closed."""
    page = _pages(pages).open()
    page.set(A)
    page.save("A")
    wanted = page.all()
    page.go("start")
    for first, second in ((0, 1), (1, 0)):
        page.go("start")
        page.js("i => T.open(i)", first)
        page.js("""async i => { const go = T.S.go("A"); for (const t of T.M()) if (t.type === "LazyTabs" && t.renderers.some(r => r.length > 0)) t.active = i
            await go; await T.idle() }""", second)
        watched = page.js("""i => T.M().filter(m => m.type === "LazyTabs").flatMap(t => t.renderers.map((r, j) => [r.length, j === i, r.every(x => x.watched === (j === i))])).filter(x => x[0])""", second)
        assert all(x[2] for x in watched), watched
        _same(wanted, page.all(), f"tab {second} opened during the restore")
    page.close()


# ------------------------------------------------------------------ 3. the tab

@pytest.mark.browser_display
@FEATURE
@_known
def test_s3_save_restore_delete_with_clicks(pages):
    page = _pages(pages).open()
    page.set({"tgl": {"value": [0, .5], "state": "on"}})
    page.tab()
    assert "start (changed, not saved): tgl = 0 ... 0.5" in page.text()
    page.page.locator(".ri-snap input[type=text]").fill("state A")
    page.page.keyboard.press("Enter")
    page.page.wait_for_timeout(100)
    assert page.names() == ["state A"] and "state A: tgl = 0 ... 0.5" in page.text()
    page.click("start (default)")
    assert page.controls() == page.js("() => T.S.start") and "start: as in the code" in page.text()
    page.set({"nBins": {"value": 5}})
    page.page.wait_for_timeout(200)
    page.click("Save")                                       # without a name
    assert page.names() == ["state A", "snapshot 2"]
    page.click("state A")
    assert page.controls()["tgl"]["value"] == [0, .5] and page.controls()["nBins"]["value"] == 20
    page.page.locator(".ri-snap input[type=text]").fill("start")
    page.click("Save")
    assert "belongs to the state in the code" in page.text() and len(page.names()) == 2
    page.click("Delete")
    assert page.names() == ["snapshot 2"] and "now (not saved): tgl = 0 ... 0.5" in page.text()
    assert page.page.locator(".ri-snap button", has_text="Delete").is_disabled()
    # the browser keeps the states of this page
    page.page.reload()
    page.ready()
    assert page.names() == ["snapshot 2"] and page.controls() == page.js("() => T.S.start")
    page.close()


def _saved_page(page, path):
    page.tab()
    with page.page.expect_download() as d:
        page.click("Save page")
    d.value.save_as(path)
    return d.value.suggested_filename


@pytest.mark.browser_display
@FEATURE
@_known
def test_s3_make_default_and_save_page(pages, tmp_path):
    """The new page opens in the chosen state in a browser that knows nothing; saved once more it is the same page. It is made from
    the page as it was written, not from the page on the screen."""
    page = _pages(pages).open()
    page.set(A)
    page.tab()
    page.page.locator(".ri-snap input[type=text]").fill("state A")
    page.click("Save")
    page.click("Make default")
    wanted = page.all()
    page.set({"nBins": {"value": 33}})
    first = tmp_path / "first.html"
    assert _saved_page(page, first) == "first_page_with_snapshots.html"
    assert "the changes of now are not in the new page" in page.text() and "the new page opens in state A" in page.text()
    page.page.reload()
    page.ready()
    assert page.controls() == wanted["controls"]                     # the browser opens it in the default state too
    page.close()
    original, new = pages.path.read_text(), first.read_text()
    script = re.search(r'<script type="application/json" id="ri-snapshots">.*?</script>', new, re.S).group(0)
    assert re.sub(r"\s+", "", new.replace(script, "")) == re.sub(r"\s+", "", original)
    opened = pages.open(first)
    _same(wanted, opened.all(), "the saved page")
    second = tmp_path / "second.html"
    opened.js("() => T.S.remove('state A')")
    _saved_page(opened, second)
    # the state was deleted: a page saved now does not have it, and the older page of this browser does not bring it back
    again = pages.open(first, opened.ctx)
    assert again.names() == [] and again.controls() == again.js("() => T.S.start")
    again.close()
    opened.close()
    last = pages.open(second)
    assert last.names() == [] and last.js("() => document.querySelectorAll('#ri-snapshots').length") == 1
    last.close()


@pytest.mark.browser_display
@FEATURE
@_known
def test_s3_states_given_to_the_page_builder(pages, tmp_path):
    states = {"narrow": {"tgl": [0, .5], "part": ["pi"], "mult": {"value": [0.5, "max"], "state": "−∅"}}, "wide": {"nBins": 8}}
    path = _pages(pages).write("given.html", snapshots={"states": states, "default": "narrow", "queries": ['adf.draw("dEdx:tgl")']})
    page = pages.open(path)
    assert page.names() == ["narrow", "wide"] and page.message() == ""
    now = page.all()
    assert now["controls"]["tgl"] == {"value": [0, .5], "state": "on"} and now["controls"]["part"]["value"] == ["pi"]
    _check_numpy(_data(), now)
    # the browser does not keep what belongs to the code, so a change of the code is seen; an own state of the same name counts
    page.js("() => T.S.save('mine')")
    kept = json.loads(page.js("() => localStorage.getItem(T.S.key)"))
    assert [s["name"] for s in kept["snapshots"]] == ["mine"]
    file = tmp_path / "states.json"
    file.write_text(page.js("() => T.S.file()"))
    assert json.loads(file.read_text())["definition"]["queries"] == ['adf.draw("dEdx:tgl")']
    page.close()
    # the file of the page, given to the page builder
    page = pages.open(pages.write("from_file.html", snapshots=str(file)))
    assert page.names() == ["narrow", "wide", "mine"]
    _same(now, page.all(), "the default of the file")
    page.close()


@pytest.mark.browser_display
@FEATURE
@_known
@pytest.mark.parametrize("told", [True, False])
def test_s3_two_windows(pages, told):
    """Both windows save, one deletes: nothing is lost, and nothing comes back; also when the browser does not tell one window
    what the other one did."""
    one = _pages(pages).open()
    two = pages.open(pages.path, one.ctx)
    if not told:
        for window in (one, two):
            window.js("() => removeEventListener('storage', T.S._on_storage)")
    # the browser needs a moment to pass on what a window has saved: a user sees a state before he clicks it
    seen = lambda window, what: window.page.wait_for_function(f"() => {{ const f = JSON.parse(localStorage.getItem(T.S.key) ?? '{{}}'); return {what} }}")
    one.save("from A")
    seen(two, "f.snapshots?.some(s => s.name === 'from A')")
    two.save("from B")
    assert set(two.names()) == {"from A", "from B"}
    seen(one, "f.snapshots?.some(s => s.name === 'from B')")
    assert one.js("() => T.S.make_default('from B')") is True
    assert set(one.names()) == {"from A", "from B"}
    two.js("() => T.S.remove('from A')")
    seen(one, "f.deleted?.['from A'] != null")
    one.save("third")
    assert set(one.names()) == {"from B", "third"}
    one.page.reload()
    one.ready()
    assert set(one.names()) == {"from B", "third"} and one.js("() => T.S.default_name") == "from B"
    two.close()
    one.close()


@pytest.mark.browser_display
@FEATURE
@_known
def test_s3_what_another_window_did_meanwhile(pages):
    """The browser has not told this window what the other one did: a file has all states; a state that was replaced is not marked as the one
    on the page; "Use text" allows only the text that the user has read; no state is saved in the middle of a restore."""
    one = _pages(pages).open()
    two = pages.open(pages.path, one.ctx)
    for window in (one, two):
        window.js("() => removeEventListener('storage', T.S._on_storage)")
    wait = lambda window, what: window.page.wait_for_function(f"() => JSON.parse(localStorage.getItem(T.S.key) ?? '{{}}').snapshots?.some(s => {what})")
    one.set({"nBins": {"value": 7}})
    one.save("cut")
    wait(two, "s.name === 'cut'")
    assert [s["name"] for s in json.loads(two.js("() => T.S.file()"))["snapshots"]] == ["cut"]
    assert '"cut"' in two.js("() => T.S.page_text()")
    # the other window saves another state with this name
    two.set({"nBins": {"value": 9}})
    two.save("cut")
    wait(one, "s.controls.nBins.value === 9")
    one.save("mine")
    one.go("cut")
    assert one.controls()["nBins"]["value"] == 9 and one.js("() => T.S.chosen") == "cut"
    two.set({"nBins": {"value": 11}})
    two.save("cut")
    wait(one, "s.controls.nBins.value === 11")
    one.js("() => T.S.make_default('mine')")
    assert one.js("() => [T.S.chosen, T.S.snapshots.get('cut').controls.nBins.value]") == [None, 11] and one.controls()["nBins"]["value"] == 9
    # the text that the user has read, and another one that came meanwhile
    entry = lambda t: json.dumps(_file(snapshots=[{"name": "text", "controls": {**one.js("() => T.S.start"), "query": {"value": t, "state": "on"}}}]))
    one.js("t => T.S.load(t)", entry("window.first = 1; return true"))
    one.tab()
    one.click("text")
    assert "window.first = 1" in one.text()
    one.js("""() => { const f = JSON.parse(localStorage.getItem(T.S.key)), s = f.snapshots.find(s => s.name === 'text')
        s.controls.query.value = 'window.second = 1; return true'; s.time = '2999-01-01T00:00:00.000Z'; localStorage.setItem(T.S.key, JSON.stringify(f)) }""")
    one.click("Use text")
    assert one.js("() => [window.first, window.second]") == [None, None] and "window.second = 1" in one.text()
    one.click("Use text")
    assert one.js("() => [window.first, window.second]") == [None, 1]
    # a save in the middle of a restore
    assert one.js("async () => { const go = T.S.go('cut'), name = T.S.save('half'), said = T.S.message; await go; return [name, said, T.S.snapshots.has('half')] }") == \
        [None, "a state is being restored: save again when the page is ready", False]
    two.close()
    one.close()


@pytest.mark.browser_display
@FEATURE
@_known
def test_s3_loading_a_file_keeps_the_own_states(pages, tmp_path):
    page = _pages(pages).open()
    page.set({"nBins": {"value": 9}})
    page.save("my cuts")
    page.save("same")
    page.js("() => T.S.make_default('my cuts')")
    file, entry = tmp_path / "f.json", lambda n: {"tgl": {"value": [0, n], "state": "on"}}
    content = _file(data={"rows": 5}, default="state A", snapshots=[
        {"name": "state A", "controls": entry(.5)}, {"name": "my cuts", "controls": entry(.25)},
        {"name": "same", "controls": page.controls(), "parameters": {"minEntries": 3}}])
    file.write_text(json.dumps(content))
    page.tab()
    load = lambda: (page.page.locator(".ri-snap input[type=file]").first.set_input_files(str(file)), page.page.wait_for_timeout(200))
    load()
    assert page.names() == ["my cuts", "same", "state A", "my cuts (file)"], page.names()
    assert "2 states loaded, 1 already here; my cuts is now my cuts (file)" in page.text()
    assert page.js("() => T.S.default_name") == "my cuts" and page.controls()["nBins"]["value"] == 9
    page.go("my cuts (file)")
    assert page.controls()["tgl"]["value"] == [0, .25] and "made with other data: 5 rows" in page.text()
    page.go("my cuts")
    assert page.controls()["nBins"]["value"] == 9 and page.controls()["tgl"]["value"] == ["min", "max"]
    # the same file again, after it was edited
    content["snapshots"][0]["controls"] = entry(.75)
    file.write_text(json.dumps(content))
    load()
    assert page.names()[-1] == "my cuts (file 2)" or "state A (file)" in page.names()
    page.go("state A (file)")
    assert page.controls()["tgl"]["value"] == [0, .75]
    page.close()


@pytest.mark.browser_display
@FEATURE
@_known
def test_s3_texts_of_a_file_are_never_run(pages, tmp_path):
    """A name is shown as text. A program text is shown and used only after "Use text", also when it comes with a saved page."""
    page = _pages(pages).open()
    start = page.controls()
    program = "window.ran = (window.ran ?? 0) + 1; return tgl > 0"
    name = '<img src=x onerror="window.ran=1">'
    content = _file(snapshots=[{"name": name, "controls": {**start, "query": {"value": program, "state": "on"}, "nBins": {"value": 6}}}])
    page.js("t => T.S.load(t)", json.dumps(content))
    page.tab()

    def look(p):
        p.click(name)
        assert p.js("() => window.ran") is None and p.controls()["query"]["value"] == "return true"
        assert p.controls()["nBins"]["value"] == 6                                 # the rest is restored
        assert name in p.text() and program in p.text() and p.page.locator(".ri-snap img").count() == 0
    look(page)
    new = tmp_path / "new.html"
    _saved_page(page, new)
    page.close()
    other = pages.open(new)
    other.tab()
    look(other)
    other.click("Use text")
    assert other.js("() => window.ran") >= 1 and other.controls()["query"]["value"] == program
    assert other.page.locator(".ri-snap button", has_text="Use text").count() == 0
    other.go("start")
    other.go(name)                                                                 # the user has agreed: not asked again
    assert other.controls()["query"]["value"] == program
    other.close()


@pytest.mark.browser_display
@FEATURE
@_known
def test_s3_many_names_are_a_menu(pages):
    page = _pages(pages).open()
    page.tab()
    width = lambda: page.js("() => Math.max(...[...T.M()].filter(m => m.type === 'SnapshotsTab').map(() => document.documentElement.scrollWidth))")
    normal = width()
    for i in range(6):
        page.js("async i => { await T.set({nBins: {value: 5 + i}}); T.S.save(`state with a rather long name ${i}`) }", i)
    page.page.wait_for_timeout(100)
    assert page.page.locator(".ri-snap select").count() == 0 and width() == normal
    for i in range(6, 21):
        page.js("async i => { await T.set({nBins: {value: 5 + i}}); T.S.save(`state with a rather long name ${i}`) }", i)
    page.page.wait_for_timeout(100)
    menu = page.page.locator(".ri-snap select")
    assert menu.count() == 1 and width() == normal and page.page.locator(".ri-snap button").count() < 14
    menu.select_option(label="state with a rather long name 12")
    page.page.wait_for_timeout(300)
    assert page.controls()["nBins"]["value"] == 17
    page.set({"nBins": {"value": 40}})
    page.click("Restore")
    assert page.controls()["nBins"]["value"] == 17
    page.close()


@pytest.mark.browser_display
@FEATURE
@_known
def test_s3_what_the_browser_cannot_read_or_keep(pages):
    page = _pages(pages).open()
    newer = json.dumps(_file(version=2))
    page.js("t => localStorage.setItem(T.S.key, t)", newer)
    page.save("x")
    assert "cannot be read" in page.message() and page.js("() => localStorage.getItem(T.S.key)") == newer and page.names() == ["x"]
    page.js("() => { localStorage.removeItem(T.S.key); Storage.prototype.setItem = () => { throw new Error('full') } }")
    page.save("y")
    assert 'this browser cannot keep the states: use "Save page"' in page.message() and page.names() == ["x", "y"]
    page.close()


@pytest.mark.browser_display
@FEATURE
@_known
@pytest.mark.parametrize("layout,options", [([[0, 1, 2], [3, 4, 5], [6, 7, 8]], {}), (None, {"page_layout": "window"})])
def test_s3_controls_without_tabs_and_the_window_layout(pages, layout, options):
    page = _pages(pages).open(pages.write("layout.html", widget_layout=layout, **options))
    titles = page.page.locator(".bk-tab").all_inner_texts()
    assert titles[-2:] == (["Controls", "Snapshots"] if layout else ["Parameters", "Snapshots"])
    page.tab()
    assert page.page.locator(".ri-snap").is_visible()
    if options:
        assert page.js("() => document.documentElement.scrollHeight <= window.innerHeight")
    page.close()


# ------------------------------------------------------------------ 4. the pages of RootInteractive

CHANGE_ALL = r"""async () => { const S = T.S, to = {}
  for (const c of S.resolve()) { const m = c.models[0], e = {...S.start[c.spec.name]}, t = m.type
    if (t === "RangeSlider") e.value = [m.start + .2 * (m.end - m.start), "max"]
    else if (t === "Slider") e.value = m.start + .5 * (m.end - m.start)
    else if (c.spec.kind === "spinnerRange") e.value = [c.models[0].value + .1 * (c.models[1].value - c.models[0].value), "max"]
    else if (t === "Spinner") e.value = m.value + (Number.isInteger(m.value) ? 2 : .1)
    else if (t === "MultiSelect") e.value = m.options.slice(0, Math.ceil(m.options.length / 2)).map(o => Array.isArray(o) ? o[0] : o)
    else if (t === "Select") { const o = m.options.map(o => Array.isArray(o) ? o[0] : o); e.value = o[Math.min(1, o.length - 1)] }
    else if (t === "Toggle") e.value = !m.active
    to[c.spec.name] = e }
  return await T.set(to) }"""


@pytest.mark.browser_display
@FEATURE
@_known
@pytest.mark.parametrize("which", ["template", "grid"])
def test_s4_the_pages_of_rootinteractive(headless_session, tmp_path, request, which):
    """The dashboard of the template and a facet grid: all controls changed, saved, and restored on a fresh page: the same numbers."""
    _module()
    path = tmp_path / "page.html"
    if which == "template":
        path = request.getfixturevalue("template_page_file")
    else:
        from bokeh.io import save
        from bokeh.resources import INLINE
        from . import test_headless_facet_grid_native_two_groups_and_counts as G
        parameters = [{"name": "nX", "value": 10, "range": [2, 40]}, {"name": "least", "value": 0, "range": [0, 50]}]
        arrays = G._page(G._hist([G.Y, ("fFt0Occ", "nX", [0, 200000]), G.RATE, G.A, G.B], unbinned_projections=True, statistics="dfdraw"),
                         "mean", {"source": "h_0", "visualization_type": "scatter+line", "error": "sem", "min_entries": "least",
                                  **G._by([G.RATE], [G.A, G.B])}, parameters=parameters, widgets=[["spinner", ["nX"]], ["slider", ["least"]]])
        save(G._build(G._rows(), arrays).pAll, filename=str(path), resources=INLINE, title="grid")
    page = Page(headless_session, path)
    start = page.all()
    out = page.js(CHANGE_ALL)
    assert not out["failed"] and out["changed"] >= 2, out
    there = page.all()
    assert there != start
    page.js("s => T.S.restore({controls: s})", start["controls"])
    _same(start, page.all(), "back at start")
    page.close()
    fresh = Page(headless_session, path)
    out = fresh.js("s => T.S.restore({controls: s})", there["controls"])
    assert not out["problems"] and not out["missing"], out
    _same(there, fresh.all(), "on a fresh page")
    fresh.close()
