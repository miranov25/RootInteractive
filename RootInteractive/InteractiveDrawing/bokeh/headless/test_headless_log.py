"""PHASE_5_6_1: the log of all interactions, and its replay (the Architect, 2026-12-29: "always resources logging and exporting, catching all
interactions" and "make a log in a way that we can replay what we did").

In plain words. A page writes down each action of the user: controls, tabs, restored states, zoom, curves hidden with the legend, points
selected, errors; with time, memory, the selected rows and a check number of everything that is drawn. The log is saved as a file and
played again, in the page or by the monitor.
- written (test_l1_...): real keys and a real mouse; every action is there, once, with the right numbers (the rows compared with numpy);
- replayed (test_l2_...): on the same page, on a page opened again, and with 40 random actions: every control, the selected rows, every drawn
  number and the zoom are as they were; a wrong number and other data are noticed;
- files (test_l3_...): damaged files are refused, program text waits for the user, the log stays complete and small;
- the monitor (test_l4_...) plays the same file.
Author: Claude10.RI, 2026-12-29.
"""
from __future__ import annotations

import json
import re

import numpy as np
import pytest

from .test_headless_facet_grid_native_drawing import KnownDefect
from .test_headless_snapshots import A, B, Page, _same, _write

FEATURE = pytest.mark.feature("DISPLAY.page_states")
FORMAT = "RootInteractive interaction log"


def _module():
    from .dashboards import page_monitor
    from pathlib import Path
    if not (Path(__file__).parents[1] / "PageLog.ts").exists():
        raise KnownDefect("a page does not write down what the user does")
    return page_monitor


def _known(f):
    """Before the code, every test here is an expected failure."""
    try:
        _module()
        return f
    except KnownDefect:
        return pytest.mark.xfail(strict=True, raises=KnownDefect, reason="a page does not write down what the user does")(f)


PLACE = """() => { const o = {}; for (const f of T.M().filter(m => m.type === 'Figure')) for (const a of ['x_range', 'y_range'])
    if (f[a].have_updated_interactively === true) o[`${f.title?.text} ${a} ${Object.keys(o).length}`] = [f[a].start, f[a].end]
    o.hidden = T.M().filter(m => m.type === 'GlyphRenderer' && !m.visible).length
    o.tabs = T.M().filter(m => m.type === 'LazyTabs').map(m => m.active); return o }"""


class Logged(Page):
    def ready(self):
        super().ready()
        self.js("() => { window.P = T.M().find(m => m.type === 'PagePerformance'); window.L = P.log }")
        self.page.wait_for_function("() => L.first != null")

    def steps(self):
        self.js("() => T.idle()")
        self.page.wait_for_timeout(450)
        return self.js("() => L.file().steps")

    def new(self, seen):
        """The steps since `seen`, which is moved on."""
        steps = self.steps()
        out = steps[len(seen):]
        seen[:] = steps
        return out

    def set(self, controls):
        """One action, one step: actions that come before the result of the last one is on the screen are one step."""
        out = super().set(controls)
        self.steps()
        return out

    def place(self):
        return self.js(PLACE)

    def replay(self, log=None):
        if log is not None:
            assert self.js("t => L.load(t)", log if isinstance(log, str) else json.dumps(log)) is None
        out = self.js("() => L.replay(0)")
        self.js("() => T.idle()")
        return out

    def figure(self, i=0):
        """The middle of a drawn figure of the open tab."""
        boxes = [b for b in (x.bounding_box() for x in self.page.locator(".bk-Canvas").all()) if b]
        return boxes[i]["x"] + boxes[i]["width"] / 2, boxes[i]["y"] + boxes[i]["height"] / 2

    def drag(self, x, y, dx, dy):
        mouse = self.page.mouse
        mouse.move(x, y), mouse.down(), mouse.move(x + dx, y + dy, steps=5), mouse.up()

    def tool(self, title, i=0):
        self.page.locator(f"[title='{title}']:visible").nth(i).click()


@pytest.fixture(scope="module")
def standard(tmp_path_factory):
    """The standard page of the monitor: profiles with mean and median, histograms, points; nine controls, four states."""
    try:
        monitor = _module()
    except KnownDefect:
        return None
    return monitor.standard_page(tmp_path_factory.mktemp("log") / "page.html", 6000)


def _check_number(rows):
    """The check number of the places of the selected rows, as the page calculates it."""
    h = 2166136261
    for i in rows:
        h = ((h ^ int(i)) * 16777619) & 0xffffffff
    return h


# ------------------------------------------------------------------ 1. what is written down

@pytest.mark.browser_display
@FEATURE
@_known
def test_l1_every_action_is_written_down(headless_session, standard):
    monitor = _module()
    page, seen, df = Logged(headless_session, standard), [], monitor.table(6000)
    g = page.page
    # keys on a slider: the rows are those of numpy
    g.locator(".noUi-handle").first.focus()
    g.keyboard.press("ArrowRight")
    (step,) = page.new(seen)
    lo = step["changed"]["tgl"]["value"][0]
    assert step["action"] == "control" and list(step["changed"]) == ["tgl"] and step["changed"]["tgl"] == {"value": [lo, "max"], "state": "on"}
    keep = np.flatnonzero(df["tgl"] >= lo)
    assert step["rows"] == [[len(keep), _check_number(keep)]] and len(keep) < 6000
    assert 0 < step["calculated_ms"] <= step["shown_ms"] and step["data_MB"] > 0 and step["tab"] == "profiles" and step["drawn"]["n"] > 100 and len(step["drawn"]["figures"]) == 8
    # the mouse: many positions, only those that were calculated; the last one is the state of the page
    box = g.locator(".noUi-handle").nth(1).bounding_box()
    page.drag(box["x"] + 5, box["y"] + 5, -90, 0)
    steps = page.new(seen)
    assert 1 <= len(steps) <= 6 and all(list(s["changed"]) == ["tgl"] for s in steps) and steps[-1]["changed"]["tgl"] == page.controls()["tgl"]
    # a list
    g.locator("select").first.select_option(index=0)
    (step,) = page.new(seen)
    assert step["changed"] == {"part": {"value": ["K"], "state": "on"}}
    # the small button of a control
    page.js("() => T.get('mult').popup.trigger_event(new (Bokeh.require('core/bokeh_events').MenuItemClick)('−∅'))")
    (step,) = page.new(seen)
    assert step["changed"] == {"mult": {"value": ["min", "max"], "state": "−∅"}}
    # a saved state, by a click on its name
    page.tab()
    page.click("one cut")
    steps = page.new(seen)
    assert [s["action"] for s in steps] == ["tab", "restore"] and steps[0]["opened"] == {"control tabs": "Snapshots"} and "calculated_ms" not in steps[0]
    assert steps[1]["state"] == "one cut" and set(steps[1]["changed"]) == {"tgl", "part", "mult"}
    assert steps[1]["rows"][0][0] == int(df["tgl"].between(-.5, .5).sum())
    # a tab with figures: its opening is calculated and timed
    g.locator(".bk-tab", has_text="histograms").click()
    (step,) = page.new(seen)
    assert (step["action"], step["opened"], step["tab"]) == ("tab", {"tabs": "histograms"}, "histograms") and step["calculated_ms"] > 0
    # an error on the page
    page.js("() => { setTimeout(() => { throw new Error('broken page') }, 0) }")
    (step,) = page.new(seen)
    assert step["action"] == "error" and "broken page" in step["error"]
    assert [s["at_s"] for s in seen] == sorted(s["at_s"] for s in seen)
    page.close(errors=["broken page"])


@pytest.mark.browser_display
@FEATURE
@_known
def test_l1_zoom_legend_and_points(headless_session, standard, tmp_path):
    """The mouse in the figures: moving, box zoom, wheel, reset, a curve hidden with the legend, points selected."""
    _module()
    page, seen = Logged(headless_session, standard), []
    page.page.locator(".bk-tab", has_text="points").click()
    page.new(seen)
    x, y = page.figure()
    page.drag(x, y, 60, 30)
    (step,) = page.new(seen)
    ranges = lambda: page.js("() => { const f = T.M().filter(m => m.type === 'Figure').find(m => m.x_range.have_updated_interactively); return f && {x: [f.x_range.start, f.x_range.end], y: [f.y_range.start, f.y_range.end]} }")
    assert step["action"] == "zoom" and list(step["zoom"].values()) == [ranges()] and list(step["zoom"])[0].startswith("points / figure")
    page.tool("Wheel Zoom")
    page.page.mouse.move(x, y)
    for _ in range(5):
        page.page.mouse.wheel(0, -100)
    (step,) = page.new(seen)
    assert list(step["zoom"].values()) == [ranges()]
    page.tool("Box Select")
    page.tool("Reset")
    assert [list(s["zoom"].values()) for s in page.new(seen) if s["action"] == "zoom"] == [["reset"]] and ranges() is None
    # the middle of the points, found on the screen: a box around them selects many
    at = page.js("""() => { const f = L._figures.find(x => x.name.startsWith('points')).model, find = v => v.model === f ? v : (v.child_views ?? []).map(find).find(x => x)
        const v = Object.values(Bokeh.index).map(find).find(x => x), b = v.el.getBoundingClientRect(), g = v.renderer_view(f.renderers[0]).glyph
        const mid = a => Array.from(a).sort((p, q) => p - q)[a.length >> 1]; return [b.left + mid(g.sx), b.top + mid(g.sy)] }""")
    page.drag(at[0] - 40, at[1] - 30, 80, 60)
    steps = page.new(seen)
    points = [s for s in steps if s["action"] == "points"]
    assert len(points) == 1 and points[0]["points"]["type"] == "rect" and points[0]["points"]["selected"] > 10, steps
    page.close()
    # a legend whose click hides a curve
    from .test_headless_snapshots import _data
    import RootInteractive.InteractiveDrawing.bokeh.bokehDrawSA as sa
    from bokeh.io import save
    from bokeh.resources import INLINE
    show, sa.show = sa.show, lambda *a, **k: None
    try:
        out = sa.bokehDrawSA.fromArray(_data(), None, [[["tgl"], ["dEdx", "dEdx*2"], {}]], [["range", ["tgl"]]], layout=[[0]], widgetLayout=[[0]], snapshots=True)
        save(out.pAll, filename=str(tmp_path / "legend.html"), resources=INLINE, title="legend")
    finally:
        sa.show = show
    page = Logged(headless_session, tmp_path / "legend.html")
    at = page.js("""() => { const find = v => v.model?.type === 'Legend' && v.model.click_policy === 'hide' ? v : (v.child_views ?? []).concat([...(v.renderer_views?.values() ?? [])]).map(find).find(x => x)
        const v = Object.values(Bokeh.index).map(find).find(x => x); if (v == null) return null; const b = v.parent.el.getBoundingClientRect()
        for (let sy = 0; sy < b.height; sy += 4) for (let sx = 0; sx < b.width; sx += 4) if (v._hit_test(sx, sy) != null) return [b.left + sx + 2, b.top + sy + 2]; return null }""")
    assert at is not None
    page.page.mouse.click(*at)
    steps = page.steps()
    assert [s["action"] for s in steps] == ["legend"] and list(steps[0]["curves"].values()) == [False]
    log, place, drawn = page.js("() => L.file()"), page.place(), page.js("() => T.drawn()")
    assert place["hidden"] == 1
    page.page.reload()
    page.ready()
    out = page.replay(log)
    assert out["differs"] == [] and out["problems"] == [] and page.place() == place
    assert page.js("() => T.drawn()") == drawn
    page.close()


# ------------------------------------------------------------------ 2. the replay

def _random(page, seed, n):
    """Actions as a user does them, in random order."""
    r, g = np.random.default_rng(seed), page.page
    for _ in range(n):
        kind = r.integers(0, 10)
        if kind <= 3:
            name = r.choice(["tgl", "rate", "qPt", "dEdx", "nCl", "mult"])
            a, b = sorted(r.uniform(0, 1, 2))
            page.js("([n, a, b]) => { const m = T.get(n).models[0], w = m.end - m.start; m.value = [m.start + a * w, m.start + b * w] }", [str(name), a, b])
        elif kind == 4:
            page.js("v => { T.get('part').models[0].value = v }", [str(x) for x in r.choice(["K", "p", "pi"], r.integers(0, 4), replace=False)])
        elif kind == 5:
            page.js("v => { T.get('nBins').models[0].value = v }", int(r.integers(2, 40)))
        elif kind == 6:
            name, state = str(r.choice(["mult", "tgl"])), str(r.choice(["on", "off", "−∅", "¬"]))
            page.js("([n, s]) => { const c = T.get(n), has = c.popup.menu.some(x => (Array.isArray(x) ? x[1] : x) === s); if (has) c.popup.trigger_event(new (Bokeh.require('core/bokeh_events').MenuItemClick)(s)) }", [name, state])
        elif kind == 7:
            g.locator(".bk-tab", has_text=str(r.choice(["profiles", "histograms", "points"]))).click()
        elif kind == 8:
            page.go(str(r.choice(["start", "one cut", "missing values", "nothing left", "seven controls"])))
        else:
            page.drag(*page.figure(), int(r.integers(-40, 40)), int(r.integers(5, 40)))
        if r.random() < .7:                   # else the next action comes before the end of this one
            page.js("() => T.idle()")
            g.wait_for_timeout(int(r.integers(0, 60)))


@pytest.mark.browser_display
@FEATURE
@_known
@pytest.mark.parametrize("seed", [1, 2, 3])
def test_l2_a_random_session_is_replayed(headless_session, standard, seed):
    """40 random actions; the page opened again and the log replayed: the same controls, rows, drawn numbers, zoom and tabs. Then the same
    log on this page once more, from the state where it is now, and the log that this page has written itself."""
    _module()
    page = Logged(headless_session, standard)
    _random(page, seed, 40)
    steps = page.steps()
    log, place, numbers = page.js("() => L.file()"), page.place(), page.js("() => T.drawn()")
    everything = page.all()
    assert len(steps) >= 15 and {"control", "tab", "zoom"} <= {s["action"] for s in steps}
    page.page.reload()
    page.ready()
    for turn in ("on a new page", "once more"):
        out = page.replay(log)
        assert out["steps"] == out["of"] == len(steps) and out["differs"] == [] and out["problems"] == [], (turn, out)
        assert page.place() == place, turn
        assert page.js("() => T.drawn()") == numbers, turn
        _same(everything, page.all(), turn)
        page.js("i => T.M().filter(m => m.type === 'LazyTabs')[0].active = i", int(np.random.default_rng(seed).integers(0, 3)))
    own = page.steps() and page.js("() => L.file()")
    assert own["steps"][0]["action"] == "replay" or own["steps"][1]["action"] == "replay"
    page.page.reload()
    page.ready()
    final = page.replay(own)
    assert final["differs"] == [] and final["problems"] == []
    _same(everything, page.all(), "the page's own log after a replay")
    page.close()


@pytest.mark.browser_display
@FEATURE
@_known
def test_l2_what_was_done_before_a_replay(headless_session, standard):
    """A log is replayed on a page where the user has already cut and zoomed: nothing of this is left. The page's own log, saved directly
    after the replay, leads to the same page."""
    _module()
    page = Logged(headless_session, standard)
    page.set({"rate": {"value": [5, 20], "state": "on"}})
    page.drag(*page.figure(), 40, 20)
    page.steps()
    log, place, controls, drawn = page.js("() => L.file()"), page.place(), page.controls(), page.js("() => T.drawn()")
    page.page.reload()
    page.ready()
    page.set({"tgl": {"value": [-.2, .5], "state": "on"}})
    page.page.locator(".bk-tab", has_text="points").click()
    page.steps()
    page.drag(*page.figure(), 60, 30)
    page.steps()
    assert page.replay(log)["differs"] == []
    own = page.js("() => L.file()")
    assert (page.place(), page.controls()) == (place, controls) and page.js("() => T.drawn()") == drawn
    page.page.reload()
    page.ready()
    out = page.replay(own)
    assert out["differs"] == [] and out["problems"] == []
    assert (page.place(), page.controls()) == (place, controls) and page.js("() => T.drawn()") == drawn
    page.close()


@pytest.mark.browser_display
@FEATURE
@_known
def test_l2_a_wrong_number_is_noticed(headless_session, standard, tmp_path):
    """One drawn number 0.001 % higher, two curves exchanged, one row more selected; other data."""
    monitor = _module()
    page = Logged(headless_session, standard)
    page.set({"tgl": {"value": [-.5, .5], "state": "on"}})
    page.set({"rate": {"value": [5, 20], "state": "on"}})
    page.steps()
    log = page.js("() => L.file()")
    assert page.replay(log)["differs"] == []
    row = "const m = T.M().find(m => m.type === 'LazyIntersectionFilter'), f = L.rows.bind(L); L.rows = () => f().map(([n, h]) => [n + 1, h]); window.back = () => { L.rows = f }"
    one = "const s = T.M().find(m => m.type === 'GlyphRenderer' && m.glyph.type === 'Scatter').data_source, f = s.get_column.bind(s); " \
          "s.get_column = k => { const a = Array.from(f(k)); if (k === 'mean') a[2] *= 1.00001; return a }; window.back = () => { s.get_column = f }"
    two = "const [a, b] = T.M().filter(m => m.type === 'GlyphRenderer' && m.glyph.type === 'Scatter').slice(0, 2); const [f, g] = [a.data_source, b.data_source]; " \
          "const swap = (x, y) => { a.data_source = x; b.data_source = y }; swap(g, f); window.back = () => swap(f, g)"
    place = row.replace("[n + 1, h]", "[n, h + 1]")
    for fault, words in ((row, "rows selected"), (place, "other rows are selected"), (one, "other numbers are drawn"), (two, "numbers")):
        page.js(f"() => {{ {fault} }}")
        differs = page.replay(log)["differs"]
        assert differs and all(words in x for x in differs), (fault, differs)
        page.js("() => back()")
    assert page.replay(log)["differs"] == []
    page.close()
    page = Logged(headless_session, monitor.standard_page(tmp_path / "page.html", 5000))
    assert page.replay(log)["differs"]
    page.tab()
    text = page.page.locator(".ri-snap").inner_text()
    assert "The log was made with other data" in text and re.search(r"2 of 2 steps replayed: \d+ differences?", text), text
    page.close()


# ------------------------------------------------------------------ 3. the tab, the files

@pytest.mark.browser_display
@FEATURE
@_known
def test_l3_save_load_and_replay_with_the_buttons(headless_session, standard, tmp_path):
    _module()
    page = Logged(headless_session, standard)
    page.tab()
    assert page.page.locator(".ri-snap button", has_text="Save log").is_enabled()             # the tab was opened: one step
    page.set({"tgl": {"value": [-.5, .5], "state": "on"}})
    page.set({"rate": {"value": [5, 20], "state": "on"}})
    page.steps()
    assert "Log of this page (3 steps):" in page.text() and "last step: rate = 5 ... 20" in page.text()
    with page.page.expect_download() as d:
        page.click("Save log")
    d.value.save_as(tmp_path / "log.json")
    assert d.value.suggested_filename == "standard_page_of_the_monitor_log.json"
    log = json.loads((tmp_path / "log.json").read_text())
    assert (log["format"], log["version"], log["page"], log["data"]["rows"], len(log["steps"])) == (FORMAT, 2, page.js("() => T.S.page"), 6000, 3)
    before = page.all()
    page.set({"tgl": {"value": [0, .1], "state": "on"}})
    page.page.locator(".ri-snap input[type=file]").last.set_input_files(tmp_path / "log.json")
    page.page.wait_for_function("() => L.loaded != null")
    page.page.wait_for_timeout(100)
    assert "Log from a file (3 steps):" in page.text()
    page.page.locator(".ri-snap button", has_text="Replay").click()
    page.page.wait_for_function("() => L.playing?.step === 2")
    page.page.wait_for_timeout(50)
    assert "replaying step 2 of 3: tgl = -0.5 ... 0.5" in page.text()
    page.page.wait_for_function("() => L.playing == null && L.result != null")
    page.page.wait_for_timeout(100)
    assert "3 of 3 steps replayed: the same rows and the same drawn numbers as in the log" in page.text()
    _same(before, page.all(), "the replay")
    page.click("Close log")
    assert "Log of this page" in page.text()
    # stop
    page.js("() => { void L.replay(300) }")
    page.page.wait_for_function("() => L.playing?.step === 1")
    page.click("Stop")
    page.page.wait_for_function("() => L.playing == null")
    assert page.js("() => L.result.steps < L.result.of")
    page.close()


@pytest.mark.browser_display
@FEATURE
@_known
def test_l3_damaged_files_and_program_text(headless_session, tmp_path):
    """A wrong file changes nothing and is named; the program text of a file runs only after "Use text"."""
    _module()
    out = tmp_path / "page.html"
    _write(out)
    page = Logged(headless_session, out)
    page.set(A)
    page.set({"query": {"value": "return tgl > 0.2"}})
    page.steps()
    log, wanted = page.js("() => L.file()"), page.all()
    page.page.reload()
    page.ready()
    before = page.controls()
    damaged = [("{", "no JSON file"), ("[]", "no log"), (dict(log, format="RootInteractive snapshots"), "no log"), (dict(log, version=3), "version"), (dict(log, version=1), "record it again"), (dict(log, steps=None), "steps are missing"),
               (dict(log, first={}), "first state"), (dict(log, steps=[{"action": "control", "changed": {"tgl": 3}}]), "step 1 is damaged"),
               (dict(log, steps=[log["steps"][0], {"action": "zoom", "zoom": {"a": {"x": [0, None]}}}]), "step 2 is damaged"), (dict(log, steps=[{"action": "tab", "opened": {"tabs": 1}}]), "step 1"),
               *((dict(log, steps=[{**log["steps"][0], k: v}]), "step 1 is damaged") for k, v in (("rows", 3), ("rows", [5]), ("rows", [[5, -1]]), ("drawn", [1, 2, 3]),
                 ("drawn", {"n": 5}), ("drawn", {"n": 5, "figures": [[0, 1]]}), ("drawn", {"n": 5, "figures": [[0, 1, 2, None]]}), ("calculated_ms", "3"), ("points", 1), ("state", 5)))]
    for file, words in damaged:
        said = page.js("t => L.load(t)", file if isinstance(file, str) else json.dumps(file))
        assert said and words in said, (said, words)
    assert page.js("() => L.loaded") is None and page.controls() == before
    result = page.replay(log)
    assert any("query: program text of a file, not used" in x for x in result["problems"]) and result["differs"]
    assert page.controls()["query"] == before["query"]
    page.tab()
    page.page.wait_for_timeout(100)
    assert "Program text of the file, not used: query = return tgl > 0.2" in page.text()
    page.click("Use text")
    result = page.replay()
    assert result["differs"] == [] and result["problems"] == []
    _same(wanted, page.all(), "with the text")
    # a text among the parameters is a text of the file, too
    page.js("() => { L.loaded = null }")
    hidden = copy_of(log)
    hidden["first"]["controls"].pop("query")
    hidden["first"]["parameters"] = {"query": "window.ran = 1; return true"}
    hidden["steps"] = []
    result = page.replay(hidden)
    assert page.js("() => [L.foreign, L.texts(), window.ran]") == [True, [["query", "window.ran = 1; return true"]], None] and any("not used" in x for x in result["problems"])
    # another log cannot be loaded while one is replayed, and gives its text no permission
    late = copy_of(log)
    late["steps"] = [{"action": "control", "changed": {"nBins": {"value": 13}}}, {"action": "control", "changed": {"query": {"value": "window.ran = 1; return true", "state": "on"}}}]
    page.js("t => L.load(t)", json.dumps(late))
    page.js("() => { window.result = L.replay(300) }")
    page.page.wait_for_function("() => L.playing?.step === 1")
    assert "a replay is running" in page.js("t => L.load(t)", json.dumps(dict(log, steps=[])))
    page.js("() => { L.loaded = null; L.foreign = false }")
    page.js("() => result")
    assert page.js("() => window.ran") is None
    # names that this page does not have
    other = copy_of(log)
    other["steps"] = [{"action": "tab", "opened": {"tabs": "no such tab"}}, {"action": "zoom", "zoom": {"figure 99": "reset"}}, {"action": "control", "changed": {"other": {"value": 1}}}]
    problems = page.replay(other)["problems"]
    assert [any(w in x for x in problems) for w in ("no tab no such tab", "no figure 99", "other: not on this page")] == [True] * 3, problems
    page.close()


def copy_of(x):
    return json.loads(json.dumps(x))


@pytest.mark.browser_display
@FEATURE
@_known
def test_l3_the_page_does_not_move_at_the_first_step(headless_session, standard):
    """The tab "Snapshots" has the lines of the log from the beginning, so its height, and with it the plots, stay as they are."""
    _module()
    page = Logged(headless_session, standard)
    height = "() => [...Bokeh.index.query(v => v.model.type === 'SnapshotsTab')][0].el.getBoundingClientRect().height"
    page.page.wait_for_timeout(200)
    before = page.js(height)
    assert before > 0 and page.js("() => L.steps.length") == 0
    page.set({"tgl": {"value": [-.5, .5], "state": "on"}})
    assert page.js(height) == before
    page.tab()
    assert "last step: tab Snapshots" in page.text() and page.js(height) == before
    page.close()


@pytest.mark.browser_display
@FEATURE
@_known
def test_l3_an_incomplete_log_is_not_a_success(headless_session, standard):
    """Steps without numbers are named as not checked; a control that the log does not have is named."""
    monitor = _module()
    page = Logged(headless_session, standard)
    page.set({"tgl": {"value": [-.5, .5], "state": "on"}})
    page.set({"rate": {"value": [5, 20], "state": "on"}})
    log = page.js("() => L.file()")
    assert page.replay(log)["unchecked"] == 0
    for lost in (("rows", "drawn"), ("rows",), ("drawn",)):
        part = copy_of(log)
        for k in lost:
            del part["steps"][0][k]
        out = page.replay(part)
        assert out["unchecked"] == 1 and out["differs"] == [], (lost, out)
    nothing = copy_of(log)
    nothing["steps"][0]["drawn"] = {"n": 0, "figures": []}
    assert page.replay(nothing)["unchecked"] == 1
    page.tab()
    page.page.wait_for_timeout(100)
    assert "2 of 2 steps replayed: 1 not checked, because the log has no numbers for it" in page.text() and "the same rows and" not in page.text()
    less = copy_of(log)
    del less["first"]["controls"]["rate"]
    assert any("not in the log, the value of the code is used: rate" in x for x in page.replay(less)["problems"])
    page.close()
    out = monitor.measure(headless_session, standard, rounds=1, log=json.dumps(part))
    assert len(out["not_checked"]) == 1 and "NOT CHECKED" in monitor.text(out) and "the same rows and" not in monitor.text(out)


@pytest.mark.browser_display
@FEATURE
@_known
def test_l3_a_query_with_an_error_is_replayed_as_it_was(headless_session, tmp_path):
    """The user types an error and corrects it: at each step the replay has the same rows as the session."""
    _module()
    out = tmp_path / "page.html"
    _write(out)
    page = Logged(headless_session, out)
    for text in ("return tgl > .25", "return tgl > ", "return tgl > nothing", "return tgl > .5"):
        page.js("t => { T.get('query').models[0].value = t }", text)
        page.steps()
    log = page.js("() => L.file()")
    assert len({s["rows"][0][0] for s in log["steps"]}) == 2 and len(log["steps"]) == 4
    page.page.reload()
    page.ready()
    page.js("t => L.load(t)", json.dumps(log))
    page.js("() => { L.foreign = false }")
    for _ in range(2):
        result = page.js("() => L.replay(0)")
        assert result["differs"] == [] and result["unchecked"] == 0 and len(result["problems"]) == 2, result
    page.close(errors=["cannot be built", "nothing is not defined"])


def _profile(path, y, order=None, start=1.7e12):
    """The mean of y in 60 bins of a time in ms, and a cut."""
    import pandas as pd
    import RootInteractive.InteractiveDrawing.bokeh.bokehDrawSA as sa
    from bokeh.io import save
    from bokeh.plotting import output_file
    from bokeh.resources import INLINE
    r = np.random.default_rng(1)
    u, noise, cut = r.uniform(-1, 1, 6000), r.normal(0, .05, 6000), r.uniform(0, 1, 6000)
    df = pd.DataFrame({"time": start + 3.6e6 * u, "dEdx": y(1 + .2 * u ** 2 + noise, u), "cut": cut})
    df = df if order is None else df.iloc[order].reset_index(drop=True)
    show, sa.show = sa.show, lambda *a, **k: None
    try:
        output_file(str(path))
        out = sa.bokehDrawSA.fromArray(
            df, None, [[["bin_center_1"], ["entries"], {"source": "h_0"}] if order is not None else [["bin_center_1"], ["mean"], {"source": "h_0"}], {"size": 5}],
            [["range", ["cut"]]], layout=[[0]], widgetLayout=[[0]], snapshots={"name": "probe"},
            histogramArray=[{"name": "h", "variables": ["dEdx", "time"], "nbins": [50, 60], "range": [[0, 4], [start - 3.6e6, start + 3.6e6]], "axis": [0],
                             "unbinned_projections": True}])
        save(out.pAll, filename=str(path), resources=INLINE, title="x")
    finally:
        sa.show = show
    return path


@pytest.mark.browser_display
@FEATURE
@_known
@pytest.mark.parametrize("change", ["nothing", "Y + 0.001", "Y + 10 %", "one half", "two halves exchanged", "other rows"])
def test_l2_a_wrong_y_beside_a_large_x_is_noticed(headless_session, tmp_path, change):
    """X is a time in ms, about 1.7e12, and Y about 1: a small change of Y on the page of the replay is noticed, and which axis it is.
    "other rows": the same table backwards draws the same numbers of entries, from other rows."""
    _module()
    change_y = {"nothing": lambda y, u: y, "Y + 0.001": lambda y, u: y + .001, "Y + 10 %": lambda y, u: 1.1 * y, "one half": lambda y, u: y + .5 * (u > 0),
                "two halves exchanged": lambda y, u: y, "other rows": lambda y, u: y}[change]
    rows = np.arange(6000) if change == "other rows" else None
    page = Logged(headless_session, _profile(tmp_path / "a.html", lambda y, u: y, rows))
    for cut in ([.2, .9], [.4, .6], [0, .5]):
        page.js("v => { T.M().find(m => m.type === 'RangeSlider').value = v }", cut)
        page.steps()
    log = page.js("() => L.file()")
    page.close()
    assert len(log["steps"]) == 3
    page = Logged(headless_session, _profile(tmp_path / "b.html", change_y, None if rows is None else rows[::-1]))
    if change == "two halves exchanged":
        page.js("""() => { const s = T.M().find(m => m.type === 'GlyphRenderer' && m.glyph.y?.field === 'mean').data_source, f = s.get_column.bind(s)
            s.get_column = k => { const a = Array.from(f(k)); return k === 'mean' ? [...a.slice(30), ...a.slice(0, 30)] : a } }""")
    out = page.replay(log)
    page.close()
    if change == "nothing":
        assert out["differs"] == [] and out["unchecked"] == 0
    elif change == "other rows":
        assert len(out["differs"]) == 3 and all("other rows are selected than in the log, as many" in x for x in out["differs"]), out["differs"]
    else:
        assert len(out["differs"]) == 3 and all("other numbers are drawn than in the log: Y of figure 1" in x for x in out["differs"]), out["differs"]


@pytest.mark.browser_display
@FEATURE
@_known
def test_l3_the_log_stays_small_and_complete(headless_session, standard):
    """1000 steps are kept; what is dropped goes into the first state, so the replay ends as the page is. "Measure" is not in the log."""
    _module()
    page = Logged(headless_session, standard)
    page.set({"tgl": {"value": [-.5, .5], "state": "on"}})
    page.go("missing values")
    page.set({"nCl": {"value": [80, "max"], "state": "on"}})
    page.drag(*page.figure(), 50, 20)
    n = len(page.steps())
    page.js("n => { for (let i = 0; i < n; i++) L._add({action: 'error', error: 'filler'}) }", 1000 - n + 3)
    page.set({"rate": {"value": [5, 20], "state": "on"}})
    page.steps()
    log, place = page.js("() => L.file()"), page.place()
    assert len(log["steps"]) == 1000 and log["dropped"] == 4 and log["first"]["zoom"] and log["first"]["controls"]["nCl"]["value"] == [80, "max"]
    wanted = page.all()
    page.steps()
    count = page.js("() => L.steps.length + L.dropped")
    page.js("() => P.measure(1)")
    page.page.wait_for_timeout(400)
    assert page.js("() => L.steps.length + L.dropped") == count, page.js("() => L.steps.slice(-2)")
    page.page.reload()
    page.ready()
    log["steps"] = log["steps"][-3:]
    out = page.replay(log)
    assert out["differs"] == [] and page.place() == place
    _same(wanted, page.all(), "after dropped steps")
    page.close()


# ------------------------------------------------------------------ 4. the monitor plays the log

@pytest.mark.browser_display
@FEATURE
@_known
def test_l4_the_monitor_plays_the_log(headless_session, standard, tmp_path):
    monitor = _module()
    page = Logged(headless_session, standard)
    _random(page, 7, 12)
    page.steps()
    log = page.js("() => L.file()")
    page.close()
    first = monitor.measure(headless_session, standard, rounds=2, log=json.dumps(log))
    steps = first["snapshots"]
    assert first["differs_from_the_log"] == [] and len(steps) == len(log["steps"]) + 1 and first["errors_on_the_page"] == []
    assert all(s["same_every_time"] and not s["not_restored"] and s["memory_MB"] for s in steps), monitor.text(first)
    assert all((s["ms_median"] is not None) == ("calculated_ms" in t) for s, t in zip(steps[1:], log["steps"]) if t["action"] != "tab")
    assert "the same rows and the same drawn numbers as in the log" in monitor.text(first)
    again = monitor.measure(headless_session, standard, rounds=1, log=json.dumps(log))
    first["memory_highest_MB"] = again["memory_highest_MB"] = None
    assert monitor.compare(first, again)[:2] == ([], [])
    # a number that was written down differently, and a file that is no log
    step = next(s for s in log["steps"] if s.get("rows"))
    step["rows"][0][0] += 1
    wrong = monitor.measure(headless_session, standard, rounds=1, log=json.dumps(log))["differs_from_the_log"]
    assert len(wrong) == 1 and "rows selected" in wrong[0]
    with pytest.raises(SystemExit, match="cannot be played"):
        monitor.measure(headless_session, standard, rounds=1, log="{}")
