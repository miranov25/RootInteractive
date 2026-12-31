"""PHASE_5_6_1, part 2 (proposal v0.4 of Claude3.RI, chapter 6): the time and the memory of a page, shown to the user, and the monitor.

In plain words.
- the display (test_p1_...): the bar of the control tabs shows the time of the last change and the memory of the data; "Measure" in the tab
  "Snapshots" restores every saved state and shows the times; a wrong time or a wrong memory would be found here (a page that is made
  slow on purpose; the browser's own count of the memory);
- one calculation for each restore (test_p2_...) also for a facet grid, and after an error nothing stays switched off;
- the monitor (test_p3_...): the same page twice: nothing is reported; nine pages with a fault made on purpose: each one is reported.
Author: Claude10.RI, 2026-12-29. The way of the monitor and several of its faults come from the prototype of Claude3.RI (Demo47).
"""
from __future__ import annotations

import copy
import json
import re

import pytest

from .test_headless_facet_grid_native_drawing import KnownDefect
from .test_headless_snapshots import A, B, COUNT, LAYOUT, Page, _calculations, _same, _write

FEATURE = pytest.mark.feature("DISPLAY.page_states")


def _module():
    try:
        from RootInteractive.InteractiveDrawing.bokeh import PagePerformance
        from .dashboards import page_monitor
        return PagePerformance, page_monitor
    except ImportError:
        raise KnownDefect("the time and the memory of a page are not measured")


def _known(f):
    """Before the code, every test here is an expected failure."""
    try:
        _module()
        return f
    except KnownDefect:
        return pytest.mark.xfail(strict=True, raises=KnownDefect, reason="the time and the memory of a page are not measured")(f)


NOTE = "() => { const f = r => { for (const e of r.querySelectorAll('*')) { if (e.classList.contains('ri-performance')) return e; " \
       "if (e.shadowRoot) { const x = f(e.shadowRoot); if (x) return x } } return null }; const e = f(document); " \
       "if (e == null) return null; const b = e.getBoundingClientRect(); return {text: e.textContent, title: e.title, box: [b.left, b.top, b.right, b.bottom]} }"
PERFORMANCE = "() => { window.P = T.M().find(m => m.type === 'PagePerformance') }"


def _open(session, path):
    page = Page(session, path)
    page.js(PERFORMANCE)
    page.page.wait_for_function("() => P.opened_ms != null")
    return page


def _note(page, pattern=None):
    if pattern:
        page.page.wait_for_function(f"p => new RegExp(p).test(({NOTE})()?.text ?? '')", arg=pattern)
    return page.js(NOTE)


@pytest.fixture(scope="module")
def path(tmp_path_factory):
    try:
        _module()
    except KnownDefect:
        return None
    out = tmp_path_factory.mktemp("performance") / "page.html"
    _write(out)
    return out


# ------------------------------------------------------------------ 1. what the user sees

SLOW = """ms => { const m = T.M().find(m => m.type === 'HistogramCDS' && m.name === 'h1') ?? T.M().find(m => m.type === 'HistogramCDS'), f = m.histogram.bind(m)
    m.histogram = (...a) => { const t = performance.now(); while (performance.now() - t < window.slow) {} return f(...a) }; window.slow = ms }"""


@pytest.mark.browser_display
@FEATURE
@_known
def test_p1_the_time_and_the_memory_in_the_bar(headless_session, path):
    _module()
    page = _open(headless_session, path)
    opened = _note(page, r"^opened [\d.]+ m?s · data [\d.]+ MB$")
    assert "The page was opened in" in opened["title"] and "bytes per row" in opened["title"]
    page.js(SLOW, 150)
    # real keys on a real slider; the calculation is 150 ms longer
    page.page.locator(".noUi-handle").first.focus()
    page.page.keyboard.press("ArrowRight")
    first = _note(page, r"^calculated \d+ ms · shown \d+ ms · data [\d.]+ MB$")
    calculated, shown = (int(x) for x in re.findall(r"(\d+) ms", first["text"]))
    assert 150 <= calculated <= shown < 5000, first
    last = page.js("() => P.last")
    assert abs(last["calculated_ms"] - calculated) <= .5 and abs(last["shown_ms"] - shown) <= .5
    # the same place in every tab of the controls, inside the window, over nothing
    for tab in ("Parameters", "Snapshots", "Selection"):
        page.page.locator(".bk-tab", has_text=tab).click()
        now = _note(page)
        assert now["box"] == first["box"] and now["box"][2] <= 1300
    right = page.js("() => Math.max(...[...document.querySelectorAll('*')].flatMap(function f(e) { return e.shadowRoot ? [...e.shadowRoot.querySelectorAll('*')].flatMap(f) "
                    ": e.classList?.contains('bk-tab') ? [e] : [] }).filter(e => Math.abs(e.getBoundingClientRect().top - %f) < 40).map(e => e.getBoundingClientRect().right))" % first["box"][1])
    assert right <= first["box"][0]
    # a restore is one change; a change that calculates nothing in the open tab is quick
    page.js("() => { window.slow = 300 }")
    page.set(A)
    page.page.wait_for_function("() => P.last.calculated_ms >= 300")
    page.js("() => { window.slow = 0 }")
    page.set({"tgl": {"value": [0, .4], "state": "on"}})
    page.page.wait_for_function("() => P.last.calculated_ms < 300")
    page.close()


@pytest.mark.browser_display
@FEATURE
@_known
@pytest.mark.parametrize("how", ["a click", "a program"])
def test_p1_the_opening_of_a_tab_counts_its_calculation(headless_session, path, how):
    """The histograms are calculated when their tab opens; a calculation that is 150 ms longer must be in the time."""
    _module()
    page = _open(headless_session, path)
    page.page.locator(".bk-tab", has_text="scatter").click()
    page.set({"tgl": {"value": [0, .5], "state": "on"}})
    page.page.wait_for_function("() => P.last != null")
    page.page.wait_for_timeout(200)
    page.js(SLOW, 150)
    page.js("() => { P.last = null }")
    if how == "a click":
        page.page.locator(".bk-tab", has_text="histograms").click()
    else:
        page.js("() => { T.M().filter(m => m.type === 'LazyTabs')[0].active = 0 }")
    page.page.wait_for_function("() => P.last != null")
    assert 150 <= page.js("() => P.last.calculated_ms") <= page.js("() => P.last.shown_ms") < 5000
    page.close()


@pytest.mark.browser_display
@FEATURE
@_known
@pytest.mark.parametrize("snapshots,option,layout,tabs,shown", [
    (None, None, LAYOUT, ["Selection", "Parameters"], False), (None, True, LAYOUT, ["Selection", "Parameters"], True),
    (True, False, LAYOUT, ["Selection", "Parameters", "Snapshots"], False), (None, True, [[0, 1, 2], [3, 4, 5], [6, 7, 8]], ["Controls"], True)])
def test_p1_the_page_option(headless_session, tmp_path, snapshots, option, layout, tabs, shown):
    """show_performance: not given, as `snapshots`; True or False decides. A page without the option looks as before."""
    _module()
    out = tmp_path / "page.html"
    _write(out, snapshots=snapshots, widget_layout=layout, **({} if option is None else {"show_performance": option}))
    page = _open(headless_session, out)
    assert (_note(page) is not None) == shown
    assert page.page.locator(".bk-tab").all_inner_texts()[2:] == tabs
    # it is measured on every page, for the monitor
    page.set(A)
    page.page.wait_for_function("() => P.last != null")
    page.close()


@pytest.mark.browser_display
@FEATURE
@_known
@pytest.mark.parametrize("wrong", ["yes", 1, {}])
def test_p1_a_wrong_option_is_refused_by_name(tmp_path, wrong):
    _module()
    with pytest.raises(ValueError, match="show_performance must be True or False"):
        _write(tmp_path / "page.html", show_performance=wrong)


@pytest.mark.browser_display
@FEATURE
@_known
@pytest.mark.parametrize("name", ["4 Y, mean", "8 Y, two drawings, a limit with a slider", "histogram, 4 selections"])
def test_p1_the_memory_agrees_with_the_browser(headless_session, tmp_path, name):
    """The page counts its own arrays; the browser counts everything after its garbage collection. From 100000 to 300000 rows both grow
    by the same number of bytes per row, within 10 %."""
    _module()
    from .dashboards import page_memory
    from .test_headless_display import _open_browser_page
    found = []
    for rows in (100000, 300000):
        ctx, page, errors = _open_browser_page(headless_session, page_memory.build(tmp_path / f"{rows}.html", rows, **page_memory.STANDARD[name]))
        page_memory.wait(page)
        cdp = ctx.new_cdp_session(page)
        page_memory.cut(page, 0, .1, .9)
        page_memory.wait(page)
        page.wait_for_timeout(200)
        found.append((page_memory.heap(cdp), page.evaluate("() => [...Bokeh.documents[0]._all_models.values()].find(m => m.type === 'PagePerformance').memory()")))
        ctx.close()
        assert not errors, errors
    browser, own = ((b - a) / 200000 for a, b in zip(*found))
    assert browser > 15 and abs(own - browser) < .1 * browser, (browser, own)


@pytest.mark.browser_display
@FEATURE
@_known
def test_p1_measure(headless_session, path, tmp_path):
    """The button "Measure": every state three times from the state in the code; then the page is as before; the file."""
    _module()
    page = _open(headless_session, path)
    page.tab()
    assert page.page.locator(".ri-snap button", has_text="Measure").is_disabled()
    for name, controls in (("A", A), ("B", B)):
        page.go("start")
        page.set(controls)
        page.save(name)
    page.js("() => T.S.go('A')")
    page.set({"nBins": {"value": 33}})
    before = page.all()
    page.js(SLOW, 60)
    page.page.locator(".ri-snap button", has_text="Measure").click()
    page.page.wait_for_function("() => P.measured != null && P.measuring === ''")
    page.js("() => { window.slow = 0 }")
    _same(before, page.all(), "after Measure")
    text = page.text()
    assert "From start to (figures: histograms)" in text and "Save measurement" in text
    with page.page.expect_download() as d:
        page.click("Save measurement")
    d.value.save_as(tmp_path / "log.json")
    assert d.value.suggested_filename == "page_performance.json"
    log = json.loads((tmp_path / "log.json").read_text())
    assert (log["format"], log["version"], log["made_by"], log["rows"]) == ("RootInteractive performance log", 1, "page", 6000)
    assert [(s["name"], s["changed"], len(s["ms"]), s["not_restored"]) for s in log["snapshots"]] == [("A", 5, 3, []), ("B", 7, 3, [])]
    for s in log["snapshots"]:
        assert all(60 <= c <= m < 5000 for c, m in zip(s["calculated_ms"], s["ms"])), s
        assert s["ms_median"] == sorted(s["ms"])[1] and s["memory_MB"] > 0
    # a second click while it runs does nothing
    page.js("() => { window.two = [P.measure(1), P.measure(1)] }")
    assert page.js("async () => (await Promise.all(two)).map(x => x == null)") == [False, True]
    page.close()


# ------------------------------------------------------------------ 2. one calculation, also for a facet grid and after an error

@pytest.mark.browser_display
@FEATURE
@_known
def test_p2_one_calculation_for_a_facet_grid(headless_session, tmp_path):
    """The standard page of the monitor (profiles with means and medians, histograms, points): a restore of seven controls calculates as
    much as a change of one control, not more."""
    _, monitor = _module()
    page = _open(headless_session, monitor.standard_page(tmp_path / "page.html", 5000))
    page.js(COUNT)
    names = page.names()
    assert names == list(monitor.STATES)
    for tab in range(3):
        page.js("i => T.open(i)", tab)
        page.go("start")
        page.js("async () => { window.calculated = {}; window.told = {}; T.get('tgl').models[0].value = [-.7, .7]; await T.idle() }")
        one, one_told = page.js("() => calculated"), page.js("() => told")
        assert one and any(k.startswith("HistoNd") for k in one) == (tab < 2), (tab, one)
        for name in (*names, names[0], "start"):
            calculated, told = _calculations(page, name)
            assert calculated and all(n <= one.get(k, 1) for k, n in calculated.items()), (tab, name, calculated, one)
            assert all(n <= max(1, one_told.get(k, 1)) for k, n in told.items()), (tab, name, told, one_told)
    page.close()


@pytest.mark.browser_display
@FEATURE
@_known
def test_p2_after_an_error_everything_calculates(headless_session, path):
    """An error in the middle of a restore: nothing stays held, a change calculates the figures once."""
    _module()
    page = _open(headless_session, path)
    page.js("""() => { const m = T.get('nBins').models[0]; Object.defineProperty(m, 'value', {configurable: true, get: () => m.properties.value.get_value(),
        set: () => { throw new Error('broken control') }}); window.back = () => { delete m.value } }""")
    assert page.js("c => T.S.restore({controls: {...T.S.start, ...c}})", A)["failed"]
    page.js("() => { back(); return T.idle() }")
    assert page.js("() => T.M().filter(m => m._held).map(m => m.type)") == [] and page.js("() => T.S.busy") is False
    page.js(COUNT)
    page.js("async () => { T.get('tgl').models[0].value = [0, .5]; await T.idle() }")
    calculated = page.js("() => calculated")
    assert set(calculated.values()) == {1} and sum(k.startswith("HistogramCDS") for k in calculated) == 2, calculated
    page.close()


# ------------------------------------------------------------------ 3. the monitor

@pytest.fixture(scope="module")
def small(headless_session, tmp_path_factory):
    """A small page with two saved states and its first measurement."""
    try:
        _, monitor = _module()
    except KnownDefect:
        return None
    folder = tmp_path_factory.mktemp("monitor")
    one = {"layout": {"all": [[0, 1, 2]]}}
    _write(folder / "page.html", **one)
    page = _open(headless_session, folder / "page.html")
    for name, controls in (("A", A), ("B", B)):
        page.go("start")
        page.set(controls)
        page.save(name)
    states = page.js("() => T.S.file()")
    page.close()
    from RootInteractive.InteractiveDrawing.bokeh.PageStates import checkFile
    states = checkFile(json.loads(states) if isinstance(states, str) else states, "states")

    def measure(prepare=None, given=states):
        out = monitor.measure(headless_session, folder / "page.html", given, 1, prepare)
        out["memory_highest_MB"] = None        # other tests use the same browser
        return out
    return monitor, measure, measure(), folder, states


def _small(small):
    _module()
    return small


@pytest.mark.browser_display
@FEATURE
@_known
def test_p3_the_same_page_twice(small):
    monitor, measure, old, _, _ = _small(small)
    assert [s["name"] for s in old["snapshots"]] == ["start", "A", "B"] and all(s["same_every_time"] and not s["not_restored"] for s in old["snapshots"])
    assert all(sum(len(v) for v in s["values"].values()) > 100 for s in old["snapshots"]) and old["errors_on_the_page"] == []
    assert old["snapshots"][1]["selected"] != old["snapshots"][2]["selected"]
    assert monitor.compare(old, measure())[:2] == ([], [])
    # a page without saved states: one cut, and all controls
    own = measure(given=None)
    assert [s["name"] for s in own["snapshots"]] == ["start", "one cut", "all controls"] and [s["changed"] for s in own["snapshots"]] == [0, 1, 8]
    assert all(s["same_every_time"] and not s["not_restored"] for s in own["snapshots"])
    assert monitor.compare(old, own)[0][0].startswith("other states")


SOURCE = "const H = Bokeh.documents[0]._all_models, R = [...H.values()].filter(m => m.type === 'GlyphRenderer' && m.glyph.y?.field === 'bin_count'); "
FAULTS = {
    "a number is wrong": (SOURCE + "const s = R[0].data_source, f = s.get_column.bind(s); s.get_column = k => { const a = f(k); if (k !== R[0].glyph.y.field) return a; "
                          "const b = Array.from(a); b[3] += 1; return b }", r"start \(tab all\): 1 differences, the first: .* number 4: "),
    "two curves are exchanged": (SOURCE + "const [a, b] = [R[0].data_source, R[1].data_source]; R[0].data_source = b; R[1].data_source = a", "differences"),
    "a curve is missing": (SOURCE + "R[1].visible = false", "missing"),
    "a control is forgotten": ("const f = RIM.S.restore.bind(RIM.S); RIM.S.restore = s => f({...s, controls: {...s.controls, part: RIM.S.start.part}})", "other rows are selected"),
    "a state is not restored": ("const f = RIM.S.restore.bind(RIM.S); RIM.S.restore = async s => { const r = await f(s); r.problems.push('tgl: wrong'); return r }", "not restored: tgl: wrong"),
    "the history counts": (SOURCE + "const s = R[0].data_source, f = s.get_column.bind(s); let n = 0; const p = RIM.play; RIM.play = x => { n++; return p(x) }; "
                           "s.get_column = k => { const b = Array.from(f(k)); b[0] += n > 5 ? 1 : 0; return b }", "depend on what was shown before"),
    "memory is lost": ("window.lost = []; const p = RIM.play; RIM.play = x => { lost.push(new Float64Array(1e6).fill(1)); return p(x) }", "memory .* MB"),
    "an error on the page": ("setTimeout(() => { throw new Error('broken page') }, 10)", "an error on the page: .*broken page"),
}


@pytest.mark.browser_display
@FEATURE
@_known
@pytest.mark.parametrize("fault", FAULTS)
def test_p3_a_fault_is_found(small, fault):
    """Each fault is made in the open page after it was opened; the comparison must stop because of it."""
    monitor, measure, old, _, _ = _small(small)
    js, words = FAULTS[fault]
    no, stop, _ = monitor.compare(old, measure(f"() => {{ {js} }}"))
    assert no == [] and any(re.search(words, s) for s in stop), stop


@pytest.mark.browser_display
@FEATURE
@_known
def test_p3_a_slow_page_is_a_warning(small):
    monitor, measure, old, _, _ = _small(small)
    slow = "() => { const f = RIM.S.restore.bind(RIM.S); RIM.S.restore = async s => { const t = performance.now(); while (performance.now() - t < 400) {} return f(s) } }"
    no, stop, warn = monitor.compare(old, measure(slow))
    assert (no, stop) == ([], []) and [bool(re.search(f"^{n}.*{w}", " | ".join(warn).replace(" | ", "\n"), re.M)) for n in "AB" for w in ("shown after", "calculated in")] == [True] * 4, warn


@pytest.mark.browser_display
@FEATURE
@_known
def test_p3_the_limits_of_the_comparison(small, tmp_path, capsys):
    """10 % memory, 30 % and 20 ms time; another page, computer or browser; the exit codes of the program."""
    monitor, _, old, _, _ = _small(small)
    old = copy.deepcopy(old)
    old.update(memory_opened_MB=100., memory_end_MB=100., memory_highest_MB=300.)
    for s in old["snapshots"][1:]:
        s.update(ms_median=100., calculated_ms_median=50., memory_MB=[100.])

    def compare(change):
        new = copy.deepcopy(old)
        change(new)
        return monitor.compare(old, new)
    state = lambda **k: lambda o: o["snapshots"][1].update(k)
    assert compare(lambda o: None) == ([], [], [])
    for k in ("memory_opened_MB", "memory_end_MB", "memory_highest_MB"):
        assert compare(lambda o: o.update({k: o[k] * 1.09})) == ([], [], []) and len(compare(lambda o: o.update({k: o[k] * 1.11}))[1]) == 1
    assert compare(state(memory_MB=[109.])) == ([], [], []) and compare(state(memory_MB=[100., 111.]))[1] == ["A (tab all): memory 100.0 -> 111.0 MB"]
    assert compare(state(ms_median=129.)) == ([], [], []) and len(compare(state(ms_median=131.))[2]) == 1
    assert compare(state(calculated_ms_median=69.)) == ([], [], []) and len(compare(state(calculated_ms_median=71.))[2]) == 1
    # faster and smaller is no problem
    assert compare(state(ms_median=1., memory_MB=[1.])) == ([], [], [])
    # another computer: the numbers count, the time does not
    other = lambda o: (o["computer"].update(processor="other"), state(ms_median=900., memory_MB=[900.])(o))
    no, stop, warn = compare(other)
    assert (no, stop) == ([], []) and len(warn) == 2 and "another computer" in warn[1]
    for k in ("page", "rows", "data", "states"):
        assert compare(lambda o: o.update({k: "other"}))[0][0].startswith("other ")
    assert "no result of the monitor" in compare(lambda o: o.update(made_by="page"))[0][0]
    assert compare(lambda o: o["snapshots"].pop(1))[1] == ["A (tab all): missing"]
    a, b = tmp_path / "old.json", tmp_path / "new.json"
    a.write_text(json.dumps(old))
    for change, code, words in ((lambda o: None, 0, "nothing must stop"), (state(memory_MB=[200.]), 1, "STOP: A"), (lambda o: o.update(rows=7), 2, "NOT COMPARABLE")):
        new = copy.deepcopy(old)
        change(new)
        b.write_text(json.dumps(new))
        assert monitor.main(["compare", str(a), str(b)]) == code and words in capsys.readouterr().out


@pytest.mark.browser_display
@FEATURE
@_known
def test_p3_tabs_inside_tabs(headless_session, tmp_path):
    """The monitor opens every tab with figures, also tabs inside a tab, each once, and finds numbers in each."""
    from . import test_headless_closed_tabs as C
    _, monitor = _module()
    arrays = C._arrays(nested=True)
    page = C.F.write_html(C.F.from_array(C._rows(), arrays), tmp_path / "page.html")
    result = monitor.measure(headless_session, page, {"snapshots": [{"name": "cut", "controls": {"z": {"value": [.2, .8]}}}]}, 1)
    outer = [t for t in arrays["layout"] if t != "inside"]
    assert list(dict.fromkeys(s["tab"] for s in result["snapshots"])) == [*outer, *(f"inside / {t}" for t in C.INNER)]
    seen = {s["tab"]: s["values"] for s in result["snapshots"] if s["name"] == "cut"}
    assert all(sum(len(v) for v in values.values()) > 0 for values in seen.values()) and len({json.dumps(v) for v in seen.values()}) == len(seen)
    assert result["errors_on_the_page"] == []


@pytest.mark.browser_display
@FEATURE
@_known
def test_p3_the_standard_page(headless_session, tmp_path):
    """Nine controls, four states, three tabs: everything is restored, the numbers are the same every time, and no error; bytes per row."""
    _, monitor = _module()
    results = [monitor.measure(headless_session, monitor.standard_page(tmp_path / f"{n}.html", n), None, 1) for n in (5000, 105000)]
    for r in results:
        assert [(s["tab"], s["name"]) for s in r["snapshots"]] == [(t, n) for t in ("profiles", "histograms", "points") for n in ("start", *monitor.STATES)]
        assert r["errors_on_the_page"] == [] and all(s["same_every_time"] and not s["not_restored"] for s in r["snapshots"]), monitor.text(r)
        assert [s["changed"] for s in r["snapshots"][:5]] == [0, 1, 1, 1, 7]
        nothing = next(s for s in r["snapshots"] if s["name"] == "nothing left")
        assert nothing["selected"][0][0] == 0 and "same every time" in monitor.text(r)
    use = monitor.per_row(*results)
    # 100000 rows more: 1 MB that the browser keeps for a moment is 10 bytes per row
    assert 20 < use["after opening"] < 60 and use["after opening"] - 10 < use["in use"] < 80, (use, [[s["memory_MB"] for s in r["snapshots"]] for r in results])
    # one value that is 1 MB too high in the small page does not change the result
    one = copy.deepcopy(results[0])
    max(one["snapshots"], key=lambda s: max(s["memory_MB"] or [0]))["memory_MB"][0] += 1
    assert abs(monitor.per_row(one, results[1])["in use"] - use["in use"]) <= 3
