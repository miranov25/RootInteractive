"""PHASE_5_7: the control tab "Labels": the texts of the figures (the Architect's decision of 2026-12-31).

In plain words.
- b1: a text written on the page gives the same picture, pixel by pixel, as the same text given in Python: titles, plot headings, names of
  the legend, above and inside the plots; a figure without a title gets one;
- b2: the texts change nothing else; Reset gives the first picture; a text is never read as HTML;
- b3: the state: snapshots, a page with other bins, wrong texts, two bins with one text, the log and its replay;
- b4: together with the tab Style; b5: as a user, with the keyboard and in a small window; b6: the option.
Author: Claude10.RI, 2026-12-31.
"""
from __future__ import annotations

import copy
import json

import numpy as np
import pytest

from RootInteractive.InteractiveDrawing.bokeh.LabelsTab import checkLabels

from .test_headless_display import template_page_file  # noqa: F401  (a fixture)
from .test_headless_style_tab import DEMO, GRIDS, WINDOW, _differ, _figure, _write, folder, pages  # noqa: F401  (two fixtures)

pytestmark = [pytest.mark.browser_display, pytest.mark.feature("DISPLAY.nd_grid_style")]

JS = """() => { const tab = T.M().find(m => m.type === "LabelsTab"), f = n => Y.figure(n)
  Y.labels = tab
  Y.write = (n, key, from, text) => { tab.choose(f(n), key, from, text); tab.finish() } }"""


def _ready(p):
    p.js(JS)
    p.settle()
    return p


def _put(p, figure, labels):
    """Writes the texts as the fields of the tab do."""
    for key, value in labels.items():
        for source, text in (value.items() if isinstance(value, dict) else [(None, value)]):
            p.js("([n, k, f, t]) => Y.write(n, k, f, t)", [figure, key, source, text])
    p.settle()


def _state(p):
    return json.loads(p.js("() => { Y.labels.write_now(); return Y.labels.value }"))


def _restore(p, content):
    p.js("v => { Y.labels.value = v }", content if isinstance(content, str) else json.dumps(content))
    p.settle()


def _texts(p, figure):
    return p.js("n => { const l = Y.figure(n).labels; return {headings: Object.keys(l.headings), legend: Object.keys(l.legend)} }", figure)


# ------------------------------------------------------------------ b1: the page and Python give the same picture

NEW = {"title": "dE/dx <calibration> & more\nsecond row", "selection": "all tracks", "xlabel": "tan(lambda)", "ylabel": "mean dE/dx (a.u.)"}


def _python(kind, headings, groups, heading):
    """The same texts as options of the figure."""
    out = {**NEW, "group_labels": groups}
    given = GRIDS[kind].get("legend")
    out["legend"] = {"mode": "all" if given == "inside" else "shared", "title": heading}
    out["facetGrid"] = {"columnHeadings": headings[:2], **({"rowHeadings": headings[2:]} if kind == "two facets" else {})}
    return out


@pytest.mark.parametrize("place", ["as given", "inside"])
def test_b1_the_same_texts_in_python(pages, place):
    kinds = ["profile", "inside", "two facets", "histogram"]
    headings, groups = ["A side", "a longer heading of a plot", "first run", "second run"], ["negative", "middle", "positive tracks"]
    style = {} if place == "as given" else {"legend.position": "inside"}
    p = _ready(pages(f"texts {place}", {str(i): [_figure(k, f"a{i}", style)] for i, k in enumerate(kinds)}, page_layout=WINDOW, snapshots=None))
    q = pages(f"texts python {place}", {str(i): [_figure(k, f"a{i}", style, **{**_python(k, headings, groups, "Charge"), **(
        {"legend": {"mode": "all", "title": "Charge"}} if style else {})})] for i, k in enumerate(kinds)}, page_layout=WINDOW, snapshots=None)
    for i, kind in enumerate(kinds):
        p.open(i), q.open(i)
        start = p.picture()
        old = _texts(p, f"a{i}")
        columns = old["headings"][:2]
        rows = old["headings"][2:]
        assert len(rows) == (2 if kind == "two facets" else 0) and len(old["legend"]) == 4
        _put(p, f"a{i}", {**NEW, "headings": dict(zip(columns + rows, headings)), "legend": dict(zip(old["legend"], ["Charge", *groups]))})
        assert _differ(p.picture(), q.picture()) <= 20, kind
        p.js("() => Y.labels.reset()")
        p.settle()
        assert _differ(p.picture(), start) == 0, kind
    assert p.errors == q.errors == [] and _state(p) == {}


def test_b1_a_figure_without_a_title_gets_one(pages):
    """Its title settings in the tab Style are grey until then."""
    bare, titled = _figure("profile", "a"), _figure("profile", "a", title="new title")
    del bare[2]["title"]
    p = _ready(pages("bare", {"0": [bare]}, page_layout=WINDOW, snapshots=None))
    q = pages("titled", {"0": [titled]}, page_layout=WINDOW, snapshots=None)
    start, used = p.picture(), "() => ['auto_title', 'auto_title.facet_fontsize'].map(n => Y.tab.look_up(n).used)"
    assert p.js(used) == [False, False]
    _put(p, "a", {"title": "new title"})
    assert p.js(used) == [True, True] and _differ(p.picture(), q.picture()) == 0
    _put(p, "a", {"title": ""})
    assert _differ(p.picture(), start) == 0 and _state(p) == {}


# ------------------------------------------------------------------ b2: nothing else

@pytest.fixture
def demo(pages):
    p = _ready(pages("demo", DEMO))
    yield p
    p.js("() => { Y.labels.value = '{}'; Y.tab.value = '{}' }")
    p.open(0)


def test_b2_only_the_texts_change(demo):
    before = demo.all()
    _put(demo, "one", {**NEW, "headings": {_texts(demo, "one")["headings"][0]: "X"}, "legend": {_texts(demo, "one")["legend"][1]: "Y"}})
    after = demo.all()
    assert after["controls"].pop("labels") != before["controls"].pop("labels")
    assert after == before and demo.errors == []


def test_b2_a_text_is_not_read_as_html(demo):
    """Texts come from files of other people, too."""
    bad = "<img src=x onerror='window.hacked = 1'><script>window.hacked = 1</script>"
    old = _texts(demo, "one")
    _put(demo, "one", {**dict.fromkeys(NEW, bad), "headings": dict.fromkeys(old["headings"], bad), "legend": dict.fromkeys(old["legend"], bad)})
    demo.page.locator(".bk-tab", has_text="Labels").first.click()
    demo.page.wait_for_timeout(200)
    assert demo.js("() => window.hacked === undefined") and demo.page.locator("img[src=x]").count() == 0
    demo.page.locator(".bk-tab", has_text="Ranges").first.click()


# ------------------------------------------------------------------ b3: the state

def test_b3_a_snapshot_keeps_the_texts(demo):
    page, start = demo.page, demo.picture()
    _put(demo, "one", {"title": "mine", "legend": {_texts(demo, "one")["legend"][1]: "negative"}})
    demo.choose("profile.markersize", 13)
    want, picture = _state(demo), demo.picture()
    page.locator(".bk-tab", has_text="Snapshots").first.click()
    page.locator("input[placeholder='name of the state']").fill("texts")
    demo.click("Save")
    demo.click("start (default)")
    demo.settle()
    assert _state(demo) == {} and _differ(demo.picture(), start) == 0
    demo.click("texts")
    demo.settle()
    assert _state(demo) == want and _differ(demo.picture(), picture) == 0
    page.locator(".bk-tab", has_text="Ranges").first.click()


def test_b3_a_text_never_moves_to_another_bin(demo):
    """The page was made again with other bins: the text of a heading that is gone is told, the others are used."""
    known = _texts(demo, "one")["headings"][1]
    _restore(demo, {"one": {"headings": {"side [7, 8)": "wrong place", known: "C side"}, "title": "new"}, "gone": {"title": "x"}})
    assert _state(demo) == {"one": {"headings": {known: "C side"}, "title": "new"}}
    message = demo.js("() => Y.labels.message")
    assert "side [7, 8)" in message and "gone" in message


@pytest.mark.parametrize("wrong,why", [("{", "no JSON"), ("[]", "no list of figures"), ('{"one": 3}', "no list of figures"),
                                       ('{"one": {"font": "x"}}', "no text font"), ('{"one": {"title": 3}}', "title is no text"),
                                       ('{"one": {"headings": "x"}}', "no list of texts"), ('{"one": {"title": null}}', "title is no text"),
                                       (json.dumps({"one": {"title": "x" * 1001}}), "title is longer than 1000 letters")])
def test_b3_what_does_not_fit_is_as_in_python(demo, wrong, why):
    """Also in a snapshot: the title before is gone, the other texts are used, the page says why, and what is saved next is what is drawn."""
    first = demo.picture()
    for way in ("text", "snapshot"):
        _put(demo, "one", {"title": "mine"})
        content = json.dumps({**json.loads(wrong), "left": {"title": "used"}}) if wrong.startswith('{"one": {') else wrong
        if way == "text":
            _restore(demo, content)
        else:
            out = demo.js("v => T.S.restore({controls: {...T.S.start, labels: {value: v}}})", content)
            demo.settle()
            assert len(out["problems"]) == 1 and out["problems"][0].startswith("labels: ") and why in out["problems"][0], out
        assert why in demo.js("() => Y.labels.message")
        assert json.loads(demo.js("() => Y.labels.value")) == demo.js("() => Y.labels.state()") == ({"left": {"title": "used"}} if content != wrong else {})
        assert _differ(demo.picture(), first) == 0


def test_b3_two_bins_with_one_text(pages):
    """Report of GPT44.RI: headings and names of the legend with the same text were renamed together. A text belongs to its bin: a page with other
    bins and the same texts does not get it."""
    same = {"facetGrid": {"columnHeadings": ["same", "same"]}, "group_labels": ["same", "same", "other"]}
    p = _ready(pages("equal texts", {"0": [_figure("profile", "a", **same)]}))
    keys = _texts(p, "a")
    assert keys == {"headings": ["side [-0.5, 0.5)", "side [0.5, 1.5]"], "legend": ["heading of q", "q [-3, -1)", "q [-1, 1)", "q [1, 3]"]}
    _put(p, "a", {"headings": {keys["headings"][1]: "second"}, "legend": {keys["legend"][2]: "middle"}})
    assert p.js("() => Y.figure('a').grid.look.cells[0].map(c => c.title.text)") == ["same", "second"]
    assert p.js("() => Y.figure('a').description.legends[0].entries.map(e => e.label)") == ["same", "middle", "other"]
    p.page.locator(".bk-tab", has_text="Labels").first.click()
    menu = lambda n: p.page.locator(f'.ri-control[data-name="{n} from"] select option').all_inner_texts()
    assert menu("headings") == ["same (side [-0.5, 0.5))", "same (side [0.5, 1.5])"] and menu("legend")[1:3] == ["same (q [-3, -1))", "same (q [-1, 1))"]
    state = _state(p)
    figure = _figure("profile", "a", **{**same, "source": "hw_0"})
    from . import test_headless_style_tab as t
    t.HISTOGRAMS.append(t._histogram("hw", ("y", 6, [0, 3]), t.TGL, ("side", 2, [-.5, 3.5]), ("q", 3, [-2, 2])))
    try:
        q = _ready(pages("equal texts, other bins", {"0": [figure]}))
    finally:
        t.HISTOGRAMS.pop()
    first = q.picture()
    _restore(q, state)
    assert _differ(q.picture(), first) == 0 and "side [0.5, 1.5]" in q.js("() => Y.labels.message")


def test_b3_headings_of_two_facet_variables(pages):
    """Columns, rows, and a grid with a heading for each plot."""
    p = _ready(pages("two variables", {"0": [_figure("two facets", "a")], "1": [_figure("two facets", "b", facetGrid={"cellTitles": [["p", "q"], ["r", "p"]]})]}))
    assert _texts(p, "a")["headings"] == ["run [-0.5, 0.5)", "run [0.5, 1.5]", "side [-0.5, 0.5)", "side [0.5, 1.5]"]
    keys = _texts(p, "b")["headings"]
    assert keys == ["run [-0.5, 0.5), side [-0.5, 0.5)", "run [0.5, 1.5], side [-0.5, 0.5)", "run [-0.5, 0.5), side [0.5, 1.5]", "run [0.5, 1.5], side [0.5, 1.5]"]
    p.open(1)
    _put(p, "b", {"headings": {keys[3]: "last"}})
    assert p.js("() => Y.figure('b').grid.look.cells.map(r => r.map(c => c.title.text))") == [["p", "q"], ["r", "last"]]


def test_b5_a_formula_is_not_damaged(demo):
    """Report of GPT44.RI: `$\\nu$` became a new line and "u" when anything was typed in its field."""
    formula = "$\\nu$ and $\\nabla$\nsecond line"
    _restore(demo, {"one": {"title": formula}})
    page = demo.page
    page.locator(".bk-tab", has_text="Labels").first.click()
    field = page.locator('.ri-control[data-name="title"] input[type=text]')
    assert field.input_value() == "$\\nu$ and $\\nabla$\u21b5second line"
    field.press("End")
    page.keyboard.type("!")
    page.keyboard.press("Enter")
    page.keyboard.type("third")
    page.keyboard.press("Tab")
    assert _state(demo) == {"one": {"title": formula + "!\nthird"}}
    page.locator(".bk-tab", has_text="Ranges").first.click()


def test_b3_the_log_replays_texts_and_style(pages):
    """The steps of the log are played again from the first state: the same texts, the same style, the same picture."""
    p = _ready(pages("log", {"0": [_figure("profile", "one")]}))
    p.js("() => { window.L = T.M().find(m => m.type === 'PagePerformance').log }")
    p.page.wait_for_function("() => L.first != null")
    for step in (lambda: _put(p, "one", {"title": "replayed"}), lambda: p.choose("profile.markersize", 11), lambda: _put(p, "one", {"xlabel": "x"})):
        step()
        p.state(), _state(p)
        p.page.wait_for_timeout(500)
    labels, style, picture = _state(p), p.state(), p.picture()
    steps = p.js("() => L.file().steps")
    assert len(steps) >= 3 and sum("labels" in json.dumps(s) for s in steps) == 2 and sum("styles" in json.dumps(s) for s in steps) == 1
    out = p.js("() => L.replay(0)")
    p.settle()
    assert out["differs"] == [] and out["problems"] == [] and out["steps"] == len(steps)
    assert _state(p) == labels == {"one": {"title": "replayed", "xlabel": "x"}} and p.state() == style and _differ(p.picture(), picture) == 0


# ------------------------------------------------------------------ b4: with the tab Style

def test_b4_texts_and_style_in_any_order(demo):
    """The same texts and settings in another order give the same picture; Reset of one tab leaves the other one."""
    old = _texts(demo, "one")
    steps = [lambda: _put(demo, "one", {"title": "T"}), lambda: demo.choose("legend.position", "inside"),
             lambda: _put(demo, "one", {"legend": {old["legend"][1]: "negative", old["legend"][0]: ""}}), lambda: demo.choose("colors.palette", "Dark2"),
             lambda: _put(demo, "one", {"ylabel": "", "headings": {old["headings"][0]: "a very long heading that is wider than its plot, so its font is smaller"}}),
             lambda: demo.choose("axes.titlesize", 18)]
    start, pictures = demo.picture(), []
    for order in (range(6), reversed(range(6)), (3, 0, 5, 1, 4, 2)):
        for i in order:
            steps[i]()
        pictures.append(demo.picture())
        demo.js("() => { Y.labels.value = '{}'; Y.tab.value = '{}' }")
        demo.settle()
        assert _differ(demo.picture(), start) == 0
    assert _differ(pictures[0], pictures[1]) == _differ(pictures[0], pictures[2]) == 0 and _differ(pictures[0], start) > 1000
    steps[0](), steps[3]()
    demo.js("() => Y.labels.reset()")
    assert _state(demo) == {} and demo.state() == {"one": {"colors.palette": "Dark2"}}


def test_b4_apply_to_all_tabs_copies_no_text(demo):
    _put(demo, "one", {"title": "only here"})
    demo.js("() => Y.tab.apply_to_all()")
    assert _state(demo) == {"one": {"title": "only here"}}


# ------------------------------------------------------------------ b5: as a user

def test_b5_typing_and_choosing(demo):
    page = demo.page
    page.locator(".bk-tab", has_text="Labels").first.click()
    field = lambda n: page.locator(f'.ri-control[data-name="{n}"] input[type=text]')
    field("title").click()
    page.keyboard.press("End")
    page.keyboard.type(" A", delay=15)
    page.wait_for_timeout(800)                                # a pause while writing: the text is saved, the cursor stays
    assert _state(demo)["one"]["title"].endswith(" A")
    page.keyboard.type("BC", delay=15)
    assert field("title").input_value().endswith(" ABC"), "the field keeps the cursor while the figure is drawn"
    page.keyboard.press("Tab")
    assert _state(demo)["one"]["title"].endswith(" ABC")
    field("title").fill("two\u21b5lines")
    page.keyboard.press("Tab")
    assert _state(demo)["one"]["title"] == "two\nlines"
    menu = page.locator('.ri-control[data-name="legend from"] select')
    name = _texts(demo, "one")["legend"][2]
    menu.select_option(label=name)
    assert name == "q [-1, 1)" and field("legend").input_value() == "[-1, 1)"
    field("legend").fill("middle")
    page.keyboard.press("Tab")
    assert _state(demo)["one"]["legend"] == {name: "middle"}
    demo.open(1)                                              # two figures: a menu for the figure
    page.locator('.ri-control[data-name="figure"] select').select_option(index=1)
    field("xlabel").fill("of the right one")
    page.keyboard.press("Tab")
    assert _state(demo)["right"] == {"xlabel": "of the right one"} and "left" not in _state(demo)
    page.locator(".ri-labels .ri-right button").click()
    assert set(_state(demo)) == {"one"}
    page.locator(".bk-tab", has_text="Ranges").first.click()


def test_b5_a_small_window(demo):
    page = demo.page
    page.locator(".bk-tab", has_text="Labels").first.click()
    page.set_viewport_size({"width": 800, "height": 600})
    try:
        demo.open(1)
        boxes = page.locator(".ri-labels input, .ri-labels select, .ri-labels button").evaluate_all(
            "x => x.map(e => { const b = e.getBoundingClientRect(); return [b.left, b.right, b.top, b.bottom] })")
        assert len(boxes) == 10 and all(0 <= b[0] and b[1] <= 800 and b[3] <= 600 for b in boxes), boxes
        for row in {b[2] for b in boxes[:-1]}:
            line = sorted(b[:2] for b in boxes[:-1] if b[2] == row)
            assert all(a[1] <= b[0] + .5 for a, b in zip(line, line[1:])), line
    finally:
        page.set_viewport_size({"width": 1300, "height": 900})
        page.locator(".bk-tab", has_text="Ranges").first.click()
        demo.settle()


# ------------------------------------------------------------------ b6: the option

def test_b6_the_option(tmp_path):
    tabs = {"0": [_figure("profile", "a")]}
    titles = lambda out: [t.title for m in out.pAll.references() if type(m).__name__ in ("Tabs", "LazyTabs") for t in m.tabs]
    assert {"Style", "Labels"} <= set(titles(_write(tmp_path / "a.html", tabs)))
    assert "Labels" not in titles(_write(tmp_path / "b.html", tabs, label_controls=False))
    with pytest.raises(ValueError, match="label_controls must be True or False"):
        _write(tmp_path / "c.html", tabs, label_controls="yes")
    with pytest.raises(ValueError, match="label_controls is used with style_controls=True"):
        _write(tmp_path / "c.html", tabs, style_controls=False, label_controls=True)


def test_b6_the_state_is_checked_in_python():
    assert checkLabels({"a": {"title": "x", "headings": {"b": "c"}}})
    for wrong in ({"a": {"titel": "x"}}, {"a": {"title": 3}}, {"a": {"legend": ["x"]}}, {"a": {"title": "x" * 1001}}, {"a": {"headings": {"b": "x" * 1001}}}):
        with pytest.raises(ValueError, match="labels: 'a'"):
            checkLabels(wrong)
