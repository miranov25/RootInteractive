"""Demo59 - the findings of GPT43.RI and GPT44.RI on the tab "Statistics" (PHASE_5_7), repeated in a real browser. Author: Claude3.RI, 2027-01-01.
Made for the source 68d4876 of the branch PHASE_5_6. State there: 7 of 9 tests fail.

Each test says what must be true. A test that FAILS shows that the error is there; all pass when all errors are corrected.
Copy the file into RootInteractive/InteractiveDrawing/bokeh/headless/ and run:  pytest -q -s test_headless_demo59_claude3.py
"""
import json

import numpy as np
import pytest

from . import test_headless_statistics as t
from .test_headless_statistics import _figure, _lines, _plots, TABLE, folder, pages  # noqa: F401
from .test_headless_display import template_page_file  # noqa: F401
from .test_headless_style_tab import _differ

pytestmark = pytest.mark.browser_display          # the test group of this file

A, L, F = "statistics.algorithm", "statistics.quantiles", "quantile.mode"
SNAPSHOT = """async () => { const S = T.M().find(m => m.type == 'PageStates'); const saved = JSON.parse(JSON.stringify(S.capture())); return saved }"""
RESTORE = """async c => { const S = T.M().find(m => m.type == 'PageStates'); const r = await S.restore({name: 'x', controls: c.controls ?? c}); await T.idle(); return {failed: r.failed, problems: r.problems} }"""
ALGORITHMS = "() => Y.tab.figures.map(f => [f.name, Y.tab.style_of(f.name)['statistics.algorithm'], f.quantiles.profiles.map(p => p.quantile_algorithm)])"
LAYOUT = "() => T.M().filter(m => m.type == 'GridDescription').map(m => JSON.stringify(m.legends))"


def _order(pages, monkeypatch, name, facets):
    """Two Y; the second histogram has the same axes in another order: X, group, facet instead of X, facet, group."""
    side = ("side", facets, [-.5, facets - .5])
    monkeypatch.setattr(t, "HISTOGRAMS", [t._histogram("hy", "y", t.X, side, t.Q), t._histogram("hz", "z", t.X, side, t.Q), t._histogram("hp2", "z", t.X, t.Q, side)])
    style = {**t.BOX, "stats.fields": ["n", "mean"]}
    p = pages(name, {"a": [_figure("a", ["hy_0", "hz_0"], style=style)], "b": [_figure("b", ["hy_0", "hp2_0"], style=style)]}, 300)
    want = [["y:", *t._expected(e, "y", fields=["n", "mean"]), "z:", *t._expected(e, "z", fields=["n", "mean"])] for e in _plots(TABLE)[:facets]]
    assert _lines(p, "a") == want, "the same order of the axes: right"
    p.js("() => { try { T.M().find(m => m.type == 'Tabs' || m.type == 'LazyTabs').active = 1 } catch (e) { T.error = String(e) } }")
    p.page.wait_for_timeout(1500)
    curves = p.js("""() => { const o = {}; for (const m of T.M().filter(m => m.type == 'HistoNdProfile')) o[m.name + '|' + m.id] = Array.from(m.get_column('mean')).filter(v => Number.isFinite(v)).sort((a, b) => a - b); return Object.values(o) }""")
    print("\ncalculated points per histogram", [len(c) for c in curves], "z the same in both orders:", any(np.allclose(a, b) for n, a in enumerate(curves) for b in curves[:n] if len(a) == len(b) and len(a)))
    return p, want


def test_1_box_with_axes_in_another_order(pages, monkeypatch):
    p, want = _order(pages, monkeypatch, "other order", 3)          # 3 facets, 3 groups
    got = _lines(p, "b")
    for n, (g, w) in enumerate(zip(got, want)):
        print(f"\nplot {n}: the box says for z {g[4:]}, pandas {w[4:]}", end="")
    assert got == want


def test_1_the_same_with_another_number_of_facets_than_groups(pages, monkeypatch):
    p, want = _order(pages, monkeypatch, "other order, 4 facets", 4)
    print("\nerrors on the page:", p.js("() => T.error ?? null"), [e[:120] for e in p.errors][:2])
    assert p.js("() => T.error ?? null") is None and p.errors == [] and _lines(p, "b") == want


@pytest.mark.parametrize("given", [{"c": {A: "counted"}}, {"a": {A: "counted"}, "c": {A: "exact"}, "b": {A: "exact"}}])
def test_2_three_figures_that_share_profiles(pages, given):
    """a reads the profile of y, c that of z, b reads both. After a restore: what is stored = what is used, or a message."""
    p = pages("shared", {"a": [_figure("a", style=None, quantiles=[.16, .84])], "c": [_figure("c", "hz_0", style=None, quantiles=[.16, .84])],
                         "b": [_figure("b", ["hy_0", "hz_0"], style=None, quantiles=[.16, .84])]})
    p.restore({})
    p.restore(given)
    stored, used, message = json.loads(p.js("() => Y.tab.value")), p.js(ALGORITHMS), p.message()
    print("\ngiven", given, "\n   stored", stored, "\n   used", used, "\n   message", repr(message))
    p.restore({})
    receipt = p.js(RESTORE, {"styles": {"value": json.dumps(given)}})
    print("   through a snapshot", receipt, p.js("() => Y.tab.value"), p.js(ALGORITHMS))
    start = {f: "exact" if p.js("n => Y.figure(n).start['statistics.algorithm']", f) == "exact" else p.js("n => Y.figure(n).start['statistics.algorithm']", f) for f in "abc"}
    assert all(stored.get(n, {}).get(A, start[n]) == a and set(q) == {a} for n, a, q in used)


def test_2_a_state_of_the_page_itself_comes_back(pages):
    p = pages("shared", {})
    for first in "abc":
        p.restore({})
        p.open("acb".index(first))
        p.choose(A, "counted")
        saved, before = p.js(SNAPSHOT), p.js(ALGORITHMS)
        p.restore({})
        r = p.js(RESTORE, saved)
        print("\nchosen at", first, before, r)
        assert p.js(ALGORITHMS) == before and r == {"failed": False, "problems": []}


def test_3_two_levels_very_near(pages):
    p = pages("near", {"a": [_figure("a", style=None)]})
    near = [.5, .5000000000005]
    p.choose(L, near)
    print("\nstored", p.js("() => Y.tab.style_of('a')['statistics.quantiles']"), "in the profile", p.js("() => Y.figure('a').quantiles.profiles[0].quantiles"), "message", repr(p.message()))
    real = [.001, .0010000001, .5, .50001]
    p.choose(L, real)
    print("realistic near levels", p.js("() => Y.figure('a').quantiles.profiles[0].quantiles"))
    p.choose(L, near)
    assert p.js("() => Y.figure('a').quantiles.profiles[0].quantiles.length") == 2 or p.js("() => Y.tab.style_of('a')['statistics.quantiles'].length") == 1


def test_4_four_areas(pages):
    p = pages("areas", {"a": [_figure("a", style=None)]}, 330)
    levels = [.05, .15, .25, .35, .65, .75, .85, .95]
    p.choose(L, levels), p.choose(F, "band")
    four, told = p.picture(), p.js("() => Y.tab.remark()")
    p.page.screenshot(path="/tmp/demo59_4.png")
    drawn = p.js("() => Y.figure('a').description.legends.flatMap(l => l.entries ?? l.items ?? []).map(e => e.label ?? e.name)")
    print("\nsaid on the page:", repr(told), "; legend:", [x for x in drawn if "%" in str(x)], "mode", p.js("() => Y.tab.style_of('a')['quantile.mode']"))
    assert told != "" or sum("%" in str(x) for x in drawn) == 4


def test_5_a_choice_of_numbers_that_the_menu_does_not_have(pages):
    """The state of a page where Python gave n, min, max, on a page with the usual numbers."""
    own = {"stats.show": True, "stats.fields": ["n", "min", "max"]}
    p = pages("own numbers", {"a": [_figure("a", style=own)]})
    q = pages("usual numbers", {"a": [_figure("a", style={"stats.show": True})]})
    saved = p.js("() => Y.tab.complete()")                           # what the tab Snapshots saves
    r = q.js(RESTORE, {"styles": {"value": saved}})
    q.settle()
    print("\nsaved", json.loads(saved)["a"]["stats.fields"], "; on the other page:", r, _lines(q, "a")[1])
    assert _lines(q, "a") == _lines(p, "a")


def test_6_minimum_with_weights_and_quantiles(pages):
    """GPT43.RI: the missing test. The minimum counts rows, not weights; the box does not change."""
    p = pages("least with weights", {"a": [_figure("a", "hw_0", style={"stats.show": True}, quantiles=[.16, .5, .84])]})
    box = _lines(p, "a")
    d = TABLE[(TABLE.side == 1) & (TABLE.w > 0) & np.isfinite(TABLE.w) & (TABLE.y >= 0) & (TABLE.y <= 2) & (TABLE.x.abs() <= 1)]
    edges = np.linspace(-1, 1, 9)
    n = np.array([[((d.x >= a) & (d.x < b) & (d.q >= -3 + 2 * k) & (d.q < -1 + 2 * k)).sum() for a, b in zip(edges, edges[1:])] for k in range(3)])
    least = int(np.median(n))
    p.choose("statistics.min_entries", least)
    got = p.js("""n => { const s = T.M().filter(m => m.type == 'DownsamplerCDS' && m.name.startsWith(n + ' rows')).map(m => Array.from(m.get_column('count'))); return s }""", "a")
    counts = sorted(x for s in got for x in s)
    print("\nminimum", least, "smallest number of rows of a drawn point", counts[:3], "box the same:", _lines(p, "a") == box)
    of_plot = sorted(n[n >= least].tolist())                         # the rows of one plot, counted with pandas
    print("rows of the points that stay in plot 1", of_plot, "all on the page:", set(of_plot) <= set(counts))
    assert counts and min(counts) >= least and set(of_plot) <= set(counts) and _lines(p, "a") == box
