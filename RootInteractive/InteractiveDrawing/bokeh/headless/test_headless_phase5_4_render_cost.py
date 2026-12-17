"""PHASE_5_4 stage 1b v0.2: what one user action costs the page, counted, against the start commit (Claude10.RI,
2026-12-17).

In plain words: the speed gate of stage 1b v0.1 failed on the pages with 30 controls (review H07): each action took
about 10 to 17 ms more than on the start commit. The cause was in the controls' layout, not in the filters: on every
move of a slider, stage 1b v0.1 drew the control's title text again (a Bokeh Div, with its 7 style sheets), and on
every choice in the popup it drew the whole button again (8 style sheets and the menu). Times are noisy; these counts
are not. This test counts, for one action at a time on a page of 30 controls built by the start commit and by the
code under test:
- the views Bokeh draws again (its render() calls),
- the style elements added to the page,
- the browser's style recalculations and layouts (Chromium's own counters).
Stage 1b may not cost more than the start commit in any of them, for the slider's cut and reset, and for switching a
control on and off (the start commit's toggle button, stage 1b's popup). A negative control puts back v0.1's title
text that is drawn again on every move, and the check must refuse it.

The start commit is the clean merge d9e530c (RI_PHASE5_4_START_TREE, as for the speed test); without it the test is
skipped. Run time: about 30 seconds (two pages of 20000 rows in one Chromium).
"""
from __future__ import annotations

from pathlib import Path

import pytest

from .dashboards import benchmark_interaction as bi
from .dashboards import phase5_4_speed as sp
from .dashboards import phase5_4_start_tree as ST

ROWS, CONTROLS = 20_000, 30
COUNTS = ("renders", "styles", "recalcs", "layouts")

# counts, per action, the views drawn again and the style elements added (across shadow roots)
HOOK_JS = r"""() => {
  const W = window.__p54cost = {renders: 0, styles: 0};
  const all = []; const walk = v => { all.push(v); for (const c of (v.child_views || [])) walk(c) };
  (Bokeh.index instanceof Map ? [...Bokeh.index.values()] : Object.values(Bokeh.index)).forEach(walk);
  const done = new Set();
  for (const v of all) {
    const proto = Object.getPrototypeOf(v);
    if (done.has(proto)) continue;
    done.add(proto);
    const orig = proto.render;
    proto.render = function (...a) { W.renders++; return orig.apply(this, a) };
  }
  const obs = new MutationObserver(ms => { for (const m of ms) for (const n of m.addedNodes) if (n.nodeName === 'STYLE' || n.nodeName === 'LINK') W.styles++ });
  const observe = root => { obs.observe(root, {childList: true, subtree: true}); for (const e of root.querySelectorAll('*')) if (e.shadowRoot) observe(e.shadowRoot) };
  observe(document);
  return all.length }"""

# the negative control: v0.1's title row, a Div written on every move of the slider (it is drawn again each time)
V01_TITLE_JS = r"""() => {
  const ms = window.__riH ? window.__riH.models() : [...Bokeh.documents[0]._all_models.values()];
  const s = ms.find(m => m.type === 'Slider' || m.type === 'RangeSlider');
  const views = []; const walk = v => { views.push(v); for (const c of (v.child_views || [])) walk(c) };
  (Bokeh.index instanceof Map ? [...Bokeh.index.values()] : Object.values(Bokeh.index)).forEach(walk);
  const divs = views.filter(v => v.model.type === 'Div');
  if (!divs.length) return false;
  const d = divs[0].model;
  s.properties.value.change.connect(() => { d.text = 'title: ' + String(s.value) });
  return true }"""


def _page(role: str, tmp_path: Path) -> Path:
    path = tmp_path / f"cost_{role}.html"
    if role == "start":
        ST.build_with(ST.start_tree(), Path(sp.__file__), "build",
                      {"path": str(path), "kind": "synthetic", "rows": ROWS, "controls": CONTROLS, "mode": "matched"},
                      full=True)
    else:
        sp.build(str(path), "synthetic", ROWS, CONTROLS, "matched")
    return path


def _metric(cdp) -> dict:
    return {m["name"]: m["value"] for m in cdp.send("Performance.getMetrics")["metrics"]}


def _costs(headless_session, path: Path, stage: bool, spoil: bool = False) -> dict:
    """{action: {renders, styles, recalcs, layouts}} of the last of three repeats of each action (the first ones warm
    up), on/off by the toggle (start) or the popup (stage)."""
    ctx, page, errors = sp.open_page(headless_session, str(path))
    try:
        page.wait_for_function("() => Bokeh.documents[0].is_idle", timeout=600_000)
        page.evaluate(bi.INSTALL_JS)
        page.evaluate(HOOK_JS)
        if spoil and not page.evaluate(V01_TITLE_JS):
            raise AssertionError("the negative control found no text element to write")
        cdp = ctx.new_cdp_session(page)
        cdp.send("Performance.enable")
        js = sp.action_js()
        out = {}
        for seq in sp.plan("synthetic", stage, "matched")[:2]:          # cut/reset, then on/off
            for rep in range(3):
                for name, step in seq:
                    page.evaluate("() => { window.__p54cost.renders = 0; window.__p54cost.styles = 0 }")
                    a = _metric(cdp)
                    m = page.evaluate(js, [step, 120_000])
                    b = _metric(cdp)
                    c = page.evaluate("() => window.__p54cost")
                    if m.get("reason"):
                        raise AssertionError(f"{name}: the page was not drawn again: {m['reason']}")
                    out[name] = {"renders": c["renders"], "styles": c["styles"],
                                 "recalcs": round(b["RecalcStyleCount"] - a["RecalcStyleCount"]),
                                 "layouts": round(b["LayoutCount"] - a["LayoutCount"])}
        assert not errors, errors
        return out
    finally:
        ctx.close()


def _cost_problems(stage: dict, start: dict) -> list:
    return [f"{a}: {k} {stage[a][k]}, the start commit {start[a][k]}" for a in start for k in COUNTS
            if stage[a][k] > start[a][k]]


@pytest.mark.browser_widgets
@pytest.mark.layer("integration")
@pytest.mark.feature("FILTER.range")
@pytest.mark.parametrize("case", ["stage", "negative_control_v01_title"])
def test_h07_an_action_costs_no_more_drawing_than_on_the_start_commit(headless_session, tmp_path, case):
    """Review H07: on a page of 30 controls, the slider's cut and reset and a control's off and on draw no more views
    again, add no more style elements, and cause no more style recalculations and layouts than on the start commit
    (MEASURED here on stage 1b v0.2: cut and reset draw nothing again, as on the start commit; off and on draw the
    one popup button with no new style element, where the start commit draws its toggle with 5). The negative
    control (v0.1's title text written on every move) must be refused."""
    if ST.start_tree() is None:
        pytest.skip("no start tree (RI_PHASE5_4_START_TREE): the start commit's page cannot be built")
    start = _costs(headless_session, _page("start", tmp_path), stage=False)
    got = _costs(headless_session, _page("stage", tmp_path), stage=True, spoil=case != "stage")
    bad = _cost_problems(got, start)
    if case == "stage":
        assert not bad, "; ".join(bad)
    else:
        assert any(b.startswith(("cut:", "reset:")) for b in bad), f"the negative control passed: {got} vs {start}"
