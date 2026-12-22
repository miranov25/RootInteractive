"""PHASE_5_4 stage 3a, Chromium: the statistics as a person sees them, after real clicks (T26) (Claude10.RI, 2026-12-18).

In plain words: stage 3 writes how many rows each control and each table keeps (proposal v0.4, 8.3): a line per table
("main: 1 234 / 2 000 selected") and, on each control's existing title row, "sel 812k ∅3.1k". The Node tests
(test_headless_phase5_4_statistics.py) check every number against numpy. This file opens pages with 5, 15 and 30 range
controls, a multiSelect and the text query (dashboards/phase5_4_stats_page.py) in Chromium and checks what is shown:
- after popup choices made by real clicks, the text shown on each title row and on the table line is the page's
  number, and that number is numpy's;
- one table line for the table, one legend line for the tab;
- no control is taller than the same control at the start commit (RI_PHASE5_4_START_TREE), measured in the same run;
- when a range control's title is too long for its row, the title is shortened, the numbers stay whole, and the cut
  is not changed.
The contract is that of the Node file: models named "ri_stats:<control>" and "ri_table_line:main".
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from RootInteractive.InteractiveDrawing.bokeh.headless.oracles import statistics as S
from .dashboards import phase5_4_stats_page as P
from .dashboards import phase5_4_start_tree as ST
from .test_headless_phase5_4_popup_browser import BUTTON_CENTRE_JS, VIEWS, _open, _wait
from .test_headless_phase5_4_list_popup_browser import ITEM_AT_JS
from .test_headless_phase5_4_statistics import expected

NOT_YET = "the page shows no statistics yet (stage 3b adds them, proposal 8.3)"
TOLERANCE_PX = 0.5


def _browser(test):
    return pytest.mark.browser_widgets(pytest.mark.backend("browser")(pytest.mark.layer("integration")(test)))


def _spec(k: int) -> dict:
    spec = {f"r{j:02d}": ("range", f"r{j:02d}") for j in range(k)}
    spec.update({"ms": ("multiSelect", "c"), "q": ("textQuery", "v")})
    return spec


LOOK_JS = "(arg) => {" + VIEWS + r"""
  const ms = window.__riH.models();
  const named = n => { const s = ms.filter(m => m.name === n); return s.length === 1 ? s[0] : null };
  // the text a person sees: the element's text without its style sheets
  const seen = m => { if (!m) return null; const v = view(m.id); if (!v) return null;
                       const e = v.shadow_el || v.el; let t = '';
                       for (const c of e.childNodes) if (c.nodeName !== 'STYLE' && c.nodeName !== 'LINK') t += c.textContent;
                       return t.trim() };
  const ctrl = n => ms.find(m => ['RangeFilter', 'MultiSelectFilter', 'ColumnFilter'].includes(m.type) && m.name === n);
  const out = {controls: {}, texts: {}, shown: {}, labels: {}, rows: Array.from(ms.find(m => m.type === 'LazyIntersectionFilter').get_indices()).length};
  for (const c of arg.controls) {
    const f = ctrl(c);
    out.controls[c] = {type: f.type, active: f.active, invert: f.invert, missing: 'missing' in f.properties ? f.missing : null,
      outside: 'outside' in f.properties ? f.outside : null, range: f.type === 'RangeFilter' ? Array.from(f.range).map(String) : null,
      selected: f.type === 'MultiSelectFilter' ? Array.from(f.selected) : null, how: f.type === 'MultiSelectFilter' ? f.how : null};
    const t = named('ri_stats:' + c); out.texts[c] = t ? t.text : null; out.shown[c] = seen(t);
    const p = named('popup:' + c); out.labels[c] = p ? p.label : null;
  }
  const l = named('ri_table_line:main'); out.lines = {main: l ? l.text : null}; out.line_shown = seen(l);
  out.n_lines = ms.filter(m => (m.name || '').startsWith('ri_table_line:')).length;
  out.n_legend = ms.filter(m => m.name === 'ri_legend').length;
  return out }"""


def _page(tmp_path, k, columns=3, missing=True):
    path = tmp_path / f"p54_t26_stats_{k}_{columns}_{int(missing)}.html"
    P.build(str(path), k, columns, missing=missing)
    return path


def _choose(page, control: str, value: str):
    pid = page.evaluate("(n) => window.__riH.models().find(m => m.name === 'popup:' + n).id", control)
    page.mouse.click(*page.evaluate(BUTTON_CENTRE_JS, pid))
    _wait(page)
    menu = page.evaluate("(n) => window.__riH.models().find(m => m.name === 'popup:' + n).menu.map(m => m[1])", control)
    page.mouse.click(*page.evaluate(ITEM_AT_JS, {"id": pid, "k": menu.index(value)}))
    _wait(page, 400)


@_browser
@pytest.mark.feature("FILTER.statistics")
@pytest.mark.parametrize("k", [5, 15, 30])
def test_t26_the_numbers_shown_after_clicks(headless_session, tmp_path, k):
    """T26 (8.3): with k range controls, after real clicks (r00 −∅, ms ¬+∅, q off, r01 off): the text shown on each
    title row and on the table line is the page's number and numpy's; one table line and one legend line."""
    df = P.table(k)
    spec = _spec(k)
    ctx, page, errors = _open(headless_session, _page(tmp_path, k))
    bad = []
    try:
        arg = {"controls": list(spec)}
        if page.evaluate(LOOK_JS, arg)["lines"]["main"] is None:
            raise AssertionError(NOT_YET)
        for c, value in [(None, None), ("r00", "−∅"), ("ms", "¬+∅"), ("q", "off"), ("r01", "off")]:
            if c:
                _choose(page, c, value)
            snap = page.evaluate(LOOK_JS, arg)
            where = f"after {c} {value}" if c else "at load"
            want = expected(df, spec, snap)
            line = S.parse_line(snap["line_shown"])
            if line != ("main", want["selected"], want["all"]):
                bad.append(f"{where}: the table line shows {snap['line_shown']!r}, numpy {want['selected']} / {want['all']}")
            for name, w in want["by_control"].items():
                text = S.title_text(w["selected"], w["missing"], not snap["controls"][name]["active"])
                if snap["shown"][name] != text:
                    bad.append(f"{where}: {name} shows {snap['shown'][name]!r}, numpy {text!r}")
            if snap["n_lines"] != 1 or snap["n_legend"] != 1:
                bad.append(f"{where}: {snap['n_lines']} table lines and {snap['n_legend']} legend lines, one each expected")
        assert not errors, errors
    finally:
        ctx.close()
    assert not bad, "\n".join(bad[:10])


HEIGHTS_JS = "(arg) => {" + VIEWS + r"""
  const ms = window.__riH.models(), out = {};
  const editor = c => c.kind === 'range' ? ms.find(m => ['RangeSlider', 'Slider'].includes(m.type) && m.name === c.name)
                    : c.kind === 'multiSelect' ? ms.find(m => m.type === 'MultiSelect' && m.title === 'c')
                    : ms.find(m => m.type === 'TextAreaInput');
  for (const c of arg) {
    const w = editor(c), v = w ? view(w.id) : null;
    if (!v) { out[c.name] = null; continue }
    const boxes = [box(v.el)];
    for (const n of ['popup:' + c.name, 'ri_stats:' + c.name]) {
      const m = ms.find(x => x.name === n), mv = m ? view(m.id) : null;
      if (mv) boxes.push(box(mv.el));
    }
    const top = Math.min(...boxes.map(b => b.top)), bottom = Math.max(...boxes.map(b => b.bottom));
    out[c.name] = {editor: boxes[0].h, control: bottom - top};
  }
  return out }"""


@_browser
@pytest.mark.feature("FILTER.statistics")
@pytest.mark.parametrize("k", [5, 30])
def test_t26_no_control_is_taller_than_at_the_start_commit(headless_session, tmp_path, k):
    """T26 (8.3): the same page built by the start commit's code and by the code under test, in the same browser at
    1200 px: each control, its editor with its popup button and its numbers, is no taller than its editor alone at the
    start commit; the list and query editors keep their height. Needs the start tree (RI_PHASE5_4_START_TREE)."""
    tree = ST.start_tree()
    if tree is None:
        pytest.skip("RI_PHASE5_4_START_TREE is not set: no start commit to compare with")
    start = tmp_path / f"p54_t26_start_{k}.html"
    ST.build_with(tree, Path(P.__file__), "build", {"path": str(start), "k": k, "missing": False})
    stage = _page(tmp_path, k, missing=False)
    arg = [{"name": c, "kind": kind} for c, (kind, _) in _spec(k).items()]
    got = {}
    for role, path in (("start", start), ("stage", stage)):
        ctx, page, errors = _open(headless_session, path)
        try:
            got[role] = page.evaluate(HEIGHTS_JS, arg)
            assert not errors, f"{role}: {errors}"
        finally:
            ctx.close()
    bad = []
    for c in _spec(k):
        s, t = got["start"].get(c), got["stage"].get(c)
        if s is None or t is None:
            bad.append(f"{c}: no editor found (start {s}, stage {t})")
            continue
        # the list and text-query editors keep their height (8.3); a slider may be lower than at the start commit,
        # where a slider in a row with a taller control was stretched to the row's height
        if _spec(k)[c][0] != "range" and abs(t["editor"] - s["editor"]) > TOLERANCE_PX:
            bad.append(f"{c}: the editor is {t['editor']:.1f} px high, {s['editor']:.1f} px at the start commit")
        if t["control"] > s["editor"] + TOLERANCE_PX:
            bad.append(f"{c}: the control with its button and numbers is {t['control']:.1f} px high, the editor alone "
                       f"{s['editor']:.1f} px at the start commit")
    assert not bad, "; ".join(bad[:10])


NARROW_JS = "(arg) => {" + VIEWS + r"""
  const ms = window.__riH.models();
  const w = ms.find(m => m.type === 'RangeSlider' && m.name === arg.name), f = ms.find(m => m.type === 'RangeFilter' && m.name === arg.name);
  const t = ms.find(m => m.name === 'ri_stats:' + arg.name);
  const v = view(w.id), title = (v.shadow_el || v.el).querySelector('.bk-slider-title');
  const tv = t ? view(t.id) : null, te = tv ? (tv.shadow_el || tv.el) : null, tb = tv ? box(tv.el) : null;
  const inner = te ? (te.querySelector('div') || te) : null;          // the text's own element (not a style sheet)
  return {range: Array.from(f.range).map(String), value: Array.from(w.value).map(String),
          title_cut: title ? title.scrollWidth > title.clientWidth + 0.5 : null,
          title: title ? {text: title.textContent, client: title.clientWidth, scroll: title.scrollWidth} : null,
          numbers_whole: inner ? inner.scrollWidth <= Math.ceil(tb.w) + 0.5 : null,
          numbers: t ? t.text : null }}"""


@_browser
@pytest.mark.feature("FILTER.statistics")
def test_t26_a_long_title_is_shortened_and_the_cut_kept(headless_session, tmp_path):
    """T26 (8.3): 30 range controls in rows of 6 at 1200 px (about 200 px per control); a cut on r00: its title
    "r00: 0.12 .. 0.88" is too long for what its row leaves beside the numbers and the button: the title is shortened
    (ellipsis), the numbers stay whole, and the filter keeps exactly the cut."""
    ctx, page, errors = _open(headless_session, _page(tmp_path, 30, columns=6))
    try:
        page.evaluate("() => { const w = window.__riH.models().find(m => m.type === 'RangeSlider' && m.name === 'r00');"
                      " w.value = [0.123456789123, 0.876543219876] }")
        _wait(page, 400)
        got = page.evaluate(NARROW_JS, {"name": "r00"})
        assert not errors, errors
    finally:
        ctx.close()
    if got["numbers"] is None:
        raise AssertionError(NOT_YET)
    bad = []
    if got["range"] != got["value"]:
        bad.append(f"the filter's range {got['range']} is not the slider's value {got['value']}")
    if got["title_cut"] is not True:
        bad.append(f"the long title is not shortened ({got['title']})")
    if got["numbers_whole"] is not True:
        bad.append(f"the numbers {got['numbers']!r} are cut")
    assert not bad, "; ".join(bad)
