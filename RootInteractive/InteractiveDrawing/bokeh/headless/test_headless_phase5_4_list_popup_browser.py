"""PHASE_5_4 stage 2a, part 4: the popup of the list controls and of the text query in Chromium, with real clicks and
keys (T37) (Claude10.RI, 2026-12-17).

In plain words: stage 2 gives the list controls (`select`, `multiSelect`), the bit-mask control and the text query the
popup the range controls got in stage 1 (proposal v0.4, 7.1). Parts 1 to 3 test what the states do in Node. This part
opens one page with a control of each kind (dashboards/phase5_4_list_page.py) in Chromium and uses it as a person
does:
- every item of every control's popup, chosen by real clicks: the label and the rows the table keeps (their
  identities) are numpy's (oracles/list_states.py), with the values the control shows at that moment;
- by keys, on the `select`: Tab from the top of the page reaches the button; Enter opens the menu; the arrows move the
  highlight one item per press; Enter chooses; Escape closes without a choice (focus back on the button); a click
  outside closes it without a choice;
- the old 70 px "disable" button is gone; no control is taller than at the start commit, and each list editor keeps
  its own height (the same page built by the start commit's code, RI_PHASE5_4_START_TREE, measured in the same run).

The popup contract is that of stage 1 (test_headless_phase5_4_popup_browser.py): a Dropdown named "popup:<control>".
Today (before stage 2b) the controls have no popup, and these tests fail with "no popup button"; the height test
needs the start tree and is skipped without it.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

from RootInteractive.InteractiveDrawing.bokeh.headless.oracles import list_states as O
from .dashboards import phase5_4_list_page as P
from .dashboards import phase5_4_start_tree as ST
from .test_headless_phase5_4_popup_browser import BUTTON_CENTRE_JS, VIEWS, _open, _wait

NO_POPUP = "no popup button for the control (a Bokeh Dropdown named 'popup:<control>'); stage 2b adds it (7.1)"
TOLERANCE_PX = 0.5


def _browser(test):
    return pytest.mark.browser_widgets(pytest.mark.backend("browser")(pytest.mark.layer("integration")(test)))


def _page(tmp_path):
    path = tmp_path / "p54_t37_list_page.html"
    P.build(str(path))
    return path


STATE_JS = "(arg) => {" + VIEWS + r"""
  const ms = window.__riH.models();
  const popups = ms.filter(m => m.name === 'popup:' + arg.control);
  const p = popups.length === 1 ? view(popups[0].id) : null;
  const inter = ms.find(m => m.type === 'LazyIntersectionFilter');
  const w = arg.title === null ? ms.find(m => m.type === arg.type) : ms.find(m => m.type === arg.type && m.title === arg.title);
  return {has_popup: !!p, id: p ? p.model.id : null, open: p ? menuOpen(p) : false, label: p ? p.model.label : null,
          menu: p ? p.model.menu.map(m => Array.isArray(m) ? m[1] : m) : [],
          value: w ? (Array.isArray(w.value) ? Array.from(w.value) : w.value) : null,
          selected: Array.from(inter.get_indices()), highlighted: p ? highlighted(p) : -1,
          focus_on_button: p ? deepActive() === button(p) : false};
}"""

ITEM_AT_JS = "(arg) => {" + VIEWS + r"""
  const p = view(arg.id); const m = menu(p); if (!m) return null;
  const e = m.children[arg.k]; if (!e) return null; const b = box(e); return [b.x + b.w / 2, b.y + b.h / 2] }"""

TAB_REACHED_JS = "(id) => {" + VIEWS + r""" return deepActive() === button(view(id)) }"""


def _arg(control: str) -> dict:
    kind, column, widget = P.CONTROLS[control]
    title = None if widget == "TextAreaInput" else ("flags" if kind == "multiSelectBitmask" else column)
    return {"control": control, "type": widget, "title": title}


def _want(df, control: str, state: str, value, others) -> list:
    """numpy's rows of the table when `control` is in `state` with `value` shown, and the other controls keep
    `others` (a mask)."""
    kind, column, _ = P.CONTROLS[control]
    if kind == "multiSelectBitmask":
        own = O.bitmask_rows(df[column].to_numpy(), "any", P.MAPPING, value, state)
    elif kind == "textQuery":
        with np.errstate(invalid="ignore"):
            own = O.query_rows(df["v"].to_numpy() > 0.5, state)
    else:
        own = O.rows(df[column].to_numpy(), state, value if isinstance(value, list) else [value])
    return sorted(set(own) & set(np.flatnonzero(others).tolist()))


def _others(df, control: str, states: dict, values: dict) -> np.ndarray:
    """The rows the other controls keep in their current states (each starts at its default)."""
    keep = np.ones(len(df), bool)
    for c in P.CONTROLS:
        if c != control:
            keep[[i for i in range(len(df)) if i not in set(_want(df, c, states[c], values[c], np.ones(len(df), bool)))]] = False
    return keep


@_browser
@pytest.mark.feature("FILTER.select")
def test_t37_every_item_of_every_list_popup_by_clicks(headless_session, tmp_path):
    """T37 (7.1) in Chromium: on the page with a `select`, a `multiSelect`, a bit-mask control and the text query,
    each popup's items are chosen in turn by real clicks (opening the menu by a click on the button). After each
    choice: the menu is closed, the label is the item's value, and the rows the table keeps are numpy's, with every
    other control in its current state."""
    path = _page(tmp_path)
    df = P.table()
    ctx, page, errors = _open(headless_session, path)
    try:
        bad, states, values = [], {}, {}
        for c in P.CONTROLS:
            st = page.evaluate(STATE_JS, _arg(c))
            if not st["has_popup"]:
                raise AssertionError(f"{c}: {NO_POPUP}")
            states[c], values[c] = st["label"], st["value"]
        for c in P.CONTROLS:
            arg = _arg(c)
            menu = page.evaluate(STATE_JS, arg)["menu"]
            for k, item in enumerate(menu):
                st = page.evaluate(STATE_JS, arg)
                page.mouse.click(*page.evaluate(BUTTON_CENTRE_JS, st["id"]))
                _wait(page)
                if not page.evaluate(STATE_JS, arg)["open"]:
                    bad.append(f"{c}: a click does not open the menu (before {item})")
                    continue
                xy = page.evaluate(ITEM_AT_JS, {"id": st["id"], "k": k})
                if xy is None:
                    bad.append(f"{c}: no item {k} ({item}) in the open menu")
                    page.keyboard.press("Escape")
                    continue
                page.mouse.click(*xy)
                _wait(page, 400)
                st = page.evaluate(STATE_JS, arg)
                states[c] = item
                want = _want(df, c, item, st["value"], _others(df, c, states, values))
                if st["open"]:
                    bad.append(f"{c} {item}: the menu stays open")
                if st["label"] != item:
                    bad.append(f"{c} {item}: the label is {st['label']!r}")
                if st["selected"] != want:
                    bad.append(f"{c} {item}: {len(st['selected'])} rows kept, numpy {len(want)} (or other rows)")
            # back to the default state, so the next control is checked with this one in a known state
            states[c] = menu[1] if len(menu) == 3 else "+∅"
            page.mouse.click(*page.evaluate(BUTTON_CENTRE_JS, page.evaluate(STATE_JS, arg)["id"]))
            _wait(page)
            page.mouse.click(*page.evaluate(ITEM_AT_JS, {"id": page.evaluate(STATE_JS, arg)["id"], "k": menu.index(states[c])}))
            _wait(page, 400)
        assert not errors, errors
    finally:
        ctx.close()
    assert not bad, "; ".join(bad)


@_browser
@pytest.mark.feature("FILTER.select")
def test_t37_the_select_popup_by_keys_escape_and_a_click_outside(headless_session, tmp_path):
    """T37 (7.1, as T15 of stage 1): on the `select`, Tab from the top of the page reaches its popup button; Enter
    opens the menu; ArrowDown and ArrowUp move the highlight one item per press; Enter chooses −∅ (the table then keeps
    numpy's rows); Space opens the menu again; Escape closes it without a choice and the focus returns to the button;
    a click outside closes it without a choice."""
    path = _page(tmp_path)
    df = P.table()
    arg = _arg("sel")
    ctx, page, errors = _open(headless_session, path)
    try:
        st = page.evaluate(STATE_JS, arg)
        if not st["has_popup"]:
            raise AssertionError(NO_POPUP)
        bad = []
        page.mouse.click(2, 2)
        page.evaluate("() => { if (document.activeElement) document.activeElement.blur() }")
        for _ in range(80):
            page.keyboard.press("Tab")
            if page.evaluate(TAB_REACHED_JS, st["id"]):
                break
        else:
            raise AssertionError("Tab never reaches the select's popup button")
        page.keyboard.press("Enter")
        _wait(page)
        if not page.evaluate(STATE_JS, arg)["open"]:
            bad.append("Enter on the focused button does not open the menu")
        target = st["menu"].index("−∅")
        for _ in range(2 * len(st["menu"]) + 2):
            h = page.evaluate(STATE_JS, arg)["highlighted"]
            if h == target:
                break
            page.keyboard.press("ArrowDown" if h < target else "ArrowUp")
            _wait(page, 60)
            h2 = page.evaluate(STATE_JS, arg)["highlighted"]
            if h >= 0 and abs(h2 - h) != 1:
                bad.append(f"one arrow key moved the highlight from item {h} to {h2}")
                break
        else:
            bad.append("the arrows never highlight −∅")
        page.keyboard.press("Enter")
        _wait(page, 400)
        st2 = page.evaluate(STATE_JS, arg)
        states = {"sel": "−∅", "ms": "+∅", "bits": "on", "q": "on"}
        values = {c: page.evaluate(STATE_JS, _arg(c))["value"] for c in P.CONTROLS}
        want = _want(df, "sel", "−∅", st2["value"], _others(df, "sel", states, values))
        if st2["open"] or st2["label"] != "−∅" or st2["selected"] != want:
            bad.append(f"keys: open {st2['open']}, label {st2['label']!r}, {len(st2['selected'])} rows; expected closed, "
                       f"'−∅', {len(want)}")
        page.keyboard.press(" ")
        _wait(page)
        if not page.evaluate(STATE_JS, arg)["open"]:
            bad.append("Space on the focused button does not open the menu")
        page.keyboard.press("Escape")
        _wait(page)
        st3 = page.evaluate(STATE_JS, arg)
        if st3["open"] or st3["label"] != "−∅" or not st3["focus_on_button"]:
            bad.append(f"Escape: open {st3['open']}, label {st3['label']!r}, focus back {st3['focus_on_button']}")
        page.mouse.click(*page.evaluate(BUTTON_CENTRE_JS, st["id"]))
        _wait(page)
        page.mouse.click(3, 3)
        _wait(page)
        st4 = page.evaluate(STATE_JS, arg)
        if st4["open"] or st4["label"] != "−∅":
            bad.append(f"a click outside: open {st4['open']}, label {st4['label']!r}")
        assert not errors, errors
    finally:
        ctx.close()
    assert not bad, "; ".join(bad)


HEIGHTS_JS = "(controls) => {" + VIEWS + r"""
  const ms = window.__riH.models(), out = {};
  for (const c of controls) {
    const w = c.title === null ? ms.find(m => m.type === c.type) : ms.find(m => m.type === c.type && m.title === c.title);
    const v = w ? view(w.id) : null;
    if (!v) { out[c.control] = null; continue }
    const e = box(v.el);
    const p = ms.find(m => m.name === 'popup:' + c.control);
    const pb = p && view(p.id) ? box(button(view(p.id))) : null;
    const top = pb ? Math.min(e.top, pb.top) : e.top, bottom = pb ? Math.max(e.bottom, pb.bottom) : e.bottom;
    out[c.control] = {editor: e.h, control: bottom - top};
  }
  out.__disable = ms.filter(m => m.type === 'Toggle' && m.label === 'disable').length;
  return out }"""


@_browser
@pytest.mark.feature("FILTER.select")
def test_t37_no_control_is_taller_than_at_the_start_commit(headless_session, tmp_path):
    """T37 (7.1): the same page built by the start commit's code and by the code under test, measured in the same
    browser at 1200 px: each list editor keeps its height (within 0.5 px); each control, its editor with its popup
    button, is no taller than the editor alone at the start commit; no "disable" button. Needs the start tree
    (RI_PHASE5_4_START_TREE)."""
    tree = ST.start_tree()
    if tree is None:
        pytest.skip("RI_PHASE5_4_START_TREE is not set: no start commit to compare with")
    start = tmp_path / "p54_t37_start.html"
    ST.build_with(tree, Path(P.__file__), "build", {"path": str(start)})
    stage = _page(tmp_path)
    controls = [_arg(c) for c in P.CONTROLS]
    got = {}
    for role, path in (("start", start), ("stage", stage)):
        ctx, page, errors = _open(headless_session, path)
        try:
            got[role] = page.evaluate(HEIGHTS_JS, controls)
            assert not errors, f"{role}: {errors}"
        finally:
            ctx.close()
    bad = []
    if got["stage"]["__disable"]:
        bad.append(f"{got['stage']['__disable']} old 'disable' buttons")
    for c in P.CONTROLS:
        s, t = got["start"][c], got["stage"][c]
        if s is None or t is None:
            bad.append(f"{c}: no editor found (start {s}, stage {t})")
            continue
        if abs(t["editor"] - s["editor"]) > TOLERANCE_PX:
            bad.append(f"{c}: the editor is {t['editor']:.1f} px high, {s['editor']:.1f} px at the start commit")
        if t["control"] > s["editor"] + TOLERANCE_PX:
            bad.append(f"{c}: the control with its button is {t['control']:.1f} px high, the editor alone "
                       f"{s['editor']:.1f} px at the start commit")
    assert not bad, "; ".join(bad)
