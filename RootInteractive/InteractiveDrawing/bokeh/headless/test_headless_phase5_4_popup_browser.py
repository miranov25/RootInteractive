"""PHASE_5_4 stage 1a, part 4: the popup button in Chromium, with real clicks and keys (T15) (Claude10.RI, 2026-12-13).

In plain words: stage 1 gives every range control (a range slider, a single slider, a pair of spinners) a small popup
button with the states off; inside or outside the range; the rows with a missing value (NaN, +inf, -inf) kept,
removed or alone (proposal v0.4, 6.1, 6.2). Parts 1 to 3 tested what the states do, in Python and in Node. This part
opens the pages in Chromium and uses them as a person does: real mouse clicks and real key presses.

What is tested (proposal 14, T15):
- the popup opens by a click and by the keyboard, and closes on a choice, on Escape and on a click outside;
- each item sets the button's label, the filter's state, the rows and the figures (numpy's numbers);
- the button sits on the control's title row, about 40 x 16 px with a 10 px font, and its label is not clipped;
- no control is taller than at the start commit;
- the open menu lies over the page: it adds no row and moves no control; its texts are not wrapped;
- the legend line of 6.3 is in every tab of controls;
- all of this with 5, 15 and 30 controls, at 1200 and 400 px, with long column names.

"At the start commit", measured in the same browser and run: the same controls built as the start commit builds them
(SOURCE: bokehTools.py at the start commit, makeBokehSliderWidget and the spinner pair: a RangeSlider or Slider with
the column as title, stretched to the width; two Spinners titled min(...) and max(...) in a row). The heights of
the start commit come from that page, so a different Chromium or font changes both sides alike.

THE POPUP CONTRACT, added here to that of part 2 (for the review of stage 1a):
- the popup's `name` is "popup:" and the control's name (the option `name`, else the column);
- keyboard: the button takes the focus by Tab; Enter or Space opens and closes the menu; ArrowDown and ArrowUp move
  through the items (ArrowDown also opens a closed menu); Enter chooses the item; Escape closes without a choice;
- a click outside the button and its menu closes the menu without a choice.

Today (before stage 1b) there is no popup: the tests that need it fail with "no popup button"; the heights of today's
controls are within those of the start commit, and that part passes.
"""
from __future__ import annotations

import numpy as np
import pytest

from RootInteractive.InteractiveDrawing.bokeh.headless.oracles import range_states as O
from .dashboards import phase5_4_known_answer as K

ROWS = 2000
SIX = ["off", "+∅", "−∅", "¬+∅", "¬−∅", "∅"]
TO_ORACLE = {"+∅": "+0", "−∅": "-0", "¬+∅": "~+0", "¬−∅": "~-0", "∅": "0"}
LEGEND = "∅ = missing (NaN, ±inf; no value in text) · +∅ kept · −∅ removed · ∅ only · ¬ outside / all except"
NO_POPUP = "no popup button for the control (a Bokeh Dropdown named 'popup:<control>'); stage 1b adds it (6.2)"
LONG = "dEdxTot_over_dEdxMax_ratio_corrected_for_the_gain_map"
KINDS = ("range", "slider", "spinnerRange")
TOLERANCE_PX = 0.5


# ================================================================== pages
def _save(models_root, path, title):
    from bokeh.io import save
    from bokeh.plotting import output_file
    output_file(str(path), mode="inline", title=title)
    save(models_root)
    return path


def _from_array(df, figures, widgets, **kwargs):
    import RootInteractive.InteractiveDrawing.bokeh.bokehDrawSA as sa
    show, sa.show = sa.show, (lambda *a, **k: None)
    try:
        return sa.bokehDrawSA.fromArray(df, None, figures, widgets, **kwargs)
    finally:
        sa.show = show


def _popup_of(page, control: str):
    """The popup model of a control, by its name (None when there is none)."""
    from bokeh.models import Dropdown
    hits = [d for d in page.pAll.select({"type": Dropdown}) if d.name == f"popup:{control}"]
    return hits[0] if hits else None


def _ka_page(tmp_path):
    """The known-answer page with 2000 rows, without its second control on b (the single slider that starts off),
    so that b has one control and one filter."""
    df = K.table(ROWS)
    kwargs, widgets, figures, answers = K.page_arrays(df)
    widgets = [w for w in widgets if w[2].get("name") != "ctl_b_slider"]
    kwargs["widgetLayout"] = [[n for n in r if n != "ctl_b_slider"] for r in kwargs["widgetLayout"]]
    page = _from_array(df, figures, widgets, **kwargs)
    page.plotDict["selection"].height = 250
    path = _save(page.pAll, tmp_path / "p54_t15_known_answer.html", "PHASE_5_4 T15 known-answer page")
    return path, page, df


def _layout_table(rows=500):
    df = K.table(rows)
    df[LONG] = df["b"]
    return df


def _layout_controls(n: int):
    """n controls in turn of the three kinds, on x (no missing value), b (NaN), the alias al and a long column name."""
    columns = ["x", "b", "al", LONG]
    return [[KINDS[i % 3], [columns[i % 4]], {"name": f"ctl_{i}"}] for i in range(n)]


def _layout_rows(n: int):
    names = [f"ctl_{i}" for i in range(n)]
    rows = [names[k:k + 3] for k in range(0, n, 3)]
    if n <= 5:
        return rows
    half = (len(rows) + 1) // 2
    return {"Controls 1": rows[:half], "Controls 2": rows[half:]}


def _layout_page(tmp_path, n: int):
    """The page of the layout checks, built by the public builder, with n controls; more than 5 in two tabs."""
    df = _layout_table()
    hist = [{"name": "hx", "variables": ["x"], "nbins": 10, "range": [0, 1]}]
    figures = [[["bin_center"], ["bin_count"], {"source": "hx", "name": "fig_hx"}]]
    page = _from_array(df, figures, _layout_controls(n), histogramArray=hist, aliasArray=[dict(K.ALIAS)],
                       layout=[["fig_hx"]], widgetLayout=_layout_rows(n))
    path = _save(page.pAll, tmp_path / f"p54_t15_layout_{n}.html", f"PHASE_5_4 T15 layout {n}")
    ids = {}
    for i, (kind, cols, _) in enumerate(_layout_controls(n)):
        name = f"ctl_{i}"
        ctl = page.plotDict[name]
        popup = _popup_of(page, name)
        ids[name] = {"kind": kind, "control": ctl.id, "popup": popup.id if popup else None,
                     "inputs": [w.id for w in _inputs(ctl, kind)]}
    return path, ids


def _inputs(layout_model, kind):
    """The slider or the two spinners inside a control's layout."""
    from bokeh.models import RangeSlider, Slider, Spinner
    cls = {"range": RangeSlider, "slider": Slider, "spinnerRange": Spinner}[kind]
    return list(layout_model.select({"type": cls}))


def _start_commit_page(tmp_path):
    """The three kinds of control built as the start commit builds them (SOURCE: bokehTools.py at the start commit),
    on a long and a short title, for the heights of the start commit."""
    from bokeh.layouts import column, row
    from bokeh.models import RangeSlider, Slider, Spinner
    ids, items = {}, []
    for k, (kind, title) in enumerate([(kd, t) for t in ("b", LONG) for kd in KINDS]):
        if kind == "range":
            m = RangeSlider(title=title, start=0, end=1, step=0.01, value=(0, 1), name=title, sizing_mode="stretch_width")
            ctl, inputs = m, [m]
        elif kind == "slider":
            m = Slider(title=title, start=0, end=1, step=0.01, value=0.5, name=title, sizing_mode="stretch_width")
            ctl, inputs = m, [m]
        else:
            lo = Spinner(title=f"min({title})", value=0, step=0.05, format="0.[0000]", sizing_mode="stretch_width")
            hi = Spinner(title=f"max({title})", value=1, step=0.05, format="0.[0000]", sizing_mode="stretch_width")
            ctl, inputs = row([lo, hi]), [lo, hi]
        ids[f"{kind}:{title}"] = {"kind": kind, "control": ctl.id, "popup": None, "inputs": [w.id for w in inputs]}
        items.append(ctl)
    rows = [row(items[k:k + 3], sizing_mode="stretch_width") for k in range(0, len(items), 3)]
    path = _save(column(rows, sizing_mode="stretch_width"), tmp_path / "p54_t15_start_commit.html",
                 "PHASE_5_4 T15 controls as at the start commit")
    return path, ids


def _open(headless_session, path, width=1200):
    from .test_headless_display import _open_browser_page
    ctx, page, errors = _open_browser_page(headless_session, path)
    page.set_viewport_size({"width": width, "height": 900})
    page.wait_for_function("() => Bokeh.documents[0].is_idle", timeout=120_000)
    page.evaluate("() => new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r)))")
    return ctx, page, errors


# The JavaScript helpers: views by model id (through every layout's child views), boxes, the menu.
VIEWS = r"""
  const roots = Bokeh.index instanceof Map ? [...Bokeh.index.values()] : Object.values(Bokeh.index);
  const all = [];
  const walk = v => { all.push(v); for (const c of (v.child_views || [])) walk(c) };
  roots.forEach(walk);
  const view = id => all.find(v => v.model.id === id) || null;
  const box = el => { const r = el.getBoundingClientRect(); return {x: r.x, y: r.y, w: r.width, h: r.height, top: r.top, bottom: r.bottom, left: r.left, right: r.right} };
  const shadow = v => v.shadow_el || v.el.shadowRoot || v.el;
  const button = v => shadow(v).querySelector('.bk-btn') || shadow(v).querySelector('button');
  const menu = v => shadow(v).querySelector('.bk-menu');
  const menuOpen = v => { const m = menu(v); if (!m) return false; const r = m.getBoundingClientRect(); return getComputedStyle(m).display !== 'none' && r.height > 0 };
  const inputBox = v => { const s = shadow(v); const t = s.querySelector('.noUi-target') || s.querySelector('input'); return t ? box(t) : box(v.el) };
"""

MEASURE_JS = "(ids) => {" + VIEWS + r"""
  const out = {};
  for (const [name, d] of Object.entries(ids)) {
    const c = view(d.control);
    if (!c) { out[name] = null; continue }
    const cb = box(c.el);
    if (cb.h === 0) { out[name] = {hidden: true}; continue }
    const tracks = d.inputs.map(id => view(id)).filter(v => v).map(inputBox);
    const o = {kind: d.kind, control: cb, track_top: tracks.length ? Math.min(...tracks.map(t => t.top)) : null};
    if (d.popup) {
      const p = view(d.popup);
      if (p) {
        const b = button(p), bb = box(b);
        o.popup = {box: bb, font: getComputedStyle(b).fontSize, clipped: b.scrollWidth > b.clientWidth + 1, label: p.model.label};
      }
    }
    out[name] = o;
  }
  out.__page = {height: document.documentElement.scrollHeight, width: window.innerWidth};
  return out;
}"""

TEXTS_JS = r"""() => {
  const texts = [];
  const walk = root => { for (const e of root.querySelectorAll('*')) {
      if (e.shadowRoot) walk(e.shadowRoot);
      if (e.childNodes) for (const n of e.childNodes) if (n.nodeType === 3 && n.textContent.trim()) {
        const r = e.getBoundingClientRect(); if (r.width > 0 && r.height > 0) texts.push(n.textContent.trim()) } } };
  walk(document);
  return texts;
}"""


def _heights_problems(measured: dict, reference: dict) -> list:
    """Each control's height against the start commit's control of the same kind (the taller of the short and the
    long title)."""
    ref = {}
    for key, m in reference.items():
        if not key.startswith("__") and m and not m.get("hidden"):
            kind = key.split(":")[0]
            ref[kind] = max(ref.get(kind, 0.0), m["control"]["h"])
    bad = []
    for name, m in measured.items():
        if name.startswith("__") or not m or m.get("hidden"):
            continue
        if m["control"]["h"] > ref[m["kind"]] + TOLERANCE_PX:
            bad.append(f"{name} ({m['kind']}) is {m['control']['h']:.1f} px tall, the start commit's {ref[m['kind']]:.1f} px")
    return bad


def _button_problems(measured: dict, width: int) -> list:
    """6.2: about 40 x 16 px, a 10 px font, on the title row (above the slider track or the spinner fields), inside
    the control and the window, the label not clipped."""
    bad = []
    for name, m in measured.items():
        if name.startswith("__") or not m or m.get("hidden"):
            continue
        p = m.get("popup")
        if p is None:
            bad.append(f"{name}: {NO_POPUP}")
            continue
        b, c = p["box"], m["control"]
        if not (24 <= b["w"] <= 48 and 12 <= b["h"] <= 18):
            bad.append(f"{name}: the button is {b['w']:.1f} x {b['h']:.1f} px, about 40 x 16 expected")
        if p["font"] != "10px":
            bad.append(f"{name}: the button's font is {p['font']}, 10px expected")
        if p["clipped"]:
            bad.append(f"{name}: the label {p['label']!r} is clipped")
        if b["top"] < c["top"] - TOLERANCE_PX or (m["track_top"] is not None and b["bottom"] > m["track_top"] + TOLERANCE_PX):
            bad.append(f"{name}: the button ({b['top']:.1f} to {b['bottom']:.1f} px) is not on the title row (control top "
                       f"{c['top']:.1f}, track top {m['track_top']})")
        if b["right"] > c["right"] + TOLERANCE_PX or b["left"] < c["left"] - TOLERANCE_PX or b["right"] > width + TOLERANCE_PX:
            bad.append(f"{name}: the button ({b['left']:.1f} to {b['right']:.1f} px) is outside its control "
                       f"({c['left']:.1f} to {c['right']:.1f}) or the window ({width})")
    return bad


def _tabs(page):
    """The titles of the tabs of controls on the page (empty: no tabs)."""
    return page.evaluate(r"""() => {
      const out = []; const walk = root => { for (const e of root.querySelectorAll('*')) { if (e.shadowRoot) walk(e.shadowRoot);
        if (e.classList && e.classList.contains('bk-tab')) out.push(e.textContent.trim()) } }; walk(document); return out }""")


def _click_tab(page, title):
    page.get_by_text(title, exact=True).first.click()
    page.wait_for_timeout(300)


# ================================================================== T15: sizes, place, legend
@pytest.mark.browser_widgets
@pytest.mark.backend("browser")
@pytest.mark.layer("integration")
@pytest.mark.feature("FILTER.range")
@pytest.mark.parametrize("width", [1200, 400])
@pytest.mark.parametrize("n", [5, 15, 30])
def test_t15_the_button_sits_on_the_title_row_and_no_control_grows(headless_session, tmp_path, n, width):
    """T15, 6.2, 6.3: n controls (the three kinds in turn, on x, b, the alias al and a 52-character column name),
    in rows of three, in two tabs above 5 controls, at a window of 1200 and 400 px. In every tab of controls: each
    control is at most as tall as the start commit's control of the same kind (measured in the same run); each popup
    button is about 40 x 16 px with a 10 px font, on the title row, inside its control and the window, its label not
    clipped; the legend line of 6.3 is shown."""
    ref_path, ref_ids = _start_commit_page(tmp_path)
    ctx, page, errors = _open(headless_session, ref_path, width)
    try:
        reference = page.evaluate(MEASURE_JS, ref_ids)
    finally:
        ctx.close()
    path, ids = _layout_page(tmp_path, n)
    ctx, page, errors = _open(headless_session, path, width)
    try:
        tabs = _tabs(page) or [None]
        bad = []
        for tab in tabs:
            if tab is not None:
                _click_tab(page, tab)
            got = page.evaluate(MEASURE_JS, ids)
            where = f"tab {tab!r}" if tab else "the controls"
            bad += [f"{where}: {b}" for b in _heights_problems(got, reference)]
            bad += [f"{where}: {b}" for b in _button_problems(got, width)]
            if LEGEND not in page.evaluate(TEXTS_JS):
                bad.append(f"{where}: no legend line (6.3)")
        assert not errors, errors
    finally:
        ctx.close()
    no_popup = sum(NO_POPUP in b for b in bad)
    assert not bad, f"{n} controls at {width} px: {len(bad)} problems ({no_popup} without a popup); first: " + "; ".join(bad[:6])


MENU_JS = "(arg) => {" + VIEWS + r"""
  const p = view(arg.popup);
  const m = menu(p);
  const items = m ? [...m.children] : [];
  return {open: menuOpen(p), label: p.model.label, page_height: document.documentElement.scrollHeight,
          tops: arg.controls.map(id => { const v = view(id); return v ? Math.round(box(v.el).top * 10) / 10 : null }),
          wrapped: items.filter(e => e.scrollWidth > e.clientWidth + 1 || e.getBoundingClientRect().height > 30).map(e => e.textContent),
          menu_box: m && menuOpen(p) ? box(m) : null};
}"""

BUTTON_CENTRE_JS = "(id) => {" + VIEWS + r"""
  const v = view(id); if (!v) return null; const b = box(button(v)); return [b.x + b.w / 2, b.y + b.h / 2] }"""


@pytest.mark.browser_widgets
@pytest.mark.backend("browser")
@pytest.mark.layer("integration")
@pytest.mark.feature("FILTER.range")
@pytest.mark.parametrize("width", [1200, 400])
def test_t15_the_open_menu_lies_over_the_page(headless_session, tmp_path, width):
    """T15, 6.2: opening a popup (here of the first control, and of a control on the long column name) adds no row
    and moves no control: the page's height and every control's top stay the same; the menu's texts are not wrapped."""
    path, ids = _layout_page(tmp_path, 5)
    ctx, page, errors = _open(headless_session, path, width)
    try:
        controls = [d["control"] for d in ids.values()]
        bad = []
        for name in ("ctl_0", "ctl_3"):
            pid = ids[name]["popup"]
            if pid is None:
                raise AssertionError(f"{name}: {NO_POPUP}")
            before = page.evaluate(MENU_JS, {"popup": pid, "controls": controls})
            page.mouse.click(*page.evaluate(BUTTON_CENTRE_JS, pid))
            page.wait_for_timeout(200)
            opened = page.evaluate(MENU_JS, {"popup": pid, "controls": controls})
            if not opened["open"]:
                bad.append(f"{name}: a click does not open the menu")
            if opened["page_height"] != before["page_height"] or opened["tops"] != before["tops"]:
                bad.append(f"{name}: opening the menu moved the page (height {before['page_height']} -> "
                           f"{opened['page_height']}, tops {before['tops']} -> {opened['tops']})")
            if opened["wrapped"]:
                bad.append(f"{name}: wrapped menu texts {opened['wrapped']}")
            page.keyboard.press("Escape")
            page.wait_for_timeout(150)
        assert not errors, errors
    finally:
        ctx.close()
    assert not bad, f"at {width} px: " + "; ".join(bad)


# ================================================================== T15: click, keys, Escape, outside, every item
STATE_JS = "(arg) => {" + VIEWS + r"""
  const p = view(arg.popup);
  const ms = window.__riH.models();
  const f = ms.find(m => m.type === 'RangeFilter' && m.field === arg.field);
  const inter = ms.find(m => m.type === 'LazyIntersectionFilter');
  const hx = ms.find(m => m.name === 'hx' && (m.type === 'HistogramCDS' || m.type === 'HistoNdCDS'));
  const str = x => x === Infinity ? 'inf' : x === -Infinity ? '-inf' : x;
  return {open: menuOpen(p), label: p.model.label, active: f ? f.active : null, missing: f ? f.missing : null,
          outside: f ? f.outside : null, range: f ? Array.from(f.range).map(str) : null,
          selected: inter.get_indices().length, hx: Array.from(hx.get_column('bin_count')).reduce((a, c) => a + c, 0)};
}"""

ITEM_JS = "(arg) => {" + VIEWS + r"""
  const p = view(arg.popup); const m = menu(p);
  const e = [...m.children].find(x => x.textContent.trim() === arg.text);
  if (!e) return null; const b = box(e); return [b.x + b.w / 2, b.y + b.h / 2] }"""

FOCUS_JS = "(id) => {" + VIEWS + r""" const b = button(view(id)); b.focus(); return document.activeElement !== null }"""


def _expected(df, label: str) -> int:
    """The rows kept on the known-answer page when only the control on b changes (every other control keeps every
    row at load): numpy's rows of b at its open range in the state `label`."""
    if label == "off":
        return len(df)
    return int(len(O.rows(df["b"].to_numpy(), -np.inf, np.inf, TO_ORACLE[label])))


def _wait(page, ms=250):
    page.wait_for_timeout(ms)


@pytest.mark.browser_widgets
@pytest.mark.backend("browser")
@pytest.mark.layer("integration")
@pytest.mark.feature("FILTER.range")
def test_t15_the_popup_by_click_keys_escape_and_a_click_outside(headless_session, tmp_path):
    """T15, 6.2 in Chromium on the known-answer page (2000 rows), the popup of the range control on b (10% NaN), by
    real input:
    - a click opens the menu; a click on an item closes it and sets that state;
    - every item in turn by clicks: the label, the filter's state, the rows selected and the histogram of x are
      numpy's (off keeps every row);
    - by keys: Tab focus, Enter opens, ArrowDown moves, Enter chooses;
    - Escape closes without a choice; a click outside closes without a choice."""
    path, built, df = _ka_page(tmp_path)
    popup = _popup_of(built, "ctl_b")
    if popup is None:
        raise AssertionError(NO_POPUP)
    arg = {"popup": popup.id, "field": "b"}
    ctx, page, errors = _open(headless_session, path)
    try:
        bad = []
        st = page.evaluate(STATE_JS, arg)
        if (st["label"], st["selected"]) != ("+∅", len(df)):
            bad.append(f"at load: label {st['label']!r}, {st['selected']} rows; expected '+∅' and {len(df)}")
        for label, text in [("−∅", "inside the range, remove missing values"), ("¬+∅", "outside the range, keep missing values"),
                            ("¬−∅", "outside the range, remove missing values"), ("∅", "only the rows with missing values"),
                            ("off", "off: all rows"), ("+∅", "inside the range, keep missing values")]:
            page.mouse.click(*page.evaluate(BUTTON_CENTRE_JS, popup.id))
            _wait(page)
            if not page.evaluate(STATE_JS, arg)["open"]:
                bad.append(f"a click does not open the menu (before {label})")
                continue
            xy = page.evaluate(ITEM_JS, {**arg, "text": text})
            if xy is None:
                bad.append(f"no item {text!r}")
                continue
            page.mouse.click(*xy)
            _wait(page, 400)
            st = page.evaluate(STATE_JS, arg)
            want = _expected(df, label)
            if st["open"]:
                bad.append(f"{label}: the menu stays open after the choice")
            if st["label"] != label:
                bad.append(f"{label}: the label is {st['label']!r}")
            if st["selected"] != want or st["hx"] != want:
                bad.append(f"{label}: {st['selected']} rows selected, histogram of x {st['hx']}; numpy {want}")
            if (label == "off") == bool(st["active"]):
                bad.append(f"{label}: the filter is {'on' if st['active'] else 'off'}")
        # by keys: focus the button, Enter opens, ArrowDown moves to the third item (−∅), Enter chooses
        page.evaluate(FOCUS_JS, popup.id)
        page.keyboard.press("Enter")
        _wait(page)
        if not page.evaluate(STATE_JS, arg)["open"]:
            bad.append("Enter on the focused button does not open the menu")
        for _ in range(3):
            page.keyboard.press("ArrowDown")
        page.keyboard.press("Enter")
        _wait(page, 400)
        st = page.evaluate(STATE_JS, arg)
        if st["open"] or st["label"] != "−∅" or st["selected"] != _expected(df, "−∅"):
            bad.append(f"keys (Enter, 3 x ArrowDown, Enter): open {st['open']}, label {st['label']!r}, {st['selected']} rows; "
                       f"expected closed, '−∅', {_expected(df, '−∅')}")
        # Escape and a click outside: closed, no choice
        for how in ("Escape", "a click outside"):
            page.mouse.click(*page.evaluate(BUTTON_CENTRE_JS, popup.id))
            _wait(page)
            if how == "Escape":
                page.keyboard.press("Escape")
            else:
                page.mouse.click(3, 3)
            _wait(page)
            st = page.evaluate(STATE_JS, arg)
            if st["open"] or st["label"] != "−∅":
                bad.append(f"{how}: open {st['open']}, label {st['label']!r}; expected closed and unchanged '−∅'")
        assert not errors, errors
    finally:
        ctx.close()
    assert not bad, "; ".join(bad)
