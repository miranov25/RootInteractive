"""PHASE_5_4 stage 1a, part 4: the popup button in Chromium, with real clicks and keys (T15) (Claude10.RI, 2026-12-13).

In plain words: stage 1 gives every range control (a range slider, a single slider, a pair of spinners) a small popup
button with the states off; inside or outside the range; the rows with a missing value (NaN, +inf, -inf) kept,
removed or alone (proposal v0.4, 6.1, 6.2). Parts 1 to 3 tested what the states do, in Python and in Node. This part
opens the pages in Chromium and uses them as a person does: real mouse clicks and real key presses.

What is tested (proposal 14, T15; version 2 after the review of stage 1a, C08, C09, C13, C14):
- the popup opens by a click and by the keyboard (a real Tab from the top of the page reaches it), and closes on a
  choice, on Escape (the focus back on the button) and on a click outside;
- each item, on a range slider (six items), on a column without missing values (three items) and on a spinner pair
  (after a low end typed by the keyboard), with a real cut: the label, the filter's state, the selected rows (their
  identities) and every bin of the histogram of x are numpy's;
- the button sits on the control's title row, about 40 x 16 px with a 10 px font, its label - also the longest - not
  clipped;
- in every tab of controls exactly that tab's controls are visible, each with its own visible button; no control is
  taller than at the start commit; no two controls overlap; the page does not overflow sideways;
- the open menu lies over the page: it adds no row and moves no control; its texts are not wrapped;
- the legend line of 6.3 is shown once in every tab of controls;
- all of this with 5, 15 and 30 controls, three in a row at 1200 px and one in a row at 400 px, with long names;
- the scatter of b draws no point for a row with a missing b (its screen position is not a number).

"At the start commit", measured in the same browser and run: the same layout page built by the start commit's code
(the start tree of RI_PHASE5_4_START_TREE, or this code while it has no popup); without either, a reconstruction of
the start commit's controls (SOURCE: bokehTools.py at the start commit, makeBokehSliderWidget and the spinner pair),
whose heights equal the builder's (the test of the reconstruction, MEASURED on today's code).

THE POPUP CONTRACT, added here to that of part 2 (for the review of stage 1a):
- the popup's `name` is "popup:" and the control's name (the option `name`, else the column);
- keyboard: the button is in the Tab order; Enter or Space opens and closes the menu; ArrowDown and ArrowUp move the
  highlight one item per press (the highlighted item has aria-selected="true" or the class bk-active; which item is
  highlighted when the menu opens is free); Enter chooses the item; Escape closes without a choice; after a choice
  and after Escape the focus is on the button;
- a click outside the button and its menu closes the menu without a choice.

Today (before stage 1b) there is no popup: the tests that need it fail with "no popup button"; the heights of today's
controls are within those of the start commit, and that part passes.
"""
from __future__ import annotations

import copy

import numpy as np
import pytest

from RootInteractive.InteractiveDrawing.bokeh.headless.oracles import range_states as O
from pathlib import Path

from .dashboards import phase5_4_known_answer as K
from .dashboards import phase5_4_layout as L5
from .dashboards import phase5_4_start_tree as ST

ROWS = 2000
SIX = ["off", "+∅", "−∅", "¬+∅", "¬−∅", "∅"]
TO_ORACLE = {"+∅": "+0", "−∅": "-0", "¬+∅": "~+0", "¬−∅": "~-0", "∅": "0"}
LEGEND = "∅ = missing (NaN, ±inf; no value in text) · +∅ kept · −∅ removed · ∅ only · ¬ outside / all except"
NO_POPUP = "no popup button for the control (a Bokeh Dropdown named 'popup:<control>'); stage 1b adds it (6.2)"
LONG = L5.LONG
KINDS = L5.KINDS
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


def _popups_named(page, control: str) -> int:
    from bokeh.models import Dropdown
    return sum(d.name == f"popup:{control}" for d in page.pAll.select({"type": Dropdown}))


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


def _per_row(width: int) -> int:
    return 3 if width >= 1000 else 1


def _layout_rows(n: int, per_row: int = 3):
    return L5.rows(n, per_row)


def _layout_page(tmp_path, n: int, per_row: int = 3):
    """The page of the layout checks (dashboards/phase5_4_layout.py), built by the code under test."""
    path = tmp_path / f"p54_t15_layout_{n}_{per_row}.html"
    return path, L5.build(str(path), n, per_row)


_POPUPS = {}


def _code_has_popups() -> bool:
    """Whether the code under test gives a range control a popup (stage 1b) or not (the start commit's behaviour)."""
    if "v" not in _POPUPS:
        from bokeh.models import Dropdown
        df = K.table(50)
        page = _from_array(df, [[["x"], ["x"]]], [["range", ["x"], {"name": "probe"}]], layout=[[0]],
                           widgetLayout=[["probe"]])
        _POPUPS["v"] = any(d.name == "popup:probe" for d in page.pAll.select({"type": Dropdown}))
    return _POPUPS["v"]


def _start_layout_page(tmp_path, n: int, per_row: int = 3):
    """The same layout page built by the start commit's code (review C08): by the start tree of
    RI_PHASE5_4_START_TREE in its own process, or - when the code under test has no popup yet, as at stage 1a - by
    this code. (None, None, why) when neither is at hand (then the reconstruction below is the reference)."""
    path = tmp_path / f"p54_t15_start_layout_{n}_{per_row}.html"
    tree = ST.start_tree()
    if tree is not None:
        return (path, ST.build_with(tree, Path(L5.__file__), "build", {"path": str(path), "n": n, "per_row": per_row}),
                f"the start tree {tree}")
    if not _code_has_popups():
        return path, L5.build(str(path), n, per_row), "this code (it has no popup: the start commit's controls)"
    return None, None, f"no start tree ({ST.ENV} not set)"


def _measure_tabs(page, ids, n, per_row=3) -> dict:
    """Each control measured in its own tab: {name: measure}, and the page's size in each tab: {"__page:<tab>": ...}
    (review D08: the start commit's width per tab and window)."""
    out = {}
    layout = _layout_rows(n, per_row)
    for tab in (_tabs(page) or [None]):
        if tab is not None:
            _click_tab(page, tab)
        got = page.evaluate(MEASURE_JS, ids)
        names = [c for r in (layout[tab] if isinstance(layout, dict) else layout) for c in r]
        out.update({k: got[k] for k in names if got.get(k) and not got[k].get("hidden")})
        out[f"__page:{tab}"] = got["__page"]
    return out


def _expected_tabs(n, per_row=3) -> list:
    layout = _layout_rows(n, per_row)
    return list(layout) if isinstance(layout, dict) else []


def _tab_problems(found: list, expected: list) -> list:
    """Review D06: the page has exactly the expected tabs of controls (a missing tab would hide its controls from every
    other check)."""
    return [] if list(found) == list(expected) else [f"tabs of controls {found}, expected {expected}"]


def _inputs(layout_model, kind):
    """The slider or the two spinners inside a control's layout."""
    from bokeh.models import RangeSlider, Slider, Spinner
    cls = {"range": RangeSlider, "slider": Slider, "spinnerRange": Spinner}[kind]
    return list(layout_model.select({"type": cls}))


def _start_commit_page(tmp_path, per_row: int = 3):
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
    rows = [row(items[k:k + per_row], sizing_mode="stretch_width") for k in range(0, len(items), per_row)]
    path = _save(column(rows, sizing_mode="stretch_width"), tmp_path / f"p54_t15_start_commit_{per_row}.html",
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
  // shown to a person: a box, and no ancestor (across shadow roots) hidden by display, visibility or opacity; an
  // inactive tab keeps its box with visibility: hidden (review C08)
  const shown = el => { const r = el.getBoundingClientRect(); return r.width > 0 && r.height > 0
                        && el.checkVisibility({checkVisibilityCSS: true, checkOpacity: true}) };
  const deepActive = () => { let a = document.activeElement; while (a && a.shadowRoot && a.shadowRoot.activeElement) a = a.shadowRoot.activeElement; return a };
  const highlighted = v => { const m = menu(v); if (!m) return -1;
    return [...m.children].findIndex(e => e.getAttribute('aria-selected') === 'true' || e.classList.contains('bk-active')) };
  const inputBox = v => { const s = shadow(v); const t = s.querySelector('.noUi-target') || s.querySelector('input'); return t ? box(t) : box(v.el) };
  const inputEl = v => { const s = shadow(v); return s.querySelector('.noUi-target') || s.querySelector('input') || v.el };
  // the visible texts inside an element, across shadow roots, each line of each text node with its box; the subtree
  // of `skip` (the popup's host element) is left out (review D06: title and value must not overlap the button)
  // the box that clips an element: the intersection of its ancestors' boxes (across shadow roots) whose overflow is
  // not visible
  const clipOf = e => { const c = {left: -Infinity, top: -Infinity, right: Infinity, bottom: Infinity};
    for (let n = e; n; n = n.parentNode && n.parentNode.nodeType === 11 ? n.parentNode.host : n.parentNode) {
      if (n.nodeType !== 1) continue;
      const cs = getComputedStyle(n);
      if (cs.overflowX !== 'visible' || cs.overflowY !== 'visible') { const q = n.getBoundingClientRect();
        c.left = Math.max(c.left, q.left); c.top = Math.max(c.top, q.top); c.right = Math.min(c.right, q.right); c.bottom = Math.min(c.bottom, q.bottom) } }
    return c };
  const textRects = (el, skip) => { const out = []; let nodes = 0;
    const walk = root => { for (const e of root.querySelectorAll('*')) {
        if (skip && (e === skip || skip.contains(e))) continue;
        if (e.shadowRoot) walk(e.shadowRoot);
        for (const n of e.childNodes) if (n.nodeType === 3 && n.textContent.trim()
                                           && e.checkVisibility({checkVisibilityCSS: true, checkOpacity: true})) {
          const rg = document.createRange(); rg.selectNodeContents(n);
          const c = clipOf(e), id = nodes++;       // one id per text node: its lines never "overlap" each other
          for (const q of rg.getClientRects()) {
            // only the part a person sees: a text shortened by its own element (overflow hidden, an ellipsis) is cut
            // to that element's box (stage 1b: the long title ends before the button)
            const r = {left: Math.max(q.left, c.left), right: Math.min(q.right, c.right), top: Math.max(q.top, c.top), bottom: Math.min(q.bottom, c.bottom)};
            if (r.right - r.left > 0 && r.bottom - r.top > 0)
              out.push({t: n.textContent.trim().slice(0, 40), ...r, node: id}) } } } };
    if (el.shadowRoot) walk(el.shadowRoot);
    walk(el);
    return out };
  // a label is clipped when any element of the button is wider inside than its box (no ellipsis allowed: review D07)
  const clippedIn = b => { const es = [b, ...b.querySelectorAll('*')];
    return es.some(e => e.scrollWidth > e.clientWidth + 1 && getComputedStyle(e).display !== 'none') };
"""

MEASURE_JS = "(ids) => {" + VIEWS + r"""
  const out = {};
  for (const [name, d] of Object.entries(ids)) {
    const c = view(d.control);
    if (!c) { out[name] = null; continue }
    const cb = box(c.el);
    if (!shown(c.el)) { out[name] = {hidden: true}; continue }
    const tracks = d.inputs.map(id => view(id)).filter(v => v).map(inputBox);
    const o = {kind: d.kind, control: cb, track_top: tracks.length ? Math.min(...tracks.map(t => t.top)) : null,
               inputs: d.inputs.map(id => { const v = view(id); if (!v) return null; const e = inputEl(v);
                                            return {box: box(e), shown: shown(e)} })};
    const p = d.popup ? view(d.popup) : null;
    o.texts = textRects(c.el, p ? p.el : null);
    if (p) {
      const b = button(p), bb = box(b);
      o.popup = {box: bb, font: getComputedStyle(b).fontSize, clipped: clippedIn(b), label: p.model.label,
                 shown: shown(b)};
    }
    out[name] = o;
  }
  out.__page = {height: document.documentElement.scrollHeight, width: window.innerWidth,
                scroll_width: document.documentElement.scrollWidth};
  return out;
}"""

TEXTS_JS = r"""() => {
  // the texts a person sees, in document order, joined without white space (a text may be split over elements)
  const texts = [];
  const walk = root => { for (const e of root.querySelectorAll('*')) {
      if (e.shadowRoot) walk(e.shadowRoot);
      if (e.childNodes) for (const n of e.childNodes) if (n.nodeType === 3 && n.textContent.trim()) {
        const r = e.getBoundingClientRect();
        if (r.width > 0 && r.height > 0 && e.checkVisibility({checkVisibilityCSS: true, checkOpacity: true})) texts.push(n.textContent) } } };
  walk(document);
  return texts.join('').replace(/\s+/g, '');
}"""


def _legend_count(page) -> int:
    """How often the legend line of 6.3 is shown (review C08: in the visible tab only, white space ignored)."""
    return page.evaluate(TEXTS_JS).count("".join(LEGEND.split()))


def _legend_problems(counts: dict) -> list:
    """Review C08, D06: the legend line of 6.3 is shown exactly once in every tab of controls."""
    return [f"{where}: the legend line of 6.3 is shown {k} times, once expected" for where, k in counts.items() if k != 1]


def _heights_problems(measured: dict, reference: dict, ids: dict) -> list:
    """Each control's height against the start commit, measured in the same run: against the same control of the
    start commit's own page when there is one (keys ctl_i), else against the reconstruction's control of the same kind
    and the same title, a short column name or the 52-character one (review C08: not the taller of the two)."""
    by_name = any(k.startswith("ctl_") for k in reference)
    ref = {}
    for key, m in reference.items():
        if not key.startswith("__") and m and not m.get("hidden"):
            ref[key] = m["control"]["h"]
    bad = []
    for name, m in measured.items():
        if name.startswith("__") or not m or m.get("hidden"):
            continue
        key = name if by_name else f"{m['kind']}:{LONG if ids[name]['column'] == LONG else 'b'}"
        if key not in ref:
            bad.append(f"{name}: no control of the start commit to compare with")
            continue
        if m["control"]["h"] > ref[key] + TOLERANCE_PX:
            bad.append(f"{name} ({key.replace(LONG, 'long title')}) is {m['control']['h']:.1f} px tall, the start "
                       f"commit's {ref[key]:.1f} px")
    return bad


def _inventory_problems(measured: dict, expected: list) -> list:
    """Review C08: exactly the controls of the shown tab are visible, each with its own visible popup button."""
    shown = sorted(n for n, m in measured.items() if not n.startswith("__") and m and not m.get("hidden"))
    bad = []
    if shown != sorted(expected):
        bad.append(f"visible controls {shown}, expected {sorted(expected)}")
    for n in expected:
        m = measured.get(n)
        if m and not m.get("hidden") and m.get("popup") and not m["popup"]["shown"]:
            bad.append(f"{n}: its popup button is not visible")
    return bad


EDITORS = {"range": 1, "slider": 1, "spinnerRange": 2}


def _editor_problems(measured: dict, ids: dict) -> list:
    """Review D06: every visible control has exactly its editors (one range slider, one slider, two spinner fields),
    each drawn, shown, of a usable size (more than 1 px each way) and inside its control (not clipped sideways)."""
    bad = []
    for name, m in measured.items():
        if name.startswith("__") or not m or m.get("hidden"):
            continue
        want = EDITORS[ids[name]["kind"]]
        if len(ids[name]["inputs"]) != want or len(m.get("inputs") or []) != want:
            bad.append(f"{name}: {len(m.get('inputs') or [])} editors, {want} expected")
            continue
        c = m["control"]
        for k, e in enumerate(m["inputs"]):
            if e is None:
                bad.append(f"{name}: editor {k} is not drawn")
            elif not e["shown"] or e["box"]["w"] <= 1 or e["box"]["h"] <= 1:
                bad.append(f"{name}: editor {k} is not usable ({e['box']['w']:.1f} x {e['box']['h']:.1f} px, shown "
                           f"{e['shown']})")
            elif e["box"]["left"] < c["left"] - TOLERANCE_PX or e["box"]["right"] > c["right"] + TOLERANCE_PX:
                bad.append(f"{name}: editor {k} ({e['box']['left']:.1f} to {e['box']['right']:.1f} px) is clipped by "
                           f"its control ({c['left']:.1f} to {c['right']:.1f})")
    return bad


def _boxes_overlap(a, b) -> bool:
    return (min(a["right"], b["right"]) - max(a["left"], b["left"]) > TOLERANCE_PX
            and min(a["bottom"], b["bottom"]) - max(a["top"], b["top"]) > TOLERANCE_PX)


def _text_overlaps(m) -> set:
    texts = m.get("texts") or []
    return {(a["t"], b["t"]) for i, a in enumerate(texts) for b in texts[i + 1:]
            if a["node"] != b["node"] and _boxes_overlap(a, b)}


def _text_problems(measured: dict, start: dict = None) -> list:
    """Review D06: inside a control, no text (the title, the range, the numbers) lies under the popup button, and no
    two texts overlap - unless the same two texts of the same control already overlap on the start commit's page in
    the same tab and window (MEASURED: the titles min(...) and max(...) of a spinner pair on the 52-character column
    overlap there at 400 px; an inherited overlap is not a defect of this stage, review D08)."""
    bad = []
    for name, m in measured.items():
        if name.startswith("__") or not m or m.get("hidden"):
            continue
        texts = m.get("texts") or []
        p = m.get("popup")
        if p:
            under = [t["t"] for t in texts if _boxes_overlap(t, p["box"])]
            if under:
                bad.append(f"{name}: the popup button covers the text {under}")
        old = _text_overlaps((start or {}).get(name) or {})
        for a, b in sorted(_text_overlaps(m) - old):
            bad.append(f"{name}: the texts {a!r} and {b!r} overlap")
    return bad


def _overlap_problems(measured: dict, start_width=None) -> list:
    """Review C08: no two visible controls overlap. Review D08: the page is no wider than the window, or than the
    start commit's page in the same tab and window when that one was already wider (an inherited overflow is not
    a defect of this stage; 1 px: scrollWidth is a whole number of pixels)."""
    ms = [(n, m["control"]) for n, m in measured.items() if not n.startswith("__") and m and not m.get("hidden")]
    bad = []
    for i, (a, ba) in enumerate(ms):
        for b, bb in ms[i + 1:]:
            w = min(ba["right"], bb["right"]) - max(ba["left"], bb["left"])
            h = min(ba["bottom"], bb["bottom"]) - max(ba["top"], bb["top"])
            if w > TOLERANCE_PX and h > TOLERANCE_PX:
                bad.append(f"{a} and {b} overlap ({w:.1f} x {h:.1f} px)")
    pg = measured["__page"]
    limit = max(pg["width"], start_width or 0) + 1
    if pg["scroll_width"] > limit:
        bad.append(f"the page is {pg['scroll_width']} px wide in a window of {pg['width']} px (the start commit's: "
                   f"{start_width} px)")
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


LONGEST_JS = "(arg) => {" + VIEWS + r"""
  // the widest label, set for a moment on each popup of the shown tab: is it clipped (an ellipsis is clipping: a
  // shown "¬…" cannot tell ¬+∅ from ¬−∅, review D07), and does the button stay inside its control? (review C08, D06)
  const out = [];
  for (const [id, control] of arg.popups) {
    const p = view(id); if (!p) continue;
    const old = p.model.label; p.model.label = arg.label;
    out.push(new Promise(r => requestAnimationFrame(() => requestAnimationFrame(() => { const b = button(p);
      const res = {name: p.model.name, clipped: clippedIn(b), box: box(b), control: control ? box(view(control).el) : null};
      p.model.label = old; r(res) }))));
  }
  return Promise.all(out);
}"""


def _longest_label_problems(page, ids, names) -> list:
    popups = [[ids[n]["popup"], ids[n]["control"]] for n in names if ids[n]["popup"]]
    got = page.evaluate(LONGEST_JS, {"popups": popups, "label": "¬−∅"}) if popups else []
    bad = []
    for g in got:
        if g["clipped"]:
            bad.append(f"{g['name']}: the longest label '¬−∅' is clipped")
        c, b = g["control"], g["box"]
        if c and (b["left"] < c["left"] - TOLERANCE_PX or b["right"] > c["right"] + TOLERANCE_PX):
            bad.append(f"{g['name']}: with the longest label the button ({b['left']:.1f} to {b['right']:.1f} px) leaves "
                       f"its control ({c['left']:.1f} to {c['right']:.1f})")
    return bad


def _tabs(page):
    """The titles of the tabs of controls on the page (empty: no tabs)."""
    return page.evaluate(r"""() => {
      const out = []; const walk = root => { for (const e of root.querySelectorAll('*')) { if (e.shadowRoot) walk(e.shadowRoot);
        if (e.classList && e.classList.contains('bk-tab')) out.push(e.textContent.trim()) } }; walk(document); return out }""")


def _click_tab(page, title):
    page.get_by_text(title, exact=True).first.click()
    page.wait_for_timeout(300)


# ================================================================== the helpers' negative controls (review D06, D08)
def _box(left, top, w, h):
    return {"x": left, "y": top, "w": w, "h": h, "left": left, "top": top, "right": left + w, "bottom": top + h}


def _good_measure():
    """A measured spinner pair as a correct stage 1b draws it: two fields, the title and the button side by side."""
    c = _box(0, 0, 300, 60)
    return {"ctl_2": {"kind": "spinnerRange", "control": c, "track_top": 25.0,
                      "inputs": [{"box": _box(5, 25, 140, 30), "shown": True}, {"box": _box(155, 25, 140, 30), "shown": True}],
                      "texts": [{"t": "al", "node": 0, **_box(5, 3, 20, 14)}, {"t": "10 .. 20", "node": 1, **_box(40, 3, 60, 14)}],
                      "popup": {"box": _box(250, 2, 40, 16), "font": "10px", "clipped": False, "label": "+∅", "shown": True}},
            "__page": {"height": 300, "width": 400, "scroll_width": 400}}


IDS2 = {"ctl_2": {"kind": "spinnerRange", "inputs": ["i1", "i2"]}}


@pytest.mark.headless_unit
@pytest.mark.feature("FILTER.range")
def test_t15_the_layout_helpers_pass_a_correct_control():
    m = _good_measure()
    assert _editor_problems(m, IDS2) == [] and _text_problems(m) == [] and _overlap_problems(m) == []
    assert _tab_problems(["Controls 1", "Controls 2"], ["Controls 1", "Controls 2"]) == []
    assert _legend_problems({"tab 'Controls 1'": 1, "tab 'Controls 2'": 1}) == []


@pytest.mark.headless_unit
@pytest.mark.feature("FILTER.range")
@pytest.mark.parametrize("spoil,helper", [
    ("a spinner field missing", "editor"), ("a spinner field not drawn", "editor"), ("a spinner field of 0 px", "editor"),
    ("a spinner field clipped by its control", "editor"), ("a spinner field hidden", "editor"),
    ("the button over the title", "text"), ("the title over the numbers", "text")])
def test_t15_the_layout_helpers_refuse_a_wrong_control(spoil, helper):
    """Review D06, negative controls: an outer control box of the right size with a missing, undrawn, empty, hidden
    or clipped editor, a button over the title, or a title over the numbers, is refused by the actual helper."""
    m = _good_measure()
    c = m["ctl_2"]
    if spoil == "a spinner field missing":
        c["inputs"] = c["inputs"][:1]
    elif spoil == "a spinner field not drawn":
        c["inputs"][1] = None
    elif spoil == "a spinner field of 0 px":
        c["inputs"][1]["box"] = _box(155, 25, 0, 30)
    elif spoil == "a spinner field clipped by its control":
        c["inputs"][1]["box"] = _box(155, 25, 200, 30)
    elif spoil == "a spinner field hidden":
        c["inputs"][1]["shown"] = False
    elif spoil == "the button over the title":
        c["popup"]["box"] = _box(10, 2, 40, 16)
    else:
        c["texts"][1] = {"t": "10 .. 20", "node": 1, **_box(15, 3, 60, 14)}
    got = _editor_problems(m, IDS2) if helper == "editor" else _text_problems(m)
    assert got, spoil


@pytest.mark.headless_unit
@pytest.mark.feature("FILTER.range")
def test_t15_an_overlap_of_texts_already_at_the_start_commit_is_not_this_stages():
    """Review D08 applied to texts: two texts that overlap on the start commit's page too are accepted; a new overlap,
    or an overlap of other texts, is refused."""
    m = _good_measure()
    m["ctl_2"]["texts"][1] = {"t": "10 .. 20", "node": 1, **_box(15, 3, 60, 14)}
    assert _text_problems(m) and _text_problems(m, {"ctl_2": copy.deepcopy(m["ctl_2"])}) == []
    other = copy.deepcopy(m["ctl_2"])
    other["texts"][1]["t"] = "something else"
    assert _text_problems(m, {"ctl_2": other})


@pytest.mark.headless_unit
@pytest.mark.feature("FILTER.range")
def test_t15_a_missing_tab_and_a_legend_in_one_tab_only_are_refused():
    """Review D06, negative controls: a page with one of its two tabs of controls missing, and a legend line shown in
    one tab only (or twice), are refused by the actual helpers."""
    assert _tab_problems(["Controls 1"], ["Controls 1", "Controls 2"])
    assert _tab_problems([], ["Controls 1", "Controls 2"])
    assert _legend_problems({"tab 'Controls 1'": 1, "tab 'Controls 2'": 0})
    assert _legend_problems({"the controls": 2})


@pytest.mark.headless_unit
@pytest.mark.feature("FILTER.range")
@pytest.mark.parametrize("scroll,start,ok", [(430, 430, True), (431, 430, True), (432, 430, False), (401, None, True),
                                             (402, None, False), (402, 401, True), (403, 401, False)])
def test_t15_the_page_width_is_compared_with_the_start_commits(scroll, start, ok):
    """Review D08: at a 400 px window the start commit's page may already be wider (430 px MEASURED on alma2, 401 px
    by Claude21): the same width is accepted, one more pixel than that plus 1 px is refused; without a start page the
    window is the limit."""
    m = _good_measure()
    m["__page"]["scroll_width"] = scroll
    assert (not _overlap_problems(m, start)) == ok, (scroll, start, _overlap_problems(m, start))


# ================================================================== T15: sizes, place, legend
@pytest.mark.browser_widgets
@pytest.mark.backend("browser")
@pytest.mark.layer("integration")
@pytest.mark.feature("FILTER.range")
@pytest.mark.parametrize("width", [1200, 400])
@pytest.mark.parametrize("n", [5, 15, 30])
def test_t15_the_button_sits_on_the_title_row_and_no_control_grows(headless_session, tmp_path, n, width):
    """T15, 6.2, 6.3: n controls (the three kinds in turn, on x, b, the alias al and a 52-character column name),
    in rows of three at a window of 1200 px and one per row at 400 px, in two tabs above 5 controls. The page has
    exactly the expected tabs (review D06). In every tab of controls: exactly that tab's controls are visible (an
    inactive tab keeps its box, hidden), each with one visible popup button of its own and exactly its editors (one
    slider, or two spinner fields), drawn, of a usable size and inside the control (D06); each control is at most as
    tall as the start commit's control of the same kind and title (measured in the same run); each popup button is
    about 40 x 16 px with a 10 px font, on the title row, inside its control and the window, covering no text of the
    control; no two texts of a control overlap (D06); its label - also the longest, '¬−∅' - is shown in full, no
    ellipsis (D07), and the button stays inside its control; no two controls overlap; the page is no wider than the
    window, or than the start commit's page in the same tab and window (D08); the legend line of 6.3 is shown exactly
    once (review C08)."""
    per_row = _per_row(width)
    ref_path, ref_ids, _ = _start_layout_page(tmp_path, n, per_row)
    if ref_path is None:                       # no start commit's builder at hand: the proven reconstruction
        ref_path, ref_ids = _start_commit_page(tmp_path, per_row)
    ctx, page, errors = _open(headless_session, ref_path, width)
    try:
        reference = (_measure_tabs(page, ref_ids, n, per_row) if any(k.startswith("ctl_") for k in ref_ids)
                     else page.evaluate(MEASURE_JS, ref_ids))
    finally:
        ctx.close()
    path, ids = _layout_page(tmp_path, n, per_row)
    ctx, page, errors = _open(headless_session, path, width)
    try:
        found = _tabs(page)
        bad = [f"ctl_{i}: {d['popups_named']} popups named popup:ctl_{i}, one expected"
               for i, d in enumerate(ids.values()) if d["popups_named"] > 1]
        bad += _tab_problems(found, _expected_tabs(n, per_row))
        layout = _layout_rows(n, per_row)
        legends = {}
        for tab in (_expected_tabs(n, per_row) or [None]):
            if tab is not None:
                _click_tab(page, tab)
            expected = [c for r in (layout[tab] if isinstance(layout, dict) else layout) for c in r]
            got = page.evaluate(MEASURE_JS, ids)
            where = f"tab {tab!r}" if tab else "the controls"
            bad += [f"{where}: {b}" for b in _inventory_problems(got, expected)]
            bad += [f"{where}: {b}" for b in _heights_problems(got, reference, ids)]
            bad += [f"{where}: {b}" for b in _button_problems(got, width)]
            bad += [f"{where}: {b}" for b in _editor_problems(got, ids)]
            bad += [f"{where}: {b}" for b in _text_problems(got, reference)]
            start_page = reference.get(f"__page:{tab}") or reference.get("__page") or {}
            bad += [f"{where}: {b}" for b in _overlap_problems(got, start_page.get("scroll_width"))]
            bad += [f"{where}: {b}" for b in _longest_label_problems(page, ids, expected)]
            legends[where] = _legend_count(page)
        bad += _legend_problems(legends)
        assert not errors, errors
    finally:
        ctx.close()
    no_popup = sum(NO_POPUP in b for b in bad)
    assert not bad, f"{n} controls at {width} px: {len(bad)} problems ({no_popup} without a popup); first: " + "; ".join(bad[:6])


@pytest.mark.browser_widgets
@pytest.mark.backend("browser")
@pytest.mark.layer("integration")
@pytest.mark.feature("FILTER.range")
@pytest.mark.parametrize("width", [1200, 400])
def test_t15_the_reconstruction_of_the_start_commit_is_its_builder(headless_session, tmp_path, width):
    """Review C08: the reconstruction of the start commit's controls (used when no start tree is at hand) has the
    heights of the start commit's own builder, control by control, for each kind and title (0.5 px). Runs where the
    start commit's builder is at hand: today's code, or a start tree."""
    path, ids, source = _start_layout_page(tmp_path, 15, _per_row(width))
    if path is None:
        pytest.skip(f"the start commit's builder is not at hand: {source}")
    ctx, page, errors = _open(headless_session, path, width)
    try:
        built = _measure_tabs(page, ids, 15, _per_row(width))
    finally:
        ctx.close()
    rec_path, rec_ids = _start_commit_page(tmp_path, _per_row(width))
    ctx, page, errors = _open(headless_session, rec_path, width)
    try:
        rec = page.evaluate(MEASURE_JS, rec_ids)
    finally:
        ctx.close()
    bad = []
    built = {k: v for k, v in built.items() if not k.startswith("__")}
    for name, m in built.items():
        key = f"{ids[name]['kind']}:{LONG if ids[name]['column'] == LONG else 'b'}"
        if abs(m["control"]["h"] - rec[key]["control"]["h"]) > TOLERANCE_PX:
            bad.append(f"{name} ({key.replace(LONG, 'long title')}): built {m['control']['h']:.1f} px, reconstruction "
                       f"{rec[key]['control']['h']:.1f} px")
    assert len(built) == 15 and not bad, f"{source}, {width} px: " + "; ".join(bad)


MENU_JS = "(arg) => {" + VIEWS + r"""
  const p = view(arg.popup);
  const m = menu(p);
  const items = m ? [...m.children] : [];
  return {open: menuOpen(p), label: p.model.label, page_height: document.documentElement.scrollHeight,
          tops: arg.controls.map(id => { const v = view(id); return v ? Math.round(box(v.el).top * 10) / 10 : null }),
          wrapped: items.filter(e => e.scrollWidth > e.clientWidth + 1 || e.getBoundingClientRect().height > 30).map(e => e.textContent),
          items: items.map(e => ({text: e.textContent.trim(), shown: shown(e), box: box(e),
                                  // what a person sees at the item's centre: the item itself, not a control over it
                                  on_top: (() => { const b = box(e); const h = shadow(p).elementFromPoint(b.x + b.w / 2, b.y + b.h / 2); return h === e || (h != null && e.contains(h)) })()})),
          window: window.innerWidth, menu_box: m && menuOpen(p) ? box(m) : null};
}"""

BUTTON_CENTRE_JS = "(id) => {" + VIEWS + r"""
  const v = view(id); if (!v) return null; const b = box(button(v)); return [b.x + b.w / 2, b.y + b.h / 2] }"""


@pytest.mark.browser_widgets
@pytest.mark.backend("browser")
@pytest.mark.layer("integration")
@pytest.mark.feature("FILTER.range")
@pytest.mark.parametrize("width", [1200, 400])
def test_t15_the_open_menu_lies_over_the_page(headless_session, tmp_path, width):
    """T15, 6.2: opening a popup (here of the first control, on x: three items, and of a control on the long column
    name, a copy of b: six items) adds no row and moves no control: the page's height and every control's top stay
    the same; the menu's texts are not wrapped; every item is shown, inside the window and on top at its centre
    (review D06: the menu lies over the page, nothing covers it)."""
    path, ids = _layout_page(tmp_path, 5, _per_row(width))
    ctx, page, errors = _open(headless_session, path, width)
    try:
        controls = [d["control"] for d in ids.values()]
        bad = []
        for name, n_items in (("ctl_0", 3), ("ctl_3", 6)):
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
            items = opened["items"]
            if len(items) != n_items:
                bad.append(f"{name}: {len(items)} menu items, {n_items} expected")
            for it in items:
                b = it["box"]
                if not it["shown"] or b["left"] < -TOLERANCE_PX or b["right"] > opened["window"] + TOLERANCE_PX:
                    bad.append(f"{name}: the item {it['text']!r} is not shown inside the window")
                elif not it["on_top"]:
                    bad.append(f"{name}: the item {it['text']!r} is covered at its centre")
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
  const fs = ms.filter(m => m.type === 'RangeFilter' && m.field === arg.field);
  const f = fs.length === 1 ? fs[0] : null;
  const inter = ms.find(m => m.type === 'LazyIntersectionFilter');
  const hx = ms.find(m => m.name === 'hx' && (m.type === 'HistogramCDS' || m.type === 'HistoNdCDS'));
  const str = x => x === Infinity ? 'inf' : x === -Infinity ? '-inf' : x;
  const b = button(p);
  return {open: menuOpen(p), label: p.model.label, active: f ? f.active : null, missing: f ? f.missing : null,
          outside: f ? f.outside : null, range: f ? Array.from(f.range).map(str) : null,
          selected: Array.from(inter.get_indices()), hx: Array.from(hx.get_column('bin_count')),
          highlighted: highlighted(p), focus_on_button: deepActive() === b};
}"""

ITEM_JS = "(arg) => {" + VIEWS + r"""
  const p = view(arg.popup); const m = menu(p);
  const e = [...m.children].find(x => x.textContent.trim() === arg.text);
  if (!e) return null; const b = box(e); return [b.x + b.w / 2, b.y + b.h / 2] }"""

ITEMS_JS = "(arg) => {" + VIEWS + r""" const m = menu(view(arg.popup)); return m ? [...m.children].map(e => e.textContent.trim()) : [] }"""

# Tab from the top of the page until the focus reaches the button (review C09: the real Tab order, not .focus())
TAB_REACHED_JS = "(arg) => {" + VIEWS + r""" const b = button(view(arg.popup)); return deepActive() === b }"""

SET_RANGE_JS = r"""(arg) => { const ms = window.__riH.models();
  const w = ms.find(m => (m.type === 'RangeSlider' || m.type === 'Slider') && m.name === arg.field);
  w.value = arg.value; return true }"""

def _wait(page, ms=250):
    page.wait_for_timeout(ms)


THREE = {"off": "off: all rows", "on": "inside the range", "¬": "outside the range"}
SIX_TEXT = {"off": "off: all rows", "+∅": "inside the range, keep missing values",
            "−∅": "inside the range, remove missing values", "¬+∅": "outside the range, keep missing values",
            "¬−∅": "outside the range, remove missing values", "∅": "only the rows with missing values"}
TO_ORACLE.update({"on": "+0", "¬": "~+0"})


def _want(df, field, label, cut, others):
    """numpy's selected rows when the control on `field`, cut to `cut`, is in the state `label`, and the other
    controls keep `others` (a mask); with the histogram of x (20 bins on [0, 1]) of those rows."""
    v = df[field].to_numpy()
    rows = np.flatnonzero(others) if label == "off" else np.array(
        sorted(set(O.rows(v, cut[0], cut[1], TO_ORACLE[label])) & set(np.flatnonzero(others).tolist())), dtype=int)
    return rows.tolist(), np.histogram(df["x"].to_numpy()[rows], bins=20, range=(0, 1))[0].tolist()


def _drive_by_clicks(page, arg, texts, df, cut, others):
    """Each item by real clicks: the label, the filter's state, the selected rows (their identities) and every bin
    of the histogram of x are numpy's; the cut is kept."""
    bad = []
    for label, text in texts.items():
        page.mouse.click(*page.evaluate(BUTTON_CENTRE_JS, arg["popup"]))
        _wait(page)
        if not page.evaluate(STATE_JS, arg)["open"]:
            bad.append(f"a click does not open the menu (before {label})")
            continue
        xy = page.evaluate(ITEM_JS, {**arg, "text": text})
        if xy is None:
            bad.append(f"no item {text!r}")
            page.keyboard.press("Escape")
            continue
        page.mouse.click(*xy)
        _wait(page, 400)
        st = page.evaluate(STATE_JS, arg)
        rows, hx = _want(df, arg["field"], label, cut, others)
        if st["open"]:
            bad.append(f"{label}: the menu stays open after the choice")
        if st["label"] != label:
            bad.append(f"{label}: the label is {st['label']!r}")
        if st["selected"] != rows:
            bad.append(f"{label}: {len(st['selected'])} rows selected, numpy {len(rows)} (or other rows)")
        if st["hx"] != hx:
            bad.append(f"{label}: the histogram of x per bin differs from numpy's")
        if (label == "off") == bool(st["active"]):
            bad.append(f"{label}: the filter is {'on' if st['active'] else 'off'}")
        if [float(t) for t in st["range"]] != [float(c) for c in cut]:
            bad.append(f"{label}: the cut became {st['range']}, {list(cut)} expected")
    return bad


def _choose_by_keys(page, arg, target_text):
    """Choose an item by keys, whatever item the menu highlights when it opens (review C09: no convention assumed):
    ArrowDown or ArrowUp, one item per press, until the target is highlighted; then Enter. Returns the problems."""
    items = page.evaluate(ITEMS_JS, arg)
    if target_text not in items:
        return [f"no item {target_text!r} in {items}"]
    target = items.index(target_text)
    bad = []
    # review D14: both keys, once each, whatever is highlighted first: move to an inner item, then up and down again
    for _ in range(len(items)):
        if page.evaluate(STATE_JS, arg)["highlighted"] >= 1:
            break
        page.keyboard.press("ArrowDown")
        _wait(page, 60)
    h = page.evaluate(STATE_JS, arg)["highlighted"]
    page.keyboard.press("ArrowUp")
    _wait(page, 60)
    up = page.evaluate(STATE_JS, arg)["highlighted"]
    page.keyboard.press("ArrowDown")
    _wait(page, 60)
    down = page.evaluate(STATE_JS, arg)["highlighted"]
    if not (h >= 1 and up == h - 1 and down == h):
        bad.append(f"ArrowUp then ArrowDown from item {h} highlighted {up} then {down}; expected {h - 1} then {h}")
    for _ in range(2 * len(items) + 2):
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
        bad.append(f"the arrows never highlight {target_text!r}")
    page.keyboard.press("Enter")
    _wait(page, 400)
    return bad


def _tab_to(page, arg, presses=80):
    """Press Tab from the top of the page until the popup's button has the focus; the number of presses, or None."""
    page.mouse.click(2, 2)
    page.evaluate("() => { if (document.activeElement) document.activeElement.blur() }")
    for k in range(1, presses + 1):
        page.keyboard.press("Tab")
        if page.evaluate(TAB_REACHED_JS, arg):
            return k
    return None


CONTROLS_T15 = [("ctl_b", "b", (0.2, 0.6), SIX_TEXT), ("ctl_x", "x", (0.2, 0.6), THREE),
                ("ctl_d", "d", None, SIX_TEXT)]


@pytest.mark.browser_widgets
@pytest.mark.backend("browser")
@pytest.mark.layer("integration")
@pytest.mark.feature("FILTER.range")
@pytest.mark.parametrize("control,field,cut,texts", CONTROLS_T15, ids=["range_b_six", "range_x_three",
                                                                        "spinner_pair_d_six"])
def test_t15_the_popup_by_click_keys_escape_and_a_click_outside(headless_session, tmp_path, control, field, cut,
                                                                  texts):
    """T15, 6.2 in Chromium on the known-answer page (2000 rows), by real input (review C08, C09, C13):
    - the range slider on b (six items) and on x (three items: off, on, ¬) cut to [0.2, 0.6]; the spinner pair on d
      (six items) with its low end typed as 0.3 by the keyboard (Enter);
    - every item in turn by clicks: the label, the filter's state, the selected rows (their identities) and every
      bin of the histogram of x are numpy's; the cut is kept;
    - by keys: Tab from the top of the page reaches the button; Enter opens the menu, the arrows move the highlight one
      item per press (whatever item is highlighted first), Enter chooses; Space opens it too; Escape closes it
      without a choice and the focus returns to the button; a click outside closes it without a choice."""
    path, built, df = _ka_page(tmp_path)
    popup = _popup_of(built, control)
    if popup is None:
        raise AssertionError(NO_POPUP)
    arg = {"popup": popup.id, "field": field}
    others = np.ones(len(df), bool)
    ctx, page, errors = _open(headless_session, path)
    try:
        bad = []
        if cut is not None:
            page.evaluate(SET_RANGE_JS, {"field": field, "value": list(cut)})
            _wait(page, 400)
        else:                                  # the spinner pair: type the low end, as a person does
            lo, hi = float(np.nanmin(np.where(np.isfinite(df[field]), df[field], np.nan))), \
                float(np.nanmax(np.where(np.isfinite(df[field]), df[field], np.nan)))
            box = page.evaluate("(t) => {" + VIEWS + r""" const s = window.__riH.models().find(m => m.type === 'Spinner' && m.title === t);
              const i = shadow(view(s.id)).querySelector('input'); const b = box(i); return [b.x + b.w / 2, b.y + b.h / 2] }""",
                                f"min({field})")
            page.mouse.click(*box)
            page.keyboard.press("Control+A")
            page.keyboard.type("0.3")
            page.keyboard.press("Enter")
            _wait(page, 500)
            cut = (0.3, hi)
            got = page.evaluate(STATE_JS, arg)["range"]
            if [float(t) for t in got] != [0.3, hi]:
                bad.append(f"the typed low end 0.3 gave the range {got}, expected [0.3, {hi}]")
        st = page.evaluate(STATE_JS, arg)
        start = "on" if texts is THREE else "+∅"
        rows, _ = _want(df, field, start, cut, others)
        if (st["label"], st["selected"]) != (start, rows):
            bad.append(f"after the cut: label {st['label']!r}, {len(st['selected'])} rows; expected {start!r}, {len(rows)}")
        bad += _drive_by_clicks(page, arg, texts, df, cut, others)
        # by keys
        k = _tab_to(page, arg)
        if k is None:
            bad.append("Tab never reaches the popup button")
        else:
            page.keyboard.press("Enter")
            _wait(page)
            if not page.evaluate(STATE_JS, arg)["open"]:
                bad.append("Enter on the focused button does not open the menu")
            target = "−∅" if texts is SIX_TEXT else "¬"
            bad += _choose_by_keys(page, arg, texts[target])
            st = page.evaluate(STATE_JS, arg)
            rows, hx = _want(df, field, target, cut, others)
            if st["open"] or st["label"] != target or st["selected"] != rows:
                bad.append(f"keys: open {st['open']}, label {st['label']!r}, {len(st['selected'])} rows; expected "
                           f"closed, {target!r}, {len(rows)}")
            page.keyboard.press(" ")
            _wait(page)
            if not page.evaluate(STATE_JS, arg)["open"]:
                bad.append("Space on the focused button does not open the menu")
            page.keyboard.press("Escape")
            _wait(page)
            st = page.evaluate(STATE_JS, arg)
            if st["open"] or st["label"] != target or not st["focus_on_button"]:
                bad.append(f"Escape: open {st['open']}, label {st['label']!r}, focus on the button "
                           f"{st['focus_on_button']}; expected closed, unchanged, focus back")
            page.mouse.click(*page.evaluate(BUTTON_CENTRE_JS, popup.id))
            _wait(page)
            page.mouse.click(3, 3)
            _wait(page)
            st = page.evaluate(STATE_JS, arg)
            if st["open"] or st["label"] != target:
                bad.append(f"a click outside: open {st['open']}, label {st['label']!r}; expected closed, unchanged")
        assert not errors, errors
    finally:
        ctx.close()
    assert not bad, f"{control}: " + "; ".join(bad)


def _dropdown_page(tmp_path, tag, width, css=None):
    """A Bokeh page with one Dropdown (a plain button of Bokeh, in its shadow root) of the given width, labelled with
    the longest state, for the negative controls of the helpers (reviews D07, D14)."""
    from bokeh.layouts import column
    from bokeh.models import Div, Dropdown, InlineStyleSheet
    d = Dropdown(label="¬−∅", menu=SIX, width=width, name="popup:probe",
                 stylesheets=[InlineStyleSheet(css=css)] if css else [])
    path = _save(column([Div(text="probe"), d]), tmp_path / f"p54_t15_{tag}.html", "PHASE_5_4 T15 probe")
    return path, d


@pytest.mark.browser_widgets
@pytest.mark.backend("browser")
@pytest.mark.layer("integration")
@pytest.mark.feature("FILTER.range")
def test_t15_the_tab_check_catches_a_button_out_of_the_tab_order(headless_session, tmp_path):
    """Reviews C09, D14, negative control of the real helper (_tab_to, through Bokeh's shadow root): Tab from the top
    reaches a Bokeh button; the same button with tabindex=-1 is never reached, although .focus() still focuses it.
    Passes today (it checks the check)."""
    path, d = _dropdown_page(tmp_path, "tab_negative", 80)
    ctx, page, errors = _open(headless_session, path)
    try:
        arg = {"popup": d.id}
        reached = _tab_to(page, arg, presses=12)
        page.evaluate("(id) => {" + VIEWS + " button(view(id)).setAttribute('tabindex', '-1') }", d.id)
        skipped = _tab_to(page, arg, presses=12)
        page.evaluate("(id) => {" + VIEWS + " button(view(id)).focus() }", d.id)
        scripted = page.evaluate(TAB_REACHED_JS, arg)
    finally:
        ctx.close()
    assert reached is not None and skipped is None, (reached, skipped)
    assert scripted, "non-vacuity: .focus() does focus the button that Tab never reaches"


@pytest.mark.browser_widgets
@pytest.mark.backend("browser")
@pytest.mark.layer("integration")
@pytest.mark.feature("FILTER.range")
def test_t15_the_label_check_catches_an_ellipsis_and_a_narrow_button(headless_session, tmp_path):
    """Review D07, negative control of the real helper (LONGEST_JS): the state '¬−∅' on a button too narrow for it
    (overflow hidden) is clipped - also when CSS shortens it with an ellipsis, so that a person sees '¬…' - and on a
    wide button it is not.
    Passes today (it checks the check)."""
    hidden = ".bk-btn { overflow: hidden; white-space: nowrap; }"
    ellipsis = ".bk-btn { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }"
    got = {}
    for tag, width, css in (("narrow", 22, hidden), ("ellipsis", 22, ellipsis), ("wide", 90, hidden)):
        path, d = _dropdown_page(tmp_path, f"label_{tag}", width, css)
        ctx, page, errors = _open(headless_session, path)
        try:
            got[tag] = page.evaluate(LONGEST_JS, {"popups": [[d.id, None]], "label": "¬−∅"})[0]["clipped"]
        finally:
            ctx.close()
    assert got == {"narrow": True, "ellipsis": True, "wide": False}, got


SCATTER_JS = "() => {" + VIEWS + r"""
  const rv = [];
  for (const v of all) if (v.renderer_views) for (const x of v.renderer_views.values()) rv.push(x);
  const r = rv.filter(v => v.model.type === 'GlyphRenderer' && v.model.data_source && v.model.data_source.type === 'DownsamplerCDS'
                           && v.model.glyph && v.model.glyph.y && v.model.glyph.y.field === 'b');
  if (r.length !== 1) return {error: r.length + ' scatter renderers of b'};
  const g = r[0].glyph, s = r[0].model.data_source;
  const b = Array.from(s.get_column('b')), sy = Array.from(g.sy || []), sx = Array.from(g.sx || []);
  const ids = Array.from(s.get_column('i') || []);      // the table's row number: the sampled rows' identities
  const fin = v => Number.isFinite(v) ? v : null;
  return {sampled: b.length, b_missing: b.filter(v => (v - v) !== 0).length, sy: sy.map(fin), sx: sx.map(fin),
          index: ids, b: b.map(fin)} }"""


@pytest.mark.browser_widgets
@pytest.mark.backend("browser")
@pytest.mark.layer("integration")
@pytest.mark.feature("FILTER.range")
def test_t14_the_scatter_draws_no_point_for_a_missing_b(headless_session, tmp_path):
    """T14, 6.8 in Chromium (reviews C14, D12): on the known-answer page, the scatter of b against x (its tab shown)
    samples exactly the selected rows, by their identities (the table's row number i), with their own values of
    b; it maps the rows with NaN in b (+∅ keeps them) to no screen position and every other row to a finite one, and
    the screen position of a drawn row is its value on one straight scale (0.5 px)."""
    path, built, df = _ka_page(tmp_path)
    try:
        ctx, page, errors = _open(headless_session, path)
    except Exception as e:                                       # noqa: BLE001 - the page itself is the finding
        raise AssertionError(f"the known-answer page does not finish drawing (today: a column with +inf blanks the "
                             f"page, the defect of the phase): {type(e).__name__}") from None
    try:
        _click_tab(page, "Scatter")
        _wait(page, 600)
        got = page.evaluate(SCATTER_JS)
        assert not errors, errors
    finally:
        ctx.close()
    assert "error" not in got, got["error"]
    n_nan = int((~np.isfinite(df["b"].to_numpy())).sum())
    assert got["sampled"] == len(df) and got["b_missing"] == n_nan, (
        f"{got['sampled']} rows sampled, {got['b_missing']} with NaN in b; expected {len(df)} and {n_nan} "
        f"(+∅ keeps the rows with a missing b)")
    ids = np.asarray(got["index"], int)
    assert ids.tolist() == list(range(len(df))), "the sampled rows are not exactly the selected rows, once each"
    b = df["b"].to_numpy()[ids]
    np.testing.assert_array_equal(np.asarray([np.nan if v is None else v for v in got["b"]], float), b,
                                  err_msg="a sampled row carries another row's b")
    sy = np.asarray([np.nan if v is None else v for v in got["sy"]], float)
    sx = np.asarray([np.nan if v is None else v for v in got["sx"]], float)
    assert sy.shape == b.shape and sx.shape == b.shape, (sy.shape, sx.shape, b.shape)
    assert np.array_equal(np.isfinite(sy), np.isfinite(b)), "a row with a missing b has a screen position, or the reverse"
    assert np.isfinite(sx).all(), "x has no missing value: every row has a horizontal screen position"
    ok = np.isfinite(b)
    k = np.polyfit(b[ok], sy[ok], 1)
    assert np.abs(np.polyval(k, b[ok]) - sy[ok]).max() <= 0.5, "a drawn row is not at its own value of b"
