"""PHASE_5_6 group C v0.2: the corrections that the reviews of group C asked for.

In plain words.
- Group C draws what stands around the cells of the native grid (title, legend, axes) and puts the figures and the
  controls of a page on one screen (page_layout="window"). Its review summary of 2026-12-25
  (PHASE_5_6_GroupC_Review_Summary_v0_1_Claude10_RI_20261225.md, section 2) lists seven points. The tests, by the numbers
  of that section:
  - w1: Chromium: a page whose first tab shows an ordinary figure, or a text, is drawn (it stayed without figures);
  - w2: Chromium: the legend above the cells shows each of Bokeh's 28 markers as Bokeh draws it in a cell (20 of them
    were shown as a circle);
  - w3: a long heading of a legend: above the cells it takes several lines (the rule in Node, the page in Chromium);
    inside a cell the legend with its heading is never wider than the plot nor higher than its part of it, else one
    legend stands above the cells;
  - w4: a legend shortcut and its dictionary mean the same, also in a single plot (dfdraw's rule v0.8, section 3a);
  - w5: title_fontsize and symbol "line" act on a legend inside a cell, also after a change of the window;
  - w6: sizes that contradict each other are named in a message, compatible ones are not;
  - w7: Chromium: a text does not decide the height of the page, and an ordinary figure never becomes higher than its own
    height. These two passed already; two deliberate mistakes of Claude3.RI showed that no test watched them;
  - w8: Chromium: a legend inside a cell is measured with the font that Bokeh draws it with. (On alma2 "helvetica", the
    font of Bokeh's legends, is drawn as DejaVu Sans, and "Helvetica, Arial, sans-serif", the font of the measurement,
    is not: a legend was 9 px too wide there, and w3 failed.) This test chooses such fonts itself;
  - w9: names of groups with several lines in a legend inside a cell count with all their lines, for the height and for
    the width (found by GPT44.RI and GPT46.RI in the review of group C v0.2).
- Before the code, each test marked in KNOWN_WRONG fails with KnownDefect, raised only for the exact wrong state.
Author: Claude10.RI, 2026-12-25. w1 and w7 follow findings of Claude3.RI; w2 to w6 of GPT46.RI and GPT44.RI;
w8 follows the run on alma2.
"""
from __future__ import annotations

import logging
import random
import re

import pytest

from .dashboards import facet_grid_native as F
from .test_headless_facet_grid_native import ROWS_SMALL, _table
from .test_headless_facet_grid_native_description import (ALL, FIRST, PT, SINGLE, _legends_of, _open, _oracle,
                                                          _page as _grid_page)
from .test_headless_facet_grid_native_drawing import GRID, KnownDefect, _arrays, _node, _python
from .test_headless_facet_grid_native_layout import LAYOUT
from .test_headless_page_layout import DIV, OPEN_TAB_JS, SIZES, _Browser, _gaps, _of, _oracle_heights, _page, _wide

# the tests that fail with KnownDefect before the code (strict expected failures); the code commit empties it
KNOWN_WRONG = {}


def _known(f):
    """The strict expected failure of a test of KNOWN_WRONG: it may fail only with KnownDefect."""
    if f.__name__ in KNOWN_WRONG:
        return pytest.mark.xfail(strict=True, raises=KnownDefect,
                                 reason=f"NOT YET CORRECTED (PHASE_5_6 group C v0.2): {KNOWN_WRONG[f.__name__]}")(f)
    return f


# ========================================================================= w1, w7: ordinary figures and texts
O = [["x"], ["y"], {"name": "o"}]
O2 = [["a"], ["y"], {"name": "o2"}]
SHORT = ["div", {"text": "a line", "name": "text"}]
SIMPLE = {
    "a figure and a text": ([O, SHORT], {"Figure": [["o"]], "Text": [["text"]]}),
    "a figure of its own height": ([O, SHORT], {"Figure": [["o"], {"plot_height": 250}], "Text": [["text"]]}),
    "a figure alone": ([O], {"Figure": [["o"]]}),
    "no tabs": ([O], [["o"]]),
    "two in a row": ([O, O2, SHORT], {"Figure": [["o", "o2"]], "Text": [["text"]]}),
    "two rows": ([O, O2], {"Figure": [["o"], ["o2"]]}),
    "two rows and a text": ([O, O2, DIV], {"Figure": [["o"], ["o2"]], "Text": [["text"]]}),
    "a text first": ([O, DIV], {"Text": [["text"]], "Figure": [["o"]]}),
}
FIGURES_JS = r"""() => { const doc = window.Bokeh?.documents?.[0]; if (doc == null) return null;
  const ms = [...doc._all_models.values()], find = m => Bokeh.index.find_one(m);
  const page = find(ms.find(m => m.type === 'PageFit'));
  const rect = v => { const r = v.el.getBoundingClientRect(); return {top: r.top, bottom: r.bottom, w: r.width, h: r.height,
    seen: v.el.checkVisibility({checkVisibilityCSS: true})} };
  const controls = ms.filter(m => /Slider$/.test(m.type)).map(find).filter(v => v).map(rect);
  return {idle: doc.is_idle, fit: page?.last_fit ?? null, figures: ms.filter(m => m.type === 'Figure').map(find).filter(v => v).map(rect),
    controls, page: document.documentElement.scrollHeight, window: innerHeight,
    area: page?.child_views?.[0]?.el.getBoundingClientRect().height ?? null} }"""


def _simple(name, **page):
    """A page of ordinary figures, by fromArray."""
    import RootInteractive.InteractiveDrawing.bokeh.bokehDrawSA as sa
    figures, layout = SIMPLE[name]
    before, sa.show = sa.show, lambda *a, **k: None
    try:
        return sa.bokehDrawSA.fromArray(_wide(3000), None, figures, [["range", ["k0"]], ["range", ["k1"]]], layout=layout,
                                        widgetLayout=[[0, 1]], nPointRender=300, parameterArray=[], page_layout="window", **page)
    finally:
        sa.show = before


def _open_any(session, page, tmp_path, size):
    """Opens a page that may stay blank (the usual helper waits until the page is idle, which it then never is);
    returns the context, the page and its errors after the page is idle, or after 5 s."""
    from bokeh.io import save
    from bokeh.resources import INLINE
    from .test_headless_display import _open_browser_page
    p = tmp_path / "page.html"
    save(page.pAll, filename=str(p), resources=INLINE, title="page")
    ctx, tab, errors = _open_browser_page(session, p, ready="window.Bokeh && Bokeh.documents.length > 0")
    tab.set_viewport_size({"width": size[0], "height": size[1]})
    for _ in range(25):
        tab.wait_for_timeout(200)
        if tab.evaluate("Bokeh.documents[0].is_idle"):
            break
    tab.wait_for_timeout(700)
    return ctx, tab, errors


@pytest.mark.browser_display
@LAYOUT
@_known
def test_w1_a_page_whose_first_tab_has_no_grid_is_drawn(headless_session, tmp_path):
    """All simple pages, two windows: the page finishes, the figures have their height, the controls are on the screen
    below them. (The two pages with two rows of figures were drawn before too.)"""
    blank = []
    for name in SIMPLE:
        ctx, tab, errors = _open_any(headless_session, _simple(name), tmp_path, SIZES[0])
        try:
            s = tab.evaluate(FIGURES_JS)
            if not s["idle"] and any("top_panel" in e for e in errors):
                blank.append(name)
                continue
            for size in SIZES[::-1]:
                tab.set_viewport_size({"width": size[0], "height": size[1]})
                tab.wait_for_timeout(700)
                s = tab.evaluate(FIGURES_JS)
                assert s["idle"] and not errors, (name, size, errors)
                own = 250 if name == "a figure of its own height" else 400
                assert len(s["figures"]) == (2 if name.startswith("two") else 1), (name, s)
                if not name.startswith("two rows"):                              # those fill the window
                    assert all(f["h"] == pytest.approx(own, abs=1) for f in s["figures"]), (name, size, s["figures"])
                    assert own <= s["area"] <= own + 45, (name, size, s["area"])            # also with a long text first
                assert len(s["controls"]) == 2 and all(c["seen"] and 0 < c["top"] and c["bottom"] <= size[1]
                                                       for c in s["controls"]), (name, size, s["controls"])
                assert s["page"] <= size[1], (name, size, s["page"])
                assert s["fit"]["scrolls"] == (name == "a text first"), (name, s["fit"])
        finally:
            ctx.close()
    if blank == [n for n in SIMPLE if not n.startswith("two rows")]:
        raise KnownDefect(f"without figures: {blank}")
    assert blank == []


@pytest.mark.browser_display
@LAYOUT
def test_w7_neither_a_text_nor_the_window_makes_a_figure_higher(headless_session, tmp_path):
    """Two rows of ordinary figures: in a high window they stay at their own 400 px, also with a text of 150 lines in the
    second tab, and the area of the figures ends below them; in a low window they are lower. (Two rows, so that the page
    was drawn before the correction too.)"""
    for name in ("two rows", "two rows and a text"):
        ctx, tab, errors = _open_any(headless_session, _simple(name), tmp_path, (1280, 1400))
        try:
            s = tab.evaluate(FIGURES_JS)
            assert [f["h"] for f in s["figures"]] == [pytest.approx(400, abs=1)] * 2, (name, s["figures"])
            assert 800 <= s["area"] <= 845, (name, s["area"])                          # the figures and the tab's header
            if name == "two rows and a text":            # the text has a height only after its tab was opened
                for title in ("Text", "Figure"):
                    tab.evaluate(OPEN_TAB_JS, title)
                    tab.wait_for_timeout(700)
                    now = tab.evaluate(FIGURES_JS)
                    assert now["area"] == s["area"] and now["fit"]["scrolls"] == (title == "Text"), (title, now)
            tab.set_viewport_size({"width": 1280, "height": 600})
            tab.wait_for_timeout(700)
            low = tab.evaluate(FIGURES_JS)
            assert all(f["h"] < 300 for f in low["figures"]) and low["page"] <= 600 and not errors, (low, errors)
        finally:
            ctx.close()


# ========================================================================= w2: the markers of the legend
# every marker of Bokeh, drawn by Bokeh on a canvas and by the legend as SVG, both 8 times enlarged: the share of the
# drawn pixels in which they agree
MARKERS_JS = r"""async (names) => {
  const {marker_funcs} = Bokeh.loader ? Bokeh.loader['models/glyphs/defs'] : Bokeh.require('models/glyphs/defs');
  const ms = [...Bokeh.documents[0]._all_models.values()], model = ms.find(m => m.type === 'GridDescription');
  const view = Bokeh.index.find_one(model), Z = 8, S = 30;
  model.legends = [{...model.legends[0], entries: names.map(marker => ({label: marker, color: '#000000', marker, angle: 0, dash: 'none'}))}];
  await new Promise(r => setTimeout(r, 300));
  const pictures = [...view.shadow_el.querySelectorAll('.ri-entry svg')], out = {};
  const pixels = draw => { const c = document.createElement('canvas'); c.width = c.height = S * Z; const x = c.getContext('2d');
    x.scale(Z, Z); x.translate(S / 2, S / 2); draw(x); return x.getImageData(0, 0, S * Z, S * Z).data };
  for (let k = 0; k < names.length; k++) {
    const want = pixels(x => { x.beginPath(); x.lineWidth = 1; x.strokeStyle = x.fillStyle = '#000000';
      const line = {apply: c => c.stroke(), set_vectorize: () => {}}, fill = {apply: c => c.fill()}, hatch = {apply: () => {}};
      marker_funcs[names[k]](x, 0, model.marker_size / 2, {line, fill, hatch}) });
    const svg = pictures[k].cloneNode(true); svg.setAttribute('viewBox', `${-S / 2} ${-S / 2} ${S} ${S}`);
    svg.setAttribute('width', S * Z); svg.setAttribute('height', S * Z); svg.setAttribute('xmlns', 'http://www.w3.org/2000/svg');
    const image = new Image(); image.src = 'data:image/svg+xml;utf8,' + encodeURIComponent(new XMLSerializer().serializeToString(svg));
    await image.decode();
    const got = pixels(x => x.drawImage(image, -S / 2, -S / 2, S, S));
    let both = 0, any = 0;
    for (let i = 3; i < want.length; i += 4) { const a = want[i] > 127, b = got[i] > 127; both += a && b; any += a || b }
    out[names[k]] = [both / any, any];
  }
  return out }"""


@pytest.mark.browser_display
@LAYOUT
@_known
def test_w2_the_legend_shows_every_marker_as_bokeh_draws_it(headless_session, tmp_path):
    from bokeh.core.enums import MarkerType
    names = sorted(MarkerType)
    ctx, page, errors = _open(headless_session, _grid_page({"legend": {"mode": "shared", "max_rows": None}}), tmp_path)
    try:
        page.wait_for_timeout(500)
        got = page.evaluate(MARKERS_JS, names)
    finally:
        ctx.close()
    assert set(got) == set(names) and len(names) == 28 and all(n > 100 for _, n in got.values()) and not errors, (got, errors)
    print(sorted((round(share, 3), k) for k, (share, _) in got.items()))
    # before, the eight known ones were drawn too, only without their line of 1 px (0.7 to 0.8)
    if all(got[k][0] < 0.55 for k in ("x", "cross", "dash", "y")) and all(got[k][0] > 0.7 for k in ("circle", "square")):
        raise KnownDefect(f"not the marker of the cells: {sorted(k for k, (share, _) in got.items() if share < 0.55)}")
    assert min(share for share, _ in got.values()) > 0.9, got


# ========================================================================= w3: long headings
WORDS = "a long heading of the legend, "
RULE_JS = r"""([width, char, plot]) => {
  const m = window.__riH.models().filter(m => m.type === 'GridDescription')[0];
  const r = m.layout_for(width, (text, px, b) => text.length * char * px, plot, 60);
  return {factor: r.factor, height: r.height, warnings: [...r.warnings].sort(), beside: r.beside,
          elements: r.elements.map(e => [e.fontsize, e.ncol, e.rows, e.heading_lines ?? null, e.width])}; }"""


@_node()
@LAYOUT
@_known
@pytest.mark.parametrize("title,title_fontsize", [(WORDS * 5, None), (WORDS * 5, 14), ("x" * 90, None), ("two\nlines", 6)])
def test_w3_the_rule_with_long_headings(node_session, tmp_path, title, title_fontsize):
    """The height, the fonts and the warnings with long headings equal the rule written again in Python; the lines of the
    heading together are the heading, and none is wider than the grid unless a warning says so."""
    legend = {"mode": "shared", "title": title, **({"title_fontsize": title_fontsize} if title_fontsize else {})}
    page = _grid_page({"legend": legend})
    F.node_open(node_session, F.write_json(page, tmp_path / "rule.json"))
    spec = [m for m in page.pAll.references() if type(m).__name__ == "GridDescription"][0].legends[0]
    legends = [{**spec, "labels": [e["label"] for e in spec["entries"]]}]
    seen = set()
    for width in (300, 640, 900, 1600):
        for plot in (200, 1500):
            got = F.node_eval(node_session, RULE_JS, [width, 0.5, plot])
            want = _oracle([], legends, width, plot, 60, 0.5, 0.6, 0.55)
            size, ncol, rows, lines, w = got["elements"][0]
            if lines is None:
                raise KnownDefect("the heading of the legend is one line, whatever its width")
            what = (title[:10], title_fontsize, width, plot)
            assert got["factor"] == pytest.approx(want["factor"]) and got["warnings"] == want["warnings"], what
            assert got["height"] == pytest.approx(want["height"]), what
            assert (size, ncol, rows) == (pytest.approx(want["elements"][0][1]), *want["elements"][0][2:]), what
            assert "".join("".join(lines).split()) == "".join(title.split()), what
            assert w <= width + 1e-6 or "legend" in got["warnings"], what
            seen.add(len(lines))
    assert len(seen) > 1 or title in ("two\nlines", "x" * 90), seen


HEADING_JS = r"""() => { const m = [...Bokeh.documents[0]._all_models.values()].find(m => m.type === 'GridDescription');
  const v = Bokeh.index.find_one(m), b = v.el.getBoundingClientRect();
  return {left: b.left, right: b.right, lines: [...v.shadow_el.querySelectorAll('.ri-heading')].map(h => {
    const r = document.createRange(); r.selectNodeContents(h); const q = r.getBoundingClientRect();
    return {text: h.textContent, left: q.left, right: q.right, bottom: q.bottom} }),
    entries: [...v.shadow_el.querySelectorAll('.ri-entry')].map(e => e.getBoundingClientRect().top), bottom: b.bottom,
    height: v.last_layout.height, block: b.height} }"""


@pytest.mark.browser_display
@LAYOUT
@_known
@pytest.mark.parametrize("page_layout", ["window", None])
def test_w3_a_long_heading_stays_on_the_page(headless_session, tmp_path, page_layout):
    """Above the cells, windows of 1440 and 700 px: every line of the heading is inside the grid, the whole text is there,
    and the entries stand below it."""
    entry = {"legend": {"mode": "shared", "title": WORDS * 7}}
    ctx, page, errors = _open(headless_session, _page(3, 2, entry=entry, page_layout=page_layout), tmp_path)
    try:
        n = []
        for width in (1440, 700):
            page.set_viewport_size({"width": width, "height": 900})
            page.wait_for_timeout(700)
            s = page.evaluate(HEADING_JS)
            if len(s["lines"]) == 1 and s["lines"][0]["left"] < s["left"] - 20:
                raise KnownDefect(f"the heading begins {s['left'] - s['lines'][0]['left']:.0f} px left of the grid")
            assert "".join("".join(e["text"] for e in s["lines"]).split()) == "".join((WORDS * 7).split())
            assert all(e["left"] >= s["left"] - 1 and e["right"] <= s["right"] + 1 for e in s["lines"]), (width, s)
            assert min(s["entries"]) >= max(e["bottom"] for e in s["lines"]) - 2 and s["block"] == pytest.approx(s["height"], abs=2)
            n.append(len(s["lines"]))
        assert n[1] > n[0] >= 1 and not errors, (n, errors)
    finally:
        ctx.close()


INSIDE_JS = r"""() => { const ms = [...Bokeh.documents[0]._all_models.values()], out = [];
  for (const m of ms) if (m.type === 'Figure' && /^P\[/.test(m.name ?? '')) { const v = Bokeh.index.find_one(m), f = v.frame.bbox;
    for (const r of v.renderer_views.values()) if (r.model.type === 'Legend' && r.model.visible)
      out.push({plot: [f.width, f.height], legend: [r.bbox.width, r.bbox.height], left: r.bbox.left - f.left, right: f.right - r.bbox.right,
                title: r.model.title, title_font: r.model.title_text_font_size, font: r.model.label_text_font_size}) }
  const d = ms.find(m => m.type === 'GridDescription');
  return {inside: out, above: d?.legends?.length ?? 0} }"""


@pytest.mark.browser_display
@LAYOUT
@_known
def test_w3_a_legend_inside_never_exceeds_its_plot(headless_session, tmp_path):
    """Legends with headings, or with long names, in cells of several sizes: wherever a legend is shown inside, it is completely in its plot
    and at most half as high; else none is shown inside and one stands above."""
    inside, too_large = 0, []
    names = [f"group {k} with a name of more than fifty characters, as in reports" for k in range(4)]
    for rows, title in ((2, "Example"), (2, WORDS * 2), (4, "Example"), (5, "Example"), (6, "Example"), (6, None), (2, names)):
        entry = {"legend": {"mode": "all", "title": title}}
        if title is names:
            entry, title = {"legend": {"mode": "all"}, "group_labels": names}, None
        with _Browser(headless_session, _page(rows, 4, entry=entry), tmp_path, SIZES[0]) as b:
            for size in (SIZES[0], (900, 720)):
                b.state(size)
                s = b.page.evaluate(INSIDE_JS)
                assert (len(s["inside"]) == rows * 4) != (s["above"] == 1), (rows, title, size, s)
                for e in s["inside"]:
                    if e["left"] < -1 or e["right"] < -1 or e["legend"][1] > e["plot"][1] / 2 + 1:
                        too_large.append((rows, title, size, e))
                    elif title:
                        assert "".join(e["title"].split()) == "".join(title.split())
                inside += len(s["inside"]) > 0
    if too_large and any(e["left"] < -50 for *_, e in too_large):
        raise KnownDefect(f"larger than its plot allows: {too_large[0]}")
    assert too_large == [] and 3 <= inside < 14, (inside, too_large[:2])


# w8: gives the legends inside the cells an own font, made of a font file and a CSS description; and what fits, calculated
# in the page: the largest font of 9, 8, 7, 6 pt with which 4 entries and a heading of one line fit into the plot,
# measured with the drawn font
OWN_FONT_JS = r"""async ([name, data, description]) => { const style = document.createElement('style');
  style.textContent = `@font-face {font-family: ${name}; src: url(data:font/ttf;base64,${data}); ${description}}`;
  document.head.append(style);
  await Promise.all(['', 'italic '].map(s => document.fonts.load(`${s}12px ${name}`)));
  for (const m of Bokeh.documents[0]._all_models.values()) if (m.type === 'Legend')
    m.setv({label_text_font: name, title_text_font: name}, {silent: true}) }"""
FITS_JS = r"""([labels, title]) => { const ms = [...Bokeh.documents[0]._all_models.values()];
  const l = ms.find(m => m.type === 'Legend'), f = Bokeh.index.find_one(ms.find(m => m.type === 'Figure' && /^P\[/.test(m.name ?? ''))).frame.bbox;
  const x = document.createElement('canvas').getContext('2d');
  for (const pt of [9, 8, 7, 6]) { const px = pt * 4 / 3, line = t => t.fontBoundingBoxAscent + t.fontBoundingBoxDescent;
    x.font = `${l.label_text_font_style} ${px}px ${l.label_text_font}`;
    const entries = labels.map(t => x.measureText(t)), wide = Math.round(2 * px) + Math.round(px / 2) + Math.max(...entries.map(t => t.width));
    x.font = `${l.title_text_font_style} ${px}px ${l.title_text_font}`;
    const head = x.measureText(title), high = 4 * Math.max(1.25 * px, line(entries[0])) + Math.max(1.25 * px, line(head)) + 5 + 6;
    if (Math.max(wide, head.width) <= f.width - 10 - 6 && high <= f.height / 2) return pt }
  return null }"""


@pytest.mark.browser_display
@LAYOUT
@_known
@pytest.mark.parametrize("font", ["wide", "high"])
def test_w8_a_legend_inside_is_measured_with_its_own_font(headless_session, tmp_path, font):
    """A font with letters 1.4 times as wide as those of DejaVu Sans, itself a wide font, and one with high lines (170 % of
    its size): the legends stay in their plots, at most half as high, with the largest font that fits; else one legend
    stands above the cells."""
    import base64
    from pathlib import Path
    matplotlib = pytest.importorskip("matplotlib")                                       # only for its font file
    data = base64.b64encode((Path(matplotlib.get_data_path()) / "fonts" / "ttf" / "DejaVuSans.ttf").read_bytes()).decode()
    # size-adjust makes the letters and the lines larger, so the lines are described smaller
    description = {"wide": "size-adjust: 140%; ascent-override: 65%; descent-override: 15%",
                   "high": "ascent-override: 130%; descent-override: 40%"}[font]
    names = [f"group {k} of the example" for k in range(4)]
    seen, wrong = [], []
    for title in ("Example", WORDS * 2):
        with _Browser(headless_session, _page(3, 4, entry={"legend": {"mode": "all", "title": title}, "group_labels": names}),
                      tmp_path, SIZES[0]) as b:
            b.page.evaluate(OWN_FONT_JS, ["RIOwn", data, description])
            for size in ((1440, 890), (1440, 830), (1440, 780), (1440, 740), (1100, 900), (980, 900), (900, 900)):
                b.state(size)
                s = b.page.evaluate(INSIDE_JS)
                assert (len(s["inside"]) == 12) != (s["above"] == 1), (title, size, s)
                wrong += [(title, size, e) for e in s["inside"]
                          if e["left"] < -1 or e["right"] < -1 or e["legend"][1] > e["plot"][1] / 2 + 1][:1]
                if title == "Example":
                    want = b.page.evaluate(FITS_JS, [names, title])
                    got = round(float(s["inside"][0]["font"][:-2]) * 3 / 4) if s["inside"] else None
                    seen.append((size, want, got))
    wrong += [("the font", size, f"{got} pt instead of {want} pt") for size, want, got in seen if want != got]
    if wrong:
        raise KnownDefect(f"measured with another font than it is drawn with: {wrong[0]}")
    print(font, seen)
    assert len({got for *_, got in seen}) >= 3, seen


# w9: the largest font of `sizes` with which the names fit into a plot, calculated in the page: Bokeh places the names
# column by column; a row is as high as its highest name; a text of n lines has n lines and n - 1 gaps
LINES_JS = r"""([labels, title, ncol, sizes]) => { const ms = [...Bokeh.documents[0]._all_models.values()];
  const l = ms.find(m => m.type === 'Legend'), f = Bokeh.index.find_one(ms.find(m => m.type === 'Figure' && /^P\[/.test(m.name ?? ''))).frame.bbox;
  const x = document.createElement('canvas').getContext('2d'), rows = Math.ceil(labels.length / ncol);
  for (const pt of sizes) { const px = pt * 4 / 3;
    const line = part => { x.font = `${l[part + '_text_font_style']} ${px}px ${l[part + '_text_font']}`; const t = x.measureText('M');
      return t.fontBoundingBoxAscent + t.fontBoundingBoxDescent };
    let high = 0; const one = line('label'), gap = (l.label_text_line_height - 1) * one;
    const names = labels.map(t => t.split('\n')), wide = Math.max(...names.flat().map(t => x.measureText(t).width));
    for (let r = 0; r < rows; r++) { const n = Math.max(...names.filter((_, i) => i % rows === r).map(t => t.length));
      high += Math.max(1.25 * px, n * one + (n - 1) * gap) }
    if (title != null || l.title != null) high += Math.max(1.25 * px, line('title')) + 5;    // PHASE_5_7: a heading without asking
    high += 6;                                             // PHASE_5_7: the frame, 3 px on each side
    if (ncol * (Math.round(2 * px) + Math.round(px / 2) + Math.max(20, wide)) <= f.width - 16 && high <= f.height / 2) return pt }
  return null }"""
L3 = ["low q/pT\n-1 to 0\nall", "B\nb\nb", "C\nc\nc", "D\nd\nd"]


@pytest.mark.browser_display
@LAYOUT
@_known
def test_w9_names_of_several_lines_inside(headless_session, tmp_path):
    """The legends inside stay at most half as high as their plot, with the largest font that fits, else one stands
    above; also with one name of several lines only, in two columns, and with a long name that is short in each line."""
    many, wrong, seen = ["a long first line\nand a second one"] * 4, [], []
    for names, title, ncol, sizes in ((L3, None, 1, [9, 8, 7, 6]), (["a\nb\nc", "d", "e", "f"], "Title", 1, [9]),
                                      (["a", "b\nb\nb", "c", "d\nd\nd"], None, 2, [9, 8, 7, 6]), (many, None, 1, [9, 8, 7, 6])):
        legend = {"mode": "all", "fontsize": 9, "min_fontsize": sizes[-1], **({"ncol": 2} if ncol == 2 else {}),
                  **({"title": title} if title else {})}
        with _Browser(headless_session, _page(2, 4, entry={"legend": legend, "group_labels": names}), tmp_path, SIZES[0]) as b:
            for size in ((1440, 1100), (1440, 900), (1440, 640), (900, 900), (760, 900)):
                b.state(size)
                s = b.page.evaluate(INSIDE_JS)
                assert (len(s["inside"]) == 8) != (s["above"] == 1), (names, size, s)
                wrong += [(names[0], size, e) for e in s["inside"]
                          if e["left"] < -1 or e["right"] < -1 or e["legend"][1] > e["plot"][1] / 2 + 1][:1]
                want = b.page.evaluate(LINES_JS, [names, title, ncol, sizes])
                seen.append((names[0], size, want, round(float(s["inside"][0]["font"][:-2]) * 3 / 4) if s["inside"] else None))
    if any(e["legend"][1] > e["plot"][1] / 2 + 1 for *_, e in wrong):
        raise KnownDefect(f"higher than its plot allows: {wrong[0]}")
    assert wrong == [] and all(want == got for *_, want, got in seen), (wrong[:2], seen)
    assert {None, 9} < {got for *_, got in seen}, seen


@_python
@LAYOUT
@_known
def test_w9_names_of_several_lines_on_a_page_of_fixed_height():
    """A page that is not fitted: plot area 400 - 67 px, half of it 166.5 px. Five names of one line: the usual 9 pt. With
    four names of three lines (three lines and two gaps of 0.2 lines) and one of one line: 4 x 3.4 + 1 = 14.6 lines of
    1.25 times the font: 170.3 px at 7 pt, 146 px at 6 pt."""
    def fonts(names):
        page = _grid_page({"legend": {"mode": "all"}, "facetGrid": {"plot_height": 400}, "group_labels": names + ["e"]})
        return {lg.label_text_font_size for lg in _of(page, "Legend") if lg.visible}
    one, three = fonts(["A", "B", "C", "D"]), fonts(L3)
    assert one == {f"{round(9 * PT, 2):g}px"}
    if three == one:
        raise KnownDefect("each name counts as one line")
    assert three == {f"{round(6 * PT, 2):g}px"}, three


@_python
@LAYOUT
@_known
def test_w3_the_font_on_a_page_of_fixed_height():
    """A page that is not fitted: plot area 200 - 67 px, 5 entries. Without a heading 7 pt (test t5). With one: at 7 pt
    58.3 + 11.7 + 5 = 75 px, at 6 pt 65 px, half of the plot is 66.5: 6 pt. (PHASE_5_7: and 6 px for the frame.)"""
    def fonts(title):
        page = _grid_page({"legend": {"mode": "all", "title": title}, "facetGrid": {"plot_height": 200}})
        return {lg.label_text_font_size for lg in _of(page, "Legend") if lg.visible}
    assert fonts(None) == {f"{round(7 * PT, 2):g}px"}
    if fonts("Example") == fonts(None):
        raise KnownDefect("the heading does not count for the height")
    assert fonts("Example") == {f"{round(6 * PT, 2):g}px"}


# ========================================================================= w4: shortcuts and dictionaries in one plot
ONE = {f"{F.ENTRY}[0,0]": 5}
PLACE = {"above": (5, {}), "inside": (0, ONE)}


@_python
@LAYOUT
@_known
def test_w4_shortcut_and_dictionary_in_a_single_plot():
    """dfdraw's table (v0.8, section 3a): in a single plot "all" and "first" leave the place to the style; more options in
    the dictionary change only what they name."""
    wrong = []
    for style in ("above", "inside"):
        for short, long in (("all", {"mode": "all"}), (True, {"mode": "all"}), ("first", {"mode": "first"}),
                            ("shared", {"mode": "shared"}), ("above", {"position": "above"}),
                            ("inside", {"position": "inside"}), ("none", {"mode": "none"}), (False, {"mode": "none"}),
                            (None, {"fontsize": 8})):
            name = short if short in ("above", "inside") else {"shared": "above"}.get(short, style)
            want = (0, {}) if short in ("none", False) and short is not None else PLACE[name]
            for legend in (short, long, {**long, "fontsize": 8}):
                extra = {"title": "t", "style": {"legend.position": style}, **({} if legend is None else {"legend": legend})}
                if short in ("above", "inside", "shared", "none", False) and short is not None:
                    extra.pop("style")                                   # the call names the place, the style is not read
                got = _legends_of(_grid_page(extra, SINGLE))
                if got != want:
                    wrong.append((style, legend, got))
    if wrong and all(isinstance(g, dict) and g.get("mode") in ("all", "first") and s == "above" for s, g, _ in wrong):
        raise KnownDefect(f"a dictionary differs from its shortcut: {wrong[:2]}")
    assert wrong == []


@_python
@LAYOUT
@_known
def test_w4_all_with_a_place_in_a_single_plot():
    """The place given in the dictionary counts; "above" is allowed there (one plot has one legend either way). In facets
    "all" is a legend in each cell, so "above" stays refused; the other legends of facets are as before."""
    for mode in ("all", "first"):
        extra = {"legend": {"mode": mode, "position": "above"}}
        err = F.build_error(_table(ROWS_SMALL), _arrays(SINGLE, extra=extra, group_control=False))
        if err is not None and "contradict each other" in err[1]:
            raise KnownDefect(err[1][:100])
        assert err is None and _legends_of(_grid_page(extra, SINGLE)) == PLACE["above"]
        for more in ({"position": "inside"}, {"loc": "lower left"}):
            assert _legends_of(_grid_page({"legend": {"mode": mode, **more}}, SINGLE)) == PLACE["inside"]
        err = F.build_error(_table(ROWS_SMALL), _arrays(GRID, extra=extra, group_control=False))
        assert err is not None and "contradict each other" in err[1], err
    assert _legends_of(_grid_page({"legend": {"mode": "all", "position": "inside"}})) == (0, ALL)
    assert _legends_of(_grid_page({"legend": {"mode": "first"}})) == (0, FIRST)


# ========================================================================= w5: the options of a legend inside a cell
@pytest.mark.browser_display
@LAYOUT
@_known
@pytest.mark.parametrize("page_layout", ["window", None])
def test_w5_heading_font_and_symbol_inside_a_cell(headless_session, tmp_path, page_layout):
    """title_fontsize 12 with entries of 8 pt: the heading is 1.5 times as large, also where both became smaller; symbol
    "line": no marker in the legend, the cells keep theirs."""
    entry = {"legend": {"mode": "all", "title": "Example", "fontsize": 8, "title_fontsize": 12, "symbol": "line"},
             "facetGrid": {"plot_height": 350}}
    page = _page(3, 4, entry=entry, page_layout=page_layout)
    legends = [lg for f in _of(page, "figure") if (f.name or "").startswith("P[") for lg in f.legend]
    kinds = {type(r.glyph).__name__ for lg in legends for i in lg.items for r in i.renderers}
    fonts = {(lg.title_text_font_size, lg.label_text_font_size) for lg in legends}
    if kinds == {"Line", "Scatter"} and {a == b for a, b in fonts} == {True}:
        raise KnownDefect(f"symbol 'line' draws {sorted(kinds)}, title_fontsize gives {sorted(fonts)}")
    assert len(legends) == 12 and kinds == {"Line"}, (len(legends), kinds)
    assert [r for r in _of(page, "GlyphRenderer") if (r.name or "").endswith("/markers")], "the cells lost their markers"
    ctx, tab, errors = _open(headless_session, page, tmp_path)
    try:
        seen = set()
        for size in (SIZES[0], (1440, 820), SIZES[1]):
            tab.set_viewport_size({"width": size[0], "height": size[1]})
            tab.wait_for_timeout(700)
            for e in tab.evaluate(INSIDE_JS)["inside"]:
                title, font = float(e["title_font"][:-2]), float(e["font"][:-2])
                assert title == pytest.approx(max(6 * PT, 1.5 * font), abs=0.02), (size, e)
                seen.add(round(font, 1))
        assert not errors and max(seen) == pytest.approx(8 * PT, abs=0.1), (seen, errors)
        assert page_layout is None or len(seen) > 1, seen
    finally:
        ctx.close()


# ========================================================================= w6: sizes that contradict each other
@_python
@LAYOUT
@_known
def test_w6_a_plot_height_below_the_smallest_plot_is_named(caplog):
    """plot_height 100 is a cell of 100 px, a plot of 40 px (as without page_layout); min_plot_height 60 asks for more."""
    def messages(plot_height, least):
        caplog.clear()
        with caplog.at_level(logging.WARNING):
            _page(2, 2, entry={"facetGrid": {"plot_height": plot_height}}, page_layout={"min_plot_height": least})
        return [r.getMessage() for r in caplog.records if "min_plot_height" in r.getMessage()]
    got = messages(100, 60)
    if not got:
        raise KnownDefect("no message")
    assert len(got) == 1 and "the tab 'Grid' allows plots of 40 px" in got[0] and "the plots get 60 px" in got[0], got
    assert messages(100, 40) == [] and messages(200, 60) == []


COLUMNS_JS = r"""(cases) => { const C = window.Bokeh.Models.get ? window.Bokeh.Models.get('FitGrid') : window.Bokeh.Models('FitGrid');
  return cases.map(([columns, borders, texts_height, row_space, top, bottom, plot, width]) => {
    const g = new C({columns, borders, texts_height, row_space, margin_top: top, margin_bottom: bottom});
    return [g.plot_width(width), g.not_followed(plot, width)] }) }"""


def _oracle_columns(n, left, right, between, spacing, margins, width):
    """The width of a plot by bisection: the largest one with which everything fits into the grid's width."""
    def needed(w):
        gap = between if spacing is None else max(between, spacing * w)
        a, b = (left, right) if margins is None else (max(left, margins[0] * width), max(right, (1 - margins[1]) * width))
        return a + b + n * w + (n - 1) * gap
    lo, hi = 0.0, float(width)
    for _ in range(80):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if needed(mid) <= width else (lo, mid)
    return lo


@_node()
@LAYOUT
@_known
def test_w6_distances_that_the_texts_do_not_allow(node_session, tmp_path):
    """Random grids: the width of a plot, and exactly the distances and margins named that the texts do not allow."""
    rnd, cases, want = random.Random(6), [], []
    for k in range(200):
        n, nrows = rnd.randint(1, 6), rnd.randint(1, 6)
        spacing = None if k % 4 == 0 else [rnd.choice([0, .02, .2, .5]), rnd.choice([0, .05, .3])]
        margins = None if k % 3 == 0 else [rnd.choice([.01, .1, .3]), rnd.choice([.99, .8]), rnd.choice([.99, .7]), rnd.choice([.01, .3])]
        left, right, between = rnd.choice([10, 90, 175]), rnd.choice([12, 40]), rnd.choice([0, 4, 62])
        borders = [[rnd.choice([0, 2, 27]), rnd.choice([0, 2, 28])] for _ in range(nrows)]
        texts, plot, width = rnd.choice([0, 30]), rnd.uniform(40, 300), rnd.uniform(900, 1900)
        cases.append([{"n": n, "left": left, "right": right, "between": between, "spacing": spacing and spacing[0],
                       "margins": margins and margins[:2]}, borders, texts, spacing[1] if spacing else 0,
                      margins and margins[2], margins and margins[3], plot, width])
        w = _oracle_columns(n, left, right, between, spacing and spacing[0], margins, width)
        named = set()
        if spacing:
            rows = max([borders[i][1] + borders[i + 1][0] for i in range(nrows - 1)], default=0)
            named |= {x for x, bad in (("two columns", n > 1 and between > spacing[0] * w + 1),
                                       ("two rows", rows > spacing[1] * plot + 1)) if bad}
        if margins:
            total, *_ = _oracle_heights(borders, texts, spacing[1] if spacing else 0, margins[2], margins[3], plot)
            named |= {x for x, asked, need in (
                ("left", margins[0] * width, left), ("right", (1 - margins[1]) * width, right),
                ("top", (1 - margins[2]) * total, borders[0][0]), ("bottom", margins[3] * total, borders[-1][1] + texts))
                if need > asked + 1}
        want.append((w, named))
    from RootInteractive.InteractiveDrawing.bokeh.FitGrid import FitGrid
    if "columns" not in FitGrid.properties():
        raise KnownDefect("FitGrid does not know the columns, so it cannot say what it could not follow")
    F.node_open(node_session, F.write_json(_page(2, 2), tmp_path / "page.json"))
    got = F.node_eval(node_session, COLUMNS_JS, cases)
    words = ("two columns", "two rows", "left", "right", "top", "bottom")
    for case, (w, messages), (width, named) in zip(cases, got, want):
        assert w == pytest.approx(width, abs=1e-6), case
        assert {x for x in words for m in messages if f"between {x};" in m or f"at the {x};" in m} == named, (case, messages)
        assert len(messages) == len(named)
    assert len({frozenset(n) for _, n in want}) > 10


@pytest.mark.browser_display
@LAYOUT
@_known
def test_w6_the_message_on_the_page(headless_session, tmp_path):
    """Cells with their own ranges and no space asked for: the numbers keep their room, one message says how much. The
    distance that it names is the drawn one, and so is the calculated width of a plot. Without such an option: none."""
    asked = {"sharex": False, "sharey": False, "subplot_spacing": [0, 0]}
    for entry, wanted in ((asked, True), ({"subplot_spacing": [0.3, 0.5]}, False), ({}, False)):
        with _Browser(headless_session, _page(3, 4, entry=entry), tmp_path, SIZES[0]) as b:
            s = b.state()
            b.page.wait_for_timeout(300)
            told = [m for m in b.messages if "subplot_spacing asks for" in m]
            _, widths, v, h = _gaps(s)
            if wanted and not told:
                raise KnownDefect(f"{min(v):.0f} and {min(h):.0f} px instead of 0, without a message")
            assert (len(told) == 1) == wanted, (entry, told)
            for size in ((1440, 860), SIZES[0]):                       # the same message is not repeated
                b.state(size)
            assert len([m for m in b.messages if "subplot_spacing asks for" in m]) == len(told)
            w = b.page.evaluate("""() => { const m = [...Bokeh.documents[0]._all_models.values()].find(m => m.type === 'FitGrid');
                return m.plot_width(Bokeh.index.find_one(m).el.clientWidth) }""")
            assert w == pytest.approx(widths[0], abs=1.1), (w, widths[0])
            if wanted:
                columns, rows = (int(n) for n in re.findall(r"need (\d+) px", told[0]))
                assert abs(columns - h[0]) <= 1 and abs(rows - v[0]) <= 1, (told, h[0], v[0])
