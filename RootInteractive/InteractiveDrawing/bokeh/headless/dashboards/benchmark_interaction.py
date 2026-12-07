"""The interaction benchmark (PHASE_5_3 stage 0): how fast a page answers the user.

In plain words. A "slider move" is: the user changes a selection, and every figure is computed and drawn again. This
module holds what the benchmark's tests use:

- the JavaScript that times a slider move in Chromium until every changed figure is drawn again, in Node until every
  column drawn in the shown tab is recomputed, and the first computation;
- the statistics: mean, median and MAD (the median of the absolute deviations from the median) of the times, and the
  straight line t(N) = a + b*N through the smallest and the largest size, quoted at 10^7 rows (the Architect's
  decision of 2026-11-30: run about 10^6 and extrapolate, 10^7 only on demand);
- how many moves: 4 + 10^5/rows, rounded (the Architect, 2026-12-01: fewer repeats where one move takes longer), after
  3 warm-up moves when a move takes under 0.5 s, else 1 (review of stage 0 v0.1, O1: the first two moves are slower);
- the results file test_logs/benchmark_interaction.tsv (every run, one line per result) and the tracked baseline file
  headless/benchmark_baseline_alma2.tsv (only accepted alma2 baselines, committed; review C1, C5 and the Architect's
  decision D4a of 2026-12-01);
- the gates (the Architect's decisions of 2026-11-29: not slower than today, the 1-second target at 10^7 rows, pages
  without a grid not slower than the alma2 baseline). All gates are judged in Chromium; Node's times are reported only
  (decision D3a, 2026-12-01: Node runs Bokeh inside a page emulation where a global name looked up in a hot loop costs
  about 20 times more, so its times say more about the emulation than about RootInteractive).

"Drawn again" (review conditions C1, C2 of stage 0 v0.1). Each shown plot view's actual canvas paint is wrapped.
- The values: at every paint after a move, each glyph with a y column has its drawn y values (`glyph._y`) compared
  with its source's current column after the glyph's transform. The first paint where they agree is that plot's
  "correct paint". This finds the plots whose data changed, and a plot never drawn with the new data.
- The canvas: a checksum of every shown plot's canvas is taken after every paint during the move; the time of the
  last paint that changed a canvas counts. Values alone do not show the final picture: on the template's 2-D tab a
  plot is painted again about 200 ms after its y values are right, with the same ranges and y values but different
  pixels, and the coloured histogram cells (Bokeh Quad) have no y column at all (measured 2026-12-01).
- A move ends when every plot whose values changed has had its correct paint and no canvas changed for a quiet time
  (the larger of 400 ms and half the move so far; not counted). The time is the latest of those paints. A paint held
  back makes the time longer; a plot never drawn with the new data never ends, and the move is INVALID (timeout). A
  move after which no plot changed, by value or by canvas, within 3 s gives no time (INVALID), never 0 ms. The
  plots whose values changed are looked for at every frame, not only the first: on the template's tabs a plot's new
  values can arrive frames after the slider was set.
- The checksums cost about 1 ms per paint of a 640 x 250 plot, inside the measured time, the same in every run.
- Canvas checksums are used only to find the last change, never compared with an expected picture: on the template's
  tabs the pixels differ from one visit of a slider position to the next, although the values are the same.

Only the shown tab. RootInteractive computes and draws only the figures of the active tab (the Architect,
2026-12-01). The Node move and the first computation therefore read only the columns of the glyphs in the active tab
(SHOWN_JS): a figure in a hidden tab is computed when its tab is opened, and is not part of a slider move.
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import platform
import socket
import statistics
import subprocess
from pathlib import Path

TARGET_ROWS = 10_000_000          # the quoted target size (the Architect, 2026-11-29: < 1 s at 10^7 rows on alma2)
TARGET_SECONDS = 1.0
NOT_SLOWER_FACTOR, NOT_SLOWER_MS = 1.2, 20.0   # T1 (2026-11-29): median <= today's; mean <= 1.2 x today's + 20 ms
PLAIN_FACTOR = 1.2                # pages without a grid: median <= 1.2 x the alma2 baseline's median + one frame
EXTREME = 0.5                     # one move more than half the median (and 3 frames) from its position's median: INVALID
STABILITY = 0.15                  # review C4: a MAD, or mean minus median, above 15 % of the median -> INVALID, once more
FRAME_MS = 17.0                   # ... unless it is within one animation frame (16.7 ms): drawn times come in frames
SHORT_MOVE_MS, SHORT_MAD_MS = 10 * FRAME_MS, 2 * FRAME_MS   # a move under 10 frames: the spread may be 2 frames
# (review of stage 0 v0.2, C10: two moves to a position differ by a frame or two near the frame floor; only the
# spread check gets the two frames, the gates, the slow-move and extreme-move checks keep one)
RULES = "stability-v3: MAD over all moves from each position's median, within 15 % or 1 frame (2 frames under 170 ms)"
WARMUP_FAST, WARMUP_SLOW, WARMUP_LIMIT_MS = 3, 1, 500.0  # warm-up moves: 3 when the first move takes under 0.5 s
PROFILED = 2                      # the CPU profile: 2 moves, at the largest size of the run only
MOVES_BASE, MOVES_ROWS = 4, 100_000  # timed moves per point: 4 + 10^5/rows, rounded (the Architect, 2026-12-01)
LINEARITY = 0.15                  # the middle size must lie on the line through the outer two, within 15 % or a frame
QUIET_MS = 400.0                  # no canvas change for max(400 ms, half the move so far) ends a move (not counted)
NOCHANGE_MS = 3000.0              # "no shown plot changed" only after 3 s without any change of value or canvas
# The way a move is measured. Baselines are compared only with results of the same method (review C5, P2-3).
METHOD = "move-v2: warm-up 3 below 0.5 s else 1; 4+1e5/rows moves; shown tab only; end at the last value or canvas change"
# The sizes (the Architect, 2026-12-01: three linearly spaced points; a fast default, a critical level before a merge,
# 10^7 only on demand). RI_BENCHMARK_LEVEL picks one; RI_BENCHMARK_ROWS (comma separated) overrides the sizes.
LEVELS = {"fast": [50_000, 100_000, 150_000], "critical": [200_000, 600_000, 1_000_000], "1e7": [TARGET_ROWS]}
NODE_ALL_SIZES = {"fast", "1e7"}  # at the critical level Node is measured at the smallest size only (run time)
# The pages measured. TXY and TXYZ are the template with weights shown on its own 2-D and 3-D histogram tabs
# (decision D1a, 2026-12-01). At 10^7 rows today's grid is left out unless named (review C8: it may not fit in memory).
CASES = ["G", "P", "TXY", "TXYZ", "N"]
TAB = {"TXY": "histoXY", "TXYZ": "histoXYZ"}
PAGES_WITHOUT_GRID = ["P", "TXY", "TXYZ"]
NUMBER_CHECKED = ("G", "P", "N")  # pages whose profiles are compared with numpy after every move (N since part 13)
SELF_CHECK_ROWS = 50_000          # the self-checks' size at every level (at 10^7 rows the template is 1.47 GB)
# RI_BENCHMARK_COMPRESSION: how the pages send their data. "none" (default): as before. "lossy8": the Architect's rule
# of 2026-12-07, about one byte per value (dashboards/benchmark_pages.py, array_compression)
COMPRESSIONS = ("none", "lossy8")
TSV_COLUMNS = ["date", "commit", "branch", "code_id", "machine", "cpu", "cores", "versions", "baseline", "backend",
               "case", "rows", "measurement", "n", "median_ms", "p95_ms", "status", "note", "mean_ms", "mad_ms",
               "method", "run_status", "shown_tab"]
# p95_ms is filled only by the first runs (20 moves each, 2026-12-01): with 4 to 6 moves it means nothing

# --------------------------------------------------------------------------------------------- JavaScript, Chromium
SHOW_TAB_JS = r"""async (title) => {
  // show the figure tab `title` (in the Tabs or LazyTabs that has it), then wait for the page to draw it
  const t = [...Bokeh.documents[0]._all_models.values()].find(m => m.properties && 'tabs' in m.properties
      && 'active' in m.properties && m.tabs.some(p => p.title === title));
  if (!t) return -1;
  t.active = t.tabs.findIndex(p => p.title === title);
  for (let i = 0; i < 10; i++) await new Promise(r => requestAnimationFrame(() => r()));
  await new Promise(r => setTimeout(r, 300));
  return t.active; }"""

INSTALL_JS = r"""() => {
  // wrap every shown plot's canvas paint; see the module text ("Drawn again")
  const B = window.__riBench = {t0: 0, plots: [], holdMs: 0, freeze: null, tracking: false, lastChange: 0};
  const same = (a, b) => { if (!a || !b || a.length !== b.length) return false;
    for (let i = 0; i < a.length; i++) { const x = a[i], y = b[i];
      if (!(x === y || (x !== x && y !== y))) return false; }
    return true; };
  const expected = (c) => { const col = c.src.get_column(c.field); if (col == null) return null;
    return c.tr ? c.tr.v_compute(col) : col; };
  const hash = (pv) => { const cv = pv.canvas_view.primary.canvas;
    const d = cv.getContext('2d').getImageData(0, 0, cv.width, cv.height).data; let h = 2166136261;
    for (let i = 0; i < d.length; i += 3) { h ^= d[i]; h = Math.imul(h, 16777619); } return h >>> 0; };
  B.same = same; B.expected = expected; B.hash = hash;
  const views = [...Bokeh.index.query(v => v.model.type === 'Figure' || v.model.type === 'Plot')];
  for (const pv of views) {
    // only figures visible on screen: a figure in a hidden tab is (rightly) drawn again only when its tab is shown
    if (!pv.is_displayed || !pv.el || getComputedStyle(pv.el).visibility === 'hidden') continue;
    const checks = []; let unwatched = 0;
    for (const r of pv.computed_renderer_views) {
      if (r.model.type !== 'GlyphRenderer' || !r.glyph) continue;
      const y = r.model.glyph.y;
      if (r.glyph._y && y && typeof y.field === 'string')
        checks.push({r, field: y.field, tr: y.transform || null, src: r.model.data_source});
      else unwatched += 1;
    }
    if (!checks.length && !unwatched) continue;
    const rec = {pv, checks, canvas: true, novalue: checks.length === 0, correct: null, snap: null, hash: 0, hash0: 0,
                 name: pv.model.title ? pv.model.title.text : pv.model.id};
    rec.ok = () => checks.every(c => same(c.r.glyph._y, expected(c)));
    const orig = pv._actual_paint.bind(pv);
    pv._actual_paint = function () {
      if (B.freeze === rec) return;                      // self-check S2b: this plot is never drawn again
      if (B.t0 && B.holdMs && !rec.held) {               // self-check S2a: the paint is held back
        rec.held = true; const end = performance.now() + B.holdMs; while (performance.now() < end) {}
      }
      if (B.t0 && B.deferMs && rec.novalue) {             // self-check S2c: a canvas change put off
        const t0 = B.t0;
        if (!rec.deferUntil) rec.deferUntil = performance.now() + B.deferMs;
        if (performance.now() < rec.deferUntil) {
          if (!rec.deferTimer) rec.deferTimer = setTimeout(() => {
            B.deferredAt = performance.now() - t0; pv._actual_paint(); }, rec.deferUntil - performance.now() + 1);
          return;
        }
      }
      const out = orig();
      const now = performance.now();
      if (B.t0 && rec.checks.length && rec.correct === null && rec.ok()) rec.correct = now;
      if (B.tracking && rec.canvas) { const h = hash(pv); if (h !== rec.hash) { rec.hash = h; B.lastChange = now; } }
      return out;
    };
    B.plots.push(rec);
  }
  return B.plots.length;
}"""

STATE_JS = r"""() => window.__riBench.plots.map(p => p.checks.map(c => Array.from(c.r.glyph._y)))"""

MOVE_JS = r"""async ([range, timeoutMs]) => {
  // one slider move in Chromium, timed from the value set until drawn again (module text)
  const B = window.__riBench;
  const slider = [...Bokeh.documents[0]._all_models.values()].find(m => m.type === 'RangeSlider');
  const frame = () => new Promise(r => requestAnimationFrame(() => r()));
  for (const p of B.plots) {
    p.snap = p.checks.map(c => Array.from(c.r.glyph._y)); p.correct = null; p.held = false;
    p.deferUntil = 0; p.deferTimer = null;
    if (p.canvas) p.hash = p.hash0 = B.hash(p.pv);       // before the clock starts: not counted
  }
  await frame(); await frame();
  B.lastChange = 0; B.tracking = true;
  B.t0 = performance.now();
  slider.value = range;
  const t0 = B.t0;
  // the plots whose values changed: checked at every frame, since a plot's new values can arrive frames later
  const changed = new Set(); let done = false;
  while (performance.now() - t0 < timeoutMs) {
    await frame();
    for (const p of B.plots) if (!changed.has(p) && p.checks.length
                                 && p.checks.some((c, i) => !B.same(p.snap[i], B.expected(c)))) changed.add(p);
    if (![...changed].every(p => p.correct !== null)) continue;
    const last = Math.max(t0, B.lastChange, ...[...changed].map(p => p.correct));
    const quiet = changed.size || B.lastChange ? Math.max(QUIET_MS, 0.5 * (last - t0)) : NOCHANGE_MS;
    if (performance.now() - last >= quiet) { done = true; break; }
  }
  const changedList = [...changed];
  B.t0 = 0; B.tracking = false;
  let late = [];
  if (!done) { late = changedList.filter(p => p.correct === null).map(p => p.name);
               if (!late.length) late = ['(a canvas kept changing until the timeout)']; }
  const canvasChanged = B.plots.filter(p => p.canvas && B.hash(p.pv) !== p.hash0).length;
  const nChanged = changedList.length;
  let ms = Math.max(0, B.lastChange ? B.lastChange - t0 : 0, ...changedList.map(p => p.correct - t0));
  let reason = '';
  if (!done) { ms = NaN; reason = 'not drawn again before the timeout'; }
  else if (nChanged === 0 && canvasChanged === 0) { ms = NaN; reason = 'no shown plot changed'; }
  return {ms, changed: nChanged, canvas_changed: canvasChanged, plots: B.plots.length,
          novalue_plots: B.plots.filter(p => p.novalue).length, late, reason};
}""".replace("NOCHANGE_MS", str(NOCHANGE_MS)).replace("QUIET_MS", str(QUIET_MS))

# The glyph renderers drawn in the shown tab (module text, "Only the shown tab"): every figure, except those inside a
# panel of a Tabs or LazyTabs that is not its active one. The layout is followed through child, children and tabs
# only. The Chromium test checks that these figures are exactly the plots Chromium shows.
SHOWN_JS = r"""const riShownFigs = () => {
  const all = [...Bokeh.documents[0]._all_models.values()];
  const isFig = m => m.type === 'Figure' || m.type === 'Plot';
  const figs = (m, acc) => {
    if (isFig(m)) { acc.add(m); return acc; }
    const walk = x => { if (Array.isArray(x)) x.forEach(walk); else if (x && x.properties) figs(x, acc); };
    for (const k of ['child', 'children', 'tabs']) if (m.properties && k in m.properties) walk(m[k]);
    return acc; };
  const hidden = new Set();
  // Bokeh's Tabs and RootInteractive's LazyTabs (a Tabs that also stops the hidden tabs' sources): any model with
  // tabs and active
  for (const t of all) if (t.properties && 'tabs' in t.properties && 'active' in t.properties)
    t.tabs.forEach((p, i) => { if (i !== t.active) figs(p, hidden); });
  return all.filter(f => isFig(f) && !hidden.has(f) && f.renderers.some(r => r.type === 'GlyphRenderer')); };
const riShownColumns = () => {
  // every (source, column) a shown glyph draws: y, x, top, bottom, left, right, colours, ...
  const out = [];
  for (const f of riShownFigs()) for (const r of f.renderers) {
    if (r.type !== 'GlyphRenderer') continue;
    for (const k of Object.keys(r.glyph.properties)) { const v = r.glyph[k];
      if (v && typeof v.field === 'string') out.push([r.data_source, v.field]); }
  }
  return out; };
const riRead = (s, f) => {
  // a table that thins its source's rows for drawing (DownsamplerCDS) updates when a plot view asks; Node has no
  // views, so it is asked here, as the view would
  if (s._needs_update && typeof s.update === 'function') s.update();
  return s.get_column(f); };"""

SHOWN_COUNT_JS = "() => { " + SHOWN_JS + " return [riShownFigs().length, riShownColumns().length]; }"

FIRST_JS = "() => { " + SHOWN_JS + r"""
  // the first computation: every histogram marked out of date, then every column drawn in the shown tab read
  const ms = [...Bokeh.documents[0]._all_models.values()];
  const cols = riShownColumns();
  const t0 = performance.now();
  for (const m of ms) if (m.type === 'HistoNdCDS') m.change_selection();
  for (const [s, f] of cols) riRead(s, f);
  return performance.now() - t0;
}"""

PROFILE_MEANS_JS = r"""() => {
  const out = {};
  for (const m of Bokeh.documents[0]._all_models.values())
    if (m.type === 'HistoNdProfile') out[m.name] = Array.from(m.get_column('mean'), v => v == null ? NaN : v);
  return out;
}"""

INJECT_DELAY_JS = r"""(ms) => {
  // self-check S1: a delay of `ms` in every profile computation, in a function named so the CPU summary shows it
  for (const m of Bokeh.documents[0]._all_models.values()) {
    if (m.type !== 'HistoNdProfile') continue;
    const orig = m.update.bind(m);
    m.update = function __riBenchmarkInjectedDelay() { const end = performance.now() + ms;
      while (performance.now() < end) {} return orig(); };
  }
}"""

DEFER_CANVAS_JS = r"""(ms) => { window.__riBench.deferMs = ms; window.__riBench.deferredAt = null; }"""

HEAP_JS = r"""() => performance.memory ? performance.memory.usedJSHeapSize / 1048576 : null"""

# ---------------------------------------------------------------------------------------------- JavaScript, Node
NODE_SHOW_TAB_JS = r"""(title) => {
  const t = [...Bokeh.documents[0]._all_models.values()].find(m => m.properties && 'tabs' in m.properties
      && 'active' in m.properties && m.tabs.some(p => p.title === title));
  if (!t) return -1; t.active = t.tabs.findIndex(p => p.title === title); return t.active; }"""

NODE_MOVE_JS = "async ([range]) => { " + SHOWN_JS + r"""
  // one slider move in Node: the value set, one timer tick for RootInteractive to take the change in (in Node it
  // applies a new selection after the assignment returns: read at once, the columns are still the old ones), then
  // every column drawn in the shown tab read (the computation only)
  const ms = [...Bokeh.documents[0]._all_models.values()];
  const slider = ms.find(m => m.type === 'RangeSlider');
  const cols = riShownColumns();
  const t0 = performance.now();
  slider.value = range;
  await new Promise(r => setTimeout(r, 0));
  for (const [s, f] of cols) riRead(s, f);
  return performance.now() - t0;
}"""

NODE_CHANGED_JS = "async ([range]) => { " + SHOWN_JS + r"""
  // not timed: how many shown columns change in a move (a Node move that changes nothing measures nothing)
  const slider = [...Bokeh.documents[0]._all_models.values()].find(m => m.type === 'RangeSlider');
  const cols = riShownColumns();
  const sig = () => cols.map(([s, f]) => { const c = riRead(s, f); if (!c) return 'null'; let h = 0;
    for (let i = 0; i < c.length; i++) { const v = +c[i]; h = (Math.imul(h, 31) + (v === v ? Math.round(v * 1e6) : 7)) | 0; }
    return c.length + ':' + h; });
  const before = sig(); slider.value = range; await new Promise(r => setTimeout(r, 0)); const after = sig();
  return before.filter((b, i) => b !== after[i]).length; }"""

NODE_FIRST_JS = "() => { " + SHOWN_JS + r"""
  const cols = riShownColumns(); const t0 = performance.now();
  for (const [s, f] of cols) riRead(s, f);
  return performance.now() - t0; }"""

NODE_SLIDER_JS = r"""() => { const s = [...Bokeh.documents[0]._all_models.values()].find(m => m.type === 'RangeSlider');
  return [s.start, s.end, s.value]; }"""

SLIDER_TITLE_JS = r"""() => { const s = [...Bokeh.documents[0]._all_models.values()].find(m => m.type === 'RangeSlider');
  return s.title || ''; }"""


# ---------------------------------------------------------------------------------------------- what is run
def level() -> str:
    name = os.environ.get("RI_BENCHMARK_LEVEL", "fast")
    if name not in LEVELS:
        raise ValueError(f"RI_BENCHMARK_LEVEL={name!r}: use one of {sorted(LEVELS)}")
    return name


def sizes() -> list:
    """The row counts of this run: the level's, or RI_BENCHMARK_ROWS if given."""
    given = os.environ.get("RI_BENCHMARK_ROWS")
    return [int(float(r)) for r in given.split(",")] if given else list(LEVELS[level()])


def node_sizes() -> list:
    s = sizes()
    return s if os.environ.get("RI_BENCHMARK_ROWS") or level() in NODE_ALL_SIZES else s[:1]


def compression() -> str:
    """How this run's pages send their data: RI_BENCHMARK_COMPRESSION, "none" by default."""
    name = os.environ.get("RI_BENCHMARK_COMPRESSION", "none")
    if name not in COMPRESSIONS:
        raise ValueError(f"RI_BENCHMARK_COMPRESSION={name!r}: use one of {list(COMPRESSIONS)}")
    return name


def method() -> str:
    """This run's method, written with every result: METHOD, plus the compression when the data are compressed, so a
    compressed run never shares baselines with an uncompressed one."""
    c = compression()
    return METHOD if c == "none" else f"{METHOD}; data compressed: {c}"


def case_skip(case: str, rows: int):
    """The reason a page is not measured at this size, or None. RI_BENCHMARK_CASES (comma separated) names the pages
    of a run; without it, today's grid is left out at 10^7 rows (review C8: about 450 bytes per row in histograms).
    The new way N is measured since PHASE_5_3 stage 2 (step 3)."""
    given = os.environ.get("RI_BENCHMARK_CASES")
    if given and case not in [c.strip() for c in given.split(",")]:
        return f"not among RI_BENCHMARK_CASES={given}"
    if not given and case == "G" and rows >= TARGET_ROWS:
        return "today's grid at 10^7 rows needs several GB of histogram arrays; name it in RI_BENCHMARK_CASES to run it"
    return None


# ---------------------------------------------------------------------------------------------- statistics
def linearity(points) -> tuple:
    """Three or more (rows, ms) points: does the middle one lie on the straight line through the outer two, within
    15 % or one animation frame? Returns (linear, note). Fewer than three points: (True, 'not checked')."""
    pts = sorted(points)
    if len(pts) < 3:
        return True, "linearity not checked (fewer than 3 sizes)"
    (n1, t1), (n3, t3) = pts[0], pts[-1]
    n2, t2 = pts[len(pts) // 2]
    line = t1 + (t3 - t1) * (n2 - n1) / (n3 - n1)
    off = abs(t2 - line)
    ok = off <= FRAME_MS or off <= LINEARITY * abs(line)
    return ok, f"middle {t2:.1f} ms against the line's {line:.1f} ms ({'linear' if ok else 'NOT LINEAR'})"


def moves(rows: int) -> int:
    """How many timed moves at `rows` rows: 4 + 10^5/rows, rounded (the Architect, 2026-12-01). 6 at 5*10^4, 5 at
    10^5 to 2*10^5, 4 from 3*10^5 on: the total time of a point grows far less than the time of one move."""
    return MOVES_BASE + int(MOVES_ROWS / rows + 0.5)


def warmups(first_ms: float) -> int:
    """How many warm-up moves, the first included: 3 when the first one took under 0.5 s, else 1 (review O1: the
    first two moves of a fast page are 20 to 70 % slower; for a slow move the difference is lost in the move)."""
    return WARMUP_FAST if first_ms == first_ms and first_ms < WARMUP_LIMIT_MS else WARMUP_SLOW


def mad_floor(median_ms: float) -> float:
    """The spread (MAD) always allowed, whatever its share of the median: one frame, two frames for a move under 10
    frames (170 ms). Near the frame floor two moves to the same position can differ by two frames, and with 4 moves
    that alone gives a MAD just over one frame (alma2, plain profile at 10^6 rows: 18.4 ms)."""
    return SHORT_MAD_MS if median_ms < SHORT_MOVE_MS else FRAME_MS


def expected_results(cases, rows, node_rows) -> set:
    """Every (backend, case, rows, measurement) a complete run must have measured: each page not skipped at each size
    in Chromium (load, first computation, move), and in Node at its sizes (first computation, move). A run missing
    any of them cannot become a baseline (review of stage 0 v0.2, C11)."""
    out = set()
    for case in cases:
        for n in rows:
            if case_skip(case, n):
                continue
            out |= {("chromium", case, n, m) for m in ("load", "first", "move")}
            if n in node_rows:
                out |= {("node", case, n, m) for m in ("first", "move")}
    return out


def _stats(v) -> dict:
    """Mean, median and MAD of one series, and its two stability checks (review C4): the MAD within 15 % of the median
    or within one frame; the mean within 15 % of the median or within one frame (one slow move)."""
    med = statistics.median(v)
    mad = statistics.median(abs(x - med) for x in v)
    mean = statistics.fmean(v)
    spread, skew = mad / max(med, 1e-9), (mean - med) / max(med, 1e-9)
    return {"median": med, "mad": mad, "mean": mean, "spread": spread, "skew": skew, "max": max(v),
            "steady": spread <= STABILITY or mad <= mad_floor(med),
            "no_tail": abs(skew) <= STABILITY or abs(mean - med) <= FRAME_MS}


def summary(values, positions=None) -> dict:
    """Mean, median and MAD of the times (MAD: the median of the absolute deviations from the median, in ms), and the
    stability check of review condition C4: the result is INVALID (the series is then measured once more) when the MAD
    is above 15 % of the median and above one animation frame (17 ms, the step in which a drawn time comes), or when
    the mean and the median differ by as much (one slow move among 4, which the MAD does not see).

    With `positions` (the slider position each move went to, R0 or R1), the moves to each position are taken as their
    own series: they are two different states and may take different times (the template's moves back to the full
    range are slower than those to the middle range). Then the median is the average of the two positions' medians
    (the time of an average move, whatever the number of moves to each), the mean the average of their means, and the
    MAD is taken over all moves, each from its own position's median (with 4 or 5 moves, a position has only 2, whose
    own MAD is half their difference: on alma2 one such pair alone made a steady series INVALID). A single move more
    than half the median and more than three frames from its position's median makes the result INVALID; so does one
    slow move among 3 or more to a position (mean against median, as above)."""
    v = [float(x) for x in values]
    finite = [x for x in v if x == x]
    if len(finite) < len(v) or not v:
        return {"n": len(finite), "mean_ms": float("nan"), "median_ms": float("nan"), "mad_ms": float("nan"),
                "status": "INVALID", "note": f"{len(v) - len(finite)} move(s) without a time (not drawn again, or no "
                                             f"plot changed)"}
    groups = {}
    for x, pos in zip(v, positions or []):
        groups.setdefault(pos, []).append(x)
    if positions and len(groups) > 1 and all(len(g) >= 2 for g in groups.values()):
        per = {pos: _stats(g) for pos, g in sorted(groups.items())}
        med = statistics.fmean(st["median"] for st in per.values())
        mean = statistics.fmean(st["mean"] for st in per.values())
        # the noise from all moves together, each move measured from its own position's median (with 2 moves to a
        # position, its own MAD is only half their difference)
        dev = [abs(x - per[pos]["median"]) for x, pos in zip(v, positions)]
        mad = statistics.median(dev)
        steady = mad / max(med, 1e-9) <= STABILITY or mad <= mad_floor(med)
        # one extreme move: more than half the median, and more than three frames, from its position's median
        extreme = max(dev) > EXTREME * med and max(dev) > 3 * FRAME_MS
        # one slow move among 3 or more to a position: mean and median of that position too far apart
        tails = [pos for pos, st in per.items() if len(groups[pos]) >= 3 and not st["no_tail"]]
        note = (f"MAD {100 * mad / max(med, 1e-9):.0f}% of the median (each move from its position's median); "
                + "; ".join(f"{pos} median {st['median']:.1f} ms, mean {100 * st['skew']:+.0f}%" for pos, st in per.items()))
        if extreme:
            note += f"; an extreme move: {max(dev):.1f} ms from its position's median"
        if tails:
            note += f"; a slow move at {', '.join(tails)}"
        ok = steady and not extreme and not tails
        return {"n": len(v), "mean_ms": mean, "median_ms": med, "mad_ms": mad, "status": "VALID" if ok else "INVALID",
                "note": note, "by_position": {pos: {k: st[k] for k in ("median", "mean", "mad")} for pos, st in per.items()}}
    st = _stats(v)
    note = f"MAD {100 * st['spread']:.0f}% of the median, mean {100 * st['skew']:+.0f}%"
    if not st["no_tail"]:
        note += f"; a slow move: {st['max']:.1f} ms"
    return {"n": len(v), "mean_ms": st["mean"], "median_ms": st["median"], "mad_ms": st["mad"],
            "status": "VALID" if st["steady"] and st["no_tail"] else "INVALID", "note": note}


def extrapolate(t_small: float, n_small: int, t_large: float, n_large: int, n_target: int = TARGET_ROWS) -> dict:
    """The straight line t(N) = a + b*N through two measured sizes, quoted at n_target (the Architect, 2026-11-30).
    For 2*10^5 and 10^6 rows it is t(10^7) = 12.25 t(10^6) - 11.25 t(2*10^5). It is a projection, never a measured
    pass: a slope below or at zero is INCONCLUSIVE (review condition C2)."""
    b = (t_large - t_small) / (n_large - n_small)
    a = t_large - n_large * b
    t = a + n_target * b
    status = "PROJECTED" if b > 0 and t > 0 else "INCONCLUSIVE"
    return {"a_ms": a, "b_ms_per_row": b, "projected_ms": t, "status": status}


def frame_resolution(n_small: int, n_large: int, n_target: int = TARGET_ROWS) -> float:
    """How far one frame (17 ms) more or less at the largest size moves the projection at n_target: a Chromium time
    comes in frames (review P2-6). 1.7 s at the fast level, 0.2 s at the critical level."""
    return FRAME_MS * (n_target - n_small) / (n_large - n_small)


def target_verdict(median: dict, mean: dict, resolution: float = 0.0, seconds: float = TARGET_SECONDS) -> str:
    """The 1-second target at 10^7 rows from the projections of the median and of the mean, each give or take
    `resolution` ms (decision D2a, 2026-12-01): BELOW TARGET (all below), ABOVE TARGET (all above), INCONCLUSIVE (they
    straddle it, or either projection is INCONCLUSIVE)."""
    if median["status"] != "PROJECTED" or mean["status"] != "PROJECTED":
        return "INCONCLUSIVE"
    lo, hi = sorted((median["projected_ms"], mean["projected_ms"]))
    if hi + resolution < 1000 * seconds:
        return "PROJECTED BELOW TARGET"
    if lo - resolution >= 1000 * seconds:
        return "PROJECTED ABOVE TARGET"
    return "INCONCLUSIVE"


def not_slower(new: dict, old: dict) -> tuple:
    """T1 (2026-11-29): the new way is not slower than today's page in the same run: median at most today's, and the
    mean (it keeps the slow moves the median hides) at most 1.2 x today's + 20 ms."""
    ok_median = new["median_ms"] <= old["median_ms"]
    ok_mean = new["mean_ms"] <= NOT_SLOWER_FACTOR * old["mean_ms"] + NOT_SLOWER_MS
    return ok_median and ok_mean, (f"median {new['median_ms']:.1f} vs {old['median_ms']:.1f} ms, "
                                   f"mean {new['mean_ms']:.1f} vs {NOT_SLOWER_FACTOR} x {old['mean_ms']:.1f} + "
                                   f"{NOT_SLOWER_MS:.0f} ms")


def plain_not_slower(now: dict, baseline: dict) -> tuple:
    """Pages without a grid: median at most 1.2 x the baseline's median + one animation frame (a drawn time comes in
    frames, so a page answering within a frame or two must not fail on one frame of jitter)."""
    limit = PLAIN_FACTOR * baseline["median_ms"] + FRAME_MS
    ok = now["median_ms"] <= limit
    return ok, (f"median {now['median_ms']:.1f} vs {PLAIN_FACTOR} x baseline {baseline['median_ms']:.1f} + "
                f"{FRAME_MS:.0f} = {limit:.1f} ms")


# ---------------------------------------------------------------------------------------------- the measured code
def repo_root() -> Path:
    return Path(__file__).resolve().parents[5]


def _git(*args, root: Path = None, check: bool = False) -> str:
    """Run git in the repository; with check=True a failure raises (the fingerprint must never hash an error)."""
    try:
        r = subprocess.run(["git", *args], cwd=root or repo_root(), capture_output=True, text=True, timeout=60)
    except Exception as exc:
        if check:
            raise RuntimeError(f"git {' '.join(args)}: {exc}") from exc
        return ""
    if check and r.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)} failed ({r.returncode}): {r.stderr.strip()[:300]}")
    return r.stdout.strip()


# Production code: RootInteractive without the tests and the benchmark (headless), MLpipeline and the tutorials.
PRODUCTION_ROOT = "RootInteractive"
NOT_PRODUCTION = ("RootInteractive/InteractiveDrawing/bokeh/headless/", "RootInteractive/MLpipeline/",
                  "RootInteractive/tutorial/")


def _production(paths) -> list:
    return [p for p in paths if p and not p.startswith(NOT_PRODUCTION)]


def dirty(root: Path = None) -> list:
    """The production files that differ from the last commit: changed, staged or new (untracked, not ignored)."""
    changed = _git("diff", "--name-only", "HEAD", "--", PRODUCTION_ROOT, root=root, check=True).splitlines()
    new = _git("ls-files", "--others", "--exclude-standard", "--", PRODUCTION_ROOT, root=root, check=True).splitlines()
    return sorted(set(_production(changed + new)))


def code_id(root: Path = None) -> str:
    """The fingerprint of the measured code (review C1): the git objects of every production file of the last commit,
    plus "+dirty" when a production file differs from it on disk. Two runs with the same code_id measured the same
    production code. A git failure raises: an empty listing is never hashed."""
    listing = _git("ls-tree", "-r", "HEAD", "--", PRODUCTION_ROOT, root=root, check=True).splitlines()
    kept = [line for line in listing if "\t" in line and not line.split("\t", 1)[1].startswith(NOT_PRODUCTION)]
    if not kept:
        raise RuntimeError("no production file found in the last commit")
    h = hashlib.sha256("\n".join(kept).encode()).hexdigest()[:12]
    return h + ("+dirty" if dirty(root) else "")


def equals_master(root: Path = None) -> bool:
    """True when the production code on disk is master's on GitHub (origin/master; a local master can be old): the
    last commit's production files equal the reference's, and none differs on disk."""
    for ref in ("origin/master", "master"):
        if _git("rev-parse", "--verify", "-q", ref, root=root):
            diff = _git("diff", "--name-only", ref, "HEAD", "--", PRODUCTION_ROOT, root=root, check=True).splitlines()
            return not _production(diff) and not dirty(root)
    return False


def machine() -> str:
    """The machine's name as recorded; RI_BENCHMARK_MACHINE renames it (for the tests of these rules), but never makes
    a run a baseline: baseline_allowed reads the real host name."""
    return os.environ.get("RI_BENCHMARK_MACHINE") or socket.gethostname().split(".")[0]


def baseline_allowed(root: Path = None) -> tuple:
    """May this run become an alma2 baseline (before its own results are known)? RI_BENCHMARK_BASELINE=1, the real
    host name starting with alma2, and master's production code on disk. Returns (allowed, reason)."""
    if os.environ.get("RI_BENCHMARK_BASELINE") != "1":
        return False, "RI_BENCHMARK_BASELINE is not 1"
    host = socket.gethostname().split(".")[0]
    if not host.startswith("alma2"):
        return False, f"the machine is {host}, not alma2"
    try:
        if not equals_master(root):
            return False, "the production code differs from origin/master, or has uncommitted changes"
    except RuntimeError as exc:
        return False, f"git failed: {exc}"
    return True, "alma2, master's production code, RI_BENCHMARK_BASELINE=1"


def cpu_model() -> str:
    """The processor model: lscpu's "Model name" (also on ARM, where /proc/cpuinfo has no model name), else
    /proc/cpuinfo, else the architecture."""
    try:
        out = subprocess.run(["lscpu"], capture_output=True, text=True, timeout=10).stdout
        for line in out.splitlines():
            if line.strip().startswith("Model name"):
                return line.split(":", 1)[1].strip()
    except Exception:
        pass
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def load_average() -> str:
    try:
        return " ".join(Path("/proc/loadavg").read_text().split()[:3])
    except OSError:
        return ""


def node_version() -> str:
    try:
        return subprocess.run(["node", "--version"], capture_output=True, text=True, timeout=10).stdout.strip()
    except Exception:
        return ""


def environment(versions: dict) -> dict:
    return {"commit": _git("rev-parse", "--short", "HEAD"), "branch": _git("rev-parse", "--abbrev-ref", "HEAD"),
            "code_id": code_id(), "machine": machine(), "cpu": cpu_model(), "cores": str(os.cpu_count()),
            "versions": " ".join(f"{k} {v}" for k, v in versions.items() if v)}


# ---------------------------------------------------------------------------------------------- the results files
def results_file() -> Path:
    return Path(os.environ.get("RI_BENCHMARK_RESULTS") or repo_root() / "test_logs" / "benchmark_interaction.tsv")


def baseline_file() -> Path:
    """The accepted alma2 baselines, tracked in git next to the tests (decision D4a, 2026-12-01): a clean checkout
    keeps them. Written only by a complete, valid alma2 run of master's code with RI_BENCHMARK_BASELINE=1."""
    return Path(os.environ.get("RI_BENCHMARK_BASELINE_FILE")
                or Path(__file__).resolve().parents[1] / "benchmark_baseline_alma2.tsv")


def append(rows: list, path: Path = None) -> Path:
    """Append result lines to a results file (written once with its header). A file written with fewer columns is
    first rewritten with today's header, its old lines kept, the new columns empty."""
    path = path or results_file()
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.stat().st_size:
        with path.open(encoding="utf-8") as f:
            header = f.readline().rstrip("\r\n").split("\t")
        if header != TSV_COLUMNS:
            old = read(path)
            with path.open("w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=TSV_COLUMNS, delimiter="\t", extrasaction="ignore")
                w.writeheader()
                for r in old:
                    w.writerow({k: r.get(k) or "" for k in TSV_COLUMNS})
    new = not path.exists() or not path.stat().st_size
    with path.open("a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=TSV_COLUMNS, delimiter="\t", extrasaction="ignore")
        if new:
            w.writeheader()
        for r in rows:
            w.writerow({k: (f"{r[k]:.1f}" if isinstance(r.get(k), float) else r.get(k, "")) for k in TSV_COLUMNS})
    return path


def read(path: Path = None) -> list:
    path = path or results_file()
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def baselines(rows: list, machine_: str, backend: str, case: str, n: int, measurement: str,
              method: str = METHOD) -> dict:
    """The two baselines of review condition C3, from the accepted baseline lines of this machine measured with the
    same method: the first one ever (never replaced) and the latest one."""
    sel = [r for r in rows if r.get("baseline") == "yes" and r.get("machine") == machine_ and r.get("status") == "VALID"
           and r.get("run_status") == "COMPLETE" and r.get("method") == method
           and r.get("backend") == backend and r.get("case") == case and r.get("rows") == str(n)
           and r.get("measurement") == measurement]
    if not sel:
        return {}
    pick = lambda r: {"median_ms": float(r["median_ms"]), "commit": r["commit"], "date": r["date"]}
    return {"first": pick(sel[0]), "latest": pick(sel[-1])}


def write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=1, default=str), encoding="utf-8")


def cpu_summary(profile: dict, top: int = 10) -> list:
    """The functions with the most own time in a CDP CPU profile: [(name, ms, share)]."""
    nodes = {n["id"]: n for n in profile["nodes"]}
    own = {}
    for sid, d in zip(profile["samples"], profile["timeDeltas"]):
        f = nodes[sid]["callFrame"]
        key = (f["functionName"] or "(anonymous)") + " " + f["url"].split("/")[-1][:30] + ":" + str(f["lineNumber"])
        own[key] = own.get(key, 0.0) + d / 1000.0
    total = sum(own.values()) or 1.0
    return [(k, round(v, 1), round(v / total, 3)) for k, v in sorted(own.items(), key=lambda kv: -kv[1])[:top]]
