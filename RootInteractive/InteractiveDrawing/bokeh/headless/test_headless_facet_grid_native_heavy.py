"""PHASE_5_3 stage 1: the two heavy Chromium measurements of the native facet grid, B3 (memory) and B7 (10^7 rows).

In plain words.
- B3 measures how many bytes of the browser's memory each added row costs, between 2*10^5 and 10^6 rows, after a
  forced garbage collection, three times each in a fresh browser context. Limit: 60 bytes per added row, for the
  facet and group variables sent as uint8 codes and as float32 values (proposal v0.4, B3; review C-V4-6). The test
  reports the types the browser actually holds for each column (not the types sent), the parts and the peak.
- B7 loads the native grid at 10^7 rows on alma2: load time, peak and retained memory, page file size; a selection
  changed and set back, the groups hidden and shown; no page error. The time of a slider move at 10^7 rows is measured
  by the stage 0 benchmark in the same acceptance step (review C-V4-9: one combined 10^7 run, no second timing tool).
- Both run only at the acceptance of stage 2 (review C-V4-9), as part of the benchmark target, and only when asked:
  RI_FACET_GRID_MEMORY=1 for B3, RI_FACET_GRID_10M=1 for B7. Until stage 2 they stop at the missing feature
  (KnownDefect), found on a small page first, so no large page is built for nothing.
Author: Claude10.RI, 2026-12-05.
"""
from __future__ import annotations

import os
import time

import numpy as np
import pytest

from .dashboards import facet_grid_native as F

pytestmark = [pytest.mark.benchmark_interaction, pytest.mark.xdist_group("benchmark_interaction"),
              pytest.mark.feature("HIST.facet_grid_native")]


class KnownDefect(AssertionError):
    """Raised only when production shows the exact signature of a registered defect or missing feature."""


def known_defect(condition: bool, message: str) -> None:
    if condition:
        raise KnownDefect(message)


STRICT = dict(strict=True, raises=KnownDefect)
LIMIT_BYTES_PER_ROW = 60
SIZES = (200_000, 1_000_000)
REPEATS = 3
KINDS = {"uint8 codes": ({"facets": [("cell", 16, [-0.5, 15.5])], "groups": [("group", 5, [-0.5, 4.5])]}, {}),
         "float32 values": (F.GRIDS["16x5"], {}),
         "float32 values, two curves": (F.GRIDS["16x5"], {"curves": ["cSide0", "cSide1W"]})}   # review F9


@pytest.fixture(autouse=True)
def _only_as_its_own_target(request):
    if "benchmark_interaction" not in (request.config.getoption("markexpr") or ""):
        pytest.skip("runs only with the benchmark target, at the acceptance of PHASE_5_3 stage 2")


def _needed(grid, kw=None):
    curves = (kw or {}).get("curves") or []
    extra = sorted({v for c in curves for v in F.CURVES[c]["variables"]})
    return [F.Y_AXIS[0], F.X_AXIS[0], "fCutVar"] + [a[0] for a in grid["facets"] + grid["groups"]] + extra


def _check_feature(grid, kw=None):
    """The missing feature on a small page (1,000 rows): KnownDefect before any large page is built."""
    obj = F.from_array(F.table(1000)[_needed(grid, kw)], F.native_arrays(grid, **(kw or {})))
    sig = F.missing_native(obj, grid)
    known_defect(sig is not None, sig or "")


HEAP_JS_TYPES = r"""(columns) => {
  const out = {};
  for (const m of window.__riH.models()) {
    if (m.type !== 'CDSCompress' && m.type !== 'ColumnDataSource') continue;
    for (const c of columns) {                    // C-S1-08: the type the browser holds, and its bytes per element
      const v = m.get_column(c);
      if (v != null && out[c] == null)
        out[c] = Object.prototype.toString.call(v).slice(8, -1) + (v.BYTES_PER_ELEMENT ? '/' + v.BYTES_PER_ELEMENT : '/array');
    }
  }
  return out; }"""


def _heap(cdp):
    """The page's memory in bytes: V8's heap plus the typed arrays' storage outside it (backingStorageSize; the
    columns, bin numbers and codes live there). Measured 2026-12-05: a plain profile's typed arrays are 2/3 of its
    cost per row, so the V8 heap alone would hide most of it."""
    h = cdp.send("Runtime.getHeapUsage")
    if "backingStorageSize" not in h:
        raise AssertionError(f"this Chromium reports no backingStorageSize, so the typed arrays cannot be counted: {h}")
    return h["usedSize"] + h["backingStorageSize"]


def _measure(headless_session, path, columns):
    """One fresh context: load, compute, a selection changed and set back, garbage collected; memory in bytes
    (_heap) and the column types the browser holds. The "peak" is one sample: the memory just after the slider move,
    before the garbage collection - not a continuously monitored maximum (review F9). Transport (the page's size) is
    reported apart from memory. `columns`: the page's own columns whose types are read (a compressed page throws for
    a column it does not hold, an uncompressed one returns nothing)."""
    from .test_headless_display import _open_browser_page
    ctx, page, errors = _open_browser_page(headless_session, path)
    try:
        cdp = ctx.new_cdp_session(page)
        page.evaluate("() => { const h = window.__riH.models().filter(m => m.type === 'HistoNdProfile');"
                      " for (const p of h) p.get_column('entries'); return h.length; }")
        page.evaluate("v => { window.__riH.slider('fCutVar').value = v; }", [0.2, 0.7])
        page.wait_for_function("() => Bokeh.documents[0].is_idle")
        peak = _heap(cdp)
        page.evaluate("() => { const s = window.__riH.slider('fCutVar'); s.value = [s.start, s.end]; }")
        page.wait_for_function("() => Bokeh.documents[0].is_idle")
        cdp.send("HeapProfiler.collectGarbage")
        used = _heap(cdp)
        types = page.evaluate(HEAP_JS_TYPES, columns)
        assert not errors, errors
        return used, max(peak, used), types
    finally:
        ctx.close()


@pytest.mark.parametrize("compression", F.COMPRESSIONS)
@pytest.mark.parametrize("kind", list(KINDS))
def test_b3_browser_memory_per_added_row(headless_session, tmp_path, kind, compression):
    """B3 (C-V4-4, C-V4-6, C-S1-02, C-S1-08): memory per added browser row between 2*10^5 and 10^6 rows, the median
    of three fresh contexts per size, with the data sent uncompressed (RootInteractive's default: at most 60 bytes)
    and compressed (reported only; its rule is decided at the acceptance of stage 2, decision D1 of 2026-12-05).
    Printed: each memory, the slope, the peak, the plain profile of the same rows, the types the browser holds. A
    float32 column held as Float64Array is named in the failure (C-V4-6: resolved explicitly, never relaxed)."""
    if os.environ.get("RI_FACET_GRID_MEMORY") != "1":
        pytest.skip("B3 runs at the acceptance of stage 2 only: set RI_FACET_GRID_MEMORY=1")
    grid, kw = KINDS[kind]
    _check_feature(grid, kw)
    from .test_headless_facet_grid_native import _plain_arrays
    heap, peaks, types, plain = {}, {}, {}, {}
    for rows in SIZES:
        df = F.table(rows)[_needed(grid, kw)]
        path = F.write_html(F.from_array(df, F.native_arrays(grid, **kw), compression), tmp_path / f"b3_{rows}.html")
        runs = [_measure(headless_session, path, _needed(grid, kw)) for _ in range(REPEATS)]
        heap[rows] = float(np.median([r[0] for r in runs]))
        peaks[rows] = max(r[1] for r in runs)
        types[rows] = runs[0][2]
        plain_columns = [F.Y_AXIS[0], F.X_AXIS[0], "fCutVar"]
        plain_path = F.write_html(F.from_array(df[plain_columns], _plain_arrays(), compression),
                                  tmp_path / f"b3_plain_{rows}.html")
        plain[rows] = float(np.median([_measure(headless_session, plain_path, plain_columns)[0]
                                       for _ in range(REPEATS)]))
    slope = (heap[SIZES[1]] - heap[SIZES[0]]) / (SIZES[1] - SIZES[0])
    plain_slope = (plain[SIZES[1]] - plain[SIZES[0]]) / (SIZES[1] - SIZES[0])
    print(f"B3 {kind}, compression {compression}: heap {heap}, peak {peaks}, {slope:.1f} bytes per added row (the plain profile of the same rows "
          f"in the same run: {plain_slope:.1f}), column types {types[SIZES[1]]}")
    widened = [c for c, t in types[SIZES[1]].items() if t.startswith("Float64Array")]
    if compression != "none":
        return                        # reported only; the rule for compressed pages is decided at stage 2 (D1)
    if kw.get("curves"):
        # reported only (the Architect, 2026-12-08): the limit is for the facet and group variables, as proposal v0.4
        # says; curves cost more (74 bytes per row measured on alma2), to be reduced by compression kept in memory
        return
    assert slope <= LIMIT_BYTES_PER_ROW, (f"{slope:.1f} bytes per added row (limit {LIMIT_BYTES_PER_ROW}); columns held "
                                          f"as float64 in the browser: {widened or 'none'}")


@pytest.mark.parametrize("compression", F.COMPRESSIONS)
@pytest.mark.parametrize("page_kind", ["plain profile", "today's 16 x 5 grid"])
def test_b3_today_memory_per_added_row(headless_session, tmp_path, page_kind, compression):
    """B3's reference, runs today (RI_FACET_GRID_MEMORY=1): the same measurement on an ordinary profile (Y, X and the
    cut column) and on today's 16 x 5 grid (one histogram per cell, 80 weight columns). Printed: bytes per added row
    and the column types the browser holds. Measured 2026-12-05 in Chromium 158: 59 and 510 bytes per row, columns
    held as Float64Array. Fails only if today's grid is not dearer than the plain profile."""
    if os.environ.get("RI_FACET_GRID_MEMORY") != "1":
        pytest.skip("set RI_FACET_GRID_MEMORY=1")
    from .test_headless_facet_grid_native import _plain_arrays
    g = F.GRIDS["16x5"]
    mem, types = {}, {}
    for rows in SIZES:
        df = F.table(rows)[_needed(g)]
        if page_kind == "plain profile":
            df, arrays = df[[F.Y_AXIS[0], F.X_AXIS[0], "fCutVar"]], _plain_arrays()
        else:
            df = F.add_weights(df, g).drop(columns=[a[0] for a in g["facets"] + g["groups"]])
            arrays = F.old_arrays(g)
        path = F.write_html(F.from_array(df, arrays, compression), tmp_path / f"today_{rows}.html")
        runs = [_measure(headless_session, path, [F.Y_AXIS[0], F.X_AXIS[0], "fCutVar"]) for _ in range(REPEATS)]
        mem[rows] = float(np.median([r[0] for r in runs]))
        types[rows] = runs[0][2]
    slope = (mem[SIZES[1]] - mem[SIZES[0]]) / (SIZES[1] - SIZES[0])
    print(f"B3 today, {page_kind}, compression {compression}: memory {mem}, {slope:.1f} bytes per added row, column types {types[SIZES[1]]}")
    TODAY[(page_kind, compression)] = slope
    if ("plain profile", compression) in TODAY and ("today's 16 x 5 grid", compression) in TODAY:
        assert TODAY[("today's 16 x 5 grid", compression)] > TODAY[("plain profile", compression)], TODAY


TODAY = {}


def test_b7_ten_million_rows(headless_session, tmp_path):
    """B7 (T2: measured and reported): the native 16 x 5 grid with two curves at 10^7 rows loads and draws; a
    selection is changed and set back; the groups and the curves are hidden and shown; no page error and no
    out-of-memory. Printed: build and load time, memory after load and one sample after a move, page file size
    (transport). Run once, in the same acceptance step as the stage 0 benchmark's 10^7 run of the new page (reviews
    C-S1-11 and F9): one large page per purpose, no second campaign."""
    if os.environ.get("RI_FACET_GRID_10M") != "1":
        pytest.skip("B7 runs once at the acceptance of stage 2, on alma2: set RI_FACET_GRID_10M=1")
    from .test_headless_display import _open_browser_page
    grid, kw = F.GRIDS["16x5"], {"curves": ["cSide0", "cSide1W"]}
    _check_feature(grid, kw)
    t0 = time.perf_counter()
    df = F.table(10_000_000)[_needed(grid, kw)]
    path = F.write_html(F.from_array(df, F.native_arrays(grid, **kw)), tmp_path / "b7.html")
    built = time.perf_counter() - t0
    t0 = time.perf_counter()
    ctx, page, errors = _open_browser_page(headless_session, path)
    try:
        cdp = ctx.new_cdp_session(page)
        page.evaluate("() => window.__riH.models().filter(m => m.type === 'HistoNdProfile')[0].get_column('entries')")
        loaded = time.perf_counter() - t0
        heap = _heap(cdp)
        page.evaluate("v => { window.__riH.slider('fCutVar').value = v; }", [0.2, 0.7])
        page.wait_for_function("() => Bokeh.documents[0].is_idle", timeout=600_000)
        peak = _heap(cdp)
        page.evaluate("() => { const s = window.__riH.slider('fCutVar'); s.value = [s.start, s.end]; }")
        page.wait_for_function("() => Bokeh.documents[0].is_idle", timeout=600_000)
        groups, curves = page.locator("select[multiple]").nth(0), page.locator("select[multiple]").nth(1)
        groups.select_option([])
        groups.select_option(["0", "1", "2", "3", "4"])
        curves.select_option(["cSide1W"])
        curves.select_option(["cSide0", "cSide1W"])
        page.wait_for_function("() => Bokeh.documents[0].is_idle", timeout=600_000)
        print(f"B7 10^7 rows: built in {built:.0f} s, loaded and computed in {loaded:.0f} s, heap {heap / 1e6:.0f} MB, "
              f"after a move {peak / 1e6:.0f} MB, page file {path.stat().st_size / 1e6:.0f} MB")
        assert not errors, errors
    finally:
        ctx.close()
