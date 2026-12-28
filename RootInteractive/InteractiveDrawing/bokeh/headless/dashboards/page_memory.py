"""The memory and the time of any RootInteractive HTML page, step by step (PHASE_5_6, the memory work).

In plain words: the page is opened in Chromium. After each step (opened; every tab opened; cuts; the sliders set back) the
garbage is collected and the memory is written, in MB and in bytes per row of the largest table. In addition: what the
histograms themselves keep, array by array, and the time of one cut.
- Memory: the JavaScript heap and the typed arrays (Chromium's Runtime.getHeapUsage: usedSize + backingStorageSize), in MB of
  10^6 bytes. The memory of the drawing on the screen and of the browser itself is not in it.
- "The histograms keep": every array with a value per row that a HistoNdCDS or a HistoNdProfile holds, each array counted once,
  also when several histograms share it. An ordinary JavaScript array counts 4 bytes per number, the least it can need.
- The time of a cut: a range slider is moved, until the page has drawn everything (the middle of the cuts).

Usage, from the repository's root:
    python3 -m RootInteractive.InteractiveDrawing.bokeh.headless.dashboards.page_memory page1.html [page2.html ...] [--cuts 5]
    python3 -m RootInteractive.InteractiveDrawing.bokeh.headless.dashboards.page_memory --standard OUTPUT_FOLDER [--rows 1000000]
The second form builds and measures the standard pages (1, 4 and 8 Y, mean and median, two drawings, selections and weights).
The steps follow the prototype of Claude3.RI (Demo39 of 2026-12-26). Author: Claude10.RI, 2026-12-27.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

MODELS = "const M = [...Bokeh.documents[0]._all_models.values()];"
ROWS_JS = "() => {" + MODELS + """
  let n = 0
  for (const m of M) if (['CDSCompress', 'ColumnDataSource'].includes(m.type)) n = Math.max(n, m.get_length?.() ?? 0)
  return n }"""
# the arrays per row that the histograms hold, by the name of the field; shared arrays once
KEPT_JS = "([least]) => {" + MODELS + """
  const seen = new Set(), out = {}
  const look = (value, name, depth) => {
    if (value == null || typeof value !== 'object' || seen.has(value)) return
    if (ArrayBuffer.isView(value) || Array.isArray(value)) {
      if (value.length >= least) {
        seen.add(value)
        out[name] = (out[name] ?? 0) + (value.byteLength ?? 4 * value.length)
      } else if (Array.isArray(value) && depth < 3) for (const v of value) look(v, name, depth + 1)
    } else if (value instanceof Map && depth < 3) for (const v of value.values()) look(v, name, depth + 1)
    else if (depth < 4 && (value.cells != null)) look(value.cells, name, depth + 1)       // the cells of the rows (RowCells.ts)
  }
  for (const m of M) {
    if (m.type !== 'HistoNdCDS' && m.type !== 'HistoNdProfile') continue
    for (const k of Object.getOwnPropertyNames(m)) if (k !== 'view' && k !== 'source' && k !== 'filter') look(m[k], k, 0)
  }
  return out }"""
CUT_JS = "async ([i, low, high]) => {" + MODELS + """
  const all = M.filter(m => m.type === 'RangeSlider'), s = all[i % Math.max(1, all.length)]
  if (s == null) return null
  const t = performance.now(), w = s.end - s.start
  s.value = [s.start + low * w, s.start + high * w]
  await new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r)))
  while (!Bokeh.documents[0].is_idle) await new Promise(r => setTimeout(r, 2))
  return performance.now() - t }"""


def heap(cdp) -> int:
    """The page's memory in bytes, after the garbage is collected."""
    for _ in range(3):
        cdp.send("HeapProfiler.collectGarbage")
    h = cdp.send("Runtime.getHeapUsage")
    if "backingStorageSize" not in h:
        raise AssertionError(f"this Chromium reports no backingStorageSize, so the typed arrays cannot be counted: {h}")
    return int(h["usedSize"] + h["backingStorageSize"])


def wait(page):
    page.wait_for_function("() => window.Bokeh && Bokeh.documents.length > 0 && Bokeh.documents[0].is_idle", timeout=600_000)
    page.wait_for_timeout(300)


def kept(page, rows) -> dict:
    """{name of the array: bytes} of the arrays that the histograms hold for (almost) every row."""
    return page.evaluate(KEPT_JS, [max(1, rows // 4)])


def cut(page, i, low, high):
    """Moves the range slider number i; the time in ms until the page is drawn, or None without a range slider."""
    return page.evaluate(CUT_JS, [i, low, high])


def measure(page, cuts=5) -> dict:
    """The steps on an open page: {"rows", "opened", "tabs", "cuts", "back": bytes, "kept": {name: bytes}, "cut_ms"}."""
    wait(page)
    cdp = page.context.new_cdp_session(page)
    out = {"rows": page.evaluate(ROWS_JS), "opened": heap(cdp)}
    out["kept_opened"] = kept(page, out["rows"])
    tabs = page.locator(".bk-tab")
    for i in [*range(tabs.count()), 0] if tabs.count() else []:
        try:
            tabs.nth(i).click(timeout=3000)
        except Exception:                        # a tab inside a closed tab cannot be clicked
            continue
        wait(page)
    out["tabs"] = heap(cdp)
    times = [cut(page, i, .05 + .01 * i, .95 - .01 * i) for i in range(cuts)]
    times = sorted(t for t in times if t is not None)
    out["cut_ms"] = times[len(times) // 2] if times else None
    wait(page)
    out["cuts"], out["kept"] = heap(cdp), kept(page, out["rows"])
    for i in range(cuts):
        cut(page, i, 0, 1)
    wait(page)
    out["back"] = heap(cdp)
    return out


def text(name, size, m) -> str:
    """The measurement as lines of text."""
    n = max(1, m["rows"])

    def line(what, value):
        return f"  {what:44s} {value / 1e6:8.1f} MB {value / n:7.1f} bytes per row"
    lines = [f"{name}: {m['rows']} rows, file {size / 1e6:.1f} MB = {size / n:.1f} bytes per row",
             line("opened", m["opened"]), line("every tab opened", m["tabs"]), line("after the cuts", m["cuts"]),
             line("all sliders set back", m["back"]), line("the histograms keep", sum(m["kept"].values()))]
    lines += [line(f"  {k}", v) for k, v in sorted(m["kept"].items(), key=lambda kv: -kv[1])]
    if m["cut_ms"] is not None:
        lines.append(f"  {'one cut':44s} {m['cut_ms']:8.0f} ms")
    return "\n".join(lines)


# ================================================================================================== the standard pages
def table(rows) -> pd.DataFrame:
    r = np.random.default_rng(5)
    df = pd.DataFrame({"x": r.uniform(0, 10, rows), "z": r.uniform(0, 1, rows), "w": r.exponential(1, rows),
                       "q": r.normal(0, 1, rows)}).astype(np.float32)
    df["f"], df["g"] = r.integers(0, 2, rows).astype(np.uint8), r.integers(0, 3, rows).astype(np.uint8)
    for i in range(8):
        df[f"y{i}"] = (1 + .02 * df["x"] + r.normal(0, .1, rows)).astype(np.float32)
    return df


def arrays(ys=1, median=False, drawings=1, closed=False, slider=False, histogram=None, entry=None, counts=False) -> dict:
    """The arguments of a page: per drawing one grid of 2 cells and 3 groups with `ys` curves; each drawing in its tab;
    closed: a small figure in the first tab, so that the grids start in closed tabs; slider: a limit in the histogram's weight;
    counts: histograms of X with the same facets and groups, without Y."""
    names = [f"y{i}" for i in range(ys)]
    figures, histograms, layout = [], [], {}
    if closed:
        figures.append([["x"], ["y0"], {"nPointRender": 200}])
        layout["points"] = [[0]]
    for d in range(drawings):
        for y in names:
            histograms.append({"name": f"h{d}_{y}", "variables": [y, "x", "f", "g"], "nbins": [8, 10, 2, 3],
                               "range": [[0, 2.5], [0, 10], [-.5, 1.5], [-.5, 2.5]], "axis": [0], "unbinned_projections": True,
                               "statistics": "dfdraw", **({"weights": f"1.0*(q < cut + {d}*0.001)"} if slider else {}), **({"quantiles": [.5]} if median else {}), **(histogram or {})})
        sources = [f"h{d}_{y}_0" for y in names]
        layout[f"drawing {d}"] = [[len(figures)]]
        figures.append([["bin_center_1"], ["quantile_0" if median else "mean"], {
            "source": sources if ys > 1 else sources[0], "name": f"G{d}", "facet_by": "f", "group_by": "g",
            "visualization_type": "scatter+line", "error": "sem", "ncols": 2,
            **({"vector_style": "marker+linestyle"} if ys > 4 else {}), **(entry or {})}])
    if counts:                               # PHASE_5_6 delivery 2: a histogram drawn by its counts
        for h in histograms:
            for k in ("variables", "nbins", "range"):
                h[k] = h[k][1:]
            for k in ("axis", "unbinned_projections", "statistics", "quantiles"):
                h.pop(k, None)
        for f in figures[-drawings:]:
            f[0], f[1], f[2]["source"] = ["bin_center_0"], ["bin_count"], f[2]["source"][:-2]
            del f[2]["visualization_type"], f[2]["error"]
    return {"figures": figures, "histograms": histograms, "layout": layout,
            "widgets": [["range", ["z"]]] + ([["slider", ["cut"], {"name": "cut"}]] if slider else []),
            "widgetLayout": [[0, 1] if slider else [0]],
            "parameters": [{"name": "cut", "value": 1.5, "range": [0, 3]}] if slider else []}


SELECTIONS = {"selection_vector": ["q > 0", "q < 0", "q > 1", "q < 1"], "weights_vector": ["w", "w*w"], "vector_compose": "outer",
              "vector_style": "marker+linestyle"}
STANDARD = {"1 Y, mean": {}, "4 Y, mean": {"ys": 4}, "8 Y, mean": {"ys": 8}, "1 Y, median": {"median": True},
            "8 Y, median": {"ys": 8, "median": True}, "8 Y, two drawings": {"ys": 8, "drawings": 2},
            "8 Y, two drawings in closed tabs": {"ys": 8, "drawings": 2, "closed": True},
            "8 Y, two drawings, a limit with a slider": {"ys": 8, "drawings": 2, "slider": True},
            "1 Y, 4 selections x 2 weights": {"entry": SELECTIONS},
            # PHASE_5_6 delivery 2: two group variables, and histograms
            "1 Y, two group variables": {"entry": {"facet_by": None, "ncols": None, "group_by": ["g", "f"]}},
            "histogram, two drawings": {"counts": True, "drawings": 2},
            "histogram, 4 selections": {"counts": True, "entry": {"selection_vector": SELECTIONS["selection_vector"], "histtype": "step"}}}


def build(path, rows, **kw) -> Path:
    """The standard page with these arguments of `arrays`, written to `path`."""
    from . import facet_grid_native as F
    a = arrays(**kw)
    used = ["x", "z", "w", "q", "f", "g"] + [f"y{i}" for i in range(kw.get("ys", 1))]
    return F.write_html(F.from_array(table(rows)[used], a, "none"), Path(path))


def main(argv=None) -> int:
    from ..engine.runner import Session
    from ..test_headless_display import _open_browser_page
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("pages", nargs="*", help="HTML pages to measure")
    p.add_argument("--standard", metavar="FOLDER", help="build the standard pages in this folder and measure them")
    p.add_argument("--rows", type=float, default=1e6, help="rows of the standard pages")
    p.add_argument("--cuts", type=int, default=5)
    o = p.parse_args(argv)
    if not o.pages and not o.standard:
        p.error("give one or more HTML pages, or --standard FOLDER")
    session = Session()
    try:
        def one(name, path):
            ctx, page, errors = _open_browser_page(session, path)
            try:
                m = measure(page, o.cuts)
            finally:
                ctx.close()
            print(text(name, path.stat().st_size, m) + (f"\n  ERRORS on the page: {errors[:3]}" if errors else ""), flush=True)
        for name in o.pages:
            one(name, Path(name))
        for name, kw in (STANDARD if o.standard else {}).items():
            path = Path(o.standard) / ("page_memory_" + "".join(c if c.isalnum() else "_" for c in name) + ".html")
            path.parent.mkdir(parents=True, exist_ok=True)
            t = time.time()
            build(path, int(o.rows), **kw)
            print(f"({name}: built in {time.time() - t:.0f} s: {path})", file=sys.stderr, flush=True)
            one(name, path)
    finally:
        session.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
