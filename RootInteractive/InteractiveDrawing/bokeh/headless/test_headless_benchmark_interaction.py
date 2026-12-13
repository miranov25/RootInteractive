"""The interaction benchmark (PHASE_5_3 stage 0): how fast a page answers a slider move, today's code first.

In plain words. Before any change to RootInteractive's code, this benchmark measures how long a page takes to answer
the user (the Architect's decision of 2026-11-29). A "slider move" is: the user changes a selection, and every figure
is computed and drawn again. Measured, for each page and size:
- in Chromium: the page load, the first computation, and a slider move until every changed figure is drawn again
  (dashboards/benchmark_interaction.py, "Drawn again");
- in Node: the same slider move until every column drawn in the shown tab is recomputed (the computation alone;
  RootInteractive computes only the active tab, the Architect, 2026-12-01). Node's times are reported, never gated
  (decision D3a, 2026-12-01).
After 3 warm-up moves (1 when a move takes 0.5 s or more), a move is timed 4 + 10^5/rows times, rounded (the
Architect, 2026-12-01): 6 at 5*10^4 rows, 5 up to 2*10^5, 4 above. Reported: mean, median and MAD (the median of the
absolute deviations from the median), the plots changed in every move, and the selected rows. At the largest size
only, 2 more moves are taken with the CPU profiler, apart from the timed ones, and summarized function by function.

The pages (dashboards/benchmark_pages.py): G, today's grid (16 cells x 5 groups, one histogram per cell); P, a plain
profile; TXY and TXYZ, the template with weights on its own 2-D and 3-D histogram tabs (the main use case; decision
D1a, 2026-12-01); N, the new way (PHASE_5_3 stage 2). RI_BENCHMARK_CASES=G,P,... picks pages.
RI_BENCHMARK_COMPRESSION=lossy8 sends the pages' data compressed, about one byte per value (the Architect, 2026-12-07);
the numbers of G, P and N are then compared with numpy on the values the page receives, and the results are written
under their own method.

Sizes (the Architect, 2026-11-30 and 2026-12-01: three linearly spaced sizes, 10^7 projected, never run by default):
- fast, the default: 5*10^4, 10^5, 1.5*10^5 rows - did a change make a page slower?
- RI_BENCHMARK_LEVEL=critical, after a critical change and before a merge: 2*10^5, 6*10^5, 10^6 rows, Node at the
  smallest only - is the scaling linear, and the projection to 10^7 rows against the 1-second target;
- RI_BENCHMARK_LEVEL=1e7: 10^7 rows, on demand (today's grid only when named in RI_BENCHMARK_CASES).
The line through the smallest and largest size is quoted at 10^7 rows, give or take what one frame at the largest
size moves it; the middle size checks that the scaling is linear. RI_BENCHMARK_ROWS=a,b,c overrides the sizes.

Results: one line per result in test_logs/benchmark_interaction.tsv; this run's samples, CPU summaries and gates in
test_logs/benchmark_interaction_<time>/. A run becomes an alma2 baseline (headless/benchmark_baseline_alma2.tsv,
tracked in git) only with RI_BENCHMARK_BASELINE=1, on alma2, with master's production code unchanged on disk, and when
it is complete: every result valid, every gate passed, the self-checks passed. The gates are in the last test.

Runs only as its own target: ./run_tests.sh --target benchmark_interaction (never in the fast or full suite).
"""
from __future__ import annotations

import html
import json
import os
import re
import sys
import time
from pathlib import Path

import numpy as np
import pytest

from .dashboards import benchmark_interaction as bi
from .dashboards import benchmark_pages as bp

pytestmark = [pytest.mark.benchmark_interaction, pytest.mark.xdist_group("benchmark_interaction")]

ROWS = bi.sizes()
NODE_ROWS = bi.node_sizes()
CASES = bi.CASES
TIMEOUT_MS = 120_000
RUN = {"stamp": time.strftime("%Y%m%d_%H%M%S"), "results": [], "pages": {}, "tables": {},
       "load_average_start": bi.load_average()}


@pytest.fixture(autouse=True)
def _only_as_its_own_target(request):
    if "benchmark_interaction" not in (request.config.getoption("markexpr") or ""):
        pytest.skip("the interaction benchmark runs only as its own target: ./run_tests.sh --target benchmark_interaction")


def _run_dir() -> Path:
    return bi.repo_root() / "test_logs" / f"benchmark_interaction_{RUN['stamp']}"


def _suffix() -> str:
    """The page files of a compressed run end in _<compression>."""
    c = bi.compression()
    return "" if c == "none" else f"_{c}"


def _page_name(case: str) -> str:
    return "T" if case in bi.TAB else case


def _page(case: str, rows: int) -> Path:
    """Build the page once per run, in the run's folder (TXY and TXYZ share the template's page)."""
    key = (_page_name(case), rows)
    if key not in RUN["pages"]:
        path = _run_dir() / "pages" / f"{key[0]}_{rows}{_suffix()}.html"
        t0 = time.perf_counter()
        info = bp.build_page(key[0], path, rows, compression=bi.compression())
        info["build_s"] = round(time.perf_counter() - t0, 1)
        RUN["pages"][key] = (path, info)
    return RUN["pages"][key][0]


def _table(rows: int):
    """The table of G, P and N as their pages receive it (rounded when the data are compressed)."""
    if rows not in RUN["tables"]:
        RUN["tables"][rows] = bp.grid_table_as_sent(bp.grid_table(rows), bi.compression())
    return RUN["tables"][rows]


def _selected(rows: int, cut) -> int:
    """The rows a cut on fCutVar selects in G, P and N (RootInteractive's rule low <= v <= high, in float64)."""
    v = _table(rows)[bp.CUT].to_numpy().astype(np.float64)
    return int(((v >= cut[0]) & (v <= cut[1])).sum())


def _record(backend, case, rows, measurement, values, extra=None, positions=None):
    v = float(values[0])
    s = bi.summary(values, positions) if len(values) > 1 else {"n": 1, "mean_ms": v, "median_ms": v, "mad_ms": 0.0,
                                                    "status": "VALID" if v == v else "INVALID", "note": "one value"}
    r = {"backend": backend, "case": case, "rows": rows, "measurement": measurement, **s, "samples": list(values),
         "shown_tab": bi.TAB.get(case, ""), **(extra or {})}
    RUN["results"].append(r)
    return r


def _ranges(start, end):
    """The two slider positions a move alternates between: R0, the full range (the state at load), and R1, the
    middle 80 %."""
    return [start, end], [start + 0.1 * (end - start), end - 0.1 * (end - start)]


def _same(a, b) -> bool:
    """Two drawn states (lists of arrays per plot and renderer) equal exactly, NaN equal to NaN."""
    if len(a) != len(b):
        return False
    for pa, pb in zip(a, b):
        if len(pa) != len(pb):
            return False
        for x, y in zip(pa, pb):
            x, y = np.asarray(x, float), np.asarray(y, float)
            if x.shape != y.shape or not np.array_equal(x, y, equal_nan=True):
                return False
    return True


def _check_numbers(case, rows, page, cut):
    """Review condition C5: after a move, every profile of G, P or N equals numpy on the selected rows."""
    got = page.evaluate(bi.PROFILE_MEANS_JS)
    want = bp.expected_profiles(case, _table(rows), cut)
    bad = []
    for (c, g), means in want.items():
        if c == "N":                    # N: the one profile hGrid_0, its whole mean column
            name = "hGrid_0"
            drawn = np.asarray(got[name], float)
            ok = np.isclose(drawn, means, rtol=1e-9, atol=1e-12) | (np.isnan(drawn) & np.isnan(means))
            if not ok.all():
                bad.append((name, None, np.flatnonzero(~ok)[:3].tolist()))
            continue
        name = "h_1" if c is None else f"h{c}_1"
        arr = np.asarray(got[name], float)
        drawn = arr if c is None else arr[g * bp.NBINS_X:(g + 1) * bp.NBINS_X]
        ok = np.isclose(drawn, means, rtol=1e-9, atol=1e-12) | (np.isnan(drawn) & np.isnan(means))
        if not ok.all():
            bad.append((name, g, np.flatnonzero(~ok)[:3].tolist()))
    return bad


def _open_shown(headless_session, case, rows):
    """Open the page of `case`, wait until it is drawn, and show its tab. Returns (ctx, page, errors, load_ms)."""
    from .test_headless_display import _open_browser_page
    path = _page(case, rows)
    t0 = time.perf_counter()
    ctx, page, errors = _open_browser_page(headless_session, path)
    page.wait_for_function("() => Bokeh.documents[0].is_idle", timeout=600_000)
    page.evaluate("() => new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r)))")
    load_ms = 1000 * (time.perf_counter() - t0)
    if case in bi.TAB:
        assert page.evaluate(bi.SHOW_TAB_JS, bi.TAB[case]) >= 0, f"no tab {bi.TAB[case]} on the page"
    RUN["chromium"] = headless_session.browser.version
    return ctx, page, errors, load_ms


# =================================================================================================== Chromium
def _measure_once(headless_session, case, rows):
    """One series on a freshly loaded page: load, first computation, warm-up and timed moves, the checks after every
    move, and at the largest size the CPU profile. A series measured once more starts again here, so both series
    follow the same protocol from the same state (review of v0.1: a retry on the same page started at the wrong
    position and on a warmer page)."""
    ctx, page, errors, load_ms = _open_shown(headless_session, case, rows)
    out = {"errors": errors, "load_ms": load_ms, "problems": []}
    problems = out["problems"]
    try:
        out["heap_load"] = page.evaluate(bi.HEAP_JS)
        out["plots"] = plots = page.evaluate(bi.INSTALL_JS)
        assert plots > 0, "no drawn plot found on the page"
        out["novalue_plots"] = page.evaluate("() => window.__riBench.plots.filter(p => p.novalue).length")
        at_load = page.evaluate(bi.STATE_JS)
        # the figures the Node move reads (the shown tab, by the layout) are exactly the plots Chromium shows
        shown_figs, out["shown_columns"] = page.evaluate(bi.SHOWN_COUNT_JS)
        out["first_ms"] = page.evaluate(bi.FIRST_JS)
        start, end, _ = page.evaluate(bi.NODE_SLIDER_JS)
        out["slider"] = page.evaluate(bi.SLIDER_TITLE_JS)
        out["r0"], out["r1"] = r0, r1 = _ranges(start, end)
        if shown_figs != plots:
            problems.append(f"the shown tab has {shown_figs} figures by the layout, but Chromium shows {plots}")
        times, positions, per_move, first_r1, i, total, warm = [], [], [], None, 0, None, None
        while total is None or i < total:
            target = r1 if i % 2 == 0 else r0
            m = page.evaluate(bi.MOVE_JS, [target, TIMEOUT_MS])
            per_move.append({k: m[k] for k in ("ms", "changed", "canvas_changed", "reason")})
            if i == 0:
                warm = bi.warmups(m["ms"])
                total = warm + bi.moves(rows)
            if i >= warm:
                times.append(m["ms"])
                positions.append("R1" if target is r1 else "R0")
            if m["reason"]:
                problems.append(f"move {i}: {m['reason']} {m['late'][:3]}")
            if case in ("G", "P") and m["changed"] != m["plots"]:
                problems.append(f"move {i}: only {m['changed']} of {m['plots']} plots changed")
            state = page.evaluate(bi.STATE_JS)
            if target is r0 and not _same(state, at_load):
                problems.append(f"move {i}: back at the full range, the drawing differs from the one at load")
            if target is r1:
                if case in bi.NUMBER_CHECKED:
                    bad = _check_numbers(case, rows, page, r1)
                    if bad:
                        problems.append(f"move {i}: profiles differ from numpy: {bad[:3]}")
                if first_r1 is None:
                    first_r1 = state
                elif not _same(state, first_r1):
                    problems.append(f"move {i}: the drawing at the same cut differs from the first one")
            i += 1
        out.update(times=times, positions=positions, per_move=per_move, warm=warm)
        out["heap_moves"] = page.evaluate(bi.HEAP_JS)
        out["cpu"] = []
        if rows == max(ROWS):                    # the CPU profile at the largest size only (run time)
            cdp = page.context.new_cdp_session(page)
            cdp.send("Profiler.enable")
            cdp.send("Profiler.setSamplingInterval", {"interval": 200})
            cdp.send("Profiler.start")
            for k in range(bi.PROFILED):
                page.evaluate(bi.MOVE_JS, [r1 if (i + k) % 2 == 0 else r0, TIMEOUT_MS])
            out["cpu"] = bi.cpu_summary(cdp.send("Profiler.stop")["profile"])
    finally:
        ctx.close()
    return out


@pytest.mark.timeout(1800)
@pytest.mark.parametrize("rows", ROWS)
@pytest.mark.parametrize("case", CASES)
def test_chromium_slider_move(headless_session, case, rows):
    """Load, first computation and slider move until drawn again, in Chromium; the numbers checked after every move
    (G, P and N against numpy, every plot of G and P must change; every case: back at R0 the drawn values equal
    the ones at load exactly, and at R1 the first R1). An unsteady series is measured once more on a fresh page."""
    reason = bi.case_skip(case, rows)
    if reason:
        pytest.skip(reason)
    first = o = _measure_once(headless_session, case, rows)
    retried = False
    if not o["problems"] and bi.summary(o["times"], o["positions"])["status"] != "VALID":
        o, retried = _measure_once(headless_session, case, rows), True    # review condition C4
    info = RUN["pages"][(_page_name(case), rows)][1]
    r0, r1 = o["r0"], o["r1"]
    selected = {"R0": _selected(rows, r0), "R1": _selected(rows, r1)} if case in bi.NUMBER_CHECKED else None
    _record("chromium", case, rows, "load", [first["load_ms"]], {"page": info, "heap_mb": first["heap_load"]})
    _record("chromium", case, rows, "first", [first["first_ms"]])
    r = _record("chromium", case, rows, "move", o["times"],
                {"plots": o["plots"], "plots_without_y": o["novalue_plots"], "shown_columns": o["shown_columns"],
                 "warmups": o["warm"], "slider": o["slider"], "R0": r0, "R1": r1, "selected_rows": selected,
                 "positions": o["positions"], "per_move": o["per_move"], "heap_mb_after": o["heap_moves"],
                 "cpu": o["cpu"], "first_series": first["times"] if retried else None},
                positions=o["positions"])
    if retried:
        r["note"] = "measured twice on a fresh page, the first series was unsteady; " + r["note"]
    if o["problems"]:
        r["status"], r["note"] = "INVALID", "; ".join(o["problems"][:3])
    print(f"\nBENCHMARK chromium {case} {rows}: load {first['load_ms']:.0f} ms, first {first['first_ms']:.0f} ms, move "
          f"mean {r['mean_ms']:.1f} median {r['median_ms']:.1f} MAD {r['mad_ms']:.1f} ms, {r['n']} moves after "
          f"{o['warm']} warm-up, {o['plots']} plots ({o['novalue_plots']} without a y column), changed per move by "
          f"value/canvas {[(m['changed'], m['canvas_changed']) for m in o['per_move']]} ({r['status']}; {r['note']})")
    assert not o["errors"] and not first["errors"], (first["errors"] + o["errors"])[:3]
    assert not o["problems"], o["problems"][:3]


# =================================================================================================== Node
def _node_document(case: str, rows: int) -> Path:
    """The page's own document (the JSON Bokeh embeds in it), for the Node harness: the same models as in Chromium."""
    name = _page_name(case)
    out = _run_dir() / "pages" / f"{name}_{rows}{_suffix()}_document.json"
    if not out.exists():
        text = _page(case, rows).read_text(encoding="utf-8")
        m = re.search(r'<script type="application/json" id="[^"]*">\s*(.*?)\s*</script>', text, re.S)
        # Bokeh writes the document into the page with & < > escaped as HTML entities
        out.write_text(json.dumps(next(iter(json.loads(html.unescape(m.group(1))).values()))), encoding="utf-8")
    return out


@pytest.mark.timeout(1800)
@pytest.mark.parametrize("rows", ROWS)
@pytest.mark.parametrize("case", CASES)
def test_node_slider_move(node_session, case, rows):
    """The computation of a slider move in Node, with the page's own document (reported, never gated)."""
    reason = bi.case_skip(case, rows)
    if reason:
        pytest.skip(reason)
    if rows not in NODE_ROWS:
        pytest.skip(f"Node is measured at {NODE_ROWS} rows at this level (run time)")
    from .engine.node_session import decode
    r = node_session.request("new_doc", path=str(_node_document(case, rows)), timeout_s=600)
    assert r.get("ok") and not r.get("page_errors"), r

    def ev(code, arg=None):
        res = node_session.request("eval", code=code, arg=arg, timeout_s=600)
        assert res.get("ok") and not res.get("page_errors"), res
        return decode(res["result"])
    if case in bi.TAB:
        assert ev(bi.NODE_SHOW_TAB_JS, bi.TAB[case]) >= 0, f"no tab {bi.TAB[case]} in the document"
    start, end, _ = ev(bi.NODE_SLIDER_JS)
    r0, r1 = _ranges(start, end)
    first_ms = ev(bi.NODE_FIRST_JS)
    figures, columns = ev(bi.SHOWN_COUNT_JS)
    for attempt in (1, 2):                       # an unsteady series is measured once more (review condition C4)
        if attempt == 2:                         # ... on a fresh document, from the same state
            r = node_session.request("new_doc", path=str(_node_document(case, rows)), timeout_s=600)
            assert r.get("ok") and not r.get("page_errors"), r
            if case in bi.TAB:
                ev(bi.NODE_SHOW_TAB_JS, bi.TAB[case])
        first = ev(bi.NODE_MOVE_JS, [r1])
        warm = bi.warmups(first)
        n = warm + bi.moves(rows)
        times = [ev(bi.NODE_MOVE_JS, [r1 if i % 2 == 0 else r0]) for i in range(1, n)][warm - 1:]
        positions = ["R1" if i % 2 == 0 else "R0" for i in range(warm, n)]
        if bi.summary(times, positions)["status"] == "VALID":
            break
    changed = ev(bi.NODE_CHANGED_JS, [r1 if (n - 1) % 2 else r0])     # the other position than the last move's
    _record("node", case, rows, "first", [first_ms])
    s = _record("node", case, rows, "move", times, {"shown_figures": figures, "shown_columns": columns,
                                                    "warmups": warm, "columns_changed_in_a_move": changed,
                                                    "positions": positions}, positions=positions)
    if attempt == 2:
        s["note"] = "measured twice, the first series was unsteady; " + s["note"]
    if not changed:
        s["status"], s["note"] = "INVALID", "no shown column changed in a move: Node computed nothing"
    print(f"\nBENCHMARK node {case} {rows}: first {first_ms:.0f} ms, move mean {s['mean_ms']:.1f} median "
          f"{s['median_ms']:.1f} MAD {s['mad_ms']:.1f} ms, {s['n']} moves, {figures} figures, {columns} columns "
          f"({s['status']}; {s['note']})")


# =================================================================================================== self-checks
@pytest.mark.timeout(1800)
def test_self_checks_the_benchmark_can_fail(headless_session):
    """S1: a delay of 50 ms per profile computation trips the gate of pages without a grid, and the CPU summary names
    it. S2a: a paint held back for 300 ms makes the move at least 300 ms longer. S2b: a plot never drawn again makes
    the move INVALID instead of fast. S3: a move after which no plot changed gives no time, never 0 ms. All on P at
    the smallest size. S2c: on the template's 2-D tab, a canvas change of a plot the value check cannot see (no y
    column), put off by 300 ms, still ends the move. At SELF_CHECK_ROWS rows at most, at every level."""
    rows = min(min(ROWS), bi.SELF_CHECK_ROWS)
    ctx, page, errors, _ = _open_shown(headless_session, "P", rows)
    try:
        page.evaluate(bi.INSTALL_JS)
        start, end, _ = page.evaluate(bi.NODE_SLIDER_JS)
        r0, r1 = _ranges(start, end)
        unchanged = page.evaluate(bi.MOVE_JS, [r0, 10_000])    # the page is at R0: nothing changes

        def moves(n=12):
            return [page.evaluate(bi.MOVE_JS, [r1 if i % 2 == 0 else r0, 5000])["ms"] for i in range(n)][2:]
        plain = bi.summary(moves())
        page.evaluate("() => { window.__riBench.holdMs = 300; }")
        held = bi.summary(moves(6))
        page.evaluate("() => { window.__riBench.holdMs = 0; window.__riBench.freeze = window.__riBench.plots[0]; }")
        frozen = page.evaluate(bi.MOVE_JS, [r1, 3000])
        page.evaluate("() => { window.__riBench.freeze = null; }")
        page.evaluate(bi.MOVE_JS, [r0, TIMEOUT_MS])
        page.evaluate(bi.INJECT_DELAY_JS, 50)
        cdp = page.context.new_cdp_session(page)
        cdp.send("Profiler.enable")
        cdp.send("Profiler.start")
        delayed = bi.summary(moves())
        cpu = bi.cpu_summary(cdp.send("Profiler.stop")["profile"])
    finally:
        ctx.close()
    ctx, page, errors2, _ = _open_shown(headless_session, "TXY", rows)
    try:
        page.evaluate(bi.INSTALL_JS)
        start, end, _ = page.evaluate(bi.NODE_SLIDER_JS)
        t0, t1 = _ranges(start, end)
        page.evaluate(bi.MOVE_JS, [t1, TIMEOUT_MS])
        page.evaluate(bi.MOVE_JS, [t0, TIMEOUT_MS])
        page.evaluate(bi.DEFER_CANVAS_JS, 300)
        deferred = page.evaluate(bi.MOVE_JS, [t1, TIMEOUT_MS])
        deferred_at = page.evaluate("() => window.__riBench.deferredAt")
    finally:
        ctx.close()
    gate_ok, why = bi.plain_not_slower(delayed, plain)
    report = {"unchanged": unchanged, "plain": plain, "held_300ms": held, "frozen": frozen, "delayed_50ms": delayed,
              "gate": [gate_ok, why], "cpu_top": cpu[:3], "deferred_canvas": deferred, "deferred_at_ms": deferred_at}
    RUN["self_checks"] = report
    print("\nBENCHMARK self-checks " + json.dumps(report, default=str)[:1800])
    assert unchanged["ms"] != unchanged["ms"] and unchanged["reason"] == "no shown plot changed", f"S3: {unchanged}"
    assert not gate_ok, f"S1: the added delay did not trip the gate: {why}"
    assert any("__riBenchmarkInjectedDelay" in name for name, _, _ in cpu[:3]), f"S1: CPU summary {cpu[:3]}"
    # the hold replaces up to one frame the page would have waited anyway
    assert held["median_ms"] >= plain["median_ms"] + 300 - bi.FRAME_MS, f"S2a: held paint not measured: {held} vs {plain}"
    assert frozen["late"] and frozen["ms"] != frozen["ms"], f"S2b: a plot never drawn again was not caught: {frozen}"
    assert deferred_at is not None and deferred["ms"] >= deferred_at - 1, \
        f"S2c: the move ended at {deferred['ms']} ms, before the put-off canvas change at {deferred_at} ms"
    assert not errors and not errors2, (errors + errors2)[:3]
    RUN["self_checks_ok"] = True


# =================================================================================================== summary, gates
def test_summary_and_gates():
    """The results files, the projection to 10^7 rows, and the gates (see the module text)."""
    import importlib.metadata
    import bokeh
    versions = {"python": sys.version.split()[0], "bokeh": bokeh.__version__, "numpy": np.__version__,
                "playwright": importlib.metadata.version("playwright"), "chromium": RUN.get("chromium"),
                "node": bi.node_version()}
    env = bi.environment(versions)
    allowed, allowed_why = bi.baseline_allowed()
    date = time.strftime("%Y-%m-%d %H:%M")
    accepted = bi.read(bi.baseline_file())
    gates, projections, extra_lines = [], {}, []
    # the projection to 10^7 rows: per backend and case, the line through its smallest and largest size, and the
    # middle size on that line (linearity), for the median and for the mean (review C6)
    for backend in ("chromium", "node"):
        for case in CASES:
            a = sorted((r for r in RUN["results"] if (r["backend"], r["case"], r["measurement"]) == (backend, case, "move")
                        and r["rows"] != bi.TARGET_ROWS), key=lambda r: r["rows"])
            if len(a) >= 2:
                s1, s2 = a[0], a[-1]
                n1, n2 = s1["rows"], s2["rows"]
                med = bi.extrapolate(s1["median_ms"], n1, s2["median_ms"], n2)
                mean = bi.extrapolate(s1["mean_ms"], n1, s2["mean_ms"], n2)
                res = bi.frame_resolution(n1, n2) if backend == "chromium" else 0.0
                verdict = bi.target_verdict(med, mean, res)
                lin_med, note_med = bi.linearity([(r["rows"], r["median_ms"]) for r in a])
                lin_mean, _ = bi.linearity([(r["rows"], r["mean_ms"]) for r in a])
                if "INVALID" in [r["status"] for r in a] or not (lin_med and lin_mean):
                    verdict = "INCONCLUSIVE"
                projections[f"{backend} {case}"] = {"median": med, "mean": mean, "resolution_ms": res,
                                                    "verdict": verdict, "linearity": note_med,
                                                    "mean_linear": lin_mean}
                extra_lines.append({"backend": backend, "case": case, "rows": bi.TARGET_ROWS,
                                    "measurement": "move projected", "n": 0, "median_ms": med["projected_ms"],
                                    "mean_ms": mean["projected_ms"], "status": verdict, "shown_tab": bi.TAB.get(case, ""),
                                    "note": f"a {med['a_ms']:.1f} ms + b {1e6 * med['b_ms_per_row']:.2f} ms per 10^6 rows; "
                                            f"give or take {res:.0f} ms; {note_med}"})
                if case == "N" and backend == "chromium" and verdict != "PROJECTED BELOW TARGET":
                    gates.append(f"FAIL the 1-second target at 10^7 rows: {verdict}")
    # 10^7 run on demand: the measured value is gated directly for the new way
    for r in RUN["results"]:
        if r["rows"] == bi.TARGET_ROWS and r["case"] == "N" and r["backend"] == "chromium" and r["measurement"] == "move":
            if not max(r["median_ms"], r["mean_ms"]) < 1000 * bi.TARGET_SECONDS:
                gates.append(f"FAIL the 1-second target, measured at 10^7 rows: median {r['median_ms']:.0f} ms, "
                             f"mean {r['mean_ms']:.0f} ms")
    chromium_moves = [r for r in RUN["results"] if r["backend"] == "chromium" and r["measurement"] == "move"]
    # not slower than today (T1): the new way against today's grid, same run, in Chromium (D3a)
    for r in chromium_moves:
        if r["case"] == "N":
            old = next((o for o in chromium_moves if (o["case"], o["rows"]) == ("G", r["rows"])), None)
            if old:
                ok, why = bi.not_slower(r, old)
                gates.append(("PASS" if ok else "FAIL") + f" not slower than today, chromium {r['rows']}: {why}")
    # pages without a grid against the accepted alma2 baselines of the same method (C3: the first ever and the latest)
    if env["machine"].startswith("alma2"):
        for r in chromium_moves:
            if r["case"] not in bi.PAGES_WITHOUT_GRID:
                continue
            found = bi.baselines(accepted, env["machine"], "chromium", r["case"], r["rows"], "move", bi.method())
            if not found:
                gates.append(f"NOTE no accepted baseline yet for chromium {r['case']} {r['rows']} ({bi.method()[:7]})")
            for which, b in found.items():
                ok, why = bi.plain_not_slower(r, b)
                gates.append(("PASS" if ok else "FAIL") + f" page without a grid vs {which} baseline ({b['commit']}), "
                             f"chromium {r['case']} {r['rows']}: {why}")
    # Node's times are reported only (D3a): an unsteady Node result is shown INVALID, but does not stop the run
    invalid = [f"{r['backend']} {r['case']} {r['rows']} {r['measurement']}: {r['note']}"
               for r in RUN["results"] if r["status"] == "INVALID" and r["backend"] == "chromium"]
    node_invalid = [f"{r['case']} {r['rows']} {r['measurement']}: {r['note']}"
                    for r in RUN["results"] if r["status"] == "INVALID" and r["backend"] == "node"]
    failed = [g for g in gates if g.startswith("FAIL")]
    # a complete run measured every page and size it should have (C11): a run cut short, or narrowed with -k, is not
    missing = sorted(bi.expected_results(CASES, ROWS, NODE_ROWS)
                     - {(r["backend"], r["case"], r["rows"], r["measurement"]) for r in RUN["results"]})
    complete = (bool(RUN["results"]) and not invalid and not failed and not missing
                and RUN.get("self_checks_ok") is True)
    run_status = "COMPLETE" if complete else "INCOMPLETE"
    baseline = "yes" if allowed and complete else "no"
    common = {**env, "date": date, "baseline": baseline, "method": bi.method(), "run_status": run_status}
    lines = [{**common, **r} for r in RUN["results"]] + [{**common, **x} for x in extra_lines]
    path = bi.append(lines)
    if baseline == "yes":
        bi.append(lines, bi.baseline_file())
    RUN["load_average_end"] = bi.load_average()
    run = _run_dir()
    bi.write_json(run / "results.json", {"environment": env, "versions": versions, "method": bi.method(),
                                         "baseline": baseline, "baseline_reason": allowed_why, "run_status": run_status,
                                         "load_average": [RUN["load_average_start"], RUN["load_average_end"]],
                                         "results": RUN["results"], "projections": projections, "gates": gates,
                                         "invalid": invalid, "node_invalid": node_invalid, "missing": missing,
                                         "rules": bi.RULES,
                                         "self_checks": RUN.get("self_checks"),
                                         "pages": {f"{c} {n}": i for (c, n), (_, i) in RUN["pages"].items()}})
    text = [f"interaction benchmark {RUN['stamp']}: level {os.environ.get('RI_BENCHMARK_LEVEL', 'fast')}, sizes {ROWS}, "
            f"commit {env['commit']} ({env['branch']}), code {env['code_id']}, machine {env['machine']}, "
            f"run {run_status}, baseline {baseline} ({allowed_why})",
            f"  versions: {env['versions']}; processor {env['cpu']}, {env['cores']} cores; load "
            f"{RUN['load_average_start']} -> {RUN['load_average_end']}",
            f"  method: {bi.method()}",
            f"  rules: {bi.RULES}"]
    text += [f"  {r['backend']:8} {r['case']:4} {r['rows']:>8} {r['measurement']:6} n {r['n']:2}  mean "
             f"{r['mean_ms']:9.1f}  median {r['median_ms']:9.1f}  MAD {r['mad_ms']:7.1f} ms  {r['status']}"
             for r in RUN["results"]]
    text += [f"  projected to 10^7 rows, {k}: median {v['median']['projected_ms']:.0f} ms, mean "
             f"{v['mean']['projected_ms']:.0f} ms, give or take {v['resolution_ms']:.0f} ms: {v['verdict']}; "
             f"{v['linearity']}" for k, v in projections.items()]
    text += ["  gate: " + g for g in gates] + ["  INVALID/RETRY: " + i for i in invalid]
    text += ["  Node, reported only, INVALID: " + i for i in node_invalid]
    if missing:
        text += [f"  not measured in this run ({len(missing)}), so it cannot become a baseline: "
                 + ", ".join(" ".join(map(str, m)) for m in missing[:6])]
    if RUN.get("self_checks_ok") is not True:
        text += ["  the self-checks did not pass in this run: it cannot become a baseline"]
    (run / "summary.txt").write_text("\n".join(text) + "\n", encoding="utf-8")
    print("\n" + "\n".join(text) + f"\nresults file: {path}\nthis run: {run}"
          + (f"\naccepted baseline written to: {bi.baseline_file()}" if baseline == "yes" else ""))
    assert RUN["results"], "no measurement in this run"
    assert not invalid, "INVALID/RETRY: " + "; ".join(invalid[:3])
    assert not failed, failed
