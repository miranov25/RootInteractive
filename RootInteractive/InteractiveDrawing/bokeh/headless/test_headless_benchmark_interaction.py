"""The interaction benchmark (PHASE_5_3 stage 0): how fast a page answers a slider move, today's code first.

In plain words. Before any change to RootInteractive's code, this benchmark measures how long a page takes to answer
the user (the Architect's decision of 2026-11-29). A "slider move" is: the user changes a selection, and every figure
is computed and drawn again. Measured, for each page and size:
- in Chromium: the page load, the first computation, and a slider move until every changed figure is drawn again;
- in Node: the same slider move until every column drawn in the shown tab is recomputed (the computation alone;
  RootInteractive computes only the active tab, the Architect, 2026-12-01).
After one warm-up move, a move is timed 4 + 10^5/rows times, rounded (the Architect, 2026-12-01: fewer repeats where
one move takes longer): 6 at 5*10^4 rows, 5 up to 2*10^5, 4 above. Reported: mean, median and MAD (the median of the
absolute deviations from the median). At the largest size only, 2 more moves are taken with the CPU profiler, apart
from the timed ones (review condition C6), and summarized function by function.

The pages (dashboards/benchmark_pages.py): G, today's grid (16 cells x 5 groups, one histogram per cell); P, a plain
profile; T, the template with weights (the main use case, the Architect's decision of 2026-12-01); N, the new way,
skipped until PHASE_5_3 stage 2 builds it.

Sizes (the Architect, 2026-11-30 and 2026-12-01: three linearly spaced sizes, 10^7 projected, never run by default):
- fast, the default: 5*10^4, 10^5, 1.5*10^5 rows - did a change make a page slower?
- RI_BENCHMARK_LEVEL=critical, after a critical change and before a merge: 2*10^5, 6*10^5, 10^6 rows, Node at the
  smallest only - is the scaling linear, and the projection to 10^7 rows against the 1-second target;
- RI_BENCHMARK_LEVEL=1e7: 10^7 rows, on demand.
The line through the smallest and largest size is quoted at 10^7 rows; the middle size checks that the scaling is
linear (otherwise the projection is INCONCLUSIVE). RI_BENCHMARK_ROWS=a,b,c overrides the sizes.

Results: one line per result in test_logs/benchmark_interaction.tsv; this run's samples, CPU summaries and gates in
test_logs/benchmark_interaction_<time>/. RI_BENCHMARK_BASELINE=1 on alma2, with master's production code, marks the
run as a baseline (T2: the baseline is measured by this test). The gates are in the last test.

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
CASES = ["G", "P", "T", "N"]
TIMEOUT_MS = 120_000
RUN = {"stamp": time.strftime("%Y%m%d_%H%M%S"), "results": [], "pages": {}, "tables": {}}


@pytest.fixture(autouse=True)
def _only_as_its_own_target(request):
    if "benchmark_interaction" not in (request.config.getoption("markexpr") or ""):
        pytest.skip("the interaction benchmark runs only as its own target: ./run_tests.sh --target benchmark_interaction")


def _run_dir() -> Path:
    return bi.repo_root() / "test_logs" / f"benchmark_interaction_{RUN['stamp']}"


def _page(case: str, rows: int) -> Path:
    """Build the page once per run, in the run's folder."""
    key = (case, rows)
    if key not in RUN["pages"]:
        path = _run_dir() / "pages" / f"{case}_{rows}.html"
        t0 = time.perf_counter()
        info = bp.build_page(case, path, rows)
        info["build_s"] = round(time.perf_counter() - t0, 1)
        RUN["pages"][key] = (path, info)
    return RUN["pages"][key][0]


def _table(rows: int):
    if rows not in RUN["tables"]:
        RUN["tables"][rows] = bp.grid_table(rows)
    return RUN["tables"][rows]


def _record(backend, case, rows, measurement, values, extra=None):
    v = float(values[0])
    s = bi.summary(values) if len(values) > 1 else {"n": 1, "mean_ms": v, "median_ms": v, "mad_ms": 0.0,
                                                    "status": "VALID", "note": "one value"}
    r = {"backend": backend, "case": case, "rows": rows, "measurement": measurement, **s, "samples": list(values),
         **(extra or {})}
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
    """Review condition C5: after a move, every profile of G or P equals numpy on the selected rows."""
    got = page.evaluate(bi.PROFILE_MEANS_JS)
    want = bp.expected_profiles(case, _table(rows), cut)
    bad = []
    for (c, g), means in want.items():
        name = "h_1" if c is None else f"h{c}_1"
        arr = np.asarray(got[name], float)
        drawn = arr if c is None else arr[g * bp.NBINS_X:(g + 1) * bp.NBINS_X]
        ok = np.isclose(drawn, means, rtol=1e-9, atol=1e-12) | (np.isnan(drawn) & np.isnan(means))
        if not ok.all():
            bad.append((name, g, np.flatnonzero(~ok)[:3].tolist()))
    return bad


# =================================================================================================== Chromium
@pytest.mark.timeout(1800)
@pytest.mark.parametrize("rows", ROWS)
@pytest.mark.parametrize("case", CASES)
def test_chromium_slider_move(headless_session, case, rows):
    """Load, first computation and slider move until drawn again, in Chromium; the numbers checked after every move
    (G and P against numpy; every case: back at R0 the drawing equals the one at load exactly)."""
    if case == "N":
        pytest.skip("the new way (one 4-dimension histogram) exists only from PHASE_5_3 stage 2")
    from .test_headless_display import _open_browser_page
    path = _page(case, rows)
    t0 = time.perf_counter()
    ctx, page, errors = _open_browser_page(headless_session, path)
    try:
        page.wait_for_function("() => Bokeh.documents[0].is_idle", timeout=600_000)
        page.evaluate("() => new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r)))")
        load_ms = 1000 * (time.perf_counter() - t0)
        plots = page.evaluate(bi.INSTALL_JS)
        assert plots > 0, "no drawn plot found on the page"
        at_load = page.evaluate(bi.STATE_JS)
        # the renderers the Node move reads (the shown tab, by the layout) are exactly those Chromium draws
        shown = page.evaluate(bi.SHOWN_COUNT_JS)
        drawn = page.evaluate("() => window.__riBench.plots.reduce((a, p) => a + p.checks.length, 0)")
        first_ms = page.evaluate(bi.FIRST_JS)
        start, end, _ = page.evaluate(bi.NODE_SLIDER_JS)
        r0, r1 = _ranges(start, end)
        problems, first_r1, retried = [], None, False
        if shown != drawn:
            problems.append(f"the shown tab has {shown} drawn columns by the layout, but Chromium draws {drawn}")
        for attempt in (1, 2):                   # an unsteady series is measured once more (review condition C4)
            times = []
            for i in range(bi.WARMUP + bi.moves(rows)):
                target = r1 if i % 2 == 0 else r0
                m = page.evaluate(bi.MOVE_JS, [target, TIMEOUT_MS])
                if i >= bi.WARMUP:
                    times.append(m["ms"])
                if m["late"]:
                    problems.append(f"move {i}: not drawn again within {TIMEOUT_MS} ms: {m['late'][:3]}")
                state = page.evaluate(bi.STATE_JS)
                if target is r0 and not _same(state, at_load):
                    problems.append(f"move {i}: back at the full range, the drawing differs from the one at load")
                if target is r1:
                    if case in ("G", "P"):
                        bad = _check_numbers(case, rows, page, r1)
                        if bad:
                            problems.append(f"move {i}: profiles differ from numpy: {bad[:3]}")
                    if first_r1 is None:
                        first_r1 = state
                    elif not _same(state, first_r1):
                        problems.append(f"move {i}: the drawing at the same cut differs from the first one")
            if problems or bi.summary(times)["status"] == "VALID":
                break
            retried = True
        cpu = []
        if rows == max(ROWS):                    # the CPU profile at the largest size only (run time)
            cdp = page.context.new_cdp_session(page)
            cdp.send("Profiler.enable")
            cdp.send("Profiler.setSamplingInterval", {"interval": 200})
            cdp.send("Profiler.start")
            for i in range(bi.PROFILED):
                page.evaluate(bi.MOVE_JS, [r1 if i % 2 == 0 else r0, TIMEOUT_MS])
            cpu = bi.cpu_summary(cdp.send("Profiler.stop")["profile"])
    finally:
        ctx.close()
    info = RUN["pages"][(case, rows)][1]
    _record("chromium", case, rows, "load", [load_ms], {"page": info})
    _record("chromium", case, rows, "first", [first_ms])
    r = _record("chromium", case, rows, "move", times, {"plots": plots, "drawn_columns": drawn, "cpu": cpu})
    if retried:
        r["note"] = "measured twice, the first series was unsteady; " + r["note"]
    if problems:
        r["status"], r["note"] = "INVALID", "; ".join(problems[:3])
    print(f"\nBENCHMARK chromium {case} {rows}: load {load_ms:.0f} ms, first {first_ms:.0f} ms, move mean "
          f"{r['mean_ms']:.1f} median {r['median_ms']:.1f} MAD {r['mad_ms']:.1f} ms, {r['n']} moves "
          f"({r['status']}; {r['note']})")
    assert not errors, errors[:3]
    assert not problems, problems[:3]


# =================================================================================================== Node
def _node_document(case: str, rows: int) -> Path:
    """The page's own document (the JSON Bokeh embeds in it), for the Node harness: the same models as in Chromium."""
    out = _run_dir() / "pages" / f"{case}_{rows}_document.json"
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
    """The computation of a slider move in Node, with the page's own document."""
    if case == "N":
        pytest.skip("the new way (one 4-dimension histogram) exists only from PHASE_5_3 stage 2")
    if rows not in NODE_ROWS:
        pytest.skip(f"Node is measured at {NODE_ROWS} rows at this level (run time)")
    from .engine.node_session import decode
    r = node_session.request("new_doc", path=str(_node_document(case, rows)), timeout_s=600)
    assert r.get("ok") and not r.get("page_errors"), r

    def ev(code, arg=None):
        res = node_session.request("eval", code=code, arg=arg, timeout_s=600)
        assert res.get("ok") and not res.get("page_errors"), res
        return decode(res["result"])
    start, end, _ = ev(bi.NODE_SLIDER_JS)
    r0, r1 = _ranges(start, end)
    first_ms = ev(bi.NODE_FIRST_JS)
    columns = ev(bi.SHOWN_COUNT_JS)
    for attempt in (1, 2):                       # an unsteady series is measured once more (review condition C4)
        times = [ev(bi.NODE_MOVE_JS, [r1 if i % 2 == 0 else r0])
                 for i in range(bi.WARMUP + bi.moves(rows))][bi.WARMUP:]
        if bi.summary(times)["status"] == "VALID":
            break
    _record("node", case, rows, "first", [first_ms])
    s = _record("node", case, rows, "move", times, {"drawn_columns": columns})
    if attempt == 2:
        s["note"] = "measured twice, the first series was unsteady; " + s["note"]
    print(f"\nBENCHMARK node {case} {rows}: first {first_ms:.0f} ms, move mean {s['mean_ms']:.1f} median "
          f"{s['median_ms']:.1f} MAD {s['mad_ms']:.1f} ms, {s['n']} moves, {columns} columns "
          f"({s['status']}; {s['note']})")


# =================================================================================================== self-checks
@pytest.mark.timeout(1800)
def test_self_checks_the_benchmark_can_fail(headless_session):
    """S1: a delay of 50 ms per profile computation trips the gate of pages without a grid, and the CPU summary names
    it. S2a: a paint held back for 300 ms makes the move at least 300 ms longer. S2b: a plot never drawn again makes
    the move INVALID instead of fast. All on P at the smallest size."""
    from .test_headless_display import _open_browser_page
    rows = min(ROWS)
    ctx, page, errors = _open_browser_page(headless_session, _page("P", rows))
    try:
        page.evaluate(bi.INSTALL_JS)
        start, end, _ = page.evaluate(bi.NODE_SLIDER_JS)
        r0, r1 = _ranges(start, end)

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
    gate_ok, why = bi.plain_not_slower(delayed, plain)
    report = {"plain": plain, "held_300ms": held, "frozen": frozen, "delayed_50ms": delayed, "gate": [gate_ok, why],
              "cpu_top": cpu[:3]}
    RUN["self_checks"] = report
    print("\nBENCHMARK self-checks " + json.dumps(report, default=str)[:1500])
    assert not gate_ok, f"S1: the added delay did not trip the gate: {why}"
    assert any("__riBenchmarkInjectedDelay" in name for name, _, _ in cpu[:3]), f"S1: CPU summary {cpu[:3]}"
    # the hold replaces up to one frame the page would have waited anyway
    assert held["median_ms"] >= plain["median_ms"] + 300 - bi.FRAME_MS, f"S2a: held paint not measured: {held} vs {plain}"
    assert frozen["late"] and frozen["ms"] != frozen["ms"], f"S2b: a plot never drawn again was not caught: {frozen}"
    assert not errors, errors[:3]


# =================================================================================================== summary, gates
def test_summary_and_gates():
    """The results file, the projection to 10^7 rows, and the gates (see the module text)."""
    import bokeh
    env = bi.environment({"python": sys.version.split()[0], "bokeh": bokeh.__version__, "numpy": np.__version__})
    baseline = "yes" if (os.environ.get("RI_BENCHMARK_BASELINE") == "1" and env["machine"].startswith("alma2")
                         and bi.equals_master()) else "no"
    date = time.strftime("%Y-%m-%d %H:%M")
    history = bi.read()
    lines, gates = [], []
    for r in RUN["results"]:
        lines.append({**env, "date": date, "baseline": baseline, **r, "rows": r["rows"]})
    # the projection to 10^7 rows: per backend and case, the line through its smallest and largest size, and the
    # middle size on that line (linearity)
    projections = {}
    for backend in ("chromium", "node"):
        for case in CASES:
            a = sorted((r for r in RUN["results"] if (r["backend"], r["case"], r["measurement"]) == (backend, case, "move")
                        and r["rows"] != bi.TARGET_ROWS), key=lambda r: r["rows"])
            if len(a) >= 2:
                s1, s2 = a[0], a[-1]
                n1, n2 = s1["rows"], s2["rows"]
                med = bi.extrapolate(s1["median_ms"], n1, s2["median_ms"], n2)
                mean = bi.extrapolate(s1["mean_ms"], n1, s2["mean_ms"], n2)
                verdict = bi.target_verdict(med, mean)
                linear, lin_note = bi.linearity([(r["rows"], r["median_ms"]) for r in a])
                if "INVALID" in [r["status"] for r in a] or not linear:
                    verdict = "INCONCLUSIVE"
                projections[f"{backend} {case}"] = {"median": med, "mean": mean, "verdict": verdict,
                                                    "linearity": lin_note}
                lines.append({**env, "date": date, "baseline": baseline, "backend": backend, "case": case,
                              "rows": bi.TARGET_ROWS, "measurement": "move projected", "n": 0,
                              "median_ms": med["projected_ms"], "mean_ms": mean["projected_ms"], "status": verdict,
                              "note": f"a {med['a_ms']:.1f} ms + b {1e6 * med['b_ms_per_row']:.2f} ms per 10^6 rows; "
                                      f"{lin_note}"})
                if case == "N" and backend == "chromium" and verdict != "PROJECTED BELOW TARGET":
                    gates.append(f"FAIL the 1-second target at 10^7 rows: {verdict}")
    # 10^7 run on demand: the measured value is gated directly for the new way
    for r in RUN["results"]:
        if r["rows"] == bi.TARGET_ROWS and r["case"] == "N" and r["backend"] == "chromium" and r["measurement"] == "move":
            if not max(r["median_ms"], r["mean_ms"]) < 1000 * bi.TARGET_SECONDS:
                gates.append(f"FAIL the 1-second target, measured at 10^7 rows: median {r['median_ms']:.0f} ms, "
                             f"mean {r['mean_ms']:.0f} ms")
    # not slower than today (T1): the new way against today's grid, same run
    for r in RUN["results"]:
        if r["case"] == "N" and r["measurement"] == "move":
            old = next((o for o in RUN["results"] if (o["backend"], o["case"], o["rows"], o["measurement"])
                        == (r["backend"], "G", r["rows"], "move")), None)
            if old:
                ok, why = bi.not_slower(r, old)
                gates.append(("PASS" if ok else "FAIL") + f" not slower than today, {r['backend']} {r['rows']}: {why}")
    # pages without a grid against the alma2 baselines (C3: the first ever and the latest)
    for r in RUN["results"]:
        if r["case"] == "P" and r["measurement"] == "move" and env["machine"].startswith("alma2"):
            for which, b in bi.baselines(history, env["machine"], r["backend"], "P", r["rows"], "move").items():
                ok, why = bi.plain_not_slower(r, b)
                gates.append(("PASS" if ok else "FAIL") + f" plain page vs {which} baseline ({b['commit']}), "
                             f"{r['backend']} {r['rows']}: {why}")
    invalid = [f"{r['backend']} {r['case']} {r['rows']} {r['measurement']}: {r['note']}"
               for r in RUN["results"] if r["status"] == "INVALID"]
    path = bi.append(lines)
    run = _run_dir()
    bi.write_json(run / "results.json", {"environment": env, "baseline": baseline, "results": RUN["results"],
                                         "projections": projections, "gates": gates, "invalid": invalid,
                                         "self_checks": RUN.get("self_checks"),
                                         "pages": {f"{c} {n}": i for (c, n), (_, i) in RUN["pages"].items()}})
    text = [f"interaction benchmark {RUN['stamp']}: level {os.environ.get('RI_BENCHMARK_LEVEL', 'fast')}, sizes {ROWS}, "
            f"commit {env['commit']} ({env['branch']}), machine {env['machine']}, baseline {baseline}"]
    text += [f"  {r['backend']:8} {r['case']} {r['rows']:>8} {r['measurement']:6} n {r['n']:2}  mean "
             f"{r['mean_ms']:9.1f}  median {r['median_ms']:9.1f}  MAD {r['mad_ms']:7.1f} ms  {r['status']}"
             for r in RUN["results"]]
    text += [f"  projected to 10^7 rows, {k}: median {v['median']['projected_ms']:.0f} ms, mean "
             f"{v['mean']['projected_ms']:.0f} ms: {v['verdict']}; {v['linearity']}" for k, v in projections.items()]
    text += ["  gate: " + g for g in gates] + ["  INVALID/RETRY: " + i for i in invalid]
    (run / "summary.txt").write_text("\n".join(text) + "\n", encoding="utf-8")
    print("\n" + "\n".join(text) + f"\nresults file: {path}\nthis run: {run}")
    assert RUN["results"], "no measurement in this run"
    assert not invalid, "INVALID/RETRY: " + "; ".join(invalid[:3])
    assert not [g for g in gates if g.startswith("FAIL")], [g for g in gates if g.startswith("FAIL")]
