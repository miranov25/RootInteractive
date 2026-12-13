"""PHASE_5_4 stage 1a, part 4: T38, the speed of a page with range controls - today's code first (Claude10.RI,
2026-12-13).

In plain words. The Architect's limit (A5, 2026-12-12): with the change, a page takes at most 1.5 times the time of the
start commit, for the median and for the 95th percentile. The protocol is fixed in dashboards/phase5_4_speed.py and
frozen now, before any timing of the change: the first test checks its checksum.

How it is used:
- at stage 1a, on alma2, at the start commit's code: the baseline. RI_PHASE5_4_SPEED_BASELINE=write writes it to
  headless/phase5_4_speed_baseline_alma2.tsv, only on alma2, with master's production code on disk, the protocol not
  overridden and every series complete;
- at stage 1b, on alma2, with the change: the same run; the last test compares it with the baseline file (by default
  headless/phase5_4_speed_baseline_alma2.tsv, or RI_PHASE5_4_SPEED_BASELINE=<file>), action by action, like with like.
  The actions with no old counterpart are compared with today's cut on the same column (P-D3) and also reported.
- RI_PHASE5_4_SPEED_ROWS=a,b / _CONTROLS=a,b / _TIMED=n shorten a run for a try; such a run is marked "overridden",
  is never a baseline and is never compared with the limit (that test is skipped).

Runs only with the benchmark marker and only when asked (like the PHASE_5_3 heavy tests), one process, this file only:
  RI_PHASE5_4_SPEED=1 python -m pytest -p no:cacheprovider -m benchmark_interaction -s <this file>
Results: test_logs/phase5_4_speed.tsv (one line per series) and test_logs/phase5_4_speed_<time>/samples.json. The
pages (up to 0.3 GB each) are deleted after their test, unless RI_PHASE5_4_SPEED_KEEP_PAGES=1.
"""
from __future__ import annotations

import csv
import json
import os
import socket
import time
from pathlib import Path

import pytest

from .dashboards import benchmark_interaction as bi
from .dashboards import phase5_4_speed as sp

pytestmark = [pytest.mark.benchmark_interaction, pytest.mark.xdist_group("benchmark_interaction")]

FROZEN_SHA256 = "8cb49e7c8f8909252f823d16203d6f91af1c20e02e70a1885304f6164c5bbc43"


def _ints(name, default):
    v = os.environ.get(name)
    return tuple(int(float(x)) for x in v.split(",")) if v else tuple(default)


ROWS = _ints("RI_PHASE5_4_SPEED_ROWS", sp.ROWS)
CONTROLS = _ints("RI_PHASE5_4_SPEED_CONTROLS", sp.CONTROLS)
TIMED = _ints("RI_PHASE5_4_SPEED_TIMED", [sp.TIMED])[0]
OVERRIDDEN = (ROWS, CONTROLS, TIMED) != (sp.ROWS, sp.CONTROLS, sp.TIMED)
RUN = {"stamp": time.strftime("%Y%m%d_%H%M%S"), "series": [], "load_average_start": bi.load_average()}
BASELINE_FILE = Path(__file__).with_name("phase5_4_speed_baseline_alma2.tsv")
COLUMNS = ["date", "commit", "branch", "code_id", "machine", "cpu", "chromium", "protocol", "overridden", "popups",
           "rows", "controls", "action", "n", "median_ms", "p95_ms", "mean_ms", "min_ms", "max_ms", "kept_rows",
           "heap_mib", "status", "note"]


@pytest.fixture(autouse=True)
def _only_when_asked(request):
    if "benchmark_interaction" not in (request.config.getoption("markexpr") or ""):
        pytest.skip("runs only when asked: RI_PHASE5_4_SPEED=1 python -m pytest -m benchmark_interaction <this file>")
    if os.environ.get("RI_PHASE5_4_SPEED") != "1":
        pytest.skip("the PHASE_5_4 speed protocol runs only when asked: RI_PHASE5_4_SPEED=1")


def _run_dir() -> Path:
    return bi.repo_root() / "test_logs" / f"phase5_4_speed_{RUN['stamp']}"


def _open(headless_session, path):
    from .test_headless_display import _open_browser_page
    t0 = time.perf_counter()
    ctx, page, errors = _open_browser_page(headless_session, path)
    page.wait_for_function("() => Bokeh.documents[0].is_idle", timeout=600_000)
    page.evaluate("() => new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r)))")
    RUN["chromium"] = headless_session.browser.version
    return ctx, page, errors, 1000 * (time.perf_counter() - t0)


def _series(rows, controls, action, values, kept=None, heap=None, popups=False, problems=()):
    s = sp.stats(values)
    complete = s["n"] == (sp.LOADS if action == "load" else TIMED * (2 if action == "on_off" else 1))
    status = "VALID" if complete and not problems else "INVALID"
    r = {"rows": rows, "controls": controls, "action": action, **s, "kept_rows": kept, "heap_mib": heap,
         "popups": popups, "status": status, "note": "; ".join(problems)[:300], "samples": list(values)}
    RUN["series"].append(r)
    return r


# ====================================================================================================== the tests
@pytest.mark.feature("FILTER.range")
def test_t38_the_protocol_is_frozen():
    """The protocol of dashboards/phase5_4_speed.py is the one frozen at stage 1a (before any timing of the change):
    a change of it changes this checksum, and so this test, visibly in the review."""
    assert sp.protocol_sha256() == FROZEN_SHA256, (
        f"the frozen speed protocol changed: {sp.protocol_sha256()} != {FROZEN_SHA256}")
    assert sp.within_limit({"median": 15.0, "p95": 30.0}, {"median": 10.0, "p95": 20.0})[0]
    assert not sp.within_limit({"median": 15.1, "p95": 30.0}, {"median": 10.0, "p95": 20.0})[0]
    assert not sp.within_limit({"median": 15.0, "p95": 30.1}, {"median": 10.0, "p95": 20.0})[0]
    assert sp.stats(range(1, 22))["p95"] == 20.0 and sp.stats(range(1, 22))["median"] == 11.0
    if os.environ.get("RI_PHASE5_4_SPEED_BASELINE") == "write":     # refused before the long run, not after it
        ok, why = _baseline_allowed(None)
        assert ok, f"this run cannot become the alma2 baseline: {why}"


@pytest.mark.feature("FILTER.range")
@pytest.mark.parametrize("controls", CONTROLS, ids=lambda c: f"{c}controls")
@pytest.mark.parametrize("rows", ROWS, ids=lambda r: f"{r}rows")
def test_t38_the_speed_of_a_page_with_range_controls(headless_session, rows, controls):
    """One page (N rows, C range controls): load 5 times on a fresh page, then on one page every timed sequence of
    the protocol, 2 warm-up and TIMED repeats. Every step must end drawn again, with no page error, and every
    sequence must bring the page back to its state at load (the rows kept)."""
    path = sp.build_page(_run_dir() / "pages" / f"speed_{rows}_{controls}.html", rows, controls)
    loads, heap, problems = [], None, []
    for k in range(sp.LOADS):
        ctx, page, errors, ms = _open(headless_session, path)
        try:
            loads.append(ms)
            if errors:
                problems.append(f"load {k}: page errors {errors[:2]}")
            if k == 0:
                heap = page.evaluate(bi.HEAP_JS)
        finally:
            ctx.close()
    _series(rows, controls, "load", loads, heap=heap, problems=problems)

    ctx, page, errors, _ = _open(headless_session, path)
    try:
        popups = page.evaluate(sp.HAS_POPUP_JS)
        plots = page.evaluate(bi.INSTALL_JS)
        assert plots == 3, f"{plots} drawn figures on the speed page, expected 3"
        kept0 = page.evaluate(sp.KEPT_JS)
        js = sp.action_js()
        times, kept, probs = {}, {}, {}
        for seq in sp.plan(popups):
            for rep in range(sp.WARMUP + TIMED):
                for name, step in seq:
                    m = page.evaluate(js, [step, sp.TIMEOUT_MS])
                    if m["reason"]:
                        probs.setdefault(name, []).append(f"repeat {rep}: {m['reason']} {m['late'][:2]}")
                    if rep >= sp.WARMUP:
                        times.setdefault(name, []).append(m["ms"])
                        if name != "back":
                            kept.setdefault(name, page.evaluate(sp.KEPT_JS))
                back = page.evaluate(sp.KEPT_JS)
                if back != kept0:
                    probs.setdefault(seq[0][0], []).append(f"repeat {rep}: {back} rows kept at the end, {kept0} at load")
        if errors:
            probs.setdefault("cut", []).append(f"page errors {errors[:2]}")
        for name, values in times.items():
            _series(rows, controls, name, values, kept=kept.get(name, kept0), popups=popups, problems=probs.get(name, []))
    finally:
        ctx.close()
        if os.environ.get("RI_PHASE5_4_SPEED_KEEP_PAGES") != "1":
            path.unlink(missing_ok=True)
    bad = [f"{r['action']}: {r['note']}" for r in RUN["series"]
           if r["rows"] == rows and r["controls"] == controls and r["status"] != "VALID" and r["action"] != "back"]
    assert not bad, f"{rows} rows, {controls} controls: " + " | ".join(bad)


@pytest.mark.feature("FILTER.range")
def test_t38_the_limit_against_the_start_commit():
    """The results of this run, written to test_logs/phase5_4_speed.tsv; at the start commit (no popups) they may
    become the alma2 baseline; with the change (popups) they are compared with the baseline: for each action, size
    and number of controls, median and 95th percentile at most 1.5 times the start commit's (A5)."""
    series = [r for r in RUN["series"] if r["action"] != "back"]
    assert series, "no speed series in this run (run the whole module)"
    rows_out = _write_results(series)
    popups = any(r["popups"] for r in series)
    mode = os.environ.get("RI_PHASE5_4_SPEED_BASELINE", "")
    if not popups:
        if mode == "write":
            ok, why = _baseline_allowed(series)
            assert ok, f"this run cannot become the alma2 baseline: {why}"
            _append(BASELINE_FILE, rows_out, fresh=True)
            print(f"RESULT the alma2 baseline written: {BASELINE_FILE} ({len(rows_out)} series)")
        else:
            print("RESULT the start commit's code measured (no popups): nothing to compare; "
                  "RI_PHASE5_4_SPEED_BASELINE=write makes it the alma2 baseline")
        return
    if OVERRIDDEN:
        pytest.skip("a shortened run (RI_PHASE5_4_SPEED_ROWS/_CONTROLS/_TIMED) is never compared with the limit")
    path = Path(mode) if mode and mode != "write" else BASELINE_FILE
    assert path.exists(), f"no baseline file {path}: run the start commit's baseline on alma2 first"
    with open(path, newline="") as f:
        base = {(int(r["rows"]), int(r["controls"]), r["action"]): r for r in csv.DictReader(f, delimiter="\t")}
    over, missing = [], []
    for r in series:
        old = base.get((r["rows"], r["controls"], sp.GATED[r["action"]]))
        if old is None:
            missing.append(f"{r['rows']}/{r['controls']}/{r['action']}")
            continue
        ok, text = sp.within_limit(r, {"median": float(old["median_ms"]), "p95": float(old["p95_ms"])})
        print(f"RESULT {r['rows']} rows {r['controls']} controls {r['action']:<20} {'OK  ' if ok else 'OVER'} {text}"
              f"  (kept {r['kept_rows']} rows, start commit {old['kept_rows']})")
        if not ok:
            over.append(f"{r['rows']}/{r['controls']}/{r['action']}: {text}")
    assert not missing, f"no start-commit series for {missing}"
    assert not over, f"over {sp.LIMIT} x the start commit: " + " | ".join(over)


# ===================================================================================================== the results
def _write_results(series) -> list:
    root = bi.repo_root()
    common = {"date": time.strftime("%Y-%m-%d %H:%M:%S"), "commit": bi._git("rev-parse", "--short", "HEAD", root=root),
              "branch": bi._git("rev-parse", "--abbrev-ref", "HEAD", root=root), "code_id": bi.code_id(root),
              "machine": bi.machine(), "cpu": bi.cpu_model(), "chromium": RUN.get("chromium", ""),
              "protocol": sp.protocol_sha256()[:12], "overridden": int(OVERRIDDEN)}
    out = []
    for r in series:
        line = dict(common, popups=int(bool(r["popups"])), **{k: r[k] for k in ("rows", "controls", "action", "n")},
                    median_ms=f"{r['median']:.1f}", p95_ms=f"{r['p95']:.1f}", mean_ms=f"{r['mean']:.1f}",
                    min_ms=f"{r['min']:.1f}", max_ms=f"{r['max']:.1f}", kept_rows=r["kept_rows"],
                    heap_mib="" if r["heap_mib"] is None else f"{r['heap_mib']:.0f}", status=r["status"],
                    note=r["note"].replace("\t", " "))
        out.append(line)
    _append(bi.repo_root() / "test_logs" / "phase5_4_speed.tsv", out)
    d = _run_dir()
    d.mkdir(parents=True, exist_ok=True)
    (d / "samples.json").write_text(json.dumps({"run": {k: v for k, v in RUN.items() if k != "series"},
                                                "series": series}, indent=1, default=str))
    for line in out:
        print("RESULT", "\t".join(str(line[c]) for c in ("rows", "controls", "action", "n", "median_ms", "p95_ms",
                                                          "kept_rows", "status")))
    return out


def _append(path: Path, lines, fresh=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    new = fresh or not path.exists()
    with open(path, "w" if fresh else "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS, delimiter="\t")
        if new:
            w.writeheader()
        w.writerows(lines)


def _baseline_allowed(series):
    host = socket.gethostname().split(".")[0]
    if not host.startswith("alma2"):
        return False, f"the machine is {host}, not alma2"
    if OVERRIDDEN:
        return False, "the protocol is overridden (RI_PHASE5_4_SPEED_ROWS/_CONTROLS/_TIMED)"
    if not bi.equals_master():
        return False, "the production code on disk is not master's"
    if series is None:                                              # before the run: the machine and the code only
        return True, ""
    want = {(n, c) for n in sp.ROWS for c in sp.CONTROLS}
    got = {(r["rows"], r["controls"]) for r in series if r["action"] == "cut"}
    if got != want:
        return False, f"not every page measured: {sorted(want - got)}"
    bad = [r["action"] for r in series if r["status"] != "VALID"]
    return (not bad), (f"invalid series: {bad}" if bad else "")
