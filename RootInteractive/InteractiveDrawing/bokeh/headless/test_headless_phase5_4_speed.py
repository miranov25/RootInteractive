"""PHASE_5_4 T38: the speed of pages with range controls, the start commit and the stage in the same run (Claude10.RI,
2026-12-13; version 3 of 2026-12-15, after the review of stage 1a v0.2; version 4 of 2026-12-17, after the review
of stage 1b v0.1: four matched pages, 3 loads, and a progress line after each page).

In plain words. The Architect's limit (A5): with the change a page takes at most 1.5 times the time of the start
commit, in the median and in the 95th percentile; one valid complete measurement decides (decision of 2026-12-14,
option c). The protocol is dashboards/phase5_4_speed.py; this driver and every file the measurement executes are
frozen (test_headless_phase5_4_speed_gate.py holds their SHA-256).

How it runs (one process, this file only, only when asked):
  RI_PHASE5_4_SPEED=1 RI_PHASE5_4_SPEED_MODE=candidate RI_PHASE5_4_START_TREE=<clean checkout of d9e530c> \\
      python -m pytest -p no:cacheprovider -m benchmark_interaction -s <this file>
- first a short preflight: the start tree is checked (the clean merge d9e530c: phase5_4_start_tree.problems) and
  one small page is built by each code and opened (review D04);
- mode "candidate" (stage 1b, on alma2): each page is built by the start tree and by the code under test and both
  are timed in this browser, in turn; the last test checks the start tree again and applies the gate;
- mode "diagnostic" (the default): what is at hand is timed and reported; never compared with the limit.
RI_PHASE5_4_SPEED_ROWS=a,b / _CONTROLS=a,b / _TIMED=n shorten a run for a try; such a run is "overridden" and never
passes the gate.
Results: test_logs/phase5_4_speed.tsv (one line per series) and test_logs/phase5_4_speed_<time>/samples.json; the
committed baseline of 2026-12-14 (phase5_4_speed_baseline_alma2.tsv) is reported beside the start commit's numbers as
the drift since then, for information. The pages (up to 0.3 GB) are deleted after use unless
RI_PHASE5_4_SPEED_KEEP_PAGES=1.
"""
from __future__ import annotations

import csv
import json
import os
import platform
import socket
import subprocess
import time
from pathlib import Path

import pytest

from .dashboards import benchmark_interaction as bi
from .dashboards import phase5_4_speed as sp
from .dashboards import phase5_4_start_tree as ST

pytestmark = [pytest.mark.benchmark_interaction, pytest.mark.xdist_group("benchmark_interaction")]


def _ints(name, default):
    v = os.environ.get(name)
    return tuple(int(float(x)) for x in v.split(",")) if v else tuple(default)


ROWS = _ints("RI_PHASE5_4_SPEED_ROWS", sp.ROWS)
CONTROLS = _ints("RI_PHASE5_4_SPEED_CONTROLS", sp.CONTROLS)
TIMED = _ints("RI_PHASE5_4_SPEED_TIMED", [sp.TIMED])[0]
OVERRIDDEN = (ROWS, CONTROLS, TIMED) != (sp.ROWS, sp.CONTROLS, sp.TIMED)
MODE = os.environ.get("RI_PHASE5_4_SPEED_MODE", "diagnostic")
BIG = max(ROWS)
if OVERRIDDEN:            # a try: every combination asked for, and the calibration page
    PAGES = [("synthetic", r, c) for r in ROWS for c in CONTROLS] + [("calibration", BIG, None)]
    DEFAULT_PAGES = [("synthetic", BIG, max(CONTROLS))]
else:
    PAGES, DEFAULT_PAGES = sp.pages(), list(sp.DEFAULT_PAGES)
T0 = time.time()


def _progress(what: str, out: list) -> None:
    """Review H07 and the Architect's rule of 2026-12-15: a line as soon as a page is measured - each series with its
    median and 95th percentile, the time since the start of the run, and the pages left."""
    done = sum(1 for r in RUN["series"] if r["action"] == "load")
    total = 2 * len(PAGES) + len(DEFAULT_PAGES) - sum(1 for k, _, _ in PAGES if k == "known_answer")
    for r in out:
        print(f"\nPROGRESS {r['role']:7s} {r['page']:22s} {r['action']:13s} n={r['n']:2d} median {r['median']:8.1f} "
              f"p95 {r['p95']:8.1f} ms  {r['status']}", end="")
    print(f"\nPROGRESS {what}: {done} of {total} page runs done, {time.time() - T0:.0f} s since the start", flush=True)
RUN = {"stamp": time.strftime("%Y%m%d_%H%M%S"), "series": [], "start_versions": None}
BASELINE_FILE = Path(__file__).with_name("phase5_4_speed_baseline_alma2.tsv")
COLUMNS = ["date", "commit", "machine", "cpu", "chromium", "protocol", "mode", "overridden", "role", "page", "action",
           "n", "median_ms", "p95_ms", "mean_ms", "min_ms", "max_ms", "kept_rows", "mem_load_retained_mib",
           "mem_end_scratch_mib", "mem_end_retained_mib", "status", "note"]


@pytest.fixture(autouse=True)
def _only_when_asked(request):
    if "benchmark_interaction" not in (request.config.getoption("markexpr") or ""):
        pytest.skip("runs only when asked: RI_PHASE5_4_SPEED=1 python -m pytest -m benchmark_interaction <this file>")
    if os.environ.get("RI_PHASE5_4_SPEED") != "1":
        pytest.skip("the PHASE_5_4 speed protocol runs only when asked: RI_PHASE5_4_SPEED=1")


def _run_dir() -> Path:
    return bi.repo_root() / "test_logs" / f"phase5_4_speed_{RUN['stamp']}"


def _settle(page):
    page.wait_for_function("() => Bokeh.documents[0].is_idle", timeout=600_000)
    page.evaluate("() => new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r)))")


def _open(headless_session, path):
    t0 = time.perf_counter()
    ctx, page, errors = sp.open_page(headless_session, path)
    _settle(page)
    RUN["chromium"] = headless_session.browser.version
    return ctx, page, errors, 1000 * (time.perf_counter() - t0)


def _build(role: str, kind: str, rows: int, controls, mode: str) -> dict:
    path = _run_dir() / "pages" / f"{role}_{mode}_{kind}_{rows}_{controls or 0}.html"
    path.parent.mkdir(parents=True, exist_ok=True)
    tree = ST.start_tree()                    # checked: the clean merge d9e530c, or refused before building
    if role == "start" and tree is not None:
        out = ST.build_with(tree, Path(sp.__file__), "build",
                            {"path": str(path), "kind": kind, "rows": rows, "controls": controls, "mode": mode},
                            full=True)
        RUN["start_versions"] = out["versions"]
        return out["result"]
    return sp.build(str(path), kind, rows, controls, mode)


def _measure(headless_session, role, kind, rows, controls, mode) -> list:
    """One page: build, load 5 times, then every timed sequence; the rows and figures of every load and of every
    repeat of every step checked against numpy (outside the timing); the memory after load and at the end."""
    built = _build(role, kind, rows, controls, mode)
    path, key, stage = Path(built["path"]), sp.page_key(kind, rows, controls), role != "start"
    if stage and not built["supports_missing"] and mode == "matched":
        raise AssertionError(f"{key}: the code under test has no setting `missing`: not a stage build")
    loads, problems, mem = [], [], {}
    at_load = sp.Model(kind, rows, controls, stage, mode)
    try:
        for k in range(sp.LOADS):
            ctx, page, errors, ms = _open(headless_session, path)
            try:
                loads.append(ms)
                if errors:
                    problems.append(f"load {k}: page errors {errors[:2]}")
                bad = sp.check(page.evaluate, at_load, kind)
                if bad:
                    problems.append(f"load {k}: {bad}")
                if k == 0:
                    mem["load_retained"] = sp.memory_mib(ctx.new_cdp_session(page), collect=True)
            finally:
                ctx.close()
        ctx, page, errors, _ = _open(headless_session, path)
        try:
            popups = page.evaluate(sp.POPUPS_JS)
            if kind == "known_answer":           # its first tab is the Explanation: show the histograms
                page.evaluate(bi.NODE_SHOW_TAB_JS, "Histograms")
                _settle(page)
            page.evaluate(bi.INSTALL_JS)
            model = sp.Model(kind, rows, controls, stage, mode)
            times, probs, kept = sp.run_plan(page.evaluate, model, kind, stage, mode, TIMED)
            cdp = ctx.new_cdp_session(page)
            mem["end_scratch"] = sp.memory_mib(cdp, collect=False)
            mem["end_retained"] = sp.memory_mib(cdp, collect=True)
            if errors:
                probs.setdefault("cut", []).append(f"page errors {errors[:2]}")
        finally:
            ctx.close()
    finally:
        if os.environ.get("RI_PHASE5_4_SPEED_KEEP_PAGES") != "1":
            path.unlink(missing_ok=True)
    as_role = role if mode == "matched" else "default"
    out = [_series(as_role, key, "load", loads, problems, popups, at_load.count(), mem)]
    for name, values in times.items():
        if name != "back":
            out.append(_series(as_role, key, name, values, probs.get(name, []) + probs.get("back", []), popups,
                               kept.get(name), mem))
    return out


def _series(role, page, action, values, problems, popups, kept, mem) -> dict:
    s = sp.stats(values)
    complete = s["n"] == (sp.LOADS if action == "load" else TIMED)
    r = {"role": role, "page": page, "action": action, **s, "samples": list(values), "popups": popups,
         "kept_rows": kept, "mem": dict(mem), "status": "VALID" if complete and not problems else "INVALID",
         "note": "; ".join(problems)[:400]}
    RUN["series"].append(r)
    return r


def _versions() -> dict:
    import bokeh
    import numpy
    import pandas
    try:
        node = subprocess.run(["node", "--version"], capture_output=True, text=True, timeout=20).stdout.strip()
    except Exception:                                            # noqa: BLE001 - recorded as missing
        node = ""
    return {"python": platform.python_version(), "numpy": numpy.__version__, "pandas": pandas.__version__,
            "bokeh": bokeh.__version__, "chromium": RUN.get("chromium", ""), "node": node}


def _candidate() -> dict:
    """The code under test: its git HEAD, whether its tracked files are unchanged, its production fingerprint."""
    root = bi.repo_root()
    ident = ST.identity(root)
    return {"head": ident["head"], "clean": ident["clean"], "changed": ident["changed"],
            "production": ident["production"]}


# ====================================================================================================== the tests
@pytest.mark.feature("FILTER.range")
def test_t38_preflight_the_start_tree_and_one_small_page(headless_session):
    """Before any timing (review D04): the start tree is the clean merge d9e530c (refused otherwise, before anything
    is built), and one small synthetic page built by it and one by the code under test both open and select numpy's
    rows."""
    tree = ST.start_tree()
    if tree is None:
        if MODE == "candidate":
            raise AssertionError(f"a candidate run needs the start tree ({ST.ENV})")
        pytest.skip(f"no start tree ({ST.ENV} not set): a diagnostic run times the code at hand only")
    RUN["start_before"] = dict(ST.checked_identity())
    for role in ("start", "stage") if sp.supports_missing() else ("start",):
        built = _build(role, "synthetic", 2000, 5, "matched")
        path = Path(built["path"])
        ctx, page, errors, _ = _open(headless_session, path)
        try:
            bad = sp.check(page.evaluate, sp.Model("synthetic", 2000, 5, role != "start", "matched"), "synthetic")
            assert not errors and not bad, f"{role}: errors {errors[:2]}; {bad}"
        finally:
            ctx.close()
            path.unlink(missing_ok=True)
    print("RESULT PREFLIGHT the start tree", RUN["start_before"]["head"][:12], "clean; small pages OK")


@pytest.mark.feature("FILTER.range")
@pytest.mark.parametrize("kind,rows,controls", PAGES, ids=[sp.page_key(*p) for p in PAGES])
def test_t38_the_start_commit_and_the_stage_on_one_page(headless_session, kind, rows, controls):
    """One page of the protocol, built by the start tree and by the code under test (matched: −∅ in the stage), timed
    in this browser, the start commit first on even pages and the stage first on odd ones. The known-answer page is
    timed for the stage only: the start commit cannot draw it. Every load's and every step's rows and figures are
    numpy's."""
    roles = []
    if kind != "known_answer" and (ST.start_tree() is not None or not sp.supports_missing()):
        roles.append("start")                  # the start tree, or this code when it is the start commit's
    if sp.supports_missing():
        roles.append("stage")
    if PAGES.index((kind, rows, controls)) % 2:
        roles.reverse()
    if MODE == "candidate" and "start" not in roles and kind != "known_answer":
        raise AssertionError(f"a candidate run needs the start tree ({ST.ENV})")
    out = []
    for role in roles:
        got = _measure(headless_session, role, kind, rows, controls, "matched")
        _progress(f"{role} {sp.page_key(kind, rows, controls)}", got)
        out += got
    bad = [f"{r['role']} {r['action']}: {r['note']}" for r in out if r["status"] != "VALID"]
    assert not bad, f"{sp.page_key(kind, rows, controls)}: " + " | ".join(bad)


@pytest.mark.feature("FILTER.range")
@pytest.mark.parametrize("kind,rows,controls", DEFAULT_PAGES, ids=[sp.page_key(*p) for p in DEFAULT_PAGES])
def test_t38_the_default_keep_missing_on_one_page(headless_session, kind, rows, controls):
    """The stage's default (+∅, no page-wide setting) on the synthetic page: load, cut and reset, timed and reported,
    never gated (its extra rows are intended, decision 3 of 2026-12-13). Every step's rows are numpy's."""
    if not sp.supports_missing():
        pytest.skip("the code under test has no +∅ (it is the start commit's)")
    out = _measure(headless_session, "stage", kind, rows, controls, "default")
    _progress(f"default {sp.page_key(kind, rows, controls)}", out)
    bad = [f"{r['action']}: {r['note']}" for r in out if r["status"] != "VALID"]
    assert not bad, f"{sp.page_key(kind, rows, controls)} (+∅): " + " | ".join(bad)


@pytest.mark.feature("FILTER.range")
def test_t38_the_limit_against_the_start_commit():
    """The results of this run, written out; in a candidate run, the gate: complete, valid, the frozen protocol, the
    start tree checked again (the clean merge d9e530c, unchanged since the preflight), the code under test identified,
    the versions recorded, on alma2, and each matched stage action within 1.5 times the start commit's."""
    from .test_headless_phase5_4_speed_gate import FROZEN_SHA256
    assert RUN["series"], "no speed series in this run (run the whole file in one process)"
    tree = ST.start_tree()
    meta = {"mode": MODE, "overridden": OVERRIDDEN, "protocol": sp.protocol_digest(),
            "host": socket.gethostname().split(".")[0],
            "processes": 1 if not os.environ.get("PYTEST_XDIST_WORKER") else 2,
            "versions": _versions(), "start_versions": RUN["start_versions"], "candidate": _candidate(),
            "start_before": RUN.get("start_before"), "start_after": ST.identity(tree) if tree else None}
    _write_results(meta)
    _drift()
    if MODE != "candidate":
        print("RESULT a diagnostic run: reported, not compared with the limit")
        return
    problems = sp.gate(RUN["series"], meta, FROZEN_SHA256)
    for p in problems:
        print("RESULT GATE", p)
    assert not problems, f"{len(problems)} problems; first: " + " | ".join(problems[:5])
    print("RESULT GATE passed: every matched action within 1.5 x the start commit")


# ===================================================================================================== the results
def _git(tree, *args) -> str:
    try:
        return subprocess.run(["git", "-C", str(tree), *args], capture_output=True, text=True, timeout=20).stdout.strip()
    except Exception:                                            # noqa: BLE001 - information only
        return ""


def _mib(v):
    return "" if v is None else f"{v:.0f}"


def _write_results(meta) -> None:
    root = bi.repo_root()
    common = {"date": time.strftime("%Y-%m-%d %H:%M:%S"), "commit": _git(root, "rev-parse", "--short", "HEAD"),
              "machine": bi.machine(), "cpu": bi.cpu_model(), "chromium": RUN.get("chromium", ""),
              "protocol": meta["protocol"][:12], "mode": meta["mode"], "overridden": int(bool(meta["overridden"]))}
    lines = []
    for r in RUN["series"]:
        m = r["mem"]
        lines.append(dict(common, role=r["role"], page=r["page"], action=r["action"], n=r["n"],
                          median_ms=f"{r['median']:.1f}", p95_ms=f"{r['p95']:.1f}", mean_ms=f"{r['mean']:.1f}",
                          min_ms=f"{r['min']:.1f}", max_ms=f"{r['max']:.1f}", kept_rows=r["kept_rows"],
                          mem_load_retained_mib=_mib(m.get("load_retained")),
                          mem_end_scratch_mib=_mib(m.get("end_scratch")),
                          mem_end_retained_mib=_mib(m.get("end_retained")),
                          status=r["status"], note=r["note"].replace("\t", " ")))
    out = root / "test_logs" / "phase5_4_speed.tsv"
    out.parent.mkdir(parents=True, exist_ok=True)
    new = not out.exists()
    with open(out, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS, delimiter="\t")
        if new:
            w.writeheader()
        w.writerows(lines)
    d = _run_dir()
    d.mkdir(parents=True, exist_ok=True)
    (d / "samples.json").write_text(json.dumps({"meta": meta, "series": RUN["series"]}, indent=1, default=str))
    for line in lines:
        print("RESULT", "\t".join(str(line[c]) for c in ("role", "page", "action", "n", "median_ms", "p95_ms",
                                                          "kept_rows", "mem_end_retained_mib", "status")))
    print("RESULT samples:", d / "samples.json")


def _drift() -> None:
    """The start commit's numbers of this run beside the committed baseline of 2026-12-14 (information only; the
    baseline's on_off series pooled both directions, so "on" and "off" are not compared with it)."""
    if not BASELINE_FILE.exists():
        return
    with open(BASELINE_FILE, newline="") as f:
        base = {(f"synthetic:{r['rows']}:{r['controls']}", r["action"]): float(r["median_ms"])
                for r in csv.DictReader(f, delimiter="\t")}
    for r in RUN["series"]:
        b = base.get((r["page"], r["action"]))
        if r["role"] == "start" and b:
            print(f"RESULT DRIFT {r['page']} {r['action']}: median {r['median']:.1f} ms now, {b:.1f} ms on 2026-12-14")
