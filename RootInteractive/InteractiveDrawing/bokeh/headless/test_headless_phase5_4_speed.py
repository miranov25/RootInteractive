"""PHASE_5_4 T38: the speed of pages with range controls, the start commit and the stage in the same run (Claude10.RI,
2026-12-13; version 2 of 2026-12-14, after the review of stage 1a).

In plain words. The Architect's limit (A5): with the change a page takes at most 1.5 times the time of the start
commit, in the median and in the 95th percentile; one valid complete measurement decides (decision of 2026-12-14,
option c). The protocol is dashboards/phase5_4_speed.py (its bytes are frozen: test_headless_phase5_4_speed_gate.py).

How it runs (one process, this file only, only when asked):
  RI_PHASE5_4_SPEED=1 RI_PHASE5_4_SPEED_MODE=candidate RI_PHASE5_4_START_TREE=<checkout of d9e530c> \\
      python -m pytest -p no:cacheprovider -m benchmark_interaction -s <this file>
- mode "candidate" (stage 1b, on alma2): each page is built by the start tree and by the code under test and both
  are timed in this browser, in turn; the last test applies the gate (phase5_4_speed.gate);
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
import socket
import subprocess
import time
from pathlib import Path

import numpy as np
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
PAGES = ([("synthetic", r, c) for r in ROWS for c in CONTROLS]
         + [("known_answer", BIG, None), ("calibration", BIG, None)])
DEFAULT_PAGES = [("synthetic", BIG, c) for c in CONTROLS]
RUN = {"stamp": time.strftime("%Y%m%d_%H%M%S"), "series": []}
BASELINE_FILE = Path(__file__).with_name("phase5_4_speed_baseline_alma2.tsv")
COLUMNS = ["date", "commit", "machine", "cpu", "chromium", "protocol", "mode", "overridden", "role", "page", "action",
           "n", "median_ms", "p95_ms", "mean_ms", "min_ms", "max_ms", "kept_rows", "heap_load_mib", "heap_end_mib",
           "status", "note"]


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


def _build(role: str, kind: str, rows: int, controls, mode: str) -> dict:
    path = _run_dir() / "pages" / f"{role}_{mode}_{kind}_{rows}_{controls or 0}.html"
    path.parent.mkdir(parents=True, exist_ok=True)
    tree = ST.start_tree()
    if role == "start" and tree is not None:
        return ST.build_with(tree, Path(sp.__file__), "build",
                             {"path": str(path), "kind": kind, "rows": rows, "controls": controls, "mode": mode})
    return sp.build(str(path), kind, rows, controls, mode)


def _hist_names(kind):
    return {"synthetic": ["h0", "h1"], "known_answer": ["hx"], "calibration": []}[kind]


def _check(page, model, kind) -> str:
    """The rows the page selects against numpy's (count, two sums of the indices, the histograms' bins)."""
    got = page.evaluate(sp.FINGERPRINT_JS, _hist_names(kind))
    want = model.fingerprint()
    if "error" in got:
        return got["error"]
    diff = [k for k in want if got.get(k) != want[k]]
    return "" if not diff else f"rows differ from numpy in {diff} (page {got['count']}, numpy {want['count']} rows)"


def _measure(headless_session, role, kind, rows, controls, mode) -> list:
    """One page: build, load 5 times, then every timed sequence; each step's rows checked against numpy."""
    built = _build(role, kind, rows, controls, mode)
    path, key, stage = Path(built["path"]), sp.page_key(kind, rows, controls), role != "start"
    if stage and not built["supports_missing"] and mode == "matched":
        raise AssertionError(f"{key}: the code under test has no setting `missing`: not a stage build")
    loads, problems, heap = [], [], {}
    try:
        for k in range(sp.LOADS):
            ctx, page, errors, ms = _open(headless_session, path)
            try:
                loads.append(ms)
                if errors:
                    problems.append(f"load {k}: page errors {errors[:2]}")
                if k == 0:
                    heap["load"] = page.evaluate(bi.HEAP_JS)
                    model = sp.Model(kind, rows, controls, stage, mode)
                    bad = _check(page, model, kind)
                    if bad:
                        problems.append(f"at load: {bad}")
            finally:
                ctx.close()
        popups = None
        ctx, page, errors, _ = _open(headless_session, path)
        try:
            popups = page.evaluate(sp.HAS_POPUP_JS)
            if kind == "known_answer":           # its first tab is the Explanation: show the histograms
                page.evaluate(bi.NODE_SHOW_TAB_JS, "Histograms")
                page.evaluate("() => new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r)))")
            page.evaluate(bi.INSTALL_JS)
            js = sp.action_js()
            model = sp.Model(kind, rows, controls, stage, mode)
            times, probs = {}, {}
            for seq in sp.plan(kind, stage, mode):
                for rep in range(sp.WARMUP + TIMED):
                    for name, step in seq:
                        m = page.evaluate(js, [step, sp.TIMEOUT_MS])
                        model.apply(step)
                        if m["reason"]:
                            probs.setdefault(name, []).append(f"repeat {rep}: {m['reason']} {m['late'][:2]}")
                        if rep >= sp.WARMUP:
                            times.setdefault(name, []).append(m["ms"])
                        if rep == sp.WARMUP:              # the rows of each step, checked once (outside the timing)
                            bad = _check(page, model, kind)
                            if bad:
                                probs.setdefault(name, []).append(f"after {step}: {bad}")
            heap["end"] = page.evaluate(bi.HEAP_JS)
            if errors:
                probs.setdefault("cut", []).append(f"page errors {errors[:2]}")
        finally:
            ctx.close()
    finally:
        if os.environ.get("RI_PHASE5_4_SPEED_KEEP_PAGES") != "1":
            path.unlink(missing_ok=True)
    kept = sp.Model(kind, rows, controls, stage, mode).fingerprint()["count"]
    out = [_series(role if mode == "matched" else "default", key, "load", loads, problems, popups, kept, heap)]
    for name, values in times.items():
        if name != "back":
            out.append(_series(role if mode == "matched" else "default", key, name, values,
                               probs.get(name, []) + probs.get("back", []), popups, kept, heap))
    return out


def _series(role, page, action, values, problems, popups, kept, heap) -> dict:
    s = sp.stats(values)
    complete = s["n"] == (sp.LOADS if action == "load" else (2 * TIMED if action == "on_off" else TIMED))
    r = {"role": role, "page": page, "action": action, **s, "samples": list(values), "popups": popups,
         "kept_rows": kept, "heap_load_mib": heap.get("load"), "heap_end_mib": heap.get("end"),
         "status": "VALID" if complete and not problems else "INVALID", "note": "; ".join(problems)[:400]}
    RUN["series"].append(r)
    return r


# ====================================================================================================== the tests
@pytest.mark.feature("FILTER.range")
@pytest.mark.parametrize("kind,rows,controls", PAGES, ids=[sp.page_key(*p) for p in PAGES])
def test_t38_the_start_commit_and_the_stage_on_one_page(headless_session, kind, rows, controls):
    """One page of the protocol, built by the start tree and by the code under test (matched: −∅ in the stage), timed
    in this browser, the start commit first on even pages and the stage first on odd ones (ABBA). The known-answer page
    is timed for the stage only: the start commit cannot draw it. Every step's rows are numpy's."""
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
        out += _measure(headless_session, role, kind, rows, controls, "matched")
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
    bad = [f"{r['action']}: {r['note']}" for r in out if r["status"] != "VALID"]
    assert not bad, f"{sp.page_key(kind, rows, controls)} (+∅): " + " | ".join(bad)


@pytest.mark.feature("FILTER.range")
def test_t38_the_limit_against_the_start_commit():
    """The results of this run, written out; in a candidate run, the gate: complete, valid, the frozen protocol, the
    start tree at the merge d9e530c, on alma2, and each matched stage action within 1.5 times the start commit's."""
    from .test_headless_phase5_4_speed_gate import FROZEN_SHA256
    assert RUN["series"], "no speed series in this run (run the whole file in one process)"
    tree = ST.start_tree()
    meta = {"mode": MODE, "overridden": OVERRIDDEN, "protocol": sp.protocol_digest(),
            "start_commit": _git(tree, "rev-parse", "HEAD") if tree else None,
            "host": socket.gethostname().split(".")[0],
            "processes": 1 if not os.environ.get("PYTEST_XDIST_WORKER") else 2}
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


def _write_results(meta) -> None:
    root = bi.repo_root()
    common = {"date": time.strftime("%Y-%m-%d %H:%M:%S"), "commit": _git(root, "rev-parse", "--short", "HEAD"),
              "machine": bi.machine(), "cpu": bi.cpu_model(), "chromium": RUN.get("chromium", ""),
              "protocol": meta["protocol"][:12], "mode": meta["mode"], "overridden": int(bool(meta["overridden"]))}
    lines = []
    for r in RUN["series"]:
        lines.append(dict(common, role=r["role"], page=r["page"], action=r["action"], n=r["n"],
                          median_ms=f"{r['median']:.1f}", p95_ms=f"{r['p95']:.1f}", mean_ms=f"{r['mean']:.1f}",
                          min_ms=f"{r['min']:.1f}", max_ms=f"{r['max']:.1f}", kept_rows=r["kept_rows"],
                          heap_load_mib="" if r["heap_load_mib"] is None else f"{r['heap_load_mib']:.0f}",
                          heap_end_mib="" if r["heap_end_mib"] is None else f"{r['heap_end_mib']:.0f}",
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
                                                          "kept_rows", "status")))


def _drift() -> None:
    """The start commit's numbers of this run beside the committed baseline of 2026-12-14 (information only)."""
    if not BASELINE_FILE.exists():
        return
    with open(BASELINE_FILE, newline="") as f:
        base = {(f"synthetic:{r['rows']}:{r['controls']}", r["action"]): float(r["median_ms"])
                for r in csv.DictReader(f, delimiter="\t")}
    for r in RUN["series"]:
        b = base.get((r["page"], r["action"]))
        if r["role"] == "start" and b:
            print(f"RESULT DRIFT {r['page']} {r['action']}: median {r['median']:.1f} ms now, {b:.1f} ms on 2026-12-14")
