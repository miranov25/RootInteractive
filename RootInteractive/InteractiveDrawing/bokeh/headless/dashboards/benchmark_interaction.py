"""The interaction benchmark (PHASE_5_3 stage 0): how fast a page answers the user.

In plain words. A "slider move" is: the user changes a selection, and every figure is computed and drawn again. This
module holds what the benchmark's tests use:

- the JavaScript that times a slider move in Chromium until every changed figure is drawn again, in Node until every
  drawn column is recomputed, and the first computation;
- the statistics: median and 95th percentile, and the straight line t(N) = a + b*N through the two measured sizes,
  quoted at 10^7 rows (the Architect's decision of 2026-11-30: run about 10^6 and extrapolate, 10^7 only on demand);
- the results file test_logs/benchmark_interaction.tsv (one line per result) and its baselines;
- the gates (the Architect's decisions of 2026-11-29: not slower than today, the 1-second target at 10^7 rows, pages
  without a grid not slower than the alma2 baseline measured by this test itself).

"Drawn again" (review condition C1). Each plot view's actual canvas paint is wrapped. At every paint after a move,
the wrapper compares each scatter's drawn y values (`glyph._y`) with its source's current column after the glyph's
transform. The first paint where they agree is that plot's "correct paint". A move ends when every plot whose data
changed has had its correct paint; the time is the latest correct paint. A paint held back makes the time longer; a
plot never drawn with the new data never ends, and the move is INVALID (timeout).
"""
from __future__ import annotations

import csv
import json
import os
import platform
import socket
import statistics
import subprocess
from pathlib import Path

TARGET_ROWS = 10_000_000          # the quoted target size (the Architect, 2026-11-29: < 1 s at 10^7 rows on alma2)
TARGET_SECONDS = 1.0
NOT_SLOWER_FACTOR, NOT_SLOWER_MS = 1.2, 20.0   # T1 (2026-11-29): p95 <= 1.2 x today's p95 + 20 ms; median <= today's
PLAIN_FACTOR = 1.2                # pages without a grid: p95 <= 1.2 x the alma2 baseline's p95
STABILITY = 0.15                  # review condition C4: halves of a run (or two runs) differing by more -> INVALID
FRAME_MS = 17.0                   # ... and by more than one animation frame (16.7 ms): a drawn time comes in frames
WARMUP, MOVES, PROFILED = 3, 20, 5
LINEARITY = 0.15                  # the middle size must lie on the line through the outer two, within 15 % or a frame
# The sizes (the Architect, 2026-12-01: three linearly spaced points; a fast default, a critical level before a merge,
# 10^7 only on demand). RI_BENCHMARK_LEVEL picks one; RI_BENCHMARK_ROWS (comma separated) overrides the sizes.
LEVELS = {"fast": [50_000, 100_000, 150_000], "critical": [200_000, 600_000, 1_000_000], "1e7": [TARGET_ROWS]}
NODE_ALL_SIZES = {"fast", "1e7"}  # at the critical level Node is measured at the smallest size only (run time)
TSV_COLUMNS = ["date", "commit", "branch", "code_id", "machine", "cpu", "cores", "versions", "baseline", "backend",
               "case", "rows", "measurement", "n", "median_ms", "p95_ms", "status", "note"]

# --------------------------------------------------------------------------------------------- JavaScript, Chromium
INSTALL_JS = r"""() => {
  // wrap every displayed plot's canvas paint; see the module text ("Drawn again")
  const B = window.__riBench = {t0: 0, plots: [], holdMs: 0, freeze: null};
  const same = (a, b) => { if (!a || !b || a.length !== b.length) return false;
    for (let i = 0; i < a.length; i++) { const x = a[i], y = b[i];
      if (!(x === y || (x !== x && y !== y))) return false; }
    return true; };
  const expected = (c) => { const col = c.src.get_column(c.field); if (col == null) return null;
    return c.tr ? c.tr.v_compute(col) : col; };
  B.same = same; B.expected = expected;
  const views = [...Bokeh.index.query(v => v.model.type === 'Figure' || v.model.type === 'Plot')];
  for (const pv of views) {
    // only figures visible on screen: a figure in a hidden tab is (rightly) drawn again only when its tab is shown
    if (!pv.is_displayed || !pv.el || getComputedStyle(pv.el).visibility === 'hidden') continue;
    const checks = [];
    for (const r of pv.computed_renderer_views) {
      if (r.model.type !== 'GlyphRenderer' || !r.glyph || !r.glyph._y) continue;
      const y = r.model.glyph.y;
      if (y && typeof y.field === 'string') checks.push({r, field: y.field, tr: y.transform || null, src: r.model.data_source});
    }
    if (!checks.length) continue;
    const rec = {pv, checks, correct: null, snap: null, name: pv.model.title ? pv.model.title.text : pv.model.id};
    rec.ok = () => checks.every(c => same(c.r.glyph._y, expected(c)));
    const orig = pv._actual_paint.bind(pv);
    pv._actual_paint = function () {
      if (B.freeze === rec) return;                      // self-check S2b: this plot is never drawn again
      if (B.t0 && B.holdMs && !rec.held) {               // self-check S2a: the paint is held back
        rec.held = true; const end = performance.now() + B.holdMs; while (performance.now() < end) {}
      }
      const out = orig();
      if (B.t0 && rec.correct === null && rec.ok()) rec.correct = performance.now();
      return out;
    };
    B.plots.push(rec);
  }
  return B.plots.length;
}"""

STATE_JS = r"""() => window.__riBench.plots.map(p => p.checks.map(c => Array.from(c.r.glyph._y)))"""

MOVE_JS = r"""async ([range, timeoutMs]) => {
  // one slider move in Chromium, timed from the value set until every changed plot has its correct paint
  const B = window.__riBench;
  const slider = [...Bokeh.documents[0]._all_models.values()].find(m => m.type === 'RangeSlider');
  const frame = () => new Promise(r => requestAnimationFrame(() => r()));
  for (const p of B.plots) { p.snap = p.checks.map(c => Array.from(c.r.glyph._y)); p.correct = null; p.held = false; }
  await frame(); await frame();
  B.t0 = performance.now();
  slider.value = range;
  let changed = null;
  while (performance.now() - B.t0 < timeoutMs) {
    await frame();
    if (changed === null) changed = B.plots.filter(p => p.checks.some((c, i) => !B.same(p.snap[i], B.expected(c))));
    if (changed.every(p => p.correct !== null)) break;
  }
  const t0 = B.t0; B.t0 = 0;
  const late = changed.filter(p => p.correct === null).map(p => p.name);
  const ms = late.length ? NaN : Math.max(0, ...changed.map(p => p.correct - t0));
  return {ms, changed: changed.length, plots: B.plots.length, late};
}"""

FIRST_JS = r"""() => {
  // the first computation: every histogram marked out of date, then every drawn column read
  const ms = [...Bokeh.documents[0]._all_models.values()];
  const t0 = performance.now();
  for (const m of ms) if (m.type === 'HistoNdCDS') m.change_selection();
  for (const m of ms) if (m.type === 'GlyphRenderer' && m.glyph.y && typeof m.glyph.y.field === 'string')
    m.data_source.get_column(m.glyph.y.field);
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

# ---------------------------------------------------------------------------------------------- JavaScript, Node
NODE_MOVE_JS = r"""([range]) => {
  // one slider move in Node: the value set, then every drawn column read (the computation only, no drawing)
  const ms = [...Bokeh.documents[0]._all_models.values()];
  const slider = ms.find(m => m.type === 'RangeSlider');
  const cols = ms.filter(m => m.type === 'GlyphRenderer' && m.glyph.y && typeof m.glyph.y.field === 'string');
  const t0 = performance.now();
  slider.value = range;
  for (const r of cols) r.data_source.get_column(r.glyph.y.field);
  return performance.now() - t0;
}"""

NODE_SLIDER_JS = r"""() => { const s = [...Bokeh.documents[0]._all_models.values()].find(m => m.type === 'RangeSlider');
  return [s.start, s.end, s.value]; }"""


# ---------------------------------------------------------------------------------------------- statistics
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


def p95(values) -> float:
    v = sorted(values)
    return v[min(len(v) - 1, int(round(0.95 * (len(v) - 1))))]


def summary(values) -> dict:
    """Median, 95th percentile, and the stability check of review condition C4: the medians of the two halves of the
    moves, in the order measured, must agree within 15 % or within one animation frame (17 ms, the step in which a
    drawn time comes); otherwise the result is INVALID (retry)."""
    v = [float(x) for x in values]
    finite = [x for x in v if x == x]
    if len(finite) < len(v) or len(v) < 2:
        return {"n": len(finite), "median_ms": float("nan"), "p95_ms": float("nan"), "status": "INVALID",
                "note": f"{len(v) - len(finite)} move(s) not drawn again before the timeout"}
    half = len(v) // 2
    m1, m2 = statistics.median(v[:half]), statistics.median(v[half:])
    spread = abs(m1 - m2) / max(min(m1, m2), 1e-9)
    status = "VALID" if spread <= STABILITY or abs(m1 - m2) <= FRAME_MS else "INVALID"
    return {"n": len(v), "median_ms": statistics.median(v), "p95_ms": p95(v), "status": status,
            "note": f"halves {m1:.1f}/{m2:.1f} ms, spread {100 * spread:.0f}%"}


def extrapolate(t_small: float, n_small: int, t_large: float, n_large: int, n_target: int = TARGET_ROWS) -> dict:
    """The straight line t(N) = a + b*N through two measured sizes, quoted at n_target (the Architect, 2026-11-30).
    For 2*10^5 and 10^6 rows it is t(10^7) = 12.25 t(10^6) - 11.25 t(2*10^5). It is a projection, never a measured
    pass: a slope below or at zero is INCONCLUSIVE (review condition C2)."""
    b = (t_large - t_small) / (n_large - n_small)
    a = t_large - n_large * b
    t = a + n_target * b
    status = "PROJECTED" if b > 0 and t > 0 else "INCONCLUSIVE"
    return {"a_ms": a, "b_ms_per_row": b, "projected_ms": t, "status": status}


def target_verdict(median: dict, p95_: dict, seconds: float = TARGET_SECONDS) -> str:
    """The 1-second target at 10^7 rows from the projections of the median and of the 95th percentile: BELOW TARGET
    (both below), ABOVE TARGET (both above), INCONCLUSIVE (they straddle it, or either is INCONCLUSIVE)."""
    if median["status"] != "PROJECTED" or p95_["status"] != "PROJECTED":
        return "INCONCLUSIVE"
    lo, hi = sorted((median["projected_ms"], p95_["projected_ms"]))
    if hi < 1000 * seconds:
        return "PROJECTED BELOW TARGET"
    if lo >= 1000 * seconds:
        return "PROJECTED ABOVE TARGET"
    return "INCONCLUSIVE"


def not_slower(new: dict, old: dict) -> tuple:
    """T1 (2026-11-29): the new way is not slower than today's page in the same run."""
    ok_median = new["median_ms"] <= old["median_ms"]
    ok_p95 = new["p95_ms"] <= NOT_SLOWER_FACTOR * old["p95_ms"] + NOT_SLOWER_MS
    return ok_median and ok_p95, (f"median {new['median_ms']:.1f} vs {old['median_ms']:.1f} ms, "
                                  f"p95 {new['p95_ms']:.1f} vs {NOT_SLOWER_FACTOR} x {old['p95_ms']:.1f} + "
                                  f"{NOT_SLOWER_MS:.0f} ms")


def plain_not_slower(now: dict, baseline: dict) -> tuple:
    """Pages without a grid: p95 at most 1.2 x the baseline's p95."""
    ok = now["p95_ms"] <= PLAIN_FACTOR * baseline["p95_ms"]
    return ok, f"p95 {now['p95_ms']:.1f} vs {PLAIN_FACTOR} x baseline {baseline['p95_ms']:.1f} ms"


# ---------------------------------------------------------------------------------------------- the results file
def repo_root() -> Path:
    return Path(__file__).resolve().parents[5]


def _git(*args) -> str:
    try:
        return subprocess.run(["git", *args], cwd=repo_root(), capture_output=True, text=True, timeout=30).stdout.strip()
    except Exception:
        return ""


PRODUCTION = ["RootInteractive", ":(exclude)RootInteractive/InteractiveDrawing/bokeh/headless",
              ":(exclude)RootInteractive/MLpipeline", ":(exclude)RootInteractive/tutorial"]


def code_id() -> str:
    """The fingerprint of the measured code: the git tree of RootInteractive without the tests, MLpipeline and the
    tutorials. Two runs with the same code_id measured the same production code."""
    listing = _git("ls-tree", "-r", "HEAD", "--", *PRODUCTION)
    import hashlib
    return hashlib.sha256(listing.encode()).hexdigest()[:12]


def equals_master() -> bool:
    """True when the production code is master's on GitHub (origin/master; a local master can be old): only then may a
    run on alma2 become a baseline (T2)."""
    for ref in ("origin/master", "master"):
        if _git("rev-parse", "--verify", "-q", ref):
            r = subprocess.run(["git", "diff", "--quiet", ref, "HEAD", "--", *PRODUCTION], cwd=repo_root())
            return r.returncode == 0
    return False


def machine() -> str:
    return os.environ.get("RI_BENCHMARK_MACHINE") or socket.gethostname().split(".")[0]


def environment(versions: dict) -> dict:
    cpu = platform.processor() or platform.machine()
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                cpu = line.split(":", 1)[1].strip()
                break
    except OSError:
        pass
    return {"commit": _git("rev-parse", "--short", "HEAD"), "branch": _git("rev-parse", "--abbrev-ref", "HEAD"),
            "code_id": code_id(), "machine": machine(), "cpu": cpu, "cores": str(os.cpu_count()),
            "versions": " ".join(f"{k} {v}" for k, v in versions.items())}


def results_file() -> Path:
    return Path(os.environ.get("RI_BENCHMARK_RESULTS") or repo_root() / "test_logs" / "benchmark_interaction.tsv")


def append(rows: list, path: Path = None) -> Path:
    """Append result lines to the results file (written once with its header)."""
    path = path or results_file()
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists()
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


def baselines(rows: list, machine_: str, backend: str, case: str, n: int, measurement: str) -> dict:
    """The two baselines of review condition C3, from the lines marked baseline on this machine: the first one ever
    (never replaced) and the latest one. Both are runs of master's production code (T2)."""
    sel = [r for r in rows if r.get("baseline") == "yes" and r.get("machine") == machine_ and r.get("status") == "VALID"
           and r.get("backend") == backend and r.get("case") == case and r.get("rows") == str(n)
           and r.get("measurement") == measurement]
    if not sel:
        return {}
    pick = lambda r: {"median_ms": float(r["median_ms"]), "p95_ms": float(r["p95_ms"]), "commit": r["commit"],
                      "date": r["date"]}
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
