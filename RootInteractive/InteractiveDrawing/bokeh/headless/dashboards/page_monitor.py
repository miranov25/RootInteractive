"""The monitor (PHASE_5_6_1, part 2; proposal v0.4 of Claude3.RI, chapter 6): plays saved states on a page, writes time, memory and
all drawn numbers into a JSON file, and compares two such files.

In plain words: when RootInteractive changes, the same page is made again and played again. `compare` then says what became
worse: another number, more memory, more time.

Usage, from the repository's root:
    python3 -m RootInteractive.InteractiveDrawing.bokeh.headless.dashboards.page_monitor measure page.html result.json [--states states.json]
    python3 -m RootInteractive.InteractiveDrawing.bokeh.headless.dashboards.page_monitor replay page.html log.json result.json
    python3 -m RootInteractive.InteractiveDrawing.bokeh.headless.dashboards.page_monitor compare old.json new.json
    python3 -m RootInteractive.InteractiveDrawing.bokeh.headless.dashboards.page_monitor rows small.json large.json
    python3 -m RootInteractive.InteractiveDrawing.bokeh.headless.dashboards.page_monitor standard FOLDER [--rows 100000 1000000]
- measure: the states of a file of the tab "Snapshots", or those saved in the page; a page without any gets two: one cut, and all
  controls changed. Each state is played in every tab with figures, `--rounds` times from the state in the code, then from state to
  state backwards and forwards: the numbers must be the same every time.
- replay: the steps of a file of "Save log" (tab "Snapshots"), as the user did them: controls, tabs, saved states, zoom. After each step the
  selected rows and the drawn numbers are compared with the log; exit code 1 if they differ or if the log has no numbers for a step. `compare` works with two such results, too.
- compare, exit code 0 nothing became worse; 1 stop: a number changed, a state was not restored, 10 % more memory, an error on the page;
  2 not comparable: other page, data or states. More time (30 % and at least 20 ms) is a warning only.
- rows: the bytes per row, from the same page with two numbers of rows.
- standard: makes the page of the monitor (profile grid, histograms, points; 9 controls; emulated data) and measures it.
Time: the page's own numbers (PagePerformance.ts): "calculated", the CPU time of the page's program, and "shown"; "cpu" is Chromium's own
count of the page's main thread, with the drawing. Memory: the browser's count after the garbage is collected (as page_memory.py),
and the page's own count of its data. "Same" is not "right": an error in both versions is not found; the tests compare with numpy.
The way of measuring follows the prototype of Claude3.RI (Demo47, 2026-12-28). Author: Claude10.RI, 2026-12-29.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

FORMAT, VERSION = "RootInteractive performance log", 1
MEMORY_LIMIT, TIME_LIMIT, TIME_LIMIT_MS = .10, .30, 20
LONG = 5000                                   # a longer series is kept as a fingerprint, not number by number

SETUP_JS = r"""() => {
  const D = Bokeh.documents[0], M = () => [...D._all_models.values()], S = M().find(m => m.type === "PageStates"), P = M().find(m => m.type === "PagePerformance")
  if (S == null || P == null) return false
  // the ways to open the page so that each figure is shown once: a list of [tabs, number of the tab], also for tabs inside tabs;
  // tabs side by side are opened together. null: no figures inside
  const views = m => {
    if (m == null || typeof m !== "object") return null
    if (m.type === "Figure") return [[]]
    if (Array.isArray(m.tabs) && typeof m.active === "number") {
      const all = m.tabs.flatMap((t, i) => (views(t.child) ?? []).map(v => [[m, i], ...v]))
      return all.length > 0 ? all : null
    }
    const kids = (Array.isArray(m.children) ? m.children : []).map(c => views(Array.isArray(c) ? c[0] : c)).filter(v => v != null)
    return kids.length === 0 ? null : Array.from({length: Math.max(...kids.map(v => v.length))}, (_, i) => kids.flatMap(v => v[Math.min(i, v.length - 1)]))
  }
  const ways = views({children: D.roots()}) ?? [[]]
  const figures = v => v.model?.type === "Figure" ? [v] : (typeof v.model?.active === "number" ? [v.child_views[v.model.active]] : v.child_views ?? []).filter(x => x != null).flatMap(figures)
  const plain = x => typeof x === "number" ? (Number.isFinite(x) ? x : String(x)) : x == null ? null : typeof x === "boolean" ? x : String(x)
  window.RIM = {S, P,
    tabs: ways.map((w, i) => [i, w.map(([m, k]) => m.tabs[k].title).join(" / ")]),
    open: async i => { for (const [m, k] of ways[i]) if (m.active !== k) m.active = k; await S.idle() },
    play: async s => { const r = await P.play(s); await S.idle(); return r },
    values: () => { const o = {}; Object.values(Bokeh.index).flatMap(figures).forEach((f, i) => f.model.renderers.forEach((r, j) => {
      if (r.type !== "GlyphRenderer" || !r.visible) return
      for (const [k, v] of Object.entries(r.glyph.attributes)) { const field = v?.field; if (typeof field !== "string") continue
        const a = r.data_source.get_column(field); if (a != null) o[`figure ${i + 1}, ${r.name ?? `series ${j + 1}`}, ${k}`] = Array.from(a, plain) } })); return o },
    selected: () => M().filter(m => m.type === "LazyIntersectionFilter").map(m => { const b = m.v_compute(); let n = 0, h = 2166136261
      for (let i = 0; i < b.length; i++) if (b[i]) { n++; h = Math.imul(h ^ i, 16777619) } return [n, h >>> 0] }),
    states: () => { const own = [...S.snapshots.values()].map(({name, controls, parameters}) => ({name, controls, parameters})); if (own.length > 0) return own
      const all = {}; let one = null
      for (const c of S.resolve()) { const m = c.models[0], e = {...S.start[c.spec.name]}, t = m.type, o = m.options?.map(x => Array.isArray(x) ? x[0] : x)
        if (t === "RangeSlider") e.value = [m.start + .1 * (m.end - m.start), m.start + .9 * (m.end - m.start)]
        else if (t === "Slider") e.value = m.start + Math.round(.75 * (m.end - m.start) / m.step) * m.step
        else if (c.spec.kind === "spinnerRange") e.value = [m.value + .1 * (c.models[1].value - m.value), "max"]
        else if (t === "MultiSelect") e.value = o.slice(0, Math.ceil(o.length / 2))
        else if (t === "Select") e.value = o[Math.min(1, o.length - 1)]
        else if (t === "Toggle") e.value = !m.active
        else if (t === "Spinner" && c.models.length === 1 && Number.isInteger(m.value)) e.value = m.value + 1
        all[c.spec.name] = e; if (one == null && t === "RangeSlider") one = {[c.spec.name]: e} }
      return [...(one != null ? [{name: "one cut", controls: {...S.start, ...one}, parameters: S.parameters}] : []), {name: "all controls", controls: all, parameters: S.parameters}] }}
  return true }"""


def computer() -> dict:
    name = platform.processor()
    if os.path.exists("/proc/cpuinfo"):
        with open("/proc/cpuinfo", encoding="utf-8") as f:
            name = next((line.split(":")[1].strip() for line in f if line.startswith("model name")), name)
    return {"system": platform.system(), "processor": name, "cores": os.cpu_count()}


def _highest(session) -> float | None:
    """The largest memory (MB) that a process of a page has needed since its start; Linux only."""
    found = []
    try:
        processes = session.browser.new_browser_cdp_session().send("SystemInfo.getProcessInfo")["processInfo"]
        for p in processes:
            if p["type"] == "renderer":
                with open(f"/proc/{p['id']}/status", encoding="utf-8") as f:
                    found.append(int(next(line for line in f if line.startswith("VmHWM")).split()[1]) * 1024 / 1e6)
    except Exception:                         # another system, or a process that has ended
        pass
    return round(max(found), 1) if found else None


def _keep(values: dict) -> dict:
    """The numbers with 12 digits; a long series as its length and a fingerprint."""
    out = {}
    for k, v in values.items():
        v = [float(f"{x:.12g}") if isinstance(x, float) else x for x in v]
        out[k] = v if len(v) <= LONG else {"n": len(v), "fingerprint": hashlib.sha256(json.dumps(v).encode()).hexdigest()[:16]}
    return out


def measure(session, path, states=None, rounds=3, prepare=None, log=None, use_text=False) -> dict:
    """One page; `states`: the content of a file with snapshots, or None; `log`: the text of a file of "Save log", whose steps are played
    instead; `use_text`: also its program texts; `prepare`: a program for the page (for the tests)."""
    from ..test_headless_display import _open_browser_page
    from . import page_memory
    ctx, page, errors = _open_browser_page(session, Path(path))
    try:
        cdp = ctx.new_cdp_session(page)
        cdp.send("Performance.enable")
        cpu = lambda: 1000 * next(m["value"] for m in cdp.send("Performance.getMetrics")["metrics"] if m["name"] == "TaskDuration")
        del errors[:]
        page.reload()                         # the opening with the counters on
        page_memory.wait(page)
        if not page.evaluate(SETUP_JS):
            raise SystemExit(f"{path}: this page cannot restore states; make it again with the present RootInteractive")
        page.wait_for_function("() => RIM.P.opened_ms != null && (!RIM.S.active || RIM.S.opened)")
        out = {"format": FORMAT, "version": VERSION, "made_by": "monitor", "date": time.strftime("%Y-%m-%dT%H:%M:%S"), "page": page.evaluate("() => RIM.S.page"),
               "file_MB": round(Path(path).stat().st_size / 1e6, 2), "rootinteractive": page.evaluate("() => RIM.S.rootinteractive"),
               "data": page.evaluate("() => RIM.S.data"), "rows": page.evaluate("() => RIM.P.rows"), "computer": computer(),
               "browser": f"Chromium {session.browser.version}", "open_s": round(page.evaluate("() => RIM.P.opened_ms") / 1000, 2),
               "open_cpu_s": round(cpu() / 1000, 2), "memory_opened_MB": round(page_memory.heap(cdp) / 1e6, 1)}
        if log is not None:
            refused = page.evaluate("([t, use]) => { const r = RIM.P.log.load(t); if (use) RIM.P.log.foreign = false; return r }", [log, use_text])
            if refused:
                raise SystemExit(f"the log cannot be played: {refused}")
            log = json.loads(log)
            played = [log["first"], *({k: s.get(k) for k in ("action", "changed", "opened", "zoom", "curves")} for s in log["steps"])]
            out["log_of"] = {k: log.get(k) for k in ("date", "page", "rows", "data", "rootinteractive", "browser", "cores", "dropped")}
        else:
            played = [{k: s.get(k) for k in ("name", "controls", "parameters")} for s in states["snapshots"]] if states else page.evaluate("() => RIM.states()")
        out["states"] = hashlib.sha256(json.dumps(played, sort_keys=True).encode()).hexdigest()[:16]
        if prepare:
            page.evaluate(prepare)
        start = page.evaluate("() => ({name: 'start', controls: RIM.S.start, parameters: RIM.S.parameters})")
        out["snapshots"] = []
        entry = lambda name, tab: {"name": name, "tab": tab, "changed": 0, "ms": [], "calculated_ms": [], "cpu_ms": [], "memory_MB": [], "data_MB": 0,
                                   "not_restored": set(), "seen": []}

        def look(f, r, used, timed):
            """What the page shows after a state or a step, and its costs."""
            f["not_restored"].update(r["problems"])
            f["seen"].append((_keep(page.evaluate("() => RIM.values()")), page.evaluate("() => RIM.selected()")))
            if len(f["seen"]) > 2:            # the first, and one that differs from it
                f["seen"].pop(1 if f["seen"][1] == f["seen"][0] else 2)
            if timed:
                f["changed"] = r["changed"]
                f["ms"].append(round(r["shown_ms"], 1)), f["calculated_ms"].append(round(r["calculated_ms"], 1)), f["cpu_ms"].append(round(used, 1))
            f["memory_MB"] += [round(page_memory.heap(cdp) / 1e6, 1)] if timed or log else []
            f["data_MB"] = round(page.evaluate("() => RIM.P.memory()") / 1e6, 1) if timed or log else f["data_MB"]

        def close(f):
            seen = f.pop("seen")
            f["values"], f["selected"] = seen[0]
            f["same_every_time"] = all(x == seen[0] for x in seen)
            f["not_restored"] = sorted(f["not_restored"])
            for k in ("ms", "calculated_ms", "cpu_ms"):
                f[f"{k}_median"] = round(statistics.median(f[k]), 1) if f[k] else None
            out["snapshots"].append(f)
        if log is not None:
            found, out["differs_from_the_log"], out["not_checked"] = {}, [], []
            for turn in range(rounds):
                for i in range(-1, len(log["steps"])):
                    before = cpu()
                    r = page.evaluate("async i => { const L = RIM.P.log, r = i < 0 ? await L.begin() : await L.play(i); await RIM.S.idle(); return {...r, text: L.playing.text, tab: RIM.P.open_tab()} }", i)
                    used = cpu() - before
                    f = found.setdefault(i, entry(f"{i + 1}: {r['text']}", r["tab"]))
                    texts = [f"{k}: program text of the log, not used (--use-text)" for k, _ in r["texts"]]
                    skipped = [p for p in r["problems"] if "not replayed" in p]
                    changed = len(log["steps"][i].get("changed") or ()) if i >= 0 else 0
                    look(f, {**r, "changed": changed, "problems": [p for p in r["problems"] if p not in skipped] + texts}, used, r["calculated_ms"] > 0 and i >= 0)
                    out["differs_from_the_log"] += [f"step {i + 1} ({r['text']}): {d}" for d in r["differs"]] if turn == 0 else []
                    out["not_checked"] += [f"step {i + 1} ({r['text']})"] if turn == 0 and r["unchecked"] else []
                page.evaluate("() => RIM.P.log.end()")
            for f in found.values():
                close(f)
        for i, title in page.evaluate("() => RIM.tabs") if log is None else ():
            page.evaluate("i => RIM.open(i)", i)
            found = {s["name"]: entry(s["name"], title) for s in [start, *played]}

            def play(state, timed):
                before = cpu()
                r = page.evaluate("s => RIM.play(s)", state)
                look(found[state["name"]], r, cpu() - before, timed)
            for _ in range(rounds):
                for s in played:
                    play(start, False)
                    play(s, True)
            for s in [*played[::-1], *played]:
                play(s, False)
            play(start, False)
            for f in found.values():
                close(f)
        out["memory_end_MB"], out["memory_highest_MB"] = round(page_memory.heap(cdp) / 1e6, 1), _highest(session)
        out["errors_on_the_page"] = [str(e)[:300] for e in errors]
        return out
    finally:
        ctx.close()


def _differ(x, y) -> bool:
    if isinstance(x, (int, float)) and isinstance(y, (int, float)) and not isinstance(x, bool) and not isinstance(y, bool):
        return not math.isclose(x, y, rel_tol=1e-9, abs_tol=1e-12)
    return x != y


def _worse(x, y, limit, least=0.) -> bool:
    return x is not None and y is not None and y > x * (1 + limit) and y - x >= least


def compare(old: dict, new: dict) -> tuple[list, list, list]:
    """(why the two cannot be compared, what must stop, warnings)."""
    for o in (old, new):
        if o.get("format") != FORMAT or o.get("version") != VERSION or o.get("made_by") != "monitor":
            return ["a file is no result of the monitor, or of another version of it"], [], []
    names = {"page": "page", "rows": "number of rows", "data": "data", "states": "states"}
    no = [f"other {text}: {old.get(k)} -> {new.get(k)}" for k, text in names.items() if old.get(k) != new.get(k)]
    if no:
        return no, [], []
    stop, warn = [], []
    same = old["computer"] == new["computer"] and old["browser"] == new["browser"]
    memory = stop if same else warn           # another computer or browser: only a warning
    for k, text in (("memory_opened_MB", "memory after opening"), ("memory_end_MB", "memory at the end"), ("memory_highest_MB", "highest memory")):
        if _worse(old[k], new[k], MEMORY_LIMIT, 1):
            memory.append(f"{text}: {old[k]} -> {new[k]} MB")
    if same and _worse(1000 * old["open_s"], 1000 * new["open_s"], TIME_LIMIT, 200):
        warn.append(f"opening the page: {old['open_s']} -> {new['open_s']} s")
    a, b = ({(s["tab"], s["name"]): s for s in o["snapshots"]} for o in (old, new))
    label = lambda k: f"{k[1]}{f' (tab {k[0]})' if k[0] else ''}"
    stop += [f"{label(k)}: missing" for k in a if k not in b] + [f"{label(k)}: new" for k in b if k not in a]
    for k in (k for k in a if k in b):
        s, t, name = a[k], b[k], label(k)
        if t["not_restored"]:
            stop.append(f"{name}: not restored: {t['not_restored'][0]}")
        if not t["same_every_time"]:
            stop.append(f"{name}: the numbers depend on what was shown before")
        if s["selected"] != t["selected"]:
            stop.append(f"{name}: other rows are selected: {[n for n, _ in s['selected']]} -> {[n for n, _ in t['selected']]} rows")
        v, w = s["values"], t["values"]
        found = [f"{c}: missing" for c in v if c not in w] + [f"{c}: new" for c in w if c not in v]
        for c in (c for c in v if c in w):
            if isinstance(v[c], dict) or isinstance(w[c], dict):
                found += [f"{c}: other numbers"] if v[c] != w[c] else []
            elif len(v[c]) != len(w[c]):
                found.append(f"{c}: {len(v[c])} -> {len(w[c])} numbers")
            else:
                found += [f"{c}, number {i + 1}: {x} -> {y}" for i, (x, y) in enumerate(zip(v[c], w[c])) if _differ(x, y)]
        if found:
            stop.append(f"{name}: {len(found)} differences, the first: {found[0]}")
        if s["memory_MB"] and t["memory_MB"] and _worse(max(s["memory_MB"]), max(t["memory_MB"]), MEMORY_LIMIT, 1):
            memory.append(f"{name}: memory {max(s['memory_MB'])} -> {max(t['memory_MB'])} MB")
        if same and _worse(s["ms_median"], t["ms_median"], TIME_LIMIT, TIME_LIMIT_MS):
            warn.append(f"{name}: shown after {s['ms_median']} -> {t['ms_median']} ms")
        if same and _worse(s["calculated_ms_median"], t["calculated_ms_median"], TIME_LIMIT, TIME_LIMIT_MS):
            warn.append(f"{name}: calculated in {s['calculated_ms_median']} -> {t['calculated_ms_median']} ms")
    if new["errors_on_the_page"]:
        stop.append(f"an error on the page: {new['errors_on_the_page'][0]}")
    if not same:
        warn.append("another computer or browser: the time is not compared, more memory is only a warning")
    return [], stop, warn


def per_row(small: dict, large: dict) -> dict:
    """Bytes per row, from the same page with two numbers of rows. "In use": state by state, the largest; the smallest value of the rounds
    counts, because the browser can keep about 1 MB for a moment. That is 10 bytes per row for 100000 rows: use 1000000 rows for exact numbers."""
    n = large["rows"] - small["rows"]
    if n <= 0:
        raise SystemExit("rows: the second file must have more rows than the first")
    a, b = ({(s["tab"], s["name"]): min(s["memory_MB"]) for s in o["snapshots"] if s["memory_MB"]} for o in (small, large))
    if not a.keys() & b.keys():
        raise SystemExit("rows: the two files have no state in common")
    return {"after opening": round((large["memory_opened_MB"] - small["memory_opened_MB"]) * 1e6 / n, 1), "in use": round(max(b[k] - a[k] for k in a.keys() & b.keys()) * 1e6 / n, 1)}


def text(o: dict) -> str:
    """The result as a table for the terminal."""
    lines = [f"{o['page']}: {o['rows']} rows, file {o['file_MB']} MB; opened in {o['open_s']} s (CPU {o['open_cpu_s']} s); memory {o['memory_opened_MB']} MB after "
             f"opening, {o['memory_end_MB']} MB at the end, {o['memory_highest_MB']} MB the highest of the process",
             f"  {'tab':16s} {'state':36s} {'controls':>8s} {'calculated':>11s} {'shown':>8s} {'CPU':>8s} {'memory':>9s} {'data':>9s}  {'numbers':>7s}  same every time"]
    for s in o["snapshots"]:
        ms = lambda k: "-" if s[k] is None else f"{s[k]:.0f} ms"
        count = sum(len(v) if isinstance(v, list) else v["n"] for v in s["values"].values())
        lines.append(f"  {s['tab'][:16]:16s} {s['name'][:36]:36s} {s['changed'] or '-':>8} {ms('calculated_ms_median'):>11s} {ms('ms_median'):>8s} {ms('cpu_ms_median'):>8s} "
                     f"{f'{max(s_mem):.1f} MB' if (s_mem := s['memory_MB']) else '-':>9s} {f'''{s['data_MB']} MB''' if s['memory_MB'] else '-':>9s}  {count:7d}  "
                     f"{'yes' if s['same_every_time'] else 'NO'}{'; not restored: ' + s['not_restored'][0] if s['not_restored'] else ''}")
    if "differs_from_the_log" in o:
        other = " (the log was made with other data)" if o["log_of"]["data"] != o["data"] else ""
        missing = o.get("not_checked", [])
        lines += [f"  NOT CHECKED, because the log has no numbers for it: {x}" for x in missing[:10]]
        lines += [f"  DIFFERS from the log{other}: {d}" for d in o["differs_from_the_log"][:10]] or \
                 ["  no difference in the other steps" if missing else "  the same rows and the same drawn numbers as in the log"]
    return "\n".join(lines + [f"  ERROR on the page: {e}" for e in o["errors_on_the_page"][:3]])


# ------------------------------------------------------------------ the standard page

def table(rows: int) -> pd.DataFrame:
    r = np.random.default_rng(11)
    f = lambda x: np.asarray(x, dtype=np.float32)
    df = pd.DataFrame({"tgl": f(r.uniform(-1, 1, rows)), "rate": f(r.uniform(0, 40, rows)), "qPt": f(r.uniform(-3, 3, rows)), "mult": f(r.exponential(1, rows)),
                       "side": r.integers(0, 2, rows).astype(np.uint8), "nCl": r.integers(60, 160, rows).astype(np.uint8)})
    df["part"] = pd.Categorical(r.choice(["K", "p", "pi"], rows, p=[.2, .2, .6])).astype(str)
    df["dEdx"] = f(50 + 8 * df["tgl"] ** 2 + .1 * df["rate"] + 1.5 * df["qPt"] + df["part"].map({"pi": 0, "K": 6, "p": 12}).astype(float) + r.normal(0, 4, rows))
    df["dEdxMax"] = f(df["dEdx"] - 6 - 4 * df["tgl"] + r.normal(0, 2, rows))
    df.loc[r.random(rows) < .1, "mult"] = np.nan
    return df


STATES = {"one cut": {"tgl": [-.5, .5]}, "missing values": {"mult": {"value": [.5, 2], "state": "¬+∅"}},
          "nothing left": {"part": []},
          "seven controls": {"tgl": [-.5, .5], "rate": [5, 35], "mult": {"value": ["min", 2], "state": "−∅"}, "part": ["K", "pi"], "nCl": [80, "max"], "nBins": 24,
                             "minEntries": 5}}


def standard_page(path, rows: int) -> Path:
    """Three tabs: a grid of profiles with a median, a grid of histograms, points; nine controls; four states."""
    import RootInteractive.InteractiveDrawing.bokeh.bokehDrawSA as sa
    from bokeh.io import save
    from bokeh.resources import INLINE
    histograms = [{"name": "hp", "variables": ["dEdx", "tgl", "rate", "qPt"], "nbins": [50, "nBins", 4, 3], "range": [[10, 110], [-1, 1], [0, 40], [-3, 3]],
                   "axis": [0], "unbinned_projections": True, "statistics": "dfdraw", "quantiles": [.5]},
                  {"name": "hc", "variables": ["dEdx", "rate", "side"], "nbins": [40, 4, 2], "range": [[30, 90], [0, 40], [-.5, 1.5]]}]
    grid = {"facet_by": "rate", "ncols": 2}
    figures = [[["bin_center_1"], ["mean"], {"source": "hp_0", "visualization_type": "scatter+line", "error": "sem", "group_by": "qPt", "min_entries": "minEntries", **grid}],
               [["bin_center_1"], ["quantile_0"], {"source": "hp_0", "visualization_type": "scatter+line", "group_by": "qPt", "min_entries": "minEntries", **grid}],
               [["bin_center_0"], ["bin_count"], {"source": "hc", "histtype": "step", "group_by": "side", **grid}],
               [["dEdx"], ["dEdxMax"], {"visualization_type": "scatter", "colorZvar": "tgl"}]]
    ranges = ["tgl", "rate", "qPt", "dEdx", "nCl", "mult"]
    widgets = [["range", [v]] for v in ranges] + [["multiSelect", ["part"]], ["spinner", ["nBins"]], ["slider", ["minEntries"]]]
    show, sa.show = sa.show, lambda *a, **k: None
    try:
        page = sa.bokehDrawSA.fromArray(
            table(rows), None, figures, widgets, layout={"profiles": [[0, 1]], "histograms": [[2]], "points": [[3]]}, histogramArray=histograms, nPointRender=2000,
            widgetLayout={"Ranges": [[0, 1, 2, 3], [4, 5, 6]], "Parameters": [[7, 8]]}, page_layout="window", snapshots={"name": "standard page of the monitor", "states": STATES},
            parameterArray=[{"name": "nBins", "value": 12, "range": [2, 60]}, {"name": "minEntries", "value": 3, "range": [0, 200], "step": 1}])
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        save(page.pAll, filename=str(path), resources=INLINE, title="The standard page of the monitor")
    finally:
        sa.show = show
    return path


def main(argv=None) -> int:
    from ..engine.runner import Session
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="what", required=True)
    m = sub.add_parser("measure", help="play the states on a page and write the result")
    m.add_argument("page")
    m.add_argument("result")
    m.add_argument("--states", help='a file of "Save to file"')
    m.add_argument("--rounds", type=int, default=3)
    r = sub.add_parser("replay", help='play the steps of a file of "Save log" and compare them with what was written down')
    r.add_argument("page")
    r.add_argument("log")
    r.add_argument("result")
    r.add_argument("--rounds", type=int, default=3)
    r.add_argument("--use-text", action="store_true", help="also run the program texts of the log; read them first")
    for name, a, b in (("compare", "old", "new"), ("rows", "small", "large")):
        q = sub.add_parser(name)
        q.add_argument(a)
        q.add_argument(b)
    s = sub.add_parser("standard", help="make the standard page and measure it")
    s.add_argument("folder")
    s.add_argument("--rows", type=float, nargs="+", default=[1e5, 1e6])
    s.add_argument("--rounds", type=int, default=3)
    o = p.parse_args(argv)
    read = lambda f: json.loads(Path(f).read_text(encoding="utf-8"))
    if o.what == "compare":
        no, stop, warn = compare(read(o.old), read(o.new))
        for line in ["NOT COMPARABLE: " + x for x in no] + ["STOP: " + x for x in stop] + ["warning: " + x for x in warn]:
            print(line)
        if not no and not stop:
            print("all numbers are the same, nothing must stop")
        return 2 if no else 1 if stop else 0
    if o.what == "rows":
        for k, v in per_row(read(o.small), read(o.large)).items():
            print(f"{k}: {v} bytes per row")
        return 0
    session = Session()
    try:
        def one(page, result, states=None, **log):
            r = measure(session, page, states, o.rounds, **log)
            Path(result).write_text(json.dumps(r, indent=1, ensure_ascii=False), encoding="utf-8")
            print(text(r) + f"\n  written: {Path(result).resolve()}", flush=True)
            return r["errors_on_the_page"] or any(x["not_restored"] or not x["same_every_time"] for x in r["snapshots"])
        if o.what == "replay":
            bad = one(o.page, o.result, log=Path(o.log).read_text(encoding="utf-8"), use_text=o.use_text)
            r = read(o.result)
            return int(bool(bad) or bool(r["not_checked"]) or (bool(r["differs_from_the_log"]) and r["log_of"]["data"] == r["data"]))
        if o.what == "measure":
            from RootInteractive.InteractiveDrawing.bokeh.PageStates import checkFile
            return int(bool(one(o.page, o.result, checkFile(read(o.states), o.states) if o.states else None)))
        bad, results = False, []
        for rows in o.rows:
            page = standard_page(Path(o.folder) / f"monitor_standard_page_{int(rows)}_rows.html", int(rows))
            results.append(page.with_suffix(".json"))
            bad |= bool(one(page, results[-1]))
        if len(results) > 1:
            print("  " + "; ".join(f"{k}: {v} bytes per row" for k, v in per_row(read(results[0]), read(results[-1])).items()))
        return int(bad)
    finally:
        session.close()


if __name__ == "__main__":
    sys.exit(main())
