"""PHASE_5_4: the speed protocol of section 9 (T38) - pages, timed actions, the checks of each action's rows and
figures, and the gate of the 1.5x limit (Claude10.RI, 2026-12-13; version 3 of 2026-12-15, after the review of
stage 1a v0.2).

In plain words: the Architect's limit (A5, 2026-12-12): with the change a page takes at most 1.5 times the time of
the start commit, for the median and for the 95th percentile; the rule (decision of 2026-12-14, option c): strict,
one valid complete measurement. This module fixes how that is measured before anything of the change is timed. Its
bytes, and the bytes of every file the measurement executes (PROTOCOL_FILES: the timing driver, the page builders,
the oracles, the browser harness), are frozen: test_headless_phase5_4_speed_gate.py holds their expected SHA-256, so
any change of any of them is visible in a review (review D03).

What is compared (reviews C01, C03, C04, D01, D02):
- the start commit and the stage in the same run, in the same browser: the start commit's pages are built by the
  start tree (RI_PHASE5_4_START_TREE, a clean checkout of the merge d9e530c, checked before use: review D04), the
  stage's by the code under test (dashboards/phase5_4_start_tree.py); the two pages of each size are built and timed
  old then new, or new then old, in turn from page to page (the order is per page, not per repeat);
- like with like: the stage's pages are built with the page-wide setting missing="reject" (every control −∅), which
  keeps exactly the rows the start commit keeps on these tables (they have NaN, no ±inf); the default +∅ is measured
  separately on three pages and reported, never gated (its extra rows are intended, decision 3 of 2026-12-13);
- the work of every load and of every repeat of every step is checked after it, outside the timed interval
  (review D02): the selected rows by their number and two order-aware digests of their indices (a different row,
  a swapped pair or another order changes them), and what the page's figures computed - the histograms' bins, the
  known-answer page's weighted profile, and on the calibration page the facet grid's entries, medians and drawn
  lines against dfdraw's statistics (the PHASE_5_3 oracle);
- the pages: the synthetic page in 9 sizes (2*10^5, 6*10^5, 10^6 rows x 5, 15, 30 range controls; three figures);
  the known-answer page at 10^6 rows (its six controls; the start commit cannot draw it - a column with +inf blanks
  it, the defect of the phase - so it is timed for the stage only and reported, not gated); a calibration page, the
  facet grid of PHASE_5_3 (one shared histogram, dfdraw's statistics, 4 facets x 5 groups) at 10^6 rows with range
  controls on qMaxExpR0 and fHadronicRate (columns with no missing value);
- the actions, each timed until every changed figure is drawn again (the PHASE_5_3 rule of
  benchmark_interaction.MOVE_JS): load (5 times, a fresh page each); cut (a slider to [0.25, 0.75]) and its reset;
  switching a control on and off as two separate series "on" and "off" (review D01; today the "disable" toggle, in
  stage 1 the popup "−∅" then "off"); and for the stage only, compared with the start commit's cut on the same
  column (P-D3): outside (after the cut, the popup "¬−∅", and back) and only missing (the popup "∅", and back);
- repeats: 2 warm-up actions, then 21 timed; reported: median, 95th percentile (the ceil(0.95 n)-th smallest),
  mean, smallest, largest, the rows kept after the action, and the page's memory (review D13): the V8 heap plus the
  typed arrays' backing store (Chromium's Runtime.getHeapUsage, usedSize + backingStorageSize), after load with
  garbage collected (retained), and after the last action before and after garbage collection (scratch, retained);
  one sample each, not the process's memory and not a continuously monitored peak.

The gate (gate()): a candidate run on alma2, the start tree checked before the first build and again at the end
(the clean merge d9e530c), the candidate's code identified, the protocol's files the frozen ones, the versions
recorded and the same in both builders, every expected series present once, valid, with its full number of finite
positive samples and its expected popups, each matched stage action within 1.5 times the start commit's comparator
in median and in 95th percentile. A run with any override is "diagnostic" and is never accepted.
"""
from __future__ import annotations

import hashlib
import importlib.util
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# protocol version 4 (stage 1b v0.2, review H07 and the Architect's 5-10 minute protocol of 2026-12-15): the pages
# that decide - the largest table with few and with many controls, the smallest base time (200000 rows, 30
# controls, where v3 failed), the calibration page - and 3 loads instead of 5 (the 95th percentile of 3 or 5 loads is
# their largest, as before); the untimed steps "back" without the quiet time of a timed step (restore_js); the timed
# repeats (21: the 95th percentile is the second largest), the checks of every repeat of every step and the limit
# are unchanged. Version 3 (9 synthetic pages, the known-answer page, 5 loads) is
# in the git history; its valid failure of 2026-12-15 (STEP2665) stays the record of stage 1b v0.1.
PROTOCOL_VERSION = 4
ROWS = (200_000, 1_000_000)
CONTROLS = (5, 30)
MATCHED_PAGES = (("synthetic", 200_000, 30), ("synthetic", 1_000_000, 5), ("synthetic", 1_000_000, 30),
                 ("calibration", 1_000_000, None))
DEFAULT_PAGES = (("synthetic", 1_000_000, 30),)
WARMUP = 2
TIMED = 21
LOADS = 3
LIMIT = 1.5
CUT = (0.25, 0.75)
TIMEOUT_MS = 120_000
START_COMMIT = "d9e530c58a7be7d824e34e67647580169cbd7c46"
BIG = 1_000_000
CALIBRATION_GRID = "4x5"
CALIBRATION_CUT = (0.95, 1.05)

# the stage's matched actions and the start commit's action each is compared with (P-D3: the nearest old one); "on"
# and "off" are two series, each against the same direction of the start commit (review D01)
GATED = {"load": "load", "cut": "cut", "reset": "reset", "on": "on", "off": "off", "outside": "cut",
         "only_missing": "cut"}
START_ACTIONS = {"synthetic": ("load", "cut", "reset", "on", "off"), "calibration": ("load", "cut", "reset")}
STAGE_ACTIONS = {"synthetic": ("load", "cut", "reset", "on", "off", "outside", "only_missing"),
                 "calibration": ("load", "cut", "reset"), "known_answer": ("load", "cut", "reset", "on", "off")}
DIAGNOSTIC_ACTIONS = ("load", "cut", "reset")

# every file the measurement executes, relative to the headless folder: frozen by their SHA-256 (review D03)
PROTOCOL_FILES = (
    "dashboards/phase5_4_speed.py",            # this protocol: pages, actions, checks, statistics, gate
    "test_headless_phase5_4_speed.py",         # the timing driver
    "dashboards/phase5_4_start_tree.py",       # the start tree's check and builder
    "dashboards/phase5_4_known_answer.py",     # the known-answer page
    "dashboards/facet_grid_native.py",         # the calibration page and its dfdraw oracle
    "dashboards/benchmark_pages.py",           # the calibration page's table
    "dashboards/invariance_oracle.py",         # the oracle's profile
    "oracles/histograms.py",                   # ... and its binning
    "dashboards/benchmark_interaction.py",     # the "drawn again" rule (MOVE_JS, INSTALL_JS), heap, tab, machine
    "engine/runner.py",                        # the browser session
    "engine/vendor.py",                        # the pinned page scripts served to the page
    "engine/compile_cache.py",                 # the compile cache of both builders
    "conftest.py",                             # the browser fixture
)


def pages() -> list:
    """The matched pages of the protocol: (kind, rows, controls). controls is None for the pages with their own
    controls."""
    return list(MATCHED_PAGES)


def page_key(kind: str, rows: int, controls) -> str:
    return f"{kind}:{rows}:{controls or '-'}"


def samples_expected(action: str) -> int:
    return LOADS if action == "load" else TIMED


def inventory() -> dict:
    """The series a complete candidate run has: {(role, page key, action): number of samples}. role: start, stage
    (matched, gated) or default (+∅, reported)."""
    out = {}
    for kind, rows, controls in pages():
        key = page_key(kind, rows, controls)
        for a in START_ACTIONS.get(kind, ()):
            out[("start", key, a)] = samples_expected(a)
        for a in STAGE_ACTIONS[kind]:
            out[("stage", key, a)] = samples_expected(a)
    for kind, rows, controls in DEFAULT_PAGES:
        for a in DIAGNOSTIC_ACTIONS:
            out[("default", page_key(kind, rows, controls), a)] = samples_expected(a)
    return out


def expected_popups(role: str, page: str) -> list:
    """The names of the popups a page must have (sorted): none at the start commit; one per control in the stage
    (popup:<control name>, or popup:<column> for a control without a name)."""
    if role == "start":
        return []
    kind, _, controls = page.split(":")
    if kind == "synthetic":
        names = [f"ctl_{k}" for k in range(int(controls))]
    elif kind == "known_answer":
        names = ["ctl_x", "ctl_b", "ctl_c", "ctl_d", "ctl_al", "ctl_b_slider"]
    else:
        names = ["qMaxExpR0", "fHadronicRate"]
    return sorted("popup:" + n for n in names)


# ============================================================================================== the tables
def table(rows: int, controls: int = max(CONTROLS)) -> pd.DataFrame:
    """v0 .. v(controls-1): ((a_k i) mod N + 0.5) / N with a_k = 7919 + 2k (no random numbers); 10% NaN in each
    column: v1 (the toggleable one) where i mod 10 = 0, every other v_k where i mod 10 = (k mod 3) + 1. So today's
    rule (a missing value is never inside a range) keeps 70% of the rows at load for any number of controls (not 0),
    switching v1 on removes 10% more, and the cut of v0 halves the rest. No ±inf: −∅ keeps today's rows."""
    i = np.arange(rows, dtype=np.int64)
    out = {"i": i}
    for k in range(controls):
        v = (((7919 + 2 * k) * i) % rows + 0.5) / rows
        v[i % 10 == (0 if k == 1 else k % 3 + 1)] = np.nan
        out[f"v{k}"] = v
    return pd.DataFrame(out)


def _by_path(name: str, file: str):
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(file))
        m = importlib.util.module_from_spec(spec)
        sys.modules[name] = m
        spec.loader.exec_module(m)
    return sys.modules[name]


def known_answer_module():
    return _by_path("phase5_4_known_answer_for_speed", "phase5_4_known_answer.py")


def facet_module():
    import RootInteractive.InteractiveDrawing.bokeh.headless.dashboards.facet_grid_native as F
    return F


# ============================================================================================== building a page
def supports_missing() -> bool:
    from RootInteractive.InteractiveDrawing.bokeh.RangeFilter import RangeFilter
    return "missing" in RangeFilter.properties()


def _arrays(kind: str, rows: int, controls):
    """(table, figures, widgets, keyword arguments) of a page."""
    if kind == "synthetic":
        widgets = [["range", [f"v{k}"], {"name": f"ctl_{k}", **({"toggleable": True} if k == 1 else {})}]
                   for k in range(controls)]
        hist = [{"name": "h0", "variables": ["v0"], "nbins": 20, "range": [0, 1]},
                {"name": "h1", "variables": ["v1"], "nbins": 20, "range": [0, 1]}]
        figures = [[["bin_center"], ["bin_count"], {"source": "h0", "name": "fig_h0"}],
                   [["bin_center"], ["bin_count"], {"source": "h1", "name": "fig_h1"}],
                   [["v0"], ["v1"], {"name": "fig_scatter", "size": 2}], {"size": 3}]
        names = [f"ctl_{k}" for k in range(controls)]
        return table(rows, controls), figures, widgets, {
            "histogramArray": hist, "layout": [["fig_h0", "fig_h1", "fig_scatter"], {"plot_height": 300}],
            "widgetLayout": [names[k:k + 5] for k in range(0, controls, 5)], "nPointRender": 10_000}
    if kind == "known_answer":
        K = known_answer_module()
        df = K.table(rows)
        kwargs, widgets, figures, _ = K.page_arrays(df)
        return df, figures, widgets, kwargs
    if kind == "calibration":
        F = facet_module()
        a = F.native_arrays(F.GRIDS[CALIBRATION_GRID], widgets=("qMaxExpR0", "fHadronicRate"), group_control=False)
        kw = {"histogramArray": a["histograms"], "parameterArray": a["parameters"], "layout": a["layout"],
              "widgetLayout": a["widgetLayout"]}
        if a.get("aliases"):
            kw["aliasArray"] = a["aliases"]
        return F.table(rows), a["figures"], a["widgets"], kw
    raise ValueError(f"unknown page {kind!r}")


def build(path: str, kind: str, rows: int, controls=None, mode: str = "matched") -> dict:
    """Build a page into `path` (inline resources) with the code RootInteractive is imported from. mode "matched":
    page-wide missing="reject" where the code has the setting (the stage), nothing where it has not (the start
    commit); "default": no setting (+∅ in the stage). Returns what was built with."""
    import RootInteractive
    import RootInteractive.InteractiveDrawing.bokeh.bokehDrawSA as sa
    from bokeh.io import save
    from bokeh.plotting import output_file
    df, figures, widgets, kwargs = _arrays(kind, rows, controls)
    has = supports_missing()
    if mode == "matched" and has:
        kwargs = dict(kwargs, missing="reject")
    output_file(str(path), mode="inline", title=f"PHASE_5_4 speed {kind} {rows} {controls or ''}")
    show, sa.show = sa.show, (lambda *a, **k: None)
    try:
        page = sa.bokehDrawSA.fromArray(df, None, figures, widgets, **kwargs)
    finally:
        sa.show = show
    if kind == "known_answer":
        page.plotDict["selection"].height = 250
    save(page.pAll)
    tree = Path(RootInteractive.__file__).resolve().parents[1]
    return {"path": str(path), "supports_missing": has, "mode": mode, "tree": str(tree)}


# ============================================================================================== opening a page
def open_page(session, path):
    """Open the saved page in a fresh browser context of the session (the PHASE_5 harness: the pinned page scripts
    served locally, every other request blocked and reported). Returns (context, page, errors)."""
    from ..engine import vendor
    from ..engine.runner import HELPER_JS
    routes = {pat.replace("**/", "/"): p for pat, p in vendor.routes().items()}
    ctx = session.browser.new_context()
    page = ctx.new_page()
    errors = []
    page.on("pageerror", lambda exc: errors.append("pageerror: " + str(exc)))
    page.on("console", lambda msg: errors.append("console.error: " + msg.text) if msg.type == "error" else None)

    def route(req):
        uri = req.request.url
        if uri.startswith("file:"):
            return req.continue_()
        for suffix, local in routes.items():
            if uri.split("?")[0].endswith(suffix):
                return req.fulfill(path=str(local), content_type="text/javascript")
        errors.append("blocked request: " + uri)
        return req.abort()
    page.route("**/*", route)
    page.add_init_script(HELPER_JS)
    page.goto(Path(path).resolve().as_uri())
    page.wait_for_function("window.Bokeh && Bokeh.documents.length > 0 && Bokeh.documents[0].is_idle",
                           timeout=600_000)
    return ctx, page, errors


def memory_mib(cdp, collect: bool) -> float:
    """The page's memory (review D13): V8's heap plus the typed arrays' backing store (Runtime.getHeapUsage), in MiB,
    after a garbage collection when `collect` (what the page retains), else as it is (with the action's scratch)."""
    if collect:
        cdp.send("HeapProfiler.collectGarbage")
    h = cdp.send("Runtime.getHeapUsage")
    if "backingStorageSize" not in h:
        raise AssertionError(f"this Chromium reports no backingStorageSize, so the typed arrays cannot be counted: {h}")
    return (h["usedSize"] + h["backingStorageSize"]) / 1048576


# ============================================================================================== expected rows
def _finite_limits(v):
    f = v[np.isfinite(v)]
    return float(f.min()), float(f.max())


# two lanes of an order-aware digest of the selected indices: each index is mixed with its position (murmur3's
# finaliser on 32-bit words) and the mixed words are added modulo 2^32. A different row, a swapped pair, a doubled
# row or another order changes them (review D02: the additive sums of v0.2 were fooled by rows 27, 78 -> 2, 103).
LANES = ((0x9E3779B1, 0x85EBCA77), (0xC2B2AE3D, 0x27D4EB2F))
DIGEST_JS = r"""(idx) => {
  const lanes = [[0x9E3779B1, 0x85EBCA77], [0xC2B2AE3D, 0x27D4EB2F]];
  const out = [];
  for (const [c1, c2] of lanes) {
    let s = 0;
    for (let k = 0; k < idx.length; k++) {
      let a = (Math.imul(idx[k], c1) + Math.imul(k, c2) + 0x165667B1) >>> 0;
      a = (a ^ (a >>> 15)) >>> 0; a = Math.imul(a, 0x2C1B3C6D) >>> 0;
      a = (a ^ (a >>> 12)) >>> 0; a = Math.imul(a, 0x297A2D39) >>> 0;
      a = (a ^ (a >>> 15)) >>> 0;
      s = (s + a) >>> 0;
    }
    out.push(s);
  }
  return out }"""


def digest(indices) -> list:
    """numpy's DIGEST_JS of ascending row indices."""
    x = np.asarray(indices, dtype=np.uint32)
    k = np.arange(x.size, dtype=np.uint32)
    out = []
    with np.errstate(over="ignore"):
        for c1, c2 in LANES:
            a = x * np.uint32(c1) + k * np.uint32(c2) + np.uint32(0x165667B1)
            a ^= a >> np.uint32(15)
            a *= np.uint32(0x2C1B3C6D)
            a ^= a >> np.uint32(12)
            a *= np.uint32(0x297A2D39)
            a ^= a >> np.uint32(15)
            out.append(int(a.sum(dtype=np.uint64) & np.uint64(0xFFFFFFFF)))
    return out


# what the check reads from each page: the histograms' bins; profiles' columns; the lines of a facet grid entry
FP_SPEC = {"synthetic": {"hists": ["h0", "h1"], "profiles": {}, "lines": None},
           "known_answer": {"hists": ["hx", "hb", "hal"], "profiles": {"hbx_1": ["entries"]}, "lines": None},
           "calibration": {"hists": [], "profiles": {"hGrid_0": ["entries", "quantile_0"]}, "lines": "grid1"}}

FINGERPRINT_JS = r"""(spec) => {
  const ms = [...Bokeh.documents[0]._all_models.values()];
  const f = ms.filter(m => m.type === 'LazyIntersectionFilter');
  if (f.length !== 1) return {error: f.length + ' intersections'};
  const idx = f[0].get_indices();
  const dig = (""" + DIGEST_JS + r""")(idx);
  const out = {count: idx.length, digest: dig};
  for (const n of spec.hists) {
    const h = ms.filter(m => m.name === n && (m.type === 'HistogramCDS' || m.type === 'HistoNdCDS'));
    out['hist:' + n] = h.length === 1 ? Array.from(h[0].get_column('bin_count')) : h.length + ' histograms ' + n }
  for (const [n, cols] of Object.entries(spec.profiles)) {
    const p = ms.filter(m => m.name === n && m.type === 'HistoNdProfile');
    for (const c of cols) out['profile:' + n + ':' + c] = p.length === 1 ? Array.from(p[0].get_column(c) || []) : p.length + ' profiles ' + n }
  if (spec.lines) {
    const lines = {};
    for (const m of ms) {
      if (m.type !== 'GlyphRenderer' || !m.name || !m.name.startsWith(spec.lines + '[')) continue;
      const g = m.glyph, s = m.data_source;
      if (s.update && s._needs_update) s.update();
      if (m.name in lines) return {error: 'two lines named ' + m.name};
      lines[m.name] = {x: Array.from(s.get_column(g.x.field) || []), y: Array.from(s.get_column(g.y.field) || [])} }
    out['lines:' + spec.lines] = lines }
  return out }"""

POPUPS_JS = r"""() => [...Bokeh.documents[0]._all_models.values()].filter(m => m.name && m.name.startsWith('popup:')).map(m => m.name).sort()"""


class Model:
    """numpy's selection of a page and what its figures must show: each control's column, its filter's range, whether
    it is on, and its state (the start commit's rule, or the stage's −∅ / +∅ / ¬−∅ / ∅). Actions change it as the
    page's widgets do. fingerprint() is cached by state: the states of a sequence repeat."""

    def __init__(self, kind: str, rows: int, controls, stage: bool, mode: str):
        self.kind, self.stage, self.mode = kind, stage, mode
        state0 = "reject" if (not stage or mode == "matched") else "include"
        self.c = {}
        self._cache = {}
        if kind == "synthetic":
            df = table(rows, controls)
            for k in range(controls):
                self.c[f"v{k}"] = dict(v=df[f"v{k}"].to_numpy(), lo=-np.inf, hi=np.inf, on=k != 1, state=state0,
                                       slider=f"v{k}", popup=f"ctl_{k}")
            self.hist = {"h0": (df["v0"].to_numpy(), 20, (0, 1)), "h1": (df["v1"].to_numpy(), 20, (0, 1))}
        elif kind == "known_answer":
            K = known_answer_module()
            df = K.table(rows)
            for f in ("x", "b", "c"):
                self.c[f] = dict(v=df[f].to_numpy(), lo=-np.inf, hi=np.inf, on=True, state=state0, slider=f,
                                 popup=f"ctl_{f}")
            al = K.alias_values(df)
            self.c["al"] = dict(v=al, lo=-np.inf, hi=np.inf, on=True, state=state0, slider="al", popup="ctl_al")
            d = df["d"].to_numpy()
            dlo, dhi = _finite_limits(d) if stage else (float(np.nanmin(d)), float(np.nanmax(d)))
            self.c["d"] = dict(v=d, lo=dlo, hi=dhi, on=True, state=state0, slider=None, popup="ctl_d")
            b = df["b"].to_numpy()
            blo, bhi = _finite_limits(b)
            mid, step = blo / 2 + bhi / 2, (bhi - blo) / 30
            self.c["b_slider"] = dict(v=b, lo=mid - step / 2, hi=mid + step / 2, on=False, state=state0, slider=None,
                                      popup="ctl_b_slider")
            self.hist = {"hx": (df["x"].to_numpy(), 20, (0, 1)), "hb": (b, 20, (0, 1)), "hal": (al, 2, (5, 25))}
            x = df["x"].to_numpy()
            self.profile = (x, b, df["w"].to_numpy())
        else:
            F = facet_module()
            df = F.table(rows)
            for f in ("qMaxExpR0", "fHadronicRate"):
                self.c[f] = dict(v=df[f].to_numpy().astype(np.float64), lo=-np.inf, hi=np.inf, on=True,
                                 state=state0, slider=f, popup=f"popup:{f}")
            self.hist = {}
            self.df = df
        self.n = len(df)

    def selected(self) -> np.ndarray:
        keep = np.ones(self.n, bool)
        for c in self.c.values():
            if not c["on"]:
                continue
            v = c["v"]
            fin = np.isfinite(v)
            inside = (v >= c["lo"]) & (v <= c["hi"])
            st = c["state"]
            if not self.stage:
                keep &= inside                                   # the start commit: a NaN is never inside
            elif st == "reject":
                keep &= fin & inside
            elif st == "include":
                keep &= inside | ~fin
            elif st == "outside_reject":
                keep &= fin & ~inside
            elif st == "only":
                keep &= ~fin
        return keep

    def apply(self, step: dict):
        if step["kind"] == "slider":
            c = next(x for x in self.c.values() if x["slider"] == step["field"])
            c["lo"], c["hi"] = (_finite_limits(c["v"]) if step["value"] == "FULL" else tuple(step["value"]))
        elif step["kind"] == "toggle":
            self.c[step["field"]]["on"] = not step["value"]      # the "disable" toggle: active means off
        elif step["kind"] == "popup":
            c = next(x for x in self.c.values() if x["popup"] in (step["control"], "popup:" + step["control"]))
            v = step["value"]
            c["on"] = v != "off"
            if v != "off":
                c["state"] = {"−∅": "reject", "+∅": "include", "¬−∅": "outside_reject", "∅": "only"}[v]

    def _key(self):
        return tuple((n, c["lo"], c["hi"], c["on"], c["state"]) for n, c in self.c.items())

    def fingerprint(self) -> dict:
        key = self._key()
        if key not in self._cache:
            self._cache[key] = self.fingerprint_of(self.selected())
        return self._cache[key]

    def count(self) -> int:
        return self.fingerprint()["count"]

    def fingerprint_of(self, sel) -> dict:
        """What the page must show when it selects the rows `sel` (FINGERPRINT_JS's keys)."""
        sel = np.asarray(sel, bool)
        idx = np.flatnonzero(sel)
        out = {"count": int(idx.size), "digest": digest(idx)}
        for name, (v, nb, rng) in self.hist.items():
            ok = sel & np.isfinite(v)
            out["hist:" + name] = np.histogram(v[ok], bins=nb, range=rng)[0].astype(float).tolist()
        if self.kind == "known_answer":
            x, b, w = self.profile
            placed = sel & np.isfinite(b) & (b >= 0) & (b <= 1)
            kx = np.clip(np.searchsorted(np.linspace(0, 1, 11), x, side="right") - 1, 0, 9)
            out["profile:hbx_1:entries"] = np.bincount(kx[placed], weights=w[placed], minlength=10).tolist()
        if self.kind == "calibration":
            F = facet_module()
            g = F.GRIDS[CALIBRATION_GRID]
            ref = F.dfdraw_profile(self.df, g, sel)
            out["profile:hGrid_0:entries"] = np.asarray(ref["entries"], float).tolist()
            out["profile:hGrid_0:quantile_0"] = np.asarray(ref["quantile_0"], float).tolist()
            out["lines:grid1"] = {f"grid1[{r},{c}]:{k}": {"x": np.asarray(x, float).tolist(),
                                                          "y": np.asarray(y, float).tolist()}
                                  for (r, c, k), (x, y) in F.oracle_lines(ref, g).items()}
        return out


def _same_numbers(got, want, rtol) -> str:
    """'' when `got` has exactly the shape of `want` and equal values (within rtol of the largest value, NaN only
    where NaN), else why not. Never broadcasts (review D10)."""
    if not isinstance(got, (list, tuple)):
        return f"not a list: {str(got)[:80]}"
    g = np.asarray([np.nan if x is None else x for x in got], float)
    w = np.asarray(want, float)
    if g.shape != w.shape:
        return f"shape {g.shape}, expected {w.shape}"
    if not np.array_equal(np.isnan(g), np.isnan(w)):
        return "NaN in other places"
    ok = ~np.isnan(w)
    scale = float(np.max(np.abs(w[ok]))) if ok.any() else 1.0
    if not np.allclose(g[ok], w[ok], rtol=rtol, atol=rtol * scale):
        k = int(np.flatnonzero(~np.isclose(g[ok], w[ok], rtol=rtol, atol=rtol * scale))[0])
        return f"value {k}: {g[ok][k]!r}, expected {w[ok][k]!r}"
    return ""


def compare(got: dict, want: dict) -> list:
    """The differences between what the page shows (FINGERPRINT_JS) and the model (fingerprint()); empty: equal.
    Counts, digests and bins exactly; profiles' columns and lines to 1e-9 relative, NaN only where NaN."""
    if not isinstance(got, dict):
        return [f"no fingerprint: {str(got)[:80]}"]
    if "error" in got:
        return [got["error"]]
    bad = []
    for k, w in want.items():
        g = got.get(k)
        if k in ("count", "digest"):
            if g != w:
                bad.append(f"{k} {g} (expected {w})")
        elif k.startswith("hist:"):
            why = _same_numbers(g, w, 0.0)
            if why:
                bad.append(f"{k}: {why}")
        elif k.startswith("profile:"):
            why = _same_numbers(g, w, 1e-9)
            if why:
                bad.append(f"{k}: {why}")
        elif k.startswith("lines:"):
            if not isinstance(g, dict) or sorted(g) != sorted(w):
                bad.append(f"{k}: lines {sorted(g)[:4] if isinstance(g, dict) else g} (expected {len(w)} lines)")
                continue
            for name in w:
                for axis in ("x", "y"):
                    why = _same_numbers(g[name][axis], w[name][axis], 1e-9)
                    if why:
                        bad.append(f"{k} {name} {axis}: {why}")
                        break
    return bad


def check(evaluate, model, kind) -> str:
    """What the page selects and shows now against the model: '' or the differences (outside any timing)."""
    bad = compare(evaluate(FINGERPRINT_JS, FP_SPEC[kind]), model.fingerprint())
    return "; ".join(bad)[:300]


# ============================================================================================== the timed actions
def action_js() -> str:
    """The PHASE_5_3 rule for "drawn again" (benchmark_interaction.MOVE_JS), with the slider move replaced by one user
    action: a slider's value, today's "disable" toggle, or a popup's menu choice."""
    from . import benchmark_interaction as bi
    src = bi.MOVE_JS
    head = "async ([range, timeoutMs]) => {"
    line = "  const slider = [...Bokeh.documents[0]._all_models.values()].find(m => m.type === 'RangeSlider');\n"
    assert src.startswith(head) and line in src and "slider.value = range;" in src, \
        "the PHASE_5_3 move changed: the protocol must be reviewed again"
    body = src[len(head):].replace(line, "").replace("slider.value = range;", "act();")
    return _ACT_HEAD + body


# version 4: a step that only brings the page back ("back", never timed) does not wait for the quiet time of a timed
# step (400 ms after the last change of a canvas): it waits until Bokeh is idle and two more frames are drawn; the
# page's rows and figures are then checked as after every step, and the next timed step starts from a page at rest
RESTORE_BODY = r"""
  act();
  const frame = () => new Promise(r => requestAnimationFrame(() => r()));
  await frame(); await frame();
  const t0 = performance.now();
  while (!Bokeh.documents[0].is_idle && performance.now() - t0 < timeoutMs) await frame();
  await frame(); await frame();
  return {ms: NaN, reason: Bokeh.documents[0].is_idle ? '' : 'not idle before the timeout', late: []};
}"""


def restore_js() -> str:
    """The untimed step "back" of version 4 (see RESTORE_BODY)."""
    return _ACT_HEAD + RESTORE_BODY


_ACT_HEAD = r"""async ([spec, timeoutMs]) => {
  const all_ = [...Bokeh.documents[0]._all_models.values()];
  const one = (f, what) => { const s = all_.filter(f); if (s.length !== 1) throw Error(s.length + ' x ' + what); return s[0] };
  let act;
  if (spec.kind === 'slider') {
    const s = one(m => (m.type === 'RangeSlider' || m.type === 'Slider') && m.name === spec.field, 'slider on ' + spec.field);
    act = () => { s.value = spec.value === 'FULL' ? [s.start, s.end] : spec.value };
  } else if (spec.kind === 'toggle') {          // today's toggleable: the one Toggle "disable" (active = filter off)
    const t = one(m => m.type === 'Toggle', 'Toggle');
    act = () => { t.active = spec.value };
  } else if (spec.kind === 'popup') {           // stage 1: the popup of the control, one menu item
    const name = spec.control.startsWith('popup:') ? spec.control : 'popup:' + spec.control;
    const d = one(m => m.name === name, name);
    const {MenuItemClick} = Bokeh.require('core/bokeh_events');
    act = () => d.trigger_event(new MenuItemClick(spec.value));
  } else throw Error('unknown action ' + spec.kind);
"""


def plan(kind: str, stage: bool, mode: str = "matched") -> list:
    """The timed sequences of one page: each a list of (name, step); a repeat does the steps in order, each timed on
    its own until drawn again, and the time of a step goes to its name ("back": a step that only brings the page back,
    checked, not gated). Every sequence ends in the page's state at load."""
    field = {"synthetic": "v0", "known_answer": "x", "calibration": "qMaxExpR0"}[kind]
    ctl = {"synthetic": "ctl_0", "known_answer": "ctl_x", "calibration": "qMaxExpR0"}[kind]
    cut = list(CALIBRATION_CUT if kind == "calibration" else CUT)
    s_cut = {"kind": "slider", "field": field, "value": cut}
    s_full = {"kind": "slider", "field": field, "value": "FULL"}
    pop = lambda c, v: {"kind": "popup", "control": c, "value": v}
    seqs = [[("cut", s_cut), ("reset", s_full)]]
    if mode == "default" or kind == "calibration":
        return seqs
    toggled = {"synthetic": "ctl_1", "known_answer": "ctl_b_slider"}[kind]
    if stage:
        seqs.append([("on", pop(toggled, "−∅")), ("off", pop(toggled, "off"))])
        if kind == "synthetic":
            seqs.append([("back", s_cut), ("outside", pop(ctl, "¬−∅")), ("back", pop(ctl, "−∅")), ("back", s_full)])
            seqs.append([("only_missing", pop(ctl, "∅")), ("back", pop(ctl, "−∅"))])
    elif kind == "synthetic":
        seqs.append([("on", {"kind": "toggle", "field": "v1", "value": False}),
                     ("off", {"kind": "toggle", "field": "v1", "value": True})])
    return seqs


def run_plan(evaluate, model, kind, stage, mode, timed=TIMED, js=None) -> tuple:
    """Every timed sequence of a page (plan()): `evaluate(js, arg)` is the page's evaluate. After every step of every
    repeat, warm-up included, the page's rows and figures are checked against the model, outside the timed interval
    (review D02). Returns ({name: times in ms}, {name: problems}, {name: rows kept after the step}). Version 4: the
    untimed steps "back" use restore_js() (a given `js`, as in the unit tests, serves both)."""
    rjs = js or restore_js()
    js = js or action_js()
    times, probs, kept = {}, {}, {}
    for seq in plan(kind, stage, mode):
        for rep in range(WARMUP + timed):
            for name, step in seq:
                m = evaluate(rjs if name == "back" else js, [step, TIMEOUT_MS])
                model.apply(step)
                if m.get("reason"):
                    probs.setdefault(name, []).append(f"repeat {rep}: {m['reason']} {m.get('late', [])[:2]}")
                if rep >= WARMUP:
                    times.setdefault(name, []).append(m["ms"])
                bad = check(evaluate, model, kind)
                if bad:
                    probs.setdefault(name, []).append(f"repeat {rep}, after {step}: {bad}")
                if rep == WARMUP:
                    kept.setdefault(name, model.count())
    return times, probs, kept


# ============================================================================================== statistics and gate
def stats(values) -> dict:
    v = sorted(float(x) for x in values)
    if not v or not all(math.isfinite(x) for x in v):
        return {"n": len(v), "median": math.nan, "p95": math.nan, "mean": math.nan, "min": math.nan, "max": math.nan}
    k = max(0, math.ceil(0.95 * len(v)) - 1)
    return {"n": len(v), "median": float(np.median(v)), "p95": v[k], "mean": float(np.mean(v)), "min": v[0],
            "max": v[-1]}


def within_limit(stage: dict, start: dict, limit: float = LIMIT) -> tuple:
    ok = stage["median"] <= limit * start["median"] and stage["p95"] <= limit * start["p95"]
    return ok, f"median {stage['median']:.1f} / {start['median']:.1f}, p95 {stage['p95']:.1f} / {start['p95']:.1f} ms"


def headless_dir() -> Path:
    return Path(__file__).resolve().parents[1]


def protocol_manifest(replace: dict = None) -> dict:
    """{file: SHA-256} of PROTOCOL_FILES (replace: {file: bytes} to see what a changed file would give)."""
    out = {}
    for f in PROTOCOL_FILES:
        data = (replace or {}).get(f)
        out[f] = hashlib.sha256(data if data is not None else (headless_dir() / f).read_bytes()).hexdigest()
    return out


def protocol_digest(replace: dict = None) -> str:
    """The SHA-256 of the manifest ("file sha256" lines in the order of PROTOCOL_FILES)."""
    m = protocol_manifest(replace)
    return hashlib.sha256("".join(f"{f} {m[f]}\n" for f in PROTOCOL_FILES).encode()).hexdigest()


META_VERSIONS = ("python", "numpy", "pandas", "bokeh", "chromium", "node")


def gate(series: list, meta: dict, frozen: str) -> list:
    """The problems that keep a run from passing the limit (empty: it passes). series: dicts with role, page, action,
    samples (ms), status, popups (the names); meta: mode, overridden, protocol, host, processes, versions,
    start_versions (of the start tree's builder), candidate (head, clean, production), start_before and start_after
    (the start tree's identity when first used and at the end)."""
    from . import phase5_4_start_tree as ST
    bad = []
    if meta.get("mode") != "candidate":
        bad.append(f"mode {meta.get('mode')!r}: only a candidate run is compared with the limit")
    if meta.get("overridden") is not False:
        bad.append(f"a setting of the protocol is overridden ({meta.get('overridden')!r})")
    if meta.get("protocol") != frozen:
        bad.append("the protocol's files are not the frozen ones")
    if not str(meta.get("host", "")).startswith("alma2"):
        bad.append(f"the machine is {meta.get('host')!r}, not alma2")
    if meta.get("processes") != 1:
        bad.append(f"the run was not one process ({meta.get('processes')!r})")
    v = meta.get("versions") or {}
    for k in META_VERSIONS:
        if not v.get(k):
            bad.append(f"the version of {k} is not recorded")
    sv = meta.get("start_versions") or {}
    for k in ("python", "numpy", "pandas", "bokeh"):
        if sv.get(k) != v.get(k):
            bad.append(f"the start tree's builder ran {k} {sv.get(k)!r}, the stage's {v.get(k)!r}")
    cand = meta.get("candidate") or {}
    if not cand.get("head") or not cand.get("production") or cand.get("clean") is not True:
        bad.append(f"the code under test is not identified as committed and clean: {cand}")
    for when in ("start_before", "start_after"):
        ident = meta.get(when)
        if not isinstance(ident, dict):
            bad.append(f"{when}: the start tree's identity is not recorded")
            continue
        for p in ST.problems(ident, START_COMMIT, ST.START_PRODUCTION):
            bad.append(f"{when}: the start tree is refused: {p}")
    if isinstance(meta.get("start_before"), dict) and meta.get("start_before") != meta.get("start_after"):
        bad.append("the start tree changed during the run")
    want = inventory()
    seen = {}
    for s in series:
        key = (s.get("role"), s.get("page"), s.get("action"))
        if key in seen:
            bad.append(f"{key}: twice")
        seen[key] = s
    for key, n in want.items():
        s = seen.get(key)
        if s is None:
            bad.append(f"{key}: missing")
            continue
        vals = s.get("samples") or []
        if s.get("status") != "VALID":
            bad.append(f"{key}: status {s.get('status')!r}")
        if len(vals) != n:
            bad.append(f"{key}: {len(vals)} samples, {n} expected")
        if not all(isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) and x > 0
                   for x in vals):
            bad.append(f"{key}: a sample that is not a finite positive time")
        if s.get("popups") != expected_popups(key[0], key[1]):
            bad.append(f"{key}: popups {s.get('popups')!r}, expected {expected_popups(key[0], key[1])}")
    for key in seen:
        if key not in want:
            bad.append(f"{key}: not a series of the protocol")
    if bad:
        return bad
    for (role, page, action), s in seen.items():
        if role != "stage" or page.startswith("known_answer"):
            continue
        old = seen[("start", page, GATED[action])]
        ok, text = within_limit(stats(s["samples"]), stats(old["samples"]))
        if not ok:
            bad.append(f"{page} {action} over {LIMIT} x the start commit's {GATED[action]}: {text}")
    return bad
