"""PHASE_5_4: the speed protocol of section 9 (T38) - pages, timed actions, the checks of each action's rows, and
the gate of the 1.5x limit (Claude10.RI, 2026-12-13; version 2 of 2026-12-14, after the review of stage 1a).

In plain words: the Architect's limit (A5, 2026-12-12): with the change a page takes at most 1.5 times the time of
the start commit, for the median and for the 95th percentile; the rule (decision of 2026-12-14, option c): strict,
one valid complete measurement. This module fixes how that is measured before anything of the change is timed; its
bytes are frozen (test_headless_phase5_4_speed_gate.py checks their SHA-256), so any change of it is visible.

What is compared (review C01, C03, C04):
- the start commit and the stage in the same run, in the same browser: the start commit's pages are built by the
  start tree (RI_PHASE5_4_START_TREE, a checkout of the merge d9e530c), the stage's by the code under test
  (dashboards/phase5_4_start_tree.py); the pages of each size are built and timed old then new, or new then old, in
  turn (ABBA: the order changes from page to page);
- like with like: the stage's pages are built with the page-wide setting missing="reject" (every control −∅), which
  keeps exactly the rows the start commit keeps on these tables (they have NaN, no ±inf); the default +∅ is measured
  separately on three pages and reported, never gated (its extra rows are intended, decision 3 of 2026-12-13);
- the rows of every action are checked against numpy after the action, outside the timed interval: the number of
  selected rows, two sums of their indices, and the bins of the histograms;
- the pages: the synthetic page in 9 sizes (2*10^5, 6*10^5, 10^6 rows x 5, 15, 30 range controls; three figures);
  the known-answer page at 10^6 rows (its six controls; the start commit cannot draw it - a column with +inf blanks
  it, the defect of the phase - so it is timed for the stage only and reported, not gated); a calibration page, the
  facet grid of PHASE_5_3 (one shared histogram, dfdraw's statistics, 4 facets x 5 groups) at 10^6 rows with range
  controls on qMaxExpR0 and fHadronicRate;
- the actions, each timed until every changed figure is drawn again (the PHASE_5_3 rule of
  benchmark_interaction.MOVE_JS): load (5 times, a fresh page each); cut (a slider to [0.25, 0.75]) and its reset;
  on/off (today the "disable" toggle; in stage 1 the popup "−∅" then "off"); and for the stage only, compared with
  the start commit's cut on the same column (P-D3): outside (after the cut, the popup "¬−∅", and back) and only
  missing (the popup "∅", and back);
- repeats: 2 warm-up actions, then 21 timed; reported: median, 95th percentile (the ceil(0.95 n)-th smallest),
  mean, smallest, largest, the rows kept, the JavaScript heap after load and after the last action (MiB; heap only:
  not the typed arrays' backing store or the process memory).

The gate (gate()): a candidate run on alma2 with the start tree at the merge d9e530c, the protocol unchanged, every
expected series present once, valid, with its full number of finite positive samples, each matched stage action
within 1.5 times the start commit's comparator in median and in 95th percentile. A run with any override is
"diagnostic" and is never accepted.
"""
from __future__ import annotations

import hashlib
import importlib.util
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROWS = (200_000, 600_000, 1_000_000)
CONTROLS = (5, 15, 30)
WARMUP = 2
TIMED = 21
LOADS = 5
LIMIT = 1.5
CUT = (0.25, 0.75)
TIMEOUT_MS = 120_000
START_COMMIT = "d9e530c58a7be7d824e34e67647580169cbd7c46"
BIG = 1_000_000
CALIBRATION_GRID = "4x5"
CALIBRATION_CUT = (0.95, 1.05)

# the stage's matched actions and the start commit's action each is compared with (P-D3: the nearest old one)
GATED = {"load": "load", "cut": "cut", "reset": "reset", "on_off": "on_off", "outside": "cut", "only_missing": "cut"}
START_ACTIONS = {"synthetic": ("load", "cut", "reset", "on_off"), "calibration": ("load", "cut", "reset")}
STAGE_ACTIONS = {"synthetic": ("load", "cut", "reset", "on_off", "outside", "only_missing"),
                 "calibration": ("load", "cut", "reset"), "known_answer": ("load", "cut", "reset", "on_off")}
DIAGNOSTIC_ACTIONS = ("load", "cut", "reset")


def pages() -> list:
    """The pages of the protocol: (kind, rows, controls). controls is None for the pages with their own controls."""
    return ([("synthetic", r, c) for r in ROWS for c in CONTROLS]
            + [("known_answer", BIG, None), ("calibration", BIG, None)])


def page_key(kind: str, rows: int, controls) -> str:
    return f"{kind}:{rows}:{controls or '-'}"


def samples_expected(action: str) -> int:
    return LOADS if action == "load" else 2 * TIMED if action == "on_off" else TIMED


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
    for c in CONTROLS:
        for a in DIAGNOSTIC_ACTIONS:
            out[("default", page_key("synthetic", BIG, c), a)] = samples_expected(a)
    return out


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
        import RootInteractive.InteractiveDrawing.bokeh.headless.dashboards.facet_grid_native as F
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


# ============================================================================================== expected rows
def _finite_limits(v):
    f = v[np.isfinite(v)]
    return float(f.min()), float(f.max())


class Model:
    """numpy's selection of a page: each control's column, its filter's range, whether it is on, and its state
    (the start commit's rule, or the stage's −∅ / +∅ / ¬−∅ / ∅). Actions change it as the page's widgets do."""

    def __init__(self, kind: str, rows: int, controls, stage: bool, mode: str):
        self.kind, self.stage, self.mode = kind, stage, mode
        state0 = "reject" if (not stage or mode == "matched") else "include"
        self.c = {}
        if kind == "synthetic":
            df = table(rows, controls)
            for k in range(controls):
                self.c[f"v{k}"] = dict(v=df[f"v{k}"].to_numpy(), lo=-np.inf, hi=np.inf, on=k != 1, state=state0,
                                       slider=f"v{k}", popup=f"ctl_{k}")
            self.hist = {"h0": df["v0"].to_numpy(), "h1": df["v1"].to_numpy()}
        elif kind == "known_answer":
            K = known_answer_module()
            df = K.table(rows)
            for f in ("x", "b", "c"):
                self.c[f] = dict(v=df[f].to_numpy(), lo=-np.inf, hi=np.inf, on=True, state=state0, slider=f,
                                 popup=f"ctl_{f}")
            self.c["al"] = dict(v=K.alias_values(df), lo=-np.inf, hi=np.inf, on=True, state=state0, slider="al",
                                popup="ctl_al")
            d = df["d"].to_numpy()
            dlo, dhi = _finite_limits(d) if stage else (float(np.nanmin(d)), float(np.nanmax(d)))
            self.c["d"] = dict(v=d, lo=dlo, hi=dhi, on=True, state=state0, slider=None, popup="ctl_d")
            b = df["b"].to_numpy()
            blo, bhi = _finite_limits(b)
            mid, step = blo / 2 + bhi / 2, (bhi - blo) / 30
            self.c["b_slider"] = dict(v=b, lo=mid - step / 2, hi=mid + step / 2, on=False, state=state0, slider=None,
                                      popup="ctl_b_slider")
            self.hist = {"hx": df["x"].to_numpy()}
        else:
            import RootInteractive.InteractiveDrawing.bokeh.headless.dashboards.facet_grid_native as F
            df = F.table(rows)
            for f in ("qMaxExpR0", "fHadronicRate"):
                self.c[f] = dict(v=df[f].to_numpy().astype(np.float64), lo=-np.inf, hi=np.inf, on=True,
                                 state=state0, slider=f, popup=f"popup:{f}")
            self.hist = {}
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

    def fingerprint(self) -> dict:
        idx = np.flatnonzero(self.selected()).astype(np.int64)
        out = {"count": int(idx.size), "sum": int(idx.sum()), "hash": int(((idx * 2654435761) % 4294967296).sum())}
        sel = self.selected()
        for name, v in self.hist.items():
            ok = sel & np.isfinite(v)
            out[name] = np.histogram(v[ok], bins=20, range=(0, 1))[0].tolist()
        return out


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
    return r"""async ([spec, timeoutMs]) => {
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
""" + body


FINGERPRINT_JS = r"""(names) => {
  const ms = [...Bokeh.documents[0]._all_models.values()];
  const f = ms.filter(m => m.type === 'LazyIntersectionFilter');
  if (f.length !== 1) return {error: f.length + ' intersections'};
  const idx = f[0].get_indices();
  let sum = 0, hash = 0;
  for (let k = 0; k < idx.length; k++) { sum += idx[k]; hash += (idx[k] * 2654435761) % 4294967296 }
  const out = {count: idx.length, sum, hash};
  for (const n of names) { const h = ms.find(m => m.name === n && (m.type === 'HistogramCDS' || m.type === 'HistoNdCDS'));
                           out[n] = h ? Array.from(h.get_column('bin_count')) : null }
  return out }"""

HAS_POPUP_JS = r"""() => [...Bokeh.documents[0]._all_models.values()].some(m => m.name && m.name.startsWith('popup:'))"""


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
        seqs.append([("on_off", pop(toggled, "−∅")), ("on_off", pop(toggled, "off"))])
        if kind == "synthetic":
            seqs.append([("back", s_cut), ("outside", pop(ctl, "¬−∅")), ("back", pop(ctl, "−∅")), ("back", s_full)])
            seqs.append([("only_missing", pop(ctl, "∅")), ("back", pop(ctl, "−∅"))])
    elif kind == "synthetic":
        seqs.append([("on_off", {"kind": "toggle", "field": "v1", "value": False}),
                     ("on_off", {"kind": "toggle", "field": "v1", "value": True})])
    return seqs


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


def protocol_digest() -> str:
    """The SHA-256 of what the protocol executes: this file, the start-tree builder, and the PHASE_5_3 functions it
    reuses (the "drawn again" rule and its installation)."""
    from . import benchmark_interaction as bi
    here = Path(__file__).resolve().parent
    h = hashlib.sha256()
    for f in ("phase5_4_speed.py", "phase5_4_start_tree.py"):
        h.update((here / f).read_bytes())
    h.update(bi.MOVE_JS.encode())
    h.update(bi.INSTALL_JS.encode())
    return h.hexdigest()


def gate(series: list, meta: dict, frozen: str) -> list:
    """The problems that keep a run from passing the limit (empty: it passes). series: dicts with role, page,
    action, samples (ms), status, popups; meta: mode, start_commit, host, protocol, overridden, processes."""
    bad = []
    if meta.get("mode") != "candidate":
        bad.append(f"mode {meta.get('mode')!r}: only a candidate run is compared with the limit")
    if meta.get("overridden"):
        bad.append("a setting of the protocol is overridden")
    if meta.get("protocol") != frozen:
        bad.append("the protocol is not the frozen one")
    if meta.get("start_commit") != START_COMMIT:
        bad.append(f"the start tree is at {meta.get('start_commit')!r}, not the merge {START_COMMIT[:7]}")
    if not str(meta.get("host", "")).startswith("alma2"):
        bad.append(f"the machine is {meta.get('host')!r}, not alma2")
    if meta.get("processes", 1) != 1:
        bad.append("the run was split over several processes")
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
        v = s.get("samples") or []
        if s.get("status") != "VALID":
            bad.append(f"{key}: status {s.get('status')!r}")
        if len(v) != n:
            bad.append(f"{key}: {len(v)} samples, {n} expected")
        if not all(isinstance(x, (int, float)) and math.isfinite(x) and x > 0 for x in v):
            bad.append(f"{key}: a sample that is not a finite positive time")
        if (key[0] == "start") == bool(s.get("popups")):
            bad.append(f"{key}: popups {s.get('popups')!r} (the start commit has none, the stage has them)")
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
