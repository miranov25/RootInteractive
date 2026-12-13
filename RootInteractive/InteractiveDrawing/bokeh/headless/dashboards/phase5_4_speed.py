"""PHASE_5_4: the frozen speed protocol of section 9 (T38) - the page, the timed actions and the 1.5x limit
(Claude10.RI, 2026-12-13).

In plain words: the Architect's limit (A5, 2026-12-12) is that a page with the change of a stage takes at most 1.5
times the time of the start commit, for the median and for the 95th percentile. This module fixes, before any timing
of the change, how that is measured (the protocol is "frozen": test_headless_phase5_4_speed.py checks its checksum,
so a change of it is a visible change of the test):

- the page: built by the public builder from a table without random numbers, N rows, with C range controls on the
  columns v0 .. v(C-1) (each uniform on [0, 1) with 10% NaN, see table()), the second control toggleable, and three figures in one
  tab: the histograms of v0 and v1 and a scatter of v1 against v0. The page draws at the start commit (no column has
  +-inf, which today blanks a page);
- the sizes: N = 2*10^5, 6*10^5, 10^6 rows; C = 5, 15, 30 controls;
- the actions, each a user action timed in Chromium until every changed figure is drawn again (the method of
  PHASE_5_3, dashboards/benchmark_interaction.py, "Drawn again"), set on the page's own widgets:
    load     open the page until Bokeh is idle and two frames later (a fresh page each time);
    cut      the range slider of v0 from its full range to [0.25, 0.75];
    reset    back to its full range;
    on_off   the toggleable control's filter switched on and off again (both times count): today the "disable"
             toggle, in stage 1 the popup ("−∅", then "off": today's "on" removes the missing values, so "−∅" is
             like with like; "+∅" at the full range keeps every row and changes nothing);
  and in stage 1 also (no old counterpart, P-D3: compared with today's cut on the same column, and reported):
    cut_remove_missing   the cut of v0 while v0 removes missing values (popup "−∅"): like with like, today's cut;
    outside              the popup of v0 set to "¬+∅" (outside the range);
    only_missing         the popup of v0 set to "∅" (only the rows with missing values);
- the repeats: 2 warm-up actions, then 21 timed (the 95th percentile of 21 is the 20th smallest, not the largest);
  load 5 times;
- reported: median, 95th percentile, mean, smallest and largest; the rows kept after the action (more rows are kept
  with +∅: intended extra rows, reported, not counted as overhead); the JavaScript heap after load (MiB);
- the limit: for each action, size and number of controls, the stage's median and 95th percentile are at most 1.5 times
  the start commit's, like with like. The start commit's numbers are a baseline run on alma2 at stage 1a (the code
  of the start commit), kept in headless/phase5_4_speed_baseline_alma2.tsv; stage 1b's run on alma2 is compared
  with it (RI_PHASE5_4_SPEED_BASELINE=<file>).

The results go to test_logs/phase5_4_speed.tsv (one line per action) and test_logs/phase5_4_speed_<time>/ (samples).
"""
from __future__ import annotations

import hashlib
import json
import math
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
PROTOCOL = {"rows": ROWS, "controls": CONTROLS, "warmup": WARMUP, "timed": TIMED, "loads": LOADS, "limit": LIMIT,
            "cut": CUT, "compared": "see GATED",
            "page": "v0..v(C-1) uniform [0,1) 10% NaN (v1: i%10==0, v_k: i%10==k%3+1), control 1 toggleable, histograms of v0 and v1, scatter v1(v0)",
            "method": "drawn again: PHASE_5_3 move-v2 end rule (benchmark_interaction.MOVE_JS), a user action instead",
            "actions": "slider value | toggle 'disable' (today) | popup MenuItemClick (stage 1)"}


def protocol_sha256() -> str:
    """The checksum of the frozen protocol (a change of the protocol changes it)."""
    return hashlib.sha256(json.dumps(PROTOCOL, sort_keys=True, default=list).encode()).hexdigest()


def table(rows: int, controls: int = max(CONTROLS)) -> pd.DataFrame:
    """v0 .. v(controls-1): ((a_k i) mod N + 0.5) / N with a_k = 7919 + 2k (no random numbers); 10% NaN in each
    column: v1 (the toggleable one) where i mod 10 = 0, every other v_k where i mod 10 = (k mod 3) + 1. So today's
    rule (a missing value is never inside a range) keeps 70% of the rows at load for any number of controls (not 0),
    switching v1 on removes 10% more, and the cut of v0 halves the rest."""
    i = np.arange(rows, dtype=np.int64)
    out = {"i": i}
    for k in range(controls):
        v = (((7919 + 2 * k) * i) % rows + 0.5) / rows
        v[i % 10 == (0 if k == 1 else k % 3 + 1)] = np.nan
        out[f"v{k}"] = v
    return pd.DataFrame(out)


def page_arrays(controls: int):
    widgets = [["range", [f"v{k}"], {"name": f"ctl_{k}", **({"toggleable": True} if k == 1 else {})}]
               for k in range(controls)]
    hist = [{"name": "h0", "variables": ["v0"], "nbins": 20, "range": [0, 1]},
            {"name": "h1", "variables": ["v1"], "nbins": 20, "range": [0, 1]}]
    figures = [[["bin_center"], ["bin_count"], {"source": "h0", "name": "fig_h0"}],
               [["bin_center"], ["bin_count"], {"source": "h1", "name": "fig_h1"}],
               [["v0"], ["v1"], {"name": "fig_scatter", "size": 2}],
               {"size": 3}]
    names = [f"ctl_{k}" for k in range(controls)]
    return {"histogramArray": hist, "layout": [["fig_h0", "fig_h1", "fig_scatter"], {"plot_height": 300}],
            "widgetLayout": [names[k:k + 5] for k in range(0, controls, 5)], "nPointRender": 10_000}, widgets, figures


def build_page(path: Path, rows: int, controls: int) -> Path:
    import RootInteractive.InteractiveDrawing.bokeh.bokehDrawSA as sa
    from bokeh.io import save
    from bokeh.plotting import output_file
    kwargs, widgets, figures = page_arrays(controls)
    df = table(rows, controls)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    output_file(str(path), mode="inline", title=f"PHASE_5_4 speed {rows} rows {controls} controls")
    show, sa.show = sa.show, (lambda *a, **k: None)
    try:
        page = sa.bokehDrawSA.fromArray(df, None, figures, widgets, **kwargs)
    finally:
        sa.show = show
    save(page.pAll)
    return path


def stats(values) -> dict:
    v = sorted(float(x) for x in values if x == x)
    if not v:
        return {"n": 0, "median": math.nan, "p95": math.nan, "mean": math.nan, "min": math.nan, "max": math.nan}
    k = max(0, math.ceil(0.95 * len(v)) - 1)        # the 95th percentile: the ceil(0.95 n)-th smallest
    return {"n": len(v), "median": float(np.median(v)), "p95": v[k], "mean": float(np.mean(v)), "min": v[0],
            "max": v[-1]}


def within_limit(stage: dict, start: dict, limit: float = LIMIT) -> tuple:
    """The limit A5: the stage's median and 95th percentile at most `limit` times the start commit's."""
    ok = stage["median"] <= limit * start["median"] and stage["p95"] <= limit * start["p95"]
    return ok, f"median {stage['median']:.1f} / {start['median']:.1f}, p95 {stage['p95']:.1f} / {start['p95']:.1f} ms"


# The timed action in Chromium: the PHASE_5_3 rule for "drawn again" (benchmark_interaction.MOVE_JS), with the slider
# move replaced by one user action of the protocol: a slider value, today's "disable" toggle, or a popup choice.
def action_js() -> str:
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
    const s = one(m => m.type === 'RangeSlider' && m.name === spec.field, 'range slider on ' + spec.field);
    act = () => { s.value = spec.value === 'FULL' ? [s.start, s.end] : spec.value };
  } else if (spec.kind === 'toggle') {          // today's toggleable: the one Toggle "disable" (active = filter off)
    const t = one(m => m.type === 'Toggle', 'Toggle');
    act = () => { t.active = spec.value };
  } else if (spec.kind === 'popup') {           // stage 1: the popup of the control, one menu item
    const d = one(m => m.name === 'popup:' + spec.control, 'popup:' + spec.control);
    const {MenuItemClick} = Bokeh.require('core/bokeh_events');
    act = () => d.trigger_event(new MenuItemClick(spec.value));
  } else throw Error('unknown action ' + spec.kind);
""" + body


HAS_POPUP_JS = r"""() => [...Bokeh.documents[0]._all_models.values()].some(m => m.name === 'popup:ctl_1')"""
KEPT_JS = r"""() => { const f = [...Bokeh.documents[0]._all_models.values()].filter(m => m.type === 'LazyIntersectionFilter');
  return f.length === 1 ? f[0].get_indices().length : null }"""


def plan(stage: bool) -> list:
    """The timed sequences of one page: each a list of (name, step); a repeat does the steps in order, each timed on
    its own until drawn again, and the time of a step goes to its name ("back" for a step that only brings the page
    back: reported, not gated). `stage` (the page has the popups) adds the actions with no old counterpart and does
    on_off with the popup. Every sequence ends in the state of the page at load."""
    cut = {"kind": "slider", "field": "v0", "value": list(CUT)}
    full = {"kind": "slider", "field": "v0", "value": "FULL"}
    pop = lambda c, v: {"kind": "popup", "control": c, "value": v}
    seqs = [[("cut", cut), ("reset", full)]]
    if stage:
        seqs += [[("on_off", pop("ctl_1", "−∅")), ("on_off", pop("ctl_1", "off"))],
                 [("back", pop("ctl_0", "−∅")), ("cut_remove_missing", cut), ("back", full), ("back", pop("ctl_0", "+∅"))],
                 [("outside", pop("ctl_0", "¬+∅")), ("back", pop("ctl_0", "+∅"))],
                 [("only_missing", pop("ctl_0", "∅")), ("back", pop("ctl_0", "+∅"))]]
    else:
        seqs += [[("on_off", {"kind": "toggle", "value": False}), ("on_off", {"kind": "toggle", "value": True})]]
    return seqs


ACTIONS = ("load", "cut", "reset", "on_off", "cut_remove_missing", "outside", "only_missing")
GATED = {"load": "load", "cut": "cut", "reset": "reset", "on_off": "on_off", "cut_remove_missing": "cut",
         "outside": "cut", "only_missing": "cut"}     # the start commit's action each is compared with
