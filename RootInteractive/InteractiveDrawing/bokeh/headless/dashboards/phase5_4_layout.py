"""PHASE_5_4 T15: the page of the layout checks, the same for the code under test and the start commit (Claude10.RI,
2026-12-14; review of stage 1a, C08).

In plain words: n range controls - the range slider, the single slider and the spinner pair in turn - on x (no
missing value), b (10% NaN), the alias al (computed in the browser) and a column with a 52-character name, in rows of
three (one in a narrow window), in two tabs of controls above 5 controls, with one histogram. The page is built by the
public builder. The module imports only RootInteractive, numpy, pandas and bokeh, and loads the known-answer table by
path, so the start commit's code can build the same page (dashboards/phase5_4_start_tree.py).

    build(path, n, per_row) -> {control name: {kind, column, control id, popup id, popups named, input ids}}
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

LONG = "dEdxTot_over_dEdxMax_ratio_corrected_for_the_gain_map"
KINDS = ("range", "slider", "spinnerRange")
COLUMNS = ("x", "b", "al", LONG)


def _known_answer():
    name = "phase5_4_known_answer_by_path"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name("phase5_4_known_answer.py"))
        m = importlib.util.module_from_spec(spec)
        sys.modules[name] = m
        spec.loader.exec_module(m)
    return sys.modules[name]


def controls(n: int) -> list:
    return [[KINDS[i % 3], [COLUMNS[i % 4]], {"name": f"ctl_{i}"}] for i in range(n)]


def rows(n: int, per_row: int = 3):
    """The widget layout: per_row controls in a row (3 in a wide window; 1 in a narrow one, where three controls side
    by side squeeze a slider to 0 px wide already at the start commit, MEASURED at 400 px); two tabs above 5."""
    names = [f"ctl_{i}" for i in range(n)]
    r = [names[k:k + per_row] for k in range(0, n, per_row)]
    if n <= 5:
        return r
    half = (len(r) + 1) // 2
    return {"Controls 1": r[:half], "Controls 2": r[half:]}


def build(path: str, n: int, per_row: int = 3, rows_in_table: int = 500) -> dict:
    import RootInteractive.InteractiveDrawing.bokeh.bokehDrawSA as sa
    from bokeh.io import save
    from bokeh.models import Dropdown, RangeSlider, Slider, Spinner
    from bokeh.plotting import output_file
    K = _known_answer()
    df = K.table(rows_in_table)
    df[LONG] = df["b"]
    hist = [{"name": "hx", "variables": ["x"], "nbins": 10, "range": [0, 1]}]
    figures = [[["bin_center"], ["bin_count"], {"source": "hx", "name": "fig_hx"}]]
    show, sa.show = sa.show, (lambda *a, **k: None)
    try:
        page = sa.bokehDrawSA.fromArray(df, None, figures, controls(n), histogramArray=hist,
                                        aliasArray=[dict(K.ALIAS)], layout=[["fig_hx"]], widgetLayout=rows(n, per_row))
    finally:
        sa.show = show
    output_file(str(path), mode="inline", title=f"PHASE_5_4 T15 layout {n}")
    save(page.pAll)
    dropdowns = list(page.pAll.select({"type": Dropdown}))
    cls = {"range": RangeSlider, "slider": Slider, "spinnerRange": Spinner}
    ids = {}
    for kind, cols, opt in controls(n):
        name = opt["name"]
        ctl = page.plotDict[name]
        mine = [d for d in dropdowns if d.name == f"popup:{name}"]
        ids[name] = {"kind": kind, "column": cols[0], "control": ctl.id, "popup": mine[0].id if mine else None,
                     "popups_named": len(mine), "inputs": [w.id for w in ctl.select({"type": cls[kind]})]}
    return ids
