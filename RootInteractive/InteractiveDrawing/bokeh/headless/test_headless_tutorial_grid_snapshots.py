"""The tutorial of the facet grid and of the snapshots: its dashboard and its two documents.

- the dashboard (tutorial/bokehDraw/facet_grid_and_snapshots.py) is made by its command, every tab opens without an error, its two
  states are restored, and the means of the first grid are those of numpy;
- the Python examples of READMEfacetGrid.md and READMEsnapshots.md run as they are written, and give pages that open and draw;
- the options that the documents name exist.
Author: Claude10.RI, 2026-12-30."""
import re
from pathlib import Path

import numpy as np
import pytest

from .test_headless_snapshots import Page

pytestmark = pytest.mark.browser_display          # the test group of this file

DOC = Path(__file__).resolve().parents[1] / "doc"
README = {name: (DOC / f"README{name}.md").read_text(encoding="utf-8") for name in ("facetGrid", "snapshots")}


def _code(name, language="python"):
    return re.findall(rf"```{language}\n(.*?)```", README[name], re.S)


# the finite numbers that are drawn in the open tab i, as the page's log sees them: [glyph, attribute, column, numbers]
DRAWN = """async i => { await T.open(i); const L = T.M().find(m => m.type === "PagePerformance").log, out = []
  for (const {model, tabs} of L._figures) if (tabs.every(([m, at]) => m.active === at))
    for (const r of model.renderers) if (r.type === "GlyphRenderer" && r.visible)
      for (const [name, v] of Object.entries(r.glyph.attributes)) if (typeof v?.field === "string") {
        const a = r.data_source.get_column(v.field)
        if (a != null) out.push([r.glyph.type, name, v.field, Array.from(a).filter(Number.isFinite)]) }
  return out }"""


def _drawn(page, tab, glyph=None, name=None):
    return [x for g, n, _, a in page.js(DRAWN, tab) if glyph in (None, g) and name in (None, n) for x in a]


@pytest.fixture(scope="module")
def dashboard(headless_session, tmp_path_factory):
    import runpy
    import sys
    path = tmp_path_factory.mktemp("tutorial") / "my_dashboard.html"
    was, sys.argv = sys.argv, ["facet_grid_and_snapshots", str(path)]
    try:                                                    # as the command of the documents does
        runpy.run_module("RootInteractive.tutorial.bokehDraw.facet_grid_and_snapshots", run_name="__main__")
    finally:
        sys.argv = was
    page = Page(headless_session, path)
    yield page
    page.close()


def test_t1_every_tab_opens_and_draws(dashboard):
    points = [len(_drawn(dashboard, i)) for i in range(6)]
    assert all(p > 20 for p in points[:5]) and points[5] == 0, points             # five tabs with figures, one with text
    assert not dashboard.errors, dashboard.errors


def test_t1_the_states_and_the_means_are_right(dashboard):
    from RootInteractive.tutorial.bokehDraw import facet_grid_and_snapshots as tutorial
    df = tutorial.table()
    assert dashboard.names() == list(tutorial.STATES)
    keep = {"start": np.ones(len(df), bool), "central pions": df.tgl.between(-.5, .5) & (df.part == "pi") & (df.mult <= 2),
            "high rate, 24 bins": df.rate >= 20}
    for name in ("central pions", "high rate, 24 bins", "start"):
        out = dashboard.go(name)
        assert not (out or {}).get("problems"), out
        rows, bins = df[np.asarray(keep[name])], 24 if name.startswith("high") else 12
        assert [n for n, _ in dashboard.js("() => T.rows()").values()][0] == len(rows), name
        got = _drawn(dashboard, 0, "Scatter", "y")
        want = _numpy(rows, bins)
        assert len(got) == len(want) > 20, (name, len(got), len(want))
        np.testing.assert_allclose(sorted(got), sorted(want), rtol=1e-9, err_msg=name)


def _numpy(rows, bins, least=3):
    """The means of dEdxTot in the cells of tgl, rate and qPt."""
    index = [np.minimum(((rows[c] - lo) / (hi - lo) * n).astype(int), n - 1)
             for c, n, lo, hi in (("tgl", bins, -1, 1), ("rate", 4, 0, 40), ("qPt", 3, -3, 3))]
    cells = rows.dEdxTot.groupby([i.to_numpy() for i in index])
    return cells.mean()[cells.size() >= least].tolist()


@pytest.mark.parametrize("name", ["facetGrid", "snapshots"])
def test_t2_the_examples_of_the_documents_run(headless_session, tmp_path, monkeypatch, name):
    from bokeh.io import save
    from bokeh.resources import INLINE
    import RootInteractive.InteractiveDrawing.bokeh.bokehDrawSA as sa
    monkeypatch.setattr(sa, "show", lambda *a, **k: None)
    known, blocks = {}, _code(name)
    exec(blocks[0], known)
    pages = [known["page"]]
    if name == "snapshots":                                 # the second block gives states to the page of the first one
        assert len(blocks) == 2
        exec(blocks[1], known)
        exec(blocks[0].replace("snapshots=True", "snapshots=snapshots"), known)
        pages.append(known["page"])
    for i, made in enumerate(pages):
        path = tmp_path / f"{name}{i}.html"
        save(made.pAll, filename=str(path), resources=INLINE, title=name)
        page = Page(headless_session, path)
        assert len(_drawn(page, 0)) > 20
        if i == 1:
            df, counts = known["df"], lambda: [n for n, _ in page.js("() => T.rows()").values()][0]
            assert page.names() == ["positive A", "fine, no missing B"]
            assert counts() == (df.A >= 0).sum()             # the page opened in its default state
            page.go("fine, no missing B")
            assert counts() == df.B.between(-1, 1).sum()
        page.close()


def test_t2_the_documents_name_only_what_exists():
    from RootInteractive.InteractiveDrawing.bokeh import bokehTools as B, PageStates
    from RootInteractive.InteractiveDrawing.bokeh.headless.dashboards import page_monitor
    known = set(B.GRID_ENTRY_KEYS + B.SEVERAL_Y_KEYS + B.VECTOR_KEYS)
    section = README["facetGrid"].split("## 3.")[1].split("\n\n`group_shown`")[0]
    named = set(re.findall(r"`(\w+)`", section))
    assert len(named) > 20 and named <= known, named - known
    values = set(re.findall(r'"([\w+]+)"', section))
    assert values <= set(B.GRID_TYPES + B.HIST_TYPES), values
    for key in PageStates.OPTION_KEYS:
        assert f"`{key}`" in README["snapshots"], key
    for command in re.findall(r"page_monitor (\w+)", README["snapshots"]):
        assert f'"{command}"' in Path(page_monitor.__file__).read_text(encoding="utf-8"), command
    ts = (DOC.parent / "SnapshotsTab.ts").read_text(encoding="utf-8")
    for button in ("Save", "Make default", "Save page", "Save to file", "Load from file", "Measure", "Replay", "Save log"):
        assert f"**{button}**" in README["snapshots"] and f'"{button}"' in ts, button
    top = (DOC.parents[3] / "README.md").read_text(encoding="utf-8")
    assert "doc/READMEfacetGrid.md" in top and "doc/READMEsnapshots.md" in top
