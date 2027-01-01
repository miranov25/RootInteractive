"""PHASE_5_7, delivery 1: tests of the style given in Python (styleSettings.py). No browser is needed.

- the one table has every name of dfdraw with its default, its old names and its ready styles, and takes the same values (only where
  dfdraw is installed; the few differences are listed in the test);
- the document RootInteractive_STYLE_SETTINGS.md is the one that the table gives;
- a style as a dictionary, a file or a ready style; wrong names, values and files are refused by name, for every kind of figure;
- the order: page, list of figures, figure, parameter of the figure;
- a complete file of dfdraw with the defaults gives the same page as no style, also with more than 10 groups;
- names without an effect are told in one line; the names that did nothing before (profile.marker, page.max_lines) work;
- palettes and colours are those of matplotlib.
Author: Claude10.RI, 2026-12-30."""
import copy
import json
import logging

import numpy as np
import pandas as pd
import pytest

from RootInteractive.InteractiveDrawing.bokeh import styleSettings as S

pytestmark = pytest.mark.feature("DISPLAY.nd_grid_style")
SIZE = "profile.markersize"
COMPLETE = {n: S.SETTINGS[S.newName(n)]["default"] for n in S.DFDRAW_NAMES}
WEAK = [None, True, False, 0, 1, 2, 3, .5, .9, 1.5, -1, 10, 100, 101, float("nan"), float("inf"), "", "x", "12", "large", "LARGE", "red", "none", "C0", "0.5",
        "tab:blue", "k", "#123456", "-", "--", "o", "Q", "above", "inside", "all", "row", "auto", "fd", "best", "upper right", "upper left",
        "outside upper right", "note", "short", "axis", "right", "vertical", "minmax", "mean", [], [1, 2], [2, 1], [0, 100], ["a"], ["wrap"],
        ["shorten", "wrap"], ["o", "s"], {}]


def _table():
    r = np.random.default_rng(1)
    return pd.DataFrame({"x": r.uniform(0, 1, 3000), "f": r.uniform(0, 2, 3000), "g": r.uniform(0, 3, 3000), "y": r.normal(5, 1, 3000)})


def _page(monkeypatch, style=None, figure=None, group=None, groups=3, **entry):
    """A page with one grid (2 plots); `style` of the page, `group` once for the list of figures, `figure` of the figure."""
    import RootInteractive.InteractiveDrawing.bokeh.bokehDrawSA as sa
    monkeypatch.setattr(sa, "show", lambda *a, **k: None)
    entry = {"source": "h_0", "facet_by": "f", "group_by": "g", "visualization_type": "scatter+line", "error": "sem", "ncols": 2, **entry}
    entry = {k: v for k, v in entry.items() if v is not None}
    if figure is not None:
        entry["style"] = figure
    figures = [[["bin_center_1"], ["mean"], entry]] + ([{"style": group}] if group is not None else [])
    options = {} if style is None else {"style": style}
    axes = [("y", 5, [0, 10]), ("x", 4, [0, 1])] + ([("f", 2, [0, 2])] if "facet_by" in entry else []) + (
        [("g", groups, [0, 3])] if "group_by" in entry else [])
    return sa.bokehDrawSA.fromArray(
        _table(), None, figures, [["range", ["x"]]], layout=[[0]], widgetLayout=[[0]], histogramArray=[
            {"name": "h", "variables": [a[0] for a in axes], "nbins": [a[1] for a in axes], "range": [a[2] for a in axes], "axis": [0],
             "unbinned_projections": True, "statistics": "dfdraw"}], **options)


def _look(page):
    """Everything that is drawn, without the numbers of the models: for each figure its glyphs, axes, title and grid lines."""
    from bokeh.models import GlyphRenderer, Label, Plot
    drop = {"id", "name", "tags", "js_property_callbacks", "js_event_callbacks", "subscribed_events", "syncable"}

    def plain(m):
        return {k: repr(v) for k, v in m.properties_with_values(include_defaults=True).items() if k not in drop and "Instance" not in repr(v)
                and "(id" not in repr(v)}
    out = []
    for f in sorted((m for m in page.pAll.references() if isinstance(m, Plot)), key=lambda m: str(m.name)):
        out.append([plain(r.glyph) for r in f.renderers if isinstance(r, GlyphRenderer)] + [plain(a) for a in [*f.axis, *f.grid]] + [
            plain(f), f.title and plain(f.title)] + [plain(a) for a in f.select(Label)])
    return out


def _markers(page):
    from bokeh.models import Scatter
    return [g for g in page.pAll.references() if isinstance(g, Scatter)]


def _sizes(page):
    return {round(g.size * .75, 3) for g in _markers(page) if isinstance(g.size, (int, float))}


def _dfdraw():
    """dfdraw's style with the names of 2026-12-29 (the shades of colours); an older dfdraw cannot be compared."""
    D = pytest.importorskip("dfextensions.dfdraw.style", reason="dfdraw is not installed here")
    if "colors.shades" not in D.DEFAULT_STYLE:
        pytest.skip(f"an older dfdraw is installed here ({D.__file__})")
    return D


def test_the_names_defaults_and_ready_styles_are_dfdraws():
    D = _dfdraw()
    theirs = {k: v for k, v in D.DEFAULT_STYLE.items() if not k.startswith(S.ND_TABLE)}
    assert set(S.DFDRAW_NAMES) == set(theirs), sorted(set(S.DFDRAW_NAMES) ^ set(theirs))
    assert not [k for k, v in theirs.items() if not S.isDefault(k, v)]
    assert S.isComplete(S.checkStyle(D.DEFAULT_STYLE)), "a complete style of the installed dfdraw is accepted"
    assert S._plain(S.READY_STYLES["publication"]) == S._plain(D.PREDEFINED_STYLES["publication"])
    assert {n: {k: S._plain(v) for k, v in s.items()} for n, s in S.READY_STYLES.items()} == \
        {n: {k: S._plain(v) for k, v in s.items()} for n, s in D.PREDEFINED_STYLES.items()}
    assert {o: n for o, n in S.OLD_NAMES.items() if not S.SETTINGS[n]["own"]} == D.STYLE_ALIASES


def test_the_allowed_values_are_dfdraws():
    """Where dfdraw checks a value, the page takes and refuses the same. Left out on purpose: numbers written as texts ("12"), and
    0 and 1 for a switch, which dfdraw takes."""
    D = _dfdraw()
    checked = set(D._SELECTED_CHECKS) | set(D.COMMON_RULE_CHECKS) | set(D._RC_MAP) | {k for k in D.DEFAULT_STYLE if k.startswith("text_fit.")}
    differ = []
    for name in sorted(k for k in checked if not k.startswith(S.ND_TABLE)):
        for value in WEAK:
            if name == "grid.linestyle" and not isinstance(value, str) or name == "axes.grid" and value in (0, 1) or value in ("12", "0.5"):
                continue
            try:
                D._checked_candidate({**D.DEFAULT_STYLE, name: value})
                theirs = True
            except Exception:
                theirs = False
            try:
                S.checkValue(name, value)
                ours = True
            except ValueError:
                ours = False
            if ours != theirs and not (name in ("facet.shared_xlabel", "facet.shared_ylabel") and value == ""):
                differ.append((name, value, "dfdraw takes it" if theirs else "only the page takes it"))
    assert not differ, differ


def test_every_default_is_allowed_and_the_document_is_the_table():
    for name, s in S.SETTINGS.items():
        S.checkValue(name, s["default"])
        assert s["state"] in S.STATES and s["meaning"] and s["allowed"], name
    assert open(S.DOCUMENT, encoding="utf-8").read() == S.document(), f"run: python3 -m {S.__name__}"


def test_old_names():
    assert S.checkStyle({"legend.facet_figure_fontsize": 7}) == {"legend.facet_fontsize": 7}
    assert S.checkStyle({"grid.max_cells": 50, "colors.many_groups": "repeat"}) == {"page.max_cells": 50, "page.many_groups": "repeat"}
    # a complete file has both names; the one that was changed counts, in either order
    for names in (("legend.facet_figure_fontsize", "legend.facet_fontsize"), ("legend.facet_fontsize", "legend.facet_figure_fontsize")):
        assert S.checkStyle({names[0]: 9, names[1]: 7}) == S.checkStyle({names[0]: 7, names[1]: 9}) == {"legend.facet_fontsize": 7}
    with pytest.raises(ValueError, match="have two values"):
        S.checkStyle({"legend.facet_figure_fontsize": 7, "legend.facet_fontsize": 8})


def test_the_names_of_the_nd_table_are_left_out(caplog, tmp_path):
    """dfdraw's settings of its ND table change no plot: a page takes a file that has them, also names that come later; only where the user wrote them by hand
    a line says that they do nothing. Other unknown names are refused as before."""
    table = {"nd.bins": 20, "nd.stats": ["count", "mean"], "nd.comes_later": 1}
    path = tmp_path / "complete.json"
    path.write_text(json.dumps({**COMPLETE, **table, SIZE: 9}))
    style = S.readStyle(path)
    assert S.isComplete(style) and style[SIZE] == 9 and not [k for k in style if k.startswith("nd.")] and caplog.text == ""
    given = {SIZE: 9, **table}
    assert S.checkStyle(given) == {SIZE: 9} and set(table) < set(given), "the style of the user was changed"
    assert "nd.bins, nd.comes_later, nd.stats" in caplog.text
    for wrong in ("nd", "ndbins", "ND.bins"):
        with pytest.raises(ValueError, match="unknown keys"):
            S.checkStyle({wrong: 1})


def test_files_and_ready_styles(tmp_path):
    path = tmp_path / "my_style.json"
    path.write_text(json.dumps({**COMPLETE, SIZE: 9}))
    assert S.readStyle(str(path))[SIZE] == S.readStyle(path)[SIZE] == 9 and S.isComplete(S.readStyle(path))
    assert S.readStyle("minimal")["axes.grid"] is False and S.readStyle(None) == {} and not S.isComplete({SIZE: 9})
    S.readStyle("minimal").clear()
    assert S.readStyle("minimal"), "the ready style itself was changed"
    for text, words in (("{", "Expecting"), ("[1]", "a dictionary"), ('{"profile.markersize": -1}', "profile.markersize must be a number >= 0; got -1"),
                        ('{"profile.markersise": 1}', "did you mean")):
        path.write_text(text)
        with pytest.raises(ValueError, match="my_style.json") as e:
            S.readStyle(str(path))
        assert words in str(e.value), e.value
    with pytest.raises(ValueError, match="neither a ready style .*nor a file .*does not exist"):
        S.readStyle("presentatoin")


def test_the_order(monkeypatch, tmp_path):
    path = tmp_path / "page.json"
    path.write_text(json.dumps({**COMPLETE, SIZE: 12}))
    assert _sizes(_page(monkeypatch)) == {6}
    assert _sizes(_page(monkeypatch, {SIZE: 12})) == _sizes(_page(monkeypatch, str(path))) == {12}
    assert _sizes(_page(monkeypatch, {SIZE: 12}, group={SIZE: 10})) == {10}
    assert _sizes(_page(monkeypatch, {SIZE: 12}, group={"lines.linewidth": 3})) == {12}        # a style changes only what it names
    assert _sizes(_page(monkeypatch, {SIZE: 12}, {SIZE: 8}, {SIZE: 10})) == {8}
    assert _sizes(_page(monkeypatch, {SIZE: 12}, "minimal")) == {12}
    assert _sizes(_page(monkeypatch, {SIZE: 12}, COMPLETE)) == {6}                             # a complete style names all
    assert _sizes(_page(monkeypatch, {SIZE: 12}, {SIZE: 8}, size=4)) == {3}                    # the parameter, in px


@pytest.mark.parametrize("groups", [3, 12])
def test_a_complete_style_with_the_defaults_changes_nothing(monkeypatch, groups):
    want = _look(_page(monkeypatch, groups=groups))
    assert sum(len(f) for f in want) > 20 and len({g["line_color"] for g in want[0] if "marker" in g}) == groups
    given = copy.deepcopy(COMPLETE)
    assert _look(_page(monkeypatch, COMPLETE, groups=groups)) == want
    assert _look(_page(monkeypatch, None, COMPLETE, groups=groups)) == want
    assert COMPLETE == given, "the style of the user was changed"
    assert _look(_page(monkeypatch, {SIZE: 7}, groups=groups)) != want


def test_names_without_an_effect_are_told_in_one_line(monkeypatch, caplog):
    def lines(*a, **k):
        caplog.clear()
        with caplog.at_level(logging.WARNING):
            _page(monkeypatch, *a, **k)
        return [r.getMessage() for r in caplog.records if r.getMessage().startswith("style:")]
    assert lines() == lines(COMPLETE) == lines(None, COMPLETE) == lines({SIZE: 9}) == []
    one, = lines({**COMPLETE, "fit.fontsize": 5, "hist.bins": 20, "scatter.alpha": .5}, {"hist.alpha": .5})
    assert "the style of the page: " in one and "fit.fontsize (fit numbers" in one and "nbins of the histogram" in one
    assert "scatter.alpha (comes with a later step)" in one and "figure 'h_0': hist.alpha (this figure does not use it)" in one


@pytest.mark.parametrize("figure,options", [
    ({"legend.fontsize": 12}, {}), ({"lines.linewidth": 3}, {"visualization_type": "line", "error": None}),
    ({"profile.capsize": 5}, {"error": None}), ({"legend.facet_fontsize": 12}, {"facet_by": None, "ncols": None})])
def test_a_name_that_this_grid_does_not_use_is_told_and_changes_nothing(monkeypatch, caplog, figure, options):
    """Before PHASE_5_7 these four were refused."""
    want = _look(_page(monkeypatch, **options))
    with caplog.at_level(logging.WARNING):
        assert _look(_page(monkeypatch, figure=figure, **options)) == want
    assert f"figure 'h_0': {next(iter(figure))} (this figure does not use it)" in caplog.text


def test_a_name_of_the_page_in_a_figure_is_told(monkeypatch, caplog):
    with caplog.at_level(logging.WARNING):
        _page(monkeypatch, {"page.max_plot_height": 200}, {"page.scroll": "never"})
    text = "only in the style of the page, with page_layout='window'"
    assert f"the style of the page: page.max_plot_height ({text})" in caplog.text and f"page.scroll ({text})" in caplog.text


def test_wrong_names_are_refused_for_every_kind_of_figure(monkeypatch):
    import RootInteractive.InteractiveDrawing.bokeh.bokehDrawSA as sa
    monkeypatch.setattr(sa, "show", lambda *a, **k: None)

    def scatter(page=None, **entry):
        return sa.bokehDrawSA.fromArray(_table(), None, [[["x"], ["y"], entry]], [["range", ["x"]]], layout=[[0]], widgetLayout=[[0]],
                                        **({} if page is None else {"style": page}))
    want = _look(scatter())
    assert _look(scatter(style={"scatter.size": 80})) == _look(scatter(COMPLETE)) == want          # older figures keep their look
    for k in ({"page": {"scatter.sise": 80}}, {"style": {"scatter.sise": 80}}):
        with pytest.raises(ValueError, match="unknown keys .*scatter.sise.*did you mean .*scatter.size"):
            scatter(**k)
    with pytest.raises(ValueError, match="scatter.alpha must be a number from 0 to 1; got 3"):
        scatter(style={"scatter.alpha": 3})


def test_the_names_that_did_nothing_before(monkeypatch):
    assert {g.marker for g in _markers(_page(monkeypatch, {"profile.marker": "s"}, group_by=None))} == {"square"}
    assert {g.marker for g in _markers(_page(monkeypatch, {"profile.marker": "s"}))} == {"circle", "square", "triangle"}
    _page(monkeypatch, {"page.max_lines": 6})                                                 # 2 plots, 3 groups
    for name in ("page.max_lines", "grid.max_lines"):
        with pytest.raises(ValueError, match="the grid has 6 curves in all its plots; at most 5"):
            _page(monkeypatch, {name: 5})


def test_the_text_of_an_empty_plot(monkeypatch):
    from bokeh.models import CustomJS, Label
    page = _page(monkeypatch, {"page.no_data.text": "nothing", "page.no_data.color": "C1", "page.no_data.fontsize": 8})
    labels = [m for m in page.pAll.references() if isinstance(m, Label) and m.name == "facet_cell_text"]
    assert {(t.text, t.text_color, t.text_font_size) for t in labels} == {("nothing", "#ff7f0e", "8pt")}
    assert {m.args["no_data"] for m in page.pAll.references() if isinstance(m, CustomJS) and "no_data" in m.args} == {"nothing"}


def test_palettes_and_colours_are_matplotlibs(monkeypatch):
    mpl = pytest.importorskip("matplotlib")
    from matplotlib.colors import to_hex
    for name in S._LISTS:
        ours = S.paletteOf(name)
        assert ours == [to_hex(c) for c in mpl.colormaps[name].colors], name
    for name in ("viridis", "plasma_r", "turbo"):
        ours, theirs = S.paletteOf(name, 5), [mpl.colormaps[name](i / 4)[:3] for i in range(5)]
        assert np.allclose([[int(c[i:i + 2], 16) / 255 for i in (1, 3, 5)] for c in ours], theirs, atol=.02), name
    assert S.paletteOf("Dark") is None
    for c in ("C3", "tab:olive", "k", "g", "0.25", "#ABCDEF", (.1, .5, 1)):
        assert S.cssColor(c) == to_hex(c), c
    for c in ("steelblue", "gray", "white"):
        from bokeh.colors import named
        assert getattr(named, S.cssColor(c)).to_hex().lower() == to_hex(c)
    assert S.cssColor("none") is None
    for c in ("bluish", "C", "", "to_css", 5, (1, 2, 3)):
        with pytest.raises(ValueError):
            S.cssColor(c)
    assert {g.fill_color for g in _markers(_page(monkeypatch, {"colors.palette": "Dark2"}))} == set(S.paletteOf("Dark2")[:3])
