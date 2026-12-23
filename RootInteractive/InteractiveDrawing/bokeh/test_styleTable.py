"""PHASE_5_6 step 1.1: tests of the style table of the native ND grid (styleTable.py).

In plain words.
- The native facet and group grid (the ND grid) reads its style values from one table with dfdraw's key names and
  defaults (the Architect's decision of 2026-12-23). These tests check that table, without a browser:
  - its copy of dfdraw's default values equals dfdraw's own (only where dfdraw is installed, else skipped with that
    reason; the test names the dfdraw file it compared);
  - the order of priority: a given value, then the entry's style, then the page's style, then the default; None, 0
    and False given explicitly count as given;
  - unknown keys and wrong values are refused by name; returned values are copies;
  - points become CSS pixels once (1 pt = 4/3 px): a profile marker of 6 pt is 8 px, a scatter area of 50 pt^2 is
    9.43 px;
  - tab10 is Bokeh's Category10 and matplotlib's tab10 (compared with matplotlib where it is installed);
  - every marker and line style of dfdraw's lists has a Bokeh equivalent; dash lengths follow matplotlib's patterns;
  - the existing native grid takes its default colours from the table: unchanged by default, and changed when the
    table's default is changed (so no colour is written into the drawing code).
Author: Claude10.RI, 2026-12-23.
"""
import math

import pytest

# Step 1.1a (tests first): styleTable.py does not exist yet, so every test fails only because that module is
# missing; step 1.1b adds it and removes this mark.
NOT_YET = pytest.mark.xfail(strict=True, raises=ModuleNotFoundError,
                            reason="the style table (styleTable.py) comes with PHASE_5_6 step 1.1b")

GRID_COLOURS_TODAY = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b", "#e377c2", "#7f7f7f",
                      "#bcbd22", "#17becf"]          # Category10, the native grid's colours before step 1.1


def table():
    import importlib
    return importlib.import_module("RootInteractive.InteractiveDrawing.bokeh.styleTable")


def plain(value):
    """Lists and tuples compared as lists (a JSON style file gives lists)."""
    return [plain(v) for v in value] if isinstance(value, (list, tuple)) else value


@pytest.mark.feature("DISPLAY.nd_grid_style")
@NOT_YET
def test_defaults_equal_dfdraw(record_property):
    S = table()
    dfdraw_style = pytest.importorskip("dfextensions.dfdraw.style", reason="dfdraw is not installed here")
    record_property("dfdraw_style_file", dfdraw_style.__file__)
    theirs = dfdraw_style.DEFAULT_STYLE
    missing = sorted(k for k in S.DFDRAW_DEFAULTS if k not in theirs)
    assert not missing, f"keys not in dfdraw's DEFAULT_STYLE ({dfdraw_style.__file__}): {missing}"
    differ = {k: (S.DFDRAW_DEFAULTS[k], theirs[k]) for k in S.DFDRAW_DEFAULTS
              if plain(S.DFDRAW_DEFAULTS[k]) != plain(theirs[k])}
    assert not differ, f"defaults differ from dfdraw's ({dfdraw_style.__file__}), ours / dfdraw's: {differ}"
    same_name = {k: (S.RI_DEFAULTS[k], theirs[k]) for k in S.RI_DEFAULTS
                 if k in theirs and plain(S.RI_DEFAULTS[k]) != plain(theirs[k])}
    assert not same_name, f"RootInteractive's own keys have other defaults in dfdraw ({dfdraw_style.__file__}): " \
                          f"{same_name}"


@pytest.mark.feature("DISPLAY.nd_grid_style")
@NOT_YET
def test_order_of_priority():
    S = table()
    entry_style, page_style = {"profile.markersize": 9}, {"profile.markersize": 7, "legend.fontsize": 12}
    assert S.styleValue("profile.markersize") == 6
    assert S.styleValue("profile.markersize", S.NOT_GIVEN, page_style) == 7
    assert S.styleValue("profile.markersize", S.NOT_GIVEN, entry_style, page_style) == 9
    assert S.styleValue("profile.markersize", 4, entry_style, page_style) == 4
    assert S.styleValue("legend.fontsize", S.NOT_GIVEN, entry_style, page_style) == 12
    assert S.styleValue("grid.max_cells") == 100
    assert S.styleValue("grid.max_lines") is None
    assert S.entryValue({"size": 5}, "size", "profile.markersize", page_style) == 5
    assert S.entryValue({}, "size", "profile.markersize", page_style) == 7


@pytest.mark.feature("DISPLAY.nd_grid_style")
@NOT_YET
def test_given_none_zero_false_count_as_given():
    S = table()
    style = {"grid.max_cells": 30}
    for given in (None, 0, False):
        assert S.styleValue("grid.max_cells", given, style) is given
        assert S.entryValue({"cells": given}, "cells", "grid.max_cells", style) is given
    assert S.styleValue("grid.max_cells", S.NOT_GIVEN, style) == 30


@pytest.mark.feature("DISPLAY.nd_grid_style")
@NOT_YET
def test_unknown_and_wrong_refused_by_name():
    S = table()
    with pytest.raises(ValueError, match="unknown style key 'legend.font_size'"):
        S.styleValue("legend.font_size")
    with pytest.raises(ValueError, match=r"unknown keys \['colours.palette'\]"):
        S.checkStyle({"colours.palette": "tab10", "legend.fontsize": 9})
    with pytest.raises(TypeError, match="a dictionary of style keys, not list"):
        S.checkStyle([("legend.fontsize", 9)])
    assert S.checkStyle(None) == {}
    with pytest.raises(ValueError, match="colors.palette 'viridis'"):
        S.paletteColors("viridis")
    with pytest.raises(ValueError, match="non-empty list of colour strings"):
        S.paletteColors([])
    with pytest.raises(ValueError, match="marker 'Q'"):
        S.bokehMarker("Q")
    with pytest.raises(ValueError, match="line style '~'"):
        S.lineDash("~")
    for bad in (-1, math.inf, math.nan, "6", True):
        with pytest.raises(ValueError, match="must be a finite number >= 0"):
            S.ptToPx(bad)


@pytest.mark.feature("DISPLAY.nd_grid_style")
@NOT_YET
def test_values_are_copies():
    S = table()
    cycle = S.styleValue("markers.cycle")
    cycle.append("Q")
    assert S.styleValue("markers.cycle") == ["o", "s", "^", "D", "P", "X", "v", "<", ">", "h"]
    page = {"channels.cycles.linestyle": ["-", ":"]}
    got = S.styleValue("channels.cycles.linestyle", S.NOT_GIVEN, page)
    got.append("--")
    assert page["channels.cycles.linestyle"] == ["-", ":"]
    checked = S.checkStyle(page)
    checked["channels.cycles.linestyle"].append("-.")
    assert page["channels.cycles.linestyle"] == ["-", ":"]


@pytest.mark.feature("DISPLAY.nd_grid_style")
@NOT_YET
def test_points_become_pixels_once():
    S = table()
    assert S.ptToPx(S.styleValue("profile.markersize")) == pytest.approx(8.0)      # 6 pt
    assert S.ptToPx(S.styleValue("profile.capsize")) == pytest.approx(4.0)         # 3 pt
    assert S.fontSize(S.styleValue("legend.facet_figure_fontsize")) == "12px"       # 9 pt
    assert S.fontSize(S.styleValue("legend.fontsize")) == "13.33px"                # 10 pt
    assert S.scatterSize(50) == pytest.approx(9.428, abs=1e-3)                     # 50 pt^2
    assert S.ptToPx(0) == 0.0


@pytest.mark.feature("DISPLAY.nd_grid_style")
@NOT_YET
def test_palettes():
    S = table()
    assert S.paletteColors(S.styleValue("colors.palette")) == GRID_COLOURS_TODAY
    assert len(S.paletteColors("tab20")) == 20
    assert S.paletteColors(("#000000", "red")) == ["#000000", "red"]


@pytest.mark.feature("DISPLAY.nd_grid_style")
@NOT_YET
def test_palettes_equal_matplotlib():
    S = table()
    mpl = pytest.importorskip("matplotlib", reason="matplotlib is not installed here")
    import matplotlib.colors as mcolors
    for name in S.PALETTES:
        theirs = [mcolors.to_hex(c) for c in mpl.colormaps[name].colors]
        assert S.paletteColors(name) == theirs, f"{name}: Bokeh's palette differs from matplotlib's"


@pytest.mark.feature("DISPLAY.nd_grid_style")
@NOT_YET
def test_markers_and_line_styles_have_bokeh_equivalents():
    from bokeh.core.enums import MarkerType
    S = table()
    codes = set(S.styleValue("markers.cycle")) | set(S.styleValue("channels.cycles.marker")) \
        | {S.styleValue("profile.marker")}
    assert codes <= set(S.MARKERS), f"dfdraw's markers without a mapping: {sorted(codes - set(S.MARKERS))}"
    for code in sorted(codes):
        name, angle = S.bokehMarker(code)
        assert name in MarkerType, f"{code!r} -> {name!r} is not a Bokeh marker"
    assert S.bokehMarker("<") == ("triangle", pytest.approx(math.pi / 2))     # counter-clockwise: points left
    assert S.bokehMarker(">") == ("triangle", pytest.approx(-math.pi / 2))
    assert S.bokehMarker("D") == ("square", pytest.approx(math.pi / 4))
    assert S.MARKERS["p"][2].startswith("nearest")
    assert [S.lineDash(c) for c in S.styleValue("channels.cycles.linestyle")] == \
        ["solid", [5, 2], [9, 2, 1, 2], [1, 2]]                                 # matplotlib's patterns at 1 pt
    assert S.lineDash("--", 2) == [10, 4]
    assert S.lineDash("solid", 3) == "solid"


@pytest.mark.feature("DISPLAY.nd_grid_style")
@NOT_YET
def test_dash_patterns_equal_matplotlib():
    S = table()
    mpl = pytest.importorskip("matplotlib", reason="matplotlib is not installed here")
    for name, pattern in S.MPL_DASH_PATTERNS.items():
        assert tuple(mpl.rcParamsDefault[f"lines.{name}_pattern"]) == pattern, f"matplotlib's {name} pattern"


@pytest.mark.feature("DISPLAY.nd_grid_style")
@NOT_YET
def test_native_grid_colours_come_from_the_table(monkeypatch):
    from bokeh.models import GlyphRenderer
    from bokeh.palettes import all_palettes
    from RootInteractive.InteractiveDrawing.bokeh.headless.dashboards import facet_grid_native as F
    S = table()
    grid = F.GRIDS["4x5"]
    df = F.table(2000)

    def colours():
        page = F.from_array(df, F.native_arrays(grid))
        lines = {r.name: r.glyph.line_color for r in page.pAll.select({"type": GlyphRenderer})
                 if (r.name or "").startswith(f"{F.ENTRY}[0,0]:")}
        return [lines[f"{F.ENTRY}[0,0]:{k}"] for k in range(F.n_groups(grid))]

    assert colours() == GRID_COLOURS_TODAY[:5], "the grid's default colours changed"
    monkeypatch.setitem(S.STYLE_DEFAULTS, "colors.palette", "tab20")
    assert colours() == list(all_palettes["Category20"][20])[:5], "the grid does not read colors.palette"
