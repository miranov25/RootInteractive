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
- Added with PHASE_5_6 group B (the review of step 1.1): None, 0 and False given in a style; a given value is copied
  too; the full expected list of markers (Bokeh name and angle); more than 10 groups take tab20; matplotlib's line
  width; Bokeh's own marker names accepted.
- Added with group B v0.2: the option colors.many_groups (the colours of more than 10 groups); a marker that is not a
  text refused by name.
Author: Claude10.RI, 2026-12-23; group B v0.2 2026-12-24.
"""
import math

import pytest

GRID_COLOURS_TODAY = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b", "#e377c2", "#7f7f7f",
                      "#bcbd22", "#17becf"]          # Category10, the native grid's colours before step 1.1


class KnownDefect(AssertionError):
    """Raised only when the table shows the exact state before PHASE_5_6 group B (the review of step 1.1)."""


def known_defect(condition, message):
    if condition:
        raise KnownDefect(message)


def table():
    import importlib
    return importlib.import_module("RootInteractive.InteractiveDrawing.bokeh.styleTable")


def plain(value):
    """Lists and tuples compared as lists (a JSON style file gives lists)."""
    return [plain(v) for v in value] if isinstance(value, (list, tuple)) else value


@pytest.mark.feature("DISPLAY.nd_grid_style")
def test_defaults_equal_dfdraw(record_property):
    S = table()
    dfdraw_style = pytest.importorskip("dfextensions.dfdraw.style", reason="dfdraw is not installed here")
    record_property("dfdraw_style_file", dfdraw_style.__file__)
    import hashlib
    # the review of step 1.1: the log names the dfdraw file compared, with its MD5
    print(f"DFDRAW_COMPARED {dfdraw_style.__file__} md5 "
          f"{hashlib.md5(open(dfdraw_style.__file__, 'rb').read()).hexdigest()}")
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
def test_given_none_zero_false_count_as_given():
    S = table()
    style = {"grid.max_cells": 30}
    for given in (None, 0, False):
        assert S.styleValue("grid.max_cells", given, style) is given
        assert S.entryValue({"cells": given}, "cells", "grid.max_cells", style) is given
    assert S.styleValue("grid.max_cells", S.NOT_GIVEN, style) == 30


@pytest.mark.feature("DISPLAY.nd_grid_style")
def test_none_zero_false_in_a_style_count_as_given():
    """Group B (review of step 1.1): None, 0 and False written in a style are that style's values, not 'not given'."""
    S = table()
    for value in (None, 0, False):
        assert S.styleValue("grid.max_cells", S.NOT_GIVEN, {"grid.max_cells": value}, {"grid.max_cells": 7}) is value
        assert S.entryValue({}, "cells", "grid.max_cells", {"grid.max_cells": value}) is value


@pytest.mark.feature("DISPLAY.nd_grid_style")
def test_a_given_value_is_copied_too():
    """Group B (review of step 1.1): the description says every returned value is a copy; a given one too."""
    S = table()
    given = ["o", "s"]
    got = S.styleValue("markers.cycle", given)
    known_defect(got is given, "a given value is returned as it is, not copied (before group B)")
    assert got == given and got is not given
    got.append("^")
    assert given == ["o", "s"]


@pytest.mark.feature("DISPLAY.nd_grid_style")
def test_the_full_list_of_markers():
    """Group B (review of step 1.1): every code with its Bokeh name and angle, so that two markers drawn as each other,
    or a marker not turned, is noticed."""
    S = table()
    want = {"o": ("circle", 0.0), "s": ("square", 0.0), "^": ("triangle", 0.0), "v": ("inverted_triangle", 0.0),
            "<": ("triangle", math.pi / 2), ">": ("triangle", -math.pi / 2), "D": ("square", math.pi / 4),
            "h": ("hex", math.pi / 6), "P": ("plus", 0.0), "X": ("plus", math.pi / 4), "p": ("hex", 0.0)}
    known_defect(S.MARKERS["X"][0] == "x", "X is drawn as a thin cross (before group B)")
    assert sorted(S.MARKERS) == sorted(want)
    for code, (name, angle) in want.items():
        got = S.bokehMarker(code)
        assert got[0] == name and got[1] == pytest.approx(angle), (code, got)
    for code in ("^", "v", "<", ">"):
        assert S.MARKERS[code][2].startswith("nearest: "), code
    assert S.bokehMarker("diamond") == ("diamond", 0.0)        # a Bokeh name is accepted as it is


@pytest.mark.feature("DISPLAY.nd_grid_style")
def test_more_than_ten_groups_take_tab20():
    """The Architect's decision of 2026-12-23: more than 10 groups switch tab10 to tab20; a list or another palette is
    kept."""
    S = table()
    known_defect(not hasattr(S, "groupColors"), "no colours for more than 10 groups (before group B)")
    assert S.groupColors("tab10", 10) == GRID_COLOURS_TODAY
    assert S.groupColors("tab10", 11) == S.paletteColors("tab20")
    assert S.groupColors(["#000000", "#ffffff"], 12) == ["#000000", "#ffffff"]
    assert S.groupColors("tab20", 3) == S.paletteColors("tab20")


@pytest.mark.feature("DISPLAY.nd_grid_style")
def test_colours_of_many_groups_are_an_option():
    """Group B v0.2, the Architect's decision D2 of 2026-12-24: colors.many_groups chooses the colours of more than 10
    groups with tab10: "tab20" (as decided on 2026-12-23) or "repeat" (tab10 repeated); its default None lets the grid
    choose by its drawing. Another value is refused by name."""
    import inspect
    S = table()
    known_defect("many" not in inspect.signature(S.groupColors).parameters, "no option colors.many_groups (group B)")
    assert S.RI_DEFAULTS["colors.many_groups"] is None and S.MANY_GROUPS == ("tab20", "repeat")
    assert S.groupColors("tab10", 12, "tab20") == S.paletteColors("tab20")
    assert S.groupColors("tab10", 12, "repeat") == GRID_COLOURS_TODAY
    assert S.groupColors("tab10", 10, "tab20") == GRID_COLOURS_TODAY
    assert S.groupColors(["#000000"], 12, "tab20") == ["#000000"]
    with pytest.raises(ValueError, match=r"colors.many_groups 'tab30': one of \['tab20', 'repeat'\]"):
        S.groupColors("tab10", 12, "tab30")


@pytest.mark.feature("DISPLAY.nd_grid_style")
def test_a_marker_that_is_not_a_text_is_refused_by_name():
    """Group B v0.2 (review summary 3.6): a list as a marker was refused with Python's own TypeError."""
    S = table()
    try:
        S.bokehMarker([])
    except TypeError as exc:
        raise KnownDefect(f"a list as a marker: TypeError {exc}")
    except ValueError as exc:
        assert "marker []" in str(exc)
    else:
        raise AssertionError("a list as a marker is accepted")


@pytest.mark.feature("DISPLAY.nd_grid_style")
def test_matplotlib_defaults_equal_matplotlib():
    """The values dfdraw draws with because it sets none (the width of a profile's line and error bars)."""
    S = table()
    known_defect("lines.linewidth" not in S.STYLE_DEFAULTS, "no line width in the table (before group B)")
    assert S.styleValue("lines.linewidth") == 1.5 and S.ptToPx(1.5) == pytest.approx(2.0)
    mpl = pytest.importorskip("matplotlib", reason="matplotlib is not installed here")
    for key, value in S.MATPLOTLIB_DEFAULTS.items():
        assert mpl.rcParamsDefault[key] == value, key


@pytest.mark.feature("DISPLAY.nd_grid_style")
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
def test_points_become_pixels_once():
    S = table()
    assert S.ptToPx(S.styleValue("profile.markersize")) == pytest.approx(8.0)      # 6 pt
    assert S.ptToPx(S.styleValue("profile.capsize")) == pytest.approx(4.0)         # 3 pt
    assert S.fontSize(S.styleValue("legend.facet_figure_fontsize")) == "12px"       # 9 pt
    assert S.fontSize(S.styleValue("legend.fontsize")) == "13.33px"                # 10 pt
    assert S.scatterSize(50) == pytest.approx(9.428, abs=1e-3)                     # 50 pt^2
    assert S.ptToPx(0) == 0.0


@pytest.mark.feature("DISPLAY.nd_grid_style")
def test_palettes():
    S = table()
    assert S.paletteColors(S.styleValue("colors.palette")) == GRID_COLOURS_TODAY
    assert len(S.paletteColors("tab20")) == 20
    assert S.paletteColors(("#000000", "red")) == ["#000000", "red"]


@pytest.mark.feature("DISPLAY.nd_grid_style")
def test_palettes_equal_matplotlib():
    S = table()
    mpl = pytest.importorskip("matplotlib", reason="matplotlib is not installed here")
    import matplotlib.colors as mcolors
    for name in S.PALETTES:
        theirs = [mcolors.to_hex(c) for c in mpl.colormaps[name].colors]
        assert S.paletteColors(name) == theirs, f"{name}: Bokeh's palette differs from matplotlib's"


@pytest.mark.feature("DISPLAY.nd_grid_style")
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
def test_dash_patterns_equal_matplotlib():
    S = table()
    mpl = pytest.importorskip("matplotlib", reason="matplotlib is not installed here")
    for name, pattern in S.MPL_DASH_PATTERNS.items():
        assert tuple(mpl.rcParamsDefault[f"lines.{name}_pattern"]) == pattern, f"matplotlib's {name} pattern"


@pytest.mark.feature("DISPLAY.nd_grid_style")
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


@pytest.mark.feature("DISPLAY.nd_grid_style")
def test_the_common_rules_names_and_values():
    """PHASE_5_6 group C: the names of dfdraw's common rule (specification v0.8, section 3) with its default values.
    dfdraw's code gets them later: each name that the installed dfdraw has must have the same default."""
    S = table()
    rule = S.DFDRAW_RULE_DEFAULTS
    assert {k: rule[k] for k in ("auto_title.fontsize", "auto_title.sel_fontsize", "auto_title.max_rows",
                                 "auto_title.sel_max_rows", "auto_title.max_chars", "auto_title.min_fontsize")} == \
        {"auto_title.fontsize": 10, "auto_title.sel_fontsize": 8, "auto_title.max_rows": 2, "auto_title.sel_max_rows": 2,
         "auto_title.max_chars": 300, "auto_title.min_fontsize": 6}
    assert {k: v for k, v in rule.items() if k.startswith("legend.")} == {
        "legend.position": "above", "legend.loc": "best", "legend.facet_fontsize": 9, "legend.title_fontsize": None,
        "legend.min_fontsize": 6, "legend.max_rows": 3, "legend.inside_max_rows": 10, "legend.max_height_fraction": 0.5,
        "legend.min_plot_fraction": 0.55}
    assert {k: v for k, v in rule.items() if k.startswith("facet.")} == {
        "facet.sharex": True, "facet.sharey": True, "facet.shared_xlabel": True, "facet.shared_ylabel": True,
        "facet.label_format": "auto"}
    assert set(rule) <= set(S.LAYOUT_KEYS) and not set(rule) & set(S.DFDRAW_DEFAULTS)
    dfdraw_style = pytest.importorskip("dfextensions.dfdraw.style", reason="dfdraw is not installed here")
    theirs = dfdraw_style.DEFAULT_STYLE
    print(f"COMMON_RULE_NAMES in dfdraw: {sorted(k for k in rule if k in theirs)}")
    differ = {k: (rule[k], theirs[k]) for k in rule if k in theirs and plain(rule[k]) != plain(theirs[k])}
    assert not differ, f"defaults of the common rule differ from dfdraw's ({dfdraw_style.__file__}): {differ}"


@pytest.mark.feature("DISPLAY.nd_grid_style")
@pytest.mark.parametrize("option,right,wrong", [
    ("fontsize", [1, 7.5], [0, None, True, "9", float("nan")]), ("title_fontsize", [None, 9], [0.5]),
    ("max_rows", [1, None, 3.0], [0, 1.5, True]), ("sel_max_chars", [20, None], [19]), ("max_cells", [1, 100], [0, None]),
    ("max_height_fraction", [1, 0.1, None], [0, 1.1]), ("min_plot_fraction", [0, 0.9], [-0.1, 0.91, None])])
def test_the_allowed_values_of_the_layout(option, right, wrong):
    S = table()
    for value in right:
        assert S.checkLayoutValue("x", option, value) == value
    for value in wrong:
        with pytest.raises(ValueError, match="x must be"):
            S.checkLayoutValue("x", option, value)
