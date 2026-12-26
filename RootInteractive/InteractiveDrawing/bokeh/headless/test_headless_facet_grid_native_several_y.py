"""PHASE_5_6 delivery 2, group 1: several Y quantities in one plot of the native grid.

In plain words.
- One grid entry draws several Y against the same X, in the same cells and groups, as dfdraw does for "[a, b]:x". Each Y
  is one profile with its own histogram: `source` is a list of profiles, or Y a list of columns (pairs in the order of the
  lists; one value counts for all).
- The tests, by number:
  - y1: Node: every point, line and error bar of each Y equals the independent result for that Y alone (dfdraw's
    statistics written again in numpy), in facets, in groups, in both, and with two facet variables; also after a cut. The
    second Y has missing values: a row that misses it still counts for the first;
  - y2: Node: min_entries counts the rows of each Y; hiding a Y hides its line, markers and error bars;
  - y3: what tells the Y apart: colour for the groups; line style, marker, or both for the Y (vector_style, as in
    dfdraw; the default: y9); without groups the colour; the same for lines alone and markers alone;
  - y4: the legends (groups by colour, then "Variable"), above and inside; the Y title by dfdraw's rule;
  - y5: wrong descriptions are refused by name;
  - y6: Chromium: the page with its legends, a cut, "(no data)" only where no Y has a point;
  - y7: against dfdraw itself, where it is installed: points, Y title and what tells the Y apart;
  - y8: one Y given as a list draws what one Y draws;
  - y9 to y13 (group 2, from the reviews of group 1): what tells several Y apart by default (the line style); the Y axis
    follows the shown groups and curves (Chromium); the entry's filter, the groups and curves hidden at the start and a live
    number of X bins, each for every Y; a legend of lines keeps the markers that tell the curves apart; two curves that look
    alike are refused; the Y title of names with several lines.
- Before the code, each test marked in KNOWN_WRONG fails with KnownDefect, raised only for today's refusal by name.
Author: Claude10.RI, 2026-12-26.
"""
from __future__ import annotations

import copy

import numpy as np
import pytest

from .dashboards import facet_grid_native as F
from .dashboards import facet_grid_one_side as ONE_SIDE
from .test_headless_facet_grid_native import ROWS_SMALL, _probes, _set_range, _table
from .test_headless_facet_grid_native_drawing import (DRAWN_JS, GRID, KnownDefect, _arrays, _expected, _models, _node,
                                                      _python)

SEVERAL = pytest.mark.feature("DISPLAY.nd_grid_drawing")
KNOWN_WRONG = {                           # the code commit empties it
    "test_y9_several_y_differ_by_the_line_style": "several Y differ by marker and line style, not by the line style alone",
    "test_y10_the_y_axis_follows_what_is_shown": "the Y axis keeps the range of a hidden Y or group",
    "test_y12_the_legend_and_the_style_keep_the_curves_apart": "a legend or a style can make two curves look alike",
    "test_y13_the_y_title_of_names_with_several_lines": "the common beginning of the names goes over a line break"}
Y1, Y2, Y3 = F.Y_AXIS[0], "yTwo", "yThree"
GRIDS = {"4x5": F.GRIDS["4x5"], "4x3x5": F.GRIDS["4x3x5"], "facets only": ONE_SIDE.GRIDS["4 facets only"],
         "groups only": ONE_SIDE.GRIDS["5 groups only"]}


def _known(f):
    if f.__name__ in KNOWN_WRONG:
        return pytest.mark.xfail(strict=True, raises=KnownDefect,
                                 reason=f"NOT YET DRAWN (PHASE_5_6 delivery 2): {KNOWN_WRONG[f.__name__]}")(f)
    return f


def _data(rows=ROWS_SMALL):
    """The benchmark's rows with two more Y: yTwo misses 30 % of its rows and all rows of the first facet with x above its
    middle; yThree falls with x."""
    df = _table(rows).copy()
    rng = np.random.default_rng(77)
    x, y = df[F.X_AXIS[0]].to_numpy(float), df[Y1].to_numpy(float)
    x = (x - F.X_AXIS[2][0]) / (F.X_AXIS[2][1] - F.X_AXIS[2][0])
    df[Y2] = (y - .1 + .2 * x).astype(np.float64)
    df.loc[rng.random(len(df)) < .3, Y2] = np.nan
    df.loc[(df["fHadronicRate"] < 12.5) & (x > .5), Y2] = np.nan
    df[Y3] = (y + .1 - .2 * x).astype(np.float64)
    return df


def _several(grid=GRID, ys=(Y1, Y2), extra=None, group_control=None, **kw):
    """The page's arrays: one histogram per Y, one entry with a list of sources."""
    out = _arrays(grid, extra=extra, group_control=bool(grid["groups"]) if group_control is None else group_control, **kw)
    if not grid["groups"]:
        out["figures"][0][2].pop("group_shown", None)
    h = out["histograms"][0]
    out["histograms"] = [{**copy.deepcopy(h), "name": f"h_{y}", "variables": [y] + h["variables"][1:]} for y in ys]
    out["figures"][0][2].update({"source": [f"h_{y}_0" for y in ys], "facetGrid": {}, **(extra or {})})
    return out


def _known_missing(df, arrays):
    err = F.build_error(df, arrays)
    if err is not None and any(t in err[1] for t in (
            "is not a histogram projection", "the grid does not use the option(s)", "draws one X and one Y column",
            "unknown keys ['channels.default.vector']")):
        raise KnownDefect(f"not drawn yet: {err[1][:110]}")
    return err


def _one(df, y):
    """The table with `y` in the place of the first Y, for the oracle of one Y."""
    return df.assign(**{Y1: df[y].to_numpy(float)})


def _finite(df, y, grid):
    """The number of points of one Y."""
    return sum(int(np.isfinite(np.asarray(v[1], float)).sum()) for v in _expected(_one(df, y), grid, error="sem").values())


def _drawn(session):
    return {key: {k: (F.decode_numbers(x) if isinstance(x, list) else x) for k, x in v.items()}
            for key, v in F.node_eval(session, DRAWN_JS, [F.ENTRY]).items() if not key.endswith("/reach")}


def _check_all(session, df, grid, ys, what, mask=None, min_entries=0, stats=None):
    drawn, want, points = _drawn(session), set(), 0
    for v, y in enumerate(ys):
        expected = _expected(_one(df, y), grid, stat=stats[v] if stats else "mean", error="sem", mask=mask,
                             min_entries=min_entries)
        for (r, c, k), (x, yy, lo, up) in expected.items():
            for part in ("", "/markers", "/errors"):
                key = f"{r},{c}:{k}:{v}{part}"
                want.add(key)
                got = drawn.get(key)
                assert got is not None, (what, key, sorted(drawn)[:5])
                F.assert_close(got["x"], x, f"{what} {key} x", rtol=1e-12)
                if part == "/errors":
                    F.assert_close(got["lower"], lo, f"{what} {key} lower")
                    F.assert_close(got["upper"], up, f"{what} {key} upper")
                else:
                    F.assert_close(got["y"], yy, f"{what} {key} y")
            points += int(np.isfinite(np.asarray(yy, float)).sum())
    assert set(drawn) == want, (what, sorted(set(drawn) ^ want)[:6])
    return points


# ========================================================================= y1, y2: the numbers
@_node()
@SEVERAL
@_known
@pytest.mark.parametrize("grid", list(GRIDS))
def test_y1_each_y_draws_its_own_result(node_session, tmp_path, grid):
    df, g, ys = _data(), GRIDS[grid], (Y1, Y2, Y3)
    arrays = _several(g, ys, extra={"error": "sem"})
    _known_missing(df, arrays)
    F.node_open(node_session, F.write_json(F.from_array(df, arrays), tmp_path / "page.json"))
    n = _check_all(node_session, df, g, ys, grid)
    # the second Y has cells with fewer points, the others do not lose theirs
    alone = {y: _finite(df, y, g) for y in ys}
    assert n == sum(alone.values()) and (alone[Y2] < alone[Y1] or not g["facets"]), (n, alone)
    v = df["fCutVar"].to_numpy(float)
    low, high = (float(q) for q in np.quantile(v, [.2, .55]))
    _set_range(node_session, "fCutVar", (low, high), [p for y in ys for p in _probes(f"h_{y}")])
    _check_all(node_session, df, g, ys, f"{grid} after a cut", mask=(v >= low) & (v <= high))


@_node()
@SEVERAL
@_known
def test_y1_two_statistics_of_one_y(node_session, tmp_path):
    """One profile and two of its columns: the mean and the median, each with its own error bars."""
    df = _data()
    arrays = _several(GRID, (Y1,), extra={"error": "sem"})
    arrays["figures"][0][1] = ["mean", "quantile_0"]
    arrays["figures"][0][2]["source"] = f"h_{Y1}_0"
    _known_missing(df, arrays)
    page = F.from_array(df, arrays)
    F.node_open(node_session, F.write_json(page, tmp_path / "page.json"))
    n = _check_all(node_session, df, GRID, (Y1, Y1), "mean and median", stats=("mean", "quantile_0"))
    assert n == 2 * _finite(df, Y1, GRID)
    assert [e[0] for e in _texts(page)[0][1][1]] == [f"<{Y1}>", f"quantile_0({Y1})"]


@_node()
@SEVERAL
@_known
def test_y2_min_entries_and_the_control_of_the_curves(node_session, tmp_path):
    df, ys = _data(2000), (Y1, Y2)
    arrays = _several(GRID, ys, extra={"error": "sem", "min_entries": 9, "curve_shown": "yShown"})
    arrays["parameters"].append({"name": "yShown", "value": [Y1, Y2], "options": [Y1, Y2]})
    arrays["widgets"].append(["multiSelect", ["yShown"], {"name": "ys"}])
    arrays["widgetLayout"] = [list(range(len(arrays["widgets"])))]
    _known_missing(df, arrays)
    F.node_open(node_session, F.write_json(F.from_array(df, arrays), tmp_path / "page.json"))
    few = _check_all(node_session, df, GRID, ys, "min_entries 9", min_entries=9)
    assert 0 < few < sum(_finite(df, y, GRID) for y in ys)
    F.node_eval(node_session, r"""() => { const all = window.__riH.models().filter(m => m.type === 'MultiSelect');
      const m = all.filter(m => m.options.length === 2)[0];
      m.value = ['yTwo']; return m.value }""")
    seen = F.node_eval(node_session, r"""() => window.__riH.models().filter(m => /^grid1\[.*:\d+:\d+/.test(m.name ?? '')
      && 'visible' in m).map(m => [m.name.replace(/.*:(\d+)(\/.*)?$/, '$1'), m.visible])""")
    assert {(v, on) for v, on in seen} == {("0", False), ("1", True)} and len(seen) == 4 * 5 * 2 * 4, len(seen)


# ========================================================================= y3: what tells the Y apart
CIRCLE, SQUARE, UP = ("circle", 0.0), ("square", 0.0), ("triangle", 0.0)
DIAMOND = ("square", pytest.approx(np.pi / 4))
GROUP_MARKS = [CIRCLE, SQUARE, UP, DIAMOND, ("plus", 0.0)]


@_python
@SEVERAL
@_known
@pytest.mark.parametrize("grouped", [True, False])
@pytest.mark.parametrize("vtype", ["scatter+line", "line", "scatter"])
def test_y3_what_tells_the_y_apart(vtype, grouped):
    df, grid = _data(), GRIDS["4x5"] if grouped else GRIDS["facets only"]
    allowed = {"scatter+line": ["linestyle", "marker", "marker+linestyle"], "line": ["linestyle"],
               "scatter": ["marker"]}[vtype]
    looks = {**({} if grouped else {None: "color", "color": "color"}), **{k: k for k in allowed}}
    for given, look in looks.items():
        for where in ("call", "style"):
            extra = {"visualization_type": vtype}
            if given is not None:
                extra.update({"vector_style": given} if where == "call" else
                             {"style": {"channels.default.vector": given}})
            arrays = _several(grid, (Y1, Y2, Y3), extra=extra)
            _known_missing(df, arrays)
            m, colours = _models(df, arrays), F.CATEGORY10
            for k in range(5 if grouped else 1):
                for v in range(3):
                    name, what = f"{F.ENTRY}[0,1]:{k}:{v}", (vtype, grouped, given, where, k, v)
                    glyph = m[name].glyph
                    colour = colours[v if look == "color" else k]
                    mark = [CIRCLE, SQUARE, UP][v] if "marker" in look else \
                        GROUP_MARKS[k] if vtype == "scatter+line" else CIRCLE
                    if vtype != "scatter":
                        assert glyph.line_color == colour, what
                        # matplotlib's dashes of "--" and "-." at 1.5 pt, in px
                        dash = [[], [7, 3], [13, 3, 2, 3]][v] if "linestyle" in look else []
                        assert list(glyph.line_dash) == dash or (glyph.line_dash, dash) == ("solid", []), (what, dash)
                    if vtype != "line":
                        glyph = m[name + ("/markers" if vtype == "scatter+line" else "")].glyph
                        assert (glyph.marker, glyph.angle) == mark and glyph.fill_color == colour, (what, glyph.marker, glyph.angle)


# ========================================================================= y4: legends and the Y title
def _texts(page):
    d = [m for m in page.pAll.references() if type(m).__name__ == "GridDescription"]
    above = [(g["title"], [(e["label"], e["color"], e["dash"] != "none", e["marker"]) for e in g["entries"]])
             for g in (d[0].legends if d else [])]
    inside = {m.name: [i.label.value for i in m.legend[0].items] for m in page.pAll.references()
              if type(m).__name__ == "figure" and m.legend and len(m.legend[0].items)}
    return above, inside


@_python
@SEVERAL
@_known
def test_y4_legends_and_the_y_title():
    df = _data()
    arrays = _several(GRID, extra={"vector_style": "marker+linestyle"})
    _known_missing(df, arrays)
    above, inside = _texts(F.from_array(df, arrays))
    c = F.CATEGORY10
    assert [t for t, _ in above] == ["Colors: mdEdxExp (5 global bins)", "Variable"] and inside == {}
    assert [e[1:] for e in above[0][1]] == [(c[k], True, None) for k in range(5)]
    assert above[1][1] == [(Y1, "black", True, "circle"), (Y2, "black", True, "square")]
    # the marker belongs to the groups: their legend shows it, that of the Y does not
    above, _ = _texts(F.from_array(df, _several(GRID, extra={"vector_style": "linestyle"})))
    assert [e[3] for e in above[0][1]] == ["circle", "square", "triangle", "square", "plus"]
    assert [e[3] for e in above[1][1]] == [None, None]
    # without groups one legend, of the Y by colour, without a heading unless given
    grid = GRIDS["facets only"]
    above, _ = _texts(F.from_array(df, _several(grid)))
    assert above == [(None, [(Y1, c[0], True, "circle"), (Y2, c[1], True, "circle")])]
    above, _ = _texts(F.from_array(df, _several(grid, extra={"legend": {"title": "Two Y"}, "curve_labels": ["one", "two"]})))
    assert above[0][0] == "Two Y" and [e[0] for e in above[0][1]] == ["one", "two"]
    assert _texts(F.from_array(df, _several(grid, extra={"legend": "none"}))) == ([], {})
    # inside the cells: the groups, then the Y
    above, inside = _texts(F.from_array(df, _several(GRID, extra={"legend": "all"})))
    assert above == [] and len(inside) == 4 and all(len(t) == 7 and t[5:] == [Y1, Y2] for t in inside.values())
    _, inside = _texts(F.from_array(df, _several(grid, extra={"legend": "first"})))
    assert inside == {f"{F.ENTRY}[0,0]": [Y1, Y2]}


@_python
@SEVERAL
@_known
@pytest.mark.parametrize("names,title", [
    (["dEdxTot", "dEdxMax"], "dEdx*"), (["a", "b"], "[a, b]"), (["xa", "xb"], "[xa, xb]"),
    (["first long name", "second long name", "a third name"], "[first long name,\nsecond long name,\na third name]"),
    (["first long name", "second long name", "a third name", "one more"],
     "[first long name, second long name, a third name, ... (+1 more)]")])
def test_y4_the_y_title_is_dfdraws(names, title):
    df, ys = _data(), [Y1, Y2, Y3, Y3][:len(names)]
    arrays = _several(GRID, ys[:3], extra={"curve_labels": names})
    if len(names) == 4:
        arrays["histograms"].append({**arrays["histograms"][2], "name": "h_four"})
        arrays["figures"][0][2]["source"].append("h_four_0")
    _known_missing(df, arrays)
    page = F.from_array(df, arrays)
    flat = [str(v).replace("<br>", "\n") for m in page.pAll.references() for v in m.properties_with_values().values()
            if isinstance(v, (str, list))]
    assert any(title in t or title.replace("\n", "\\n") in t for t in flat), [t for t in flat if names[0] in t][:5]
    assert not any(f"<{names[0]}>" in t for t in flat)
    dfdraw = pytest.importorskip("dfextensions.dfdraw.drawer", reason="dfdraw is not installed here")
    owner = next(c for c in vars(dfdraw).values() if isinstance(c, type) and hasattr(c, "_vector_list_label"))
    assert owner._vector_list_label(names) == title


# ========================================================================= y5: refusals
def _changed(change):
    arrays = _several(GRID)
    change(arrays)
    return arrays


REFUSED = {
    "lengths": (lambda a: a["figures"][0].__setitem__(1, ["mean"] * 3), ["2 sources", "3 Y columns"]),
    "empty": (lambda a: a["figures"][0].__setitem__(1, []), ["empty list"]),
    "same names": (lambda a: a["figures"][0][2].update(source=["h_yTwo_0"] * 2), ["curve_labels", "different names"]),
    "labels": (lambda a: a["figures"][0][2].update(curve_labels=["a"]), ["curve_labels", "2 different names"]),
    "labels twice": (lambda a: a["figures"][0][2].update(curve_labels=["a", "a"]), ["curve_labels", "2 different names"]),
    "style": (lambda a: a["figures"][0][2].update(vector_style="dash"), ["vector_style", "'dash'"]),
    "colour": (lambda a: a["figures"][0][2].update(vector_style="color"), ["belongs to the groups"]),
    "colour in the style": (lambda a: a["figures"][0][2].update(style={"channels.default.vector": "color"}),
                            ["channels.default.vector", "belongs to the groups"]),
    "marker of lines": (lambda a: a["figures"][0][2].update(visualization_type="line", vector_style="marker"),
                        ["not visible", "'line'"]),
    "dash of markers": (lambda a: a["figures"][0][2].update(visualization_type="scatter", vector_style="linestyle"),
                        ["not visible", "'scatter'"]),
    "group markers": (lambda a: a["figures"][0][2].update(group_markers=["o"] * 5, vector_style="marker"), ["group_markers", "vector_style"]),
    "other X bins": (lambda a: a["histograms"][1]["nbins"].__setitem__(1, 7), ["the X axis", "h_yTwo_0"]),
    "other facets": (lambda a: a["histograms"][1]["range"].__setitem__(2, [0, 40]), ["facet variables", "h_yTwo_0"]),
    "other groups": (lambda a: a["histograms"][1]["range"].__setitem__(3, [40, 90]), ["group variables", "h_yTwo_0"]),
    "no such profile": (lambda a: a["figures"][0][2]["source"].__setitem__(1, "h_no_0"),
                        ["h_no_0", "not a histogram projection"]),
    "unknown option": (lambda a: a["figures"][0][2].update(curve_colours=["r", "b"]), ["curve_colours"]),
    "hidden by a wrong list": (lambda a: (a["figures"][0][2].update(curve_shown="yShown"),
                                          a["parameters"].append({"name": "yShown", "value": ["no"]})), ["curve_shown", "'no'"]),
}


@_python
@SEVERAL
@_known
@pytest.mark.parametrize("case", list(REFUSED))
def test_y5_wrong_descriptions_are_refused_by_name(case):
    change, words = REFUSED[case]
    df = _data(500)
    _known_missing(df, _several(GRID))
    err = F.build_error(df, _changed(change))
    assert err is not None and err[0] == "ValueError" and all(w in err[1] for w in words), err


@_python
@SEVERAL
@_known
def test_y5_too_many_y_and_options_of_one_y():
    df = _data(500)
    _known_missing(df, _several(GRID))

    def many(n, **extra):
        arrays = _several(GRID, extra={"curve_labels": [f"y {i}" for i in range(n)], **extra})
        arrays["figures"][0][2]["source"] = ["h_yTwo_0"] * n
        return F.build_error(df, arrays)
    assert many(8, vector_style="marker+linestyle") is None and many(4, vector_style="linestyle") is None
    for n, extra in ((9, {"vector_style": "marker+linestyle"}), (5, {"vector_style": "linestyle"}), (9, {"vector_style": "marker"})):
        err = many(n, **extra)
        assert err is not None and "alike" in err[1], (n, extra, err)
    # a histogram with a list of weights of its own is not combined with several Y
    arrays = _several(GRID, curves=list(F.CURVES)[:2], curve_control=False)
    err = F.build_error(df, arrays)
    assert err is not None and "several weights" in err[1], err
    one = _arrays(GRID, extra={"vector_style": "marker"})
    err = F.build_error(df, one)
    assert err is not None and "used with several" in err[1], err


# ========================================================================= y6: the page in Chromium
PAGE_JS = r"""() => { const ms = [...Bokeh.documents[0]._all_models.values()], find = m => Bokeh.index.find_one(m);
  const d = find(ms.find(m => m.type === 'GridDescription')), b = d.el.getBoundingClientRect();
  const legends = [...d.shadow_el.querySelectorAll('.ri-legend')].map(l => { const r = l.getBoundingClientRect();
    return {text: l.innerText, left: r.left - b.left, right: b.right - r.right, top: r.top, bottom: r.bottom} });
  const none = ms.filter(m => m.type === 'Label' && m.text === '(no data)').map(m => m.visible);
  return {legends, none, idle: Bokeh.documents[0].is_idle, page: document.documentElement.scrollHeight, window: innerHeight} }"""


@pytest.mark.browser_display
@SEVERAL
@_known
def test_y6_the_page_with_several_y(headless_session, tmp_path):
    """Two legends side by side above the cells, the page on one screen; after a cut to rows of one Y only, no cell says
    "(no data)" while one Y has a point, and every cell does when no Y has one."""
    from .test_headless_facet_grid_native_description import _open
    df = _data()
    flag = np.arange(len(df)) % 3
    df["part"] = flag.astype(float)
    df.loc[flag == 1, Y1] = np.nan                     # part 1: only yTwo has values; part 2: no Y
    df.loc[flag == 1, Y2] = .9
    df.loc[flag == 2, [Y1, Y2]] = np.nan
    arrays = _several(GRID, extra={"error": "sem"}, widgets=("part",))
    _known_missing(df, arrays)
    ctx, page, errors = _open(headless_session, F.from_array(df, arrays), tmp_path)
    try:
        page.set_viewport_size({"width": 1300, "height": 900})
        page.wait_for_timeout(700)
        s = page.evaluate(PAGE_JS)
        assert len(s["legends"]) == 2 and "Variable" in s["legends"][1]["text"] and Y2 in s["legends"][1]["text"], s
        assert all(e["left"] >= -1 and e["right"] >= -1 for e in s["legends"]) and s["none"] == [False] * 4, s
        for part, empty in ((1, False), (2, True), (0, False)):
            page.evaluate("""v => { const m = [...Bokeh.documents[0]._all_models.values()].find(m => /RangeSlider$/.test(m.type));
                m.value = [v - .2, v + .2] }""", part)
            page.wait_for_timeout(600)
            s = page.evaluate(PAGE_JS)
            assert s["none"] == [empty] * 4 and not errors, (part, s["none"], errors)
    finally:
        ctx.close()


# ========================================================================= y7: dfdraw itself
@_node()
@SEVERAL
@_known
def test_y7_the_points_are_dfdraws(node_session, tmp_path):
    """profile("[a, b]:x") of dfdraw with the same X bins and groups: the same points for each Y and group, the colour by
    group, the line style by Y (dfdraw's rule, here asked for)."""
    dfdraw = pytest.importorskip("dfextensions.dfdraw", reason="dfdraw is not installed here")
    import matplotlib
    matplotlib.use("Agg")
    df, grid, ys = _data(), GRIDS["groups only"], (Y1, Y3)
    name, n, (lo, hi) = grid["groups"][0]
    take = df[(df[name] >= lo) & (df[name] < hi)]
    for y in ys:
        take = take[(take[y] >= F.Y_RANGE[0]) & (take[y] < F.Y_RANGE[1])]
    take = take.assign(code=np.floor((take[name].to_numpy(float) - lo) / (hi - lo) * n).astype(int)).reset_index(drop=True)
    arrays = _several(grid, ys, extra={"vector_style": "linestyle"})
    _known_missing(df, arrays)
    drawer = next(c for c in vars(dfdraw).values() if isinstance(c, type) and hasattr(c, "profile"))(take)
    _, ax, _ = drawer.profile(f"[{Y1},{Y3}]:{F.X_AXIS[0]}", group_by="code", bins=F.X_AXIS[1],
                              range=tuple(F.X_AXIS[2]), min_entries=1)
    theirs = {}
    for line in ax.lines:
        x, y = (np.asarray(v, float) for v in line.get_data())
        ok = np.isfinite(y)
        if len(x) > 2 and ok.any():
            theirs.setdefault((matplotlib.colors.to_hex(line.get_color()), line.get_linestyle()), (x[ok], y[ok]))
    F.node_open(node_session, F.write_json(F.from_array(take, arrays), tmp_path / "page.json"))
    drawn, compared = _drawn(node_session), 0
    for v, dash in enumerate(("-", "--")):
        for k in range(n):
            got = drawn[f"0,0:{k}:{v}"]
            x, y = theirs[(F.CATEGORY10[k], dash)]
            ok = np.isfinite(got["y"])
            order = np.argsort(got["x"][ok])
            assert np.allclose(got["x"][ok][order], x) and np.allclose(got["y"][ok][order], y, rtol=1e-9), (v, k)
            compared += len(x)
    print(f"DFDRAW_POINTS_COMPARED {compared}")
    assert compared > 50


# ========================================================================= y8: one Y in a list
@_python
@SEVERAL
@_known
def test_y8_a_list_of_one_is_one_y():
    df = _data()
    listed = _several(GRID, (Y2,))
    single = _several(GRID, (Y2,))
    single["figures"][0][2]["source"] = "h_yTwo_0"
    _known_missing(df, listed)
    a, b = _models(df, listed), _models(df, single)
    assert sorted(a) == sorted(b) and f"{F.ENTRY}[0,0]:0" in a and f"{F.ENTRY}[0,0]:0:0" not in a


# ========================================================================= y9 to y13: from the reviews of group 1
def _wrong_today(wrong, what):
    """The defect that the reviews found, where it is seen: before the code commit the test must end here."""
    if wrong:
        raise KnownDefect(what)


@_python
@SEVERAL
@_known
def test_y9_several_y_differ_by_the_line_style():
    """The Architect's decision of 2026-12-26 (the convention of the proposal "Ranges&Facetting", chapter 5): colour and
    marker by group, line style by Y. The legend: the groups with their markers, the Y as black lines."""
    df, arrays = _data(500), _several(GRID, (Y1, Y2, Y3))
    m = _models(df, arrays)
    for k in range(5):
        for v in range(3):
            name = f"{F.ENTRY}[0,1]:{k}:{v}"
            line, mark = m[name].glyph, m[f"{name}/markers"].glyph
            _wrong_today((mark.marker, mark.angle) != GROUP_MARKS[k], "the marker is not the group's")
            assert line.line_color == mark.fill_color == F.CATEGORY10[k]
            assert (line.line_dash if v else []) == [[], [7, 3], [13, 3, 2, 3]][v] and (v or line.line_dash in ("solid", []))
    above, _ = _texts(F.from_array(df, arrays))
    assert [e[3] for e in above[0][1]] == ["circle", "square", "triangle", "square", "plus"]
    assert above[1] == ("Variable", [(y, "black", True, None) for y in (Y1, Y2, Y3)])
    # a fifth Y has no line style left: refused, with the way out
    arrays = _several(GRID, extra={"curve_labels": [f"y {i}" for i in range(5)]})
    arrays["figures"][0][2]["source"] = ["h_yTwo_0"] * 5
    err = F.build_error(df, arrays)
    assert err is not None and "need 5 line styles" in err[1] and "vector_style" in err[1], err


RANGE_JS = r"""() => { const ms = [...Bokeh.documents[0]._all_models.values()], f = ms.find(m => m.type === 'Figure');
  return [f.y_range.start, f.y_range.end] }"""
SHOW_JS = r"""([name, value]) => { const ms = [...Bokeh.documents[0]._all_models.values()];
  const w = ms.find(m => m.type === 'MultiSelect' && m.options.length === (name === 'groups' ? 5 : 2)); w.value = value }"""


@pytest.mark.browser_display
@SEVERAL
@_known
def test_y10_the_y_axis_follows_what_is_shown(headless_session, tmp_path):
    """yTwo is 8 units higher. Hiding it narrows the Y axis to the first Y, showing it widens the axis again; the same for
    groups (the last group is 3 units lower); after hiding everything the axis comes back."""
    from .test_headless_facet_grid_native_description import _open
    df = _data()
    df[Y2] = df[Y1] + 8
    last = df["mdEdxExp"] >= 88
    df.loc[last, Y1] -= 3
    arrays = _several(GRID, extra={"error": "sem", "curve_shown": "yShown"})
    for h, r in zip(arrays["histograms"], ([-5, 3], [5, 12])):
        h["range"][0] = r
    arrays["parameters"].append({"name": "yShown", "value": [Y1, Y2], "options": [Y1, Y2]})
    arrays["widgets"].append(["multiSelect", ["yShown"], {"name": "ys"}])
    arrays["widgetLayout"] = [list(range(len(arrays["widgets"])))]
    ctx, page, errors = _open(headless_session, F.from_array(df, arrays), tmp_path)

    def shown(name, value):
        if name is not None:
            page.evaluate(SHOW_JS, [name, value])
        page.wait_for_timeout(500)
        low, high = page.evaluate(RANGE_JS)
        assert value == [] or low < high, (name, value, low, high)
        return low, high
    try:
        page.wait_for_timeout(500)
        low, high = shown(None, None)
        assert low < -1.5 and high > 8.5, (low, high)
        first = shown("ys", [Y1])
        _wrong_today(first[1] > 5, f"the Y axis keeps the range of the hidden Y: {first}")
        assert first[0] < -1.5 and 1 < first[1] < 2, first
        without = shown("groups", ["0", "1", "2", "3"])
        assert .5 < without[0] < 1 and 1 < without[1] < 1.5, without
        assert shown("ys", [Y2])[0] > 8
        shown("groups", [])
        assert shown("groups", ["0", "1", "2", "3", "4"])[0] > 8
        again = shown("ys", [Y1, Y2])
        assert np.allclose(again, (low, high), atol=.02) and not errors, (again, low, high, errors)
    finally:
        ctx.close()


@_node()
@SEVERAL
def test_y11_filter_and_start_values_and_live_bins_for_every_y(node_session, tmp_path):
    """Four mistakes that the tests of group 1 did not notice when a reviewer built them in."""
    df, ys = _data(2000), (Y1, Y2)
    arrays = _several(GRID, ys, extra={"error": "sem", "curve_shown": "yShown"}, x_bins_parameter=True, min_entries=9)
    arrays["parameters"].append({"name": "yShown", "value": [Y2], "options": [Y1, Y2]})
    next(p for p in arrays["parameters"] if p["name"] == "groupsShown")["value"] = [1, 3]
    F.node_open(node_session, F.write_json(F.from_array(df, arrays), tmp_path / "page.json"))
    # the entry's filter (count >= 9) acts on each Y
    n = _check_all(node_session, df, GRID, ys, "filter", min_entries=9)
    assert 0 < n < sum(_finite(df, y, GRID) for y in ys)
    # only yTwo and the groups 1 and 3 are drawn at the start, with their markers and error bars
    seen = F.node_eval(node_session, r"""() => window.__riH.models().filter(m => /^grid1\[.*:\d+:\d+/.test(m.name ?? '')
      && 'visible' in m).map(m => [...m.name.match(/:(\d+):(\d+)/).slice(1), m.visible])""")
    assert len(seen) == 4 * 5 * 2 * 4 and all(on == (v == "1" and k in ("1", "3")) for k, v, on in seen), seen[:8]
    # a live number of X bins changes each Y
    F.node_eval(node_session, """() => { const m = window.__riH.models().find(m => m.type === 'Select'
      && m.options.map(String).includes('20')); m.value = '5'; return m.value }""")
    drawn = _drawn(node_session)
    for v, y in enumerate(ys):
        ref = F.dfdraw_profile(_one(df, y), GRID, x_bins=5)
        for (r, c, k), (x, yy) in F.oracle_lines(ref, GRID, stat="mean", min_entries=9, x_bins=5).items():
            got = drawn[f"{r},{c}:{k}:{v}"]
            F.assert_close(got["x"], x, f"5 bins, {y}, x", rtol=1e-12)
            F.assert_close(got["y"], yy, f"5 bins, {y}")


@_python
@SEVERAL
@_known
def test_y12_the_legend_and_the_style_keep_the_curves_apart():
    df = _data(500)
    # a legend of lines leaves out the markers, but not those that tell the curves apart
    above, _ = _texts(F.from_array(df, _several(GRID, extra={"vector_style": "marker", "legend": {"symbol": "line"}})))
    assert [e[3] for e in above[0][1]] == [None] * 5
    _wrong_today([e[3] for e in above[1][1]] == [None, None], "the legend shows two black lines for two Y")
    assert [e[3] for e in above[1][1]] == ["circle", "square"]
    # the style's values may be the same: refused with the names of the curves
    for extra, grid in (({"vector_style": "marker", "style": {"channels.cycles.marker": ["o", "o"]}}, GRID),
                        ({"vector_style": "linestyle", "style": {"channels.cycles.linestyle": ["--", "dashed"]}}, GRID),
                        ({"style": {"colors.palette": ["red", "#FF0000"]}}, GRIDS["facets only"])):
        err = F.build_error(df, _several(grid, extra=extra))
        assert err is not None and "would look alike" in err[1] and Y1 in err[1] and Y2 in err[1], (extra, err)
    # one of the two may repeat as long as the pair differs
    assert F.build_error(df, _several(GRID, extra={"vector_style": "marker+linestyle",
                                                   "style": {"channels.cycles.marker": ["o", "o"]}})) is None


@_python
@SEVERAL
@_known
def test_y13_the_y_title_of_names_with_several_lines():
    from RootInteractive.InteractiveDrawing.bokeh.bokehTools import curvesLabel
    _wrong_today("\n" in curvesLabel(["dEdx\nregion A", "dEdx\nregion B"]), "the common beginning goes over the line break")
    assert curvesLabel(["dEdx\nregion A", "dEdx\nregion B"]) == "dEdx*"
    assert curvesLabel(["dEdxTot\n(A)", "dEdxMax\n(A)"]) == "dEdx*"
    assert curvesLabel(["a\nx1", "a\nx2"]) == "[a\nx1, a\nx2]"
