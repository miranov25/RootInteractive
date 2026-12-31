"""PHASE_5_6_1: save the state of a page and continue from it (proposal v0.4 of Claude3.RI, chapters 2, 4 and 5).

In plain words. A snapshot holds the values of all controls and parameters of a page, never a picture: the figures are
calculated again. The page builder gives each control one fixed name and knows its state in the code ("start").
- PageStates: the one place that reads, checks and restores a state. It is on every page of bokehDrawSA.fromArray, also
  without the tab, so that the user, the tests and a monitor use the same function.
- SnapshotsTab: the tab "Snapshots" with the names, Save, Delete, Make default, Save page and the file.

The page option `snapshots` of bokehDrawSA.fromArray:
- not given: no tab;
- True: the tab, without any state of the code;
- a path: the tab, with the states of a file made by "Save to file";
- a dictionary: "states" (a path, the content of such a file, or {name: {control: value, ...}}), "default" (the name of
  the state in which the page opens), "name" (of the page; else that of the output file), "queries" (texts that are
  written into the file, for comparison only), "tab" (False: the page opens in the default state, without the tab).
A value is what the control shows; a range is [low, high], where "min" and "max" stand for the ends of the control. "all"
stands for all entries of a list. {"value": ..., "state": ...} gives the state of the small button too.
"""
import json
import os

import numpy as np
from bokeh.core.properties import Any, Bool, Instance, Int, List, Nullable, String
from bokeh.core.properties import Dict as DictOf
from bokeh.model import Model
from bokeh.models import Column, Div, MultiSelect, RangeSlider, Select, Slider, Spinner, TabPanel, TextAreaInput, Toggle

from RootInteractive.InteractiveDrawing.bokeh.LazyTabs import LazyTabs

FILE_FORMAT = "RootInteractive snapshots"
FILE_VERSION = 1
OPTION_KEYS = ("states", "default", "name", "queries", "tab")
START = "start"
TAB_TITLE = "Snapshots"


class PageStates(Model):
    """Reads, checks and restores the state of all controls of a page. The controls are given by the ids of their models,
    so that nothing else becomes reachable from this model (as in RIStatistics)."""
    __implementation__ = "PageStates.ts"

    page = String("", help="the name of the page; the browser keeps the states under it")
    named = Bool(False, help="the name was given or is that of the output file")
    active = Bool(False, help="the page has saved states or the tab: open in the default state, keep states in the browser")
    controls = List(Any, help="for each control: name, kind, models (ids), popup, toggle, filter (id or ''), integer")
    start = DictOf(String, Any, help="the state in the code: for each control its value and the state of its button")
    parameters = DictOf(String, Any, help="the parameters without a control, with their values")
    not_saved = List(String, help="the parameters that cannot be written into a file")
    data = DictOf(String, Any, help="a quick check of the data: the numbers of rows and one sum")
    definition = DictOf(String, Any, help="the queries and controls of the page, written into the file for comparison only")
    states = DictOf(String, Any, help="the states of the code, in the format of the file")
    rootinteractive = String("", help="the version of RootInteractive")
    menu_above = Int(6, help="more names than this are shown as a menu")


class SnapshotsTab(Div):
    """The content of the tab "Snapshots"."""
    __implementation__ = "SnapshotsTab.ts"

    page_states = Instance(PageStates)
    performance = Nullable(Instance(Model), help="a PagePerformance, for the button Measure")


def _plain(value):
    """The value as JSON knows it; ValueError or TypeError if that is not possible."""
    if isinstance(value, dict):
        if any(not isinstance(k, str) for k in value):
            raise TypeError("a key is no text")
        return {k: _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [_plain(v) for v in value]
    if isinstance(value, np.generic):
        value = value.item()
    json.dumps(value, allow_nan=False)
    return value


def registerControl(options, name, kind, widgets, popup=None, toggle=None, widgetFilter=None, integer=False, table=None,
                    column=None, isParameter=False, functions=()):
    """Called by the page builder for each control: its fixed name, its models and its state in the code. `functions`: what is
    built from the text of a text field; each says whether the text can be used."""
    controls = options.get("page_controls")
    if controls is None:
        return
    first = widgets[0]
    fromData = bool(getattr(widgetFilter, "limits_from_data", False))
    limits = None
    if isinstance(first, RangeSlider):
        value = ["min" if first.value[0] == first.start else first.value[0],
                 "max" if first.value[1] == first.end else first.value[1]]
    elif kind == "spinnerRange":
        value = ["min", "max"]
        limits = [_plain(w.value) for w in widgets]
    elif isinstance(first, Slider):
        value = "middle" if fromData else first.value
    elif isinstance(first, Toggle):
        value = bool(first.active)
    elif isinstance(first, MultiSelect):
        value = "all" if len(first.options) > 0 and set(first.value) == set(_entries(first)) else list(first.value)
    elif isinstance(first, (Select, Spinner, TextAreaInput)):
        value = first.value
    else:
        return
    entry = {"value": _plain(value)}
    if popup is not None:
        entry["state"] = popup.label
    elif toggle is not None:
        entry["state"] = "off" if toggle.active else "on"
    controls.append({"name": str(name), "kind": kind, "widgets": list(widgets), "popup": popup, "toggle": toggle,
                     "filter": widgetFilter if fromData else None, "limits": limits, "integer": integer, "start": entry,
                     "table": table, "column": column, "parameter": isParameter, "functions": list(functions)})


def _entries(widget):
    return [o if isinstance(o, str) else o[0] for o in widget.options]


def _quickCheck(df, sourceArray):
    """The number of rows of each table and the sum of the first numeric column: a quick check, not a proof."""
    out = {"rows": int(len(df))}
    for name in df.columns:
        column = df[name]
        if isinstance(name, str) and column.dtype.kind in "iuf":
            values = column.to_numpy()
            total = float(np.sum(values[np.isfinite(values)], dtype=np.float64))
            if np.isfinite(total):
                out[f"sum of {name}"] = float(f"{total:.9g}")
            break
    for source in sourceArray or []:
        data = source.get("data") if isinstance(source, dict) else None
        if data is not None and source.get("name") is not None and hasattr(data, "columns"):
            out[f"rows of {source['name']}"] = int(len(data))
    return out


def checkFile(content, where):
    """The content of a file with snapshots, or a ValueError that says what is wrong. The page checks a file in the same way."""
    if not isinstance(content, dict) or content.get("format") != FILE_FORMAT:
        raise ValueError(f"{where} is no file with RootInteractive snapshots")
    version = content.get("version")
    if version != FILE_VERSION or isinstance(version, (bool, float)):
        raise ValueError(f"{where} has version {version!r}; this RootInteractive knows version {FILE_VERSION}")
    states = content.get("snapshots")
    if not isinstance(states, list):
        raise ValueError(f"{where} has no list of snapshots")
    names = []
    for s in states:
        if not isinstance(s, dict) or not isinstance(s.get("name"), str) or not s["name"].strip() \
                or not isinstance(s.get("controls"), dict) or any(not isinstance(c, dict) for c in s["controls"].values()) \
                or not isinstance(s.get("parameters", {}), dict):
            raise ValueError(f"{where}: a snapshot has no name or no controls")
        names.append(s["name"])
    if START in names:
        raise ValueError(f"{where}: the name {START!r} belongs to the state in the code")
    if len(set(names)) < len(names):
        raise ValueError(f"{where}: two snapshots have the same name")
    return content


def _givenStates(states, controls, parameters):
    """The states given to the page builder, in the format of the file. Values written in the code belong to the code; the
    texts of a file are not run without a click of the user (rule 9), so they are marked."""
    if states is None:
        return {}
    if isinstance(states, (str, os.PathLike)):
        with open(states, encoding="utf-8") as f:
            content = checkFile(json.load(f), str(states))
        return {**content, "snapshots": [{**s, "foreign": True} for s in content["snapshots"]]}
    if not isinstance(states, dict):
        raise ValueError(f"snapshots: states must be a path or a dictionary; got {type(states).__name__}")
    if "format" in states:
        content = checkFile(states, "snapshots: states")
        return {**_plain(content), "snapshots": [{**_plain(s), "foreign": True} for s in content["snapshots"]]}
    out = []
    for name, values in states.items():
        if not isinstance(values, dict):
            raise ValueError(f"snapshots: the state {name!r} must be a dictionary {{control: value}}")
        entries, others = {}, {}
        for key, value in values.items():
            if key in controls:
                entry = value if isinstance(value, dict) else {"value": value}
                if not entry or set(entry) - {"value", "state"}:
                    raise ValueError(f"snapshots: the state {name!r}, control {key!r}: a dictionary has the keys 'value' "
                                     f"and 'state' only; got {list(entry)}")
                entries[key] = _plain(entry)
            elif key in parameters:
                others[key] = _plain(value)
            else:
                raise ValueError(f"snapshots: the state {name!r} has the control {key!r}, which is not on this page; the "
                                 f"controls are {list(controls)}")
        # what is not written stays at its value in the code: that is meant, so the page does not report it
        out.append({"name": name, "controls": {**{k: dict(c) for k, c in controls.items()},
                                               **{k: {**controls[k], **e} for k, e in entries.items()}},
                    "parameters": {**parameters, **others}})
    return checkFile({"format": FILE_FORMAT, "version": FILE_VERSION, "snapshots": out}, "snapshots: states")


def _uniqueNames(controls, strict):
    """Each control has one name. Two equal ones are refused on a page with snapshots; other pages stay as they are, and
    the later one, in the order of the code, gets a number."""
    seen = {}
    for c in controls:
        name, n = c["name"], 1
        if name in seen and strict:
            raise ValueError(f"snapshots: two controls have the name {name!r} ({seen[name]['kind']} and {c['kind']}); give one "
                             f"of them its own name with the option {{'name': ...}}")
        while name in seen:
            n += 1
            name = f"{c['name']} ({n})"
        c["name"] = name
        seen[name] = c


def pageOption(option):
    """The page option `snapshots` as a dictionary; None: not given."""
    if option is None or option is False:
        return None
    if option is True:
        return {}
    if isinstance(option, (str, os.PathLike)):
        return {"states": option}
    if not isinstance(option, dict):
        raise ValueError(f"snapshots must be True, a path or a dictionary with the keys {list(OPTION_KEYS)}; got {option!r}")
    unknown = [k for k in option if k not in OPTION_KEYS]
    if unknown:
        raise ValueError(f"snapshots: unknown {unknown}; the keys are {list(OPTION_KEYS)}")
    if option.get("states") is None and option.get("default") is not None:
        raise ValueError("snapshots: 'default' needs 'states'")
    return dict(option)


def controlTabs(widgetList):
    """The controls as tabs; controls without tabs go into a tab "Controls"."""
    if isinstance(widgetList, LazyTabs):
        return widgetList
    panels = [] if widgetList is None else [TabPanel(title="Controls", child=widgetList)]
    return LazyTabs(tabs=panels, renderers=[[] for _ in panels], sizing_mode="stretch_width")


def addSnapshotsTab(widgetList, states, performance=None):
    """The controls with the tab "Snapshots" after the other tabs."""
    panel = TabPanel(title=TAB_TITLE, child=Column(SnapshotsTab(page_states=states, performance=performance, sizing_mode="stretch_width", name="ri_snapshots"),
                                                   sizing_mode="stretch_width"))
    widgetList = controlTabs(widgetList)
    widgetList.renderers = list(widgetList.renderers) + [[]]
    widgetList.tabs = list(widgetList.tabs) + [panel]
    return widgetList


def _pageName():
    """The name of the output file without its ending: it stays the same when the page is made again."""
    from bokeh.io.state import curstate
    file = curstate().file
    return os.path.splitext(os.path.basename(file.filename))[0] if file is not None and file.filename else ""


def _version():
    from importlib.metadata import PackageNotFoundError, version
    try:
        return version("RootInteractive")
    except PackageNotFoundError:
        return ""


def fillPageStates(states, option, controls, page, paramDict, parameterArray, df, sourceArray):
    """Everything the page has to know, once the page is built: only what is on the page can be saved."""
    given = option or {}
    onPage = {m.id for m in page.references()}
    # a control that was described but not laid out cannot be moved
    controls = [c for c in controls if all(w.id in onPage for w in c["widgets"])]
    _uniqueNames(controls, strict=option is not None)
    controlled = {c["column"] for c in controls if c["parameter"]}
    parameters, notSaved = {}, []
    for p in parameterArray or []:
        name = str(p["name"])
        if name in controlled or name not in paramDict:
            continue
        try:
            parameters[name] = _plain(paramDict[name]["value"])
        except (TypeError, ValueError):
            notSaved.append(name)
    ident = lambda m: m.id if m is not None and m.id in onPage else ""
    states.controls = [{"name": c["name"], "kind": c["kind"], "models": [w.id for w in c["widgets"]], "popup": ident(c["popup"]),
                        "toggle": ident(c["toggle"]), "filter": ident(c["filter"]), "limits": c["limits"],
                        "integer": c["integer"], "functions": [f for f in map(ident, c.get("functions", ())) if f]}
                       for c in controls]
    states.start = {c["name"]: c["start"] for c in controls}
    states.parameters, states.not_saved = parameters, notSaved
    states.data = _quickCheck(df, sourceArray)
    states.definition = {"queries": _plain(given.get("queries") or []), "parameters": parameters,
                         "controls": {c["name"]: {"kind": c["kind"], "column": c["column"], "table": c["table"], **c["start"]}
                                      for c in controls}}
    states.rootinteractive = _version()
    name = given.get("name")
    if name is not None and (not isinstance(name, str) or not name.strip()):
        raise ValueError(f"snapshots: name must be a text; got {name!r}")
    name = name or _pageName()
    states.page, states.named = name or "page", bool(name)
    content = _givenStates(given.get("states"), states.start, parameters)
    if "default" in given:
        names = [s["name"] for s in content.get("snapshots", [])]
        if given["default"] is not None and given["default"] not in names + [START]:
            raise ValueError(f"snapshots: the default {given['default']!r} is none of the states {names}")
        content = {**content, "default": None if given["default"] == START else given["default"]}
    states.states = content
    states.active = option is not None
