"""PHASE_5_7: the control tab "Labels" (the Architect's decision of 2026-12-31: an own tab, not a part of the tab "Style").

In plain words. The tab changes the texts of the figures of the open tab: title, second line (the selection), X and Y title, the headings
of the plots, the names in the legend. Fonts and colours belong to the tab "Style". The state is one control named "labels", saved in the
snapshots and written into the log. It holds only the changed texts:
    {"name of the figure": {"title": "...", "xlabel": "...", "headings": {"rate [0, 10)": "low rate"}, "legend": {"qPt [-3, -1)": "negative"}}}
A heading is known by its bin, a name of the legend by its bin or its curve, whatever text Python gave them. A saved text therefore never
stands at another bin when the page is made again with other bins, and two bins with the same text are told apart. The same texts in Python: the options title, selection, xlabel, ylabel, group_labels,
curve_labels, legend={"title": ...} and facetGrid={"columnHeadings": ...} of the figure."""
from bokeh.core.properties import Any, String
from bokeh.models import Column, Div, TabPanel

from RootInteractive.InteractiveDrawing.bokeh.PageStates import controlTabs

TAB_TITLE = "Labels"
CONTROL = "labels"                                                     # its name among the controls of the page
TEXTS = {"title": "title", "selection": "second line", "xlabel": "X title", "ylabel": "Y title"}
LISTS = {"headings": "plot heading", "legend": "legend"}
LONGEST = 1000


class LabelsTab(Div):
    """The content of the tab "Labels"; the model StyleTab draws the texts."""
    __implementation__ = "LabelsTab.ts"

    value = String(default="{}", help="the state: for each figure the changed texts, as JSON")
    style_tab = Any(default=None, help="the StyleTab of the page: its figures and their tabs")
    texts = Any(default={}, help="TEXTS")
    lists = Any(default={}, help="LISTS")


def _isText(v):
    return isinstance(v, str) and len(v) <= LONGEST


def checkLabels(content):
    """The state of the tab in Python (for tests and files), each part checked by the rules of the page."""
    for figure, labels in content.items():
        for name, value in labels.items():
            if name in LISTS:
                if not isinstance(value, dict) or not all(isinstance(key, str) and _isText(t) for key, t in value.items()):
                    raise ValueError(f"{CONTROL}: {figure!r}: {name} must be a dictionary {{bin or curve: new text}}, a text with at most "
                                     f"{LONGEST} letters; got {str(value)[:200]}")
            elif name not in TEXTS:
                raise ValueError(f"{CONTROL}: {figure!r}: unknown text {name!r}; the known ones are {[*TEXTS, *LISTS]}")
            elif not _isText(value):
                raise ValueError(f"{CONTROL}: {figure!r}: {name} must be a text with at most {LONGEST} letters; got {str(value)[:200]!r}")
    return content


def addLabelsTab(widgetList, style_tab, controls):
    """The controls with the tab "Labels" after the tab "Style"."""
    tab = LabelsTab(style_tab=style_tab, texts=TEXTS, lists=LISTS, sizing_mode="stretch_width", name="ri_labels")
    widgetList = controlTabs(widgetList)
    widgetList.renderers = list(widgetList.renderers) + [[]]
    widgetList.tabs = list(widgetList.tabs) + [TabPanel(title=TAB_TITLE, child=Column(tab, sizing_mode="stretch_width"))]
    controls.append({"name": CONTROL, "kind": "labels", "widgets": [tab], "popup": None, "toggle": None, "filter": None, "limits": None,
                     "integer": False, "start": {"value": "{}"}, "table": None, "column": None, "parameter": False})
    return widgetList
