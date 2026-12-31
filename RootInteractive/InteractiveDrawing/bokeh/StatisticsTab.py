"""PHASE_5_7: the control tab "Statistics" (proposal v0.3 of Claude20.RI, chapter 4).

In plain words. The tab chooses which numbers the figures of the open tab show: the mean or the median, the kind of the error bars (error of
the mean, or spread), quantiles of any levels, the minimum of entries of a point, and the statistics box in the plots. The bins stay as they
are; no histogram is calculated again.
The settings belong to the figures as those of the tab "Style", and they are saved with them, in the control "styles". Two of them, error
bars and statistics box shown or hidden, are the same settings in both tabs, and so is the form of the quantiles. The numbers themselves are
not style: "Reset" and "Apply to all tabs" of the tab "Style" leave what begins with "statistics." as it is.
The same choices in Python: the Y column of the figure ("mean", or the quantile column of the level 0.5), its options error, quantiles,
quantile_mode and min_entries, the option quantile_algorithm of the histogram, and the style stats.show, stats.fields.
Exact or counted belongs to the profile: figures that read the same one change together."""
from bokeh.core.properties import Any
from bokeh.models import Column, Div, TabPanel

from RootInteractive.InteractiveDrawing.bokeh.GridQuantiles import MOST_LEVELS, checkLevels
from RootInteractive.InteractiveDrawing.bokeh.PageStates import controlTabs

TAB_TITLE = "Statistics"
# what is no style; the names begin with "statistics."
STATISTICS = {
    "statistics.central": {"kind": "menu", "text": "points at", "options": [["mean", "mean"], ["median", "median"]]},
    "statistics.error": {"kind": "menu", "text": "error bars show", "options": [["error of the mean", "sem"], ["spread", "std"]]},
    # numbers: a list typed as text, or one of the examples
    "statistics.quantiles": {"kind": "numbers", "text": "quantiles", "most": MOST_LEVELS, "examples": ["0.16, 0.84", "0.16, 0.5, 0.84", "0.025, 0.16, 0.84, 0.975",
                                                                                                      "0.1, 0.25, 0.75, 0.9"]},
    "statistics.min_entries": {"kind": "number", "text": "minimum of entries"},
    "statistics.algorithm": {"kind": "menu", "text": "calculated", "options": [["automatic", "automatic"], ["exact", "exact"], ["counted", "counted"]]},
}
SUBTABS = {
    "Main": ["statistics.central", "statistics.error", "profile.error_bars", "statistics.quantiles", "quantile.mode", "statistics.min_entries", "stats.show"],
    "Quantiles": ["statistics.quantiles", "quantile.mode", "statistics.algorithm"],
    "Statistics box": ["stats.show", "stats.fields"],
}


def checkStatistic(name, value, where):
    """A value of STATISTICS in Python; anything else is refused."""
    c = STATISTICS[name]
    if c["kind"] == "numbers":
        checkLevels(value)
    elif c["kind"] == "number":
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError(f"{where}: {name} must be a whole number >= 0, not {value!r}")
    elif value not in [v for _, v in c["options"]]:
        raise ValueError(f"{where}: {name} must be one of {[v for _, v in c['options']]}, not {value!r}")


class StatisticsTab(Div):
    """The content of the tab "Statistics"; the model StyleTab holds the settings and draws the figures."""
    __implementation__ = "StatisticsTab.ts"

    style_tab = Any(default=None, help="the StyleTab of the page")
    subtabs = Any(default={}, help="SUBTABS")


def addStatisticsTab(widgetList, style_tab):
    """The controls with the tab "Statistics" after the other tabs."""
    tab = StatisticsTab(style_tab=style_tab, subtabs=SUBTABS, sizing_mode="stretch_width", name="ri_statistics")
    widgetList = controlTabs(widgetList)
    widgetList.renderers = list(widgetList.renderers) + [[]]
    widgetList.tabs = list(widgetList.tabs) + [TabPanel(title=TAB_TITLE, child=Column(tab, sizing_mode="stretch_width"))]
    return widgetList
