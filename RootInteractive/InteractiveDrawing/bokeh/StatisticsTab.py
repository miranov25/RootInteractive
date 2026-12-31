"""PHASE_5_7: the control tab "Statistics" (proposal v0.3 of Claude20.RI, chapter 4), its first part.

In plain words. The tab chooses which numbers the figures of the open tab show: the mean or the median, the kind of the error bars (error of
the mean, or spread), and the statistics box in the plots. The bins stay as they are; no histogram is calculated again.
The settings belong to the figures as those of the tab "Style", and they are saved with them, in the control "styles". Two of them, error
bars and statistics box shown or hidden, are the same settings in both tabs. The numbers themselves are not style: "Reset" and "Apply to
all tabs" of the tab "Style" leave "statistics.central" and "statistics.error" as they are.
The same choices in Python: the Y column of the figure ("mean", or the quantile column of the level 0.5), its option error, and the style
stats.show, stats.fields.
A later step adds the levels of the quantiles, the minimum of entries, and exact or counted."""
from bokeh.core.properties import Any, List, String
from bokeh.models import Column, Div, TabPanel

from RootInteractive.InteractiveDrawing.bokeh.PageStates import controlTabs

TAB_TITLE = "Statistics"
# what is no style; the names begin with "statistics."
STATISTICS = {
    "statistics.central": {"kind": "menu", "text": "points at", "options": [["mean", "mean"], ["median", "median"]]},
    "statistics.error": {"kind": "menu", "text": "error bars show", "options": [["error of the mean", "sem"], ["spread", "std"]]},
}
SHOWN = ["statistics.central", "statistics.error", "profile.error_bars", "stats.show", "stats.fields"]


class StatisticsTab(Div):
    """The content of the tab "Statistics"; the model StyleTab holds the settings and draws the figures."""
    __implementation__ = "StatisticsTab.ts"

    style_tab = Any(default=None, help="the StyleTab of the page")
    names = List(String, help="the settings that it shows, SHOWN")


def addStatisticsTab(widgetList, style_tab):
    """The controls with the tab "Statistics" after the other tabs."""
    tab = StatisticsTab(style_tab=style_tab, names=SHOWN, sizing_mode="stretch_width", name="ri_statistics")
    widgetList = controlTabs(widgetList)
    widgetList.renderers = list(widgetList.renderers) + [[]]
    widgetList.tabs = list(widgetList.tabs) + [TabPanel(title=TAB_TITLE, child=Column(tab, sizing_mode="stretch_width"))]
    return widgetList
