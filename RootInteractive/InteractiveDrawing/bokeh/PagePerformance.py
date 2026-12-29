"""PHASE_5_6_1, part 2 (proposal v0.4 of Claude3.RI, chapter 6; the Architect, 2026-12-29: "we should show them to the user in some
standard place"): the time and the memory of a page, shown to the user and used by the monitor.

In plain words.
- PagePerformance measures: how long the calculation after a change takes, when the result is on the screen, and how much
  memory the data of the page take. It is on every page, as PageStates is; the program page_monitor.py uses the same functions.
- The bar with the tabs of the controls shows it at its right end (LazyTabs.ts), in the same place whatever tab is open:
  "calculated 60 ms · shown 95 ms · data 34 MB". Pages with the option `snapshots` have it; the page option
  show_performance=True or False decides otherwise.
- The log (PageLog.ts): every page writes down what the user does - controls, tabs, saved states, zoom, legend, points, errors - with the
  time, the memory, the selected rows and a check number of all drawn values; the last 1000 steps, nothing is sent anywhere. The tab
  "Snapshots" saves it as a file, loads one and replays it; "page_monitor.py replay" does the same without a user. Points selected
  with the mouse are written down, not replayed. A program text in a log from a file runs only after a click on "Use text".
"""
from bokeh.core.properties import Instance
from bokeh.model import Model

from RootInteractive.InteractiveDrawing.bokeh.PageStates import PageStates


class PagePerformance(Model):
    __implementation__ = "PagePerformance.ts"

    page_states = Instance(PageStates)


def showPerformance(option, snapshots):
    """The page option show_performance; not given: as the option snapshots."""
    if option is None:
        return snapshots is not None
    if not isinstance(option, bool):
        raise ValueError(f"show_performance must be True or False; got {option!r}")
    return option
