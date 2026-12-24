from bokeh.core.properties import Any, List
from bokeh.models import Column


class PageFit(Column):
    """PHASE_5_6 group C, the page layout: the figures (first child) above the controls (second child) on one screen. The
    figures get the height that the window leaves above the controls; a tab of figures scrolls only as a last resort,
    each tab for itself; the controls never scroll (the Architect, 2026-12-24)."""
    __implementation__ = "PageFit.ts"

    tabs = List(Any, help="for each tab of figures: scroll ('auto' or 'never'), min_plot_height, max_plot_height (px)")
