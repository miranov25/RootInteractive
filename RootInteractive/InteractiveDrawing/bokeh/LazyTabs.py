from bokeh.models.layouts import Tabs
from bokeh.core.properties import List, Instance, Bool, Nullable
from bokeh.model import Model

class LazyTabs(Tabs):

    __implementation__ = "LazyTabs.ts"

    renderers = List(List(Instance(Model)))
    watched = Bool(default=True)
    performance = Nullable(Instance(Model), help="PHASE_5_6_1: a PagePerformance, whose time and memory are shown at the right end of the bar")

