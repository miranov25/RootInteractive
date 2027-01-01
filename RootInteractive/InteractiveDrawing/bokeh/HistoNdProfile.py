from bokeh.core.properties import Any, Instance, List, Float, Int, Bool, String, Either, Dict, Enum
from bokeh.models import ColumnarDataSource
from RootInteractive.InteractiveDrawing.bokeh.HistoNdCDS import HistoNdCDS

try:
    from bokeh.core.properties import Nullable
    nullable_available = True
except ImportError:
    nullable_available = False

class HistoNdProfile(ColumnarDataSource):

    __implementation__ = "HistoNdProfile.ts"

    # Below are all the "properties" for this model. Bokeh properties are
    # class attributes that define the fields (and their types) that can be
    # communicated automatically between Python and the browser. Properties
    # also support type validation. More information about properties in
    # can be found here:
    #
    #    https://docs.bokeh.org/en/latest/docs/reference/core/properties.html#bokeh-core-properties

    source = Instance(HistoNdCDS)
    axis_idx = Int(default=0)
    quantiles = List(Float)
    sum_range = List(List(Float))
    unbinned = Bool(default=False)
    if nullable_available:
        weights = Nullable(Either(List(Nullable(String())), String()), default=None)
        # the display text of a weight column, {column: text}; the legend shows it instead of the column's name
        weights_labels = Nullable(Dict(String, String), default=None)
    else:
        weights = Either(List(String), String(), default=None)
        weights_labels = Dict(String, String)
    # PHASE_5_2 stage 3: the quantile of a cell. "subbin" is RootInteractive's present method (DEC-10); "linear" and
    # "inverted_cdf" are dfdraw's estimators over all the cell's rows (unbinned projections only)
    # PHASE_5_3 stage 2: one method, or one per weight series {series: method} (the series "None" for no weight)
    quantile_method = Either(Enum("subbin", "linear", "inverted_cdf"),
                             Dict(String, Enum("subbin", "linear", "inverted_cdf")), default="subbin")
    # PHASE_5_3 stage 2 (proposal v0.9, section 3.3): "classic" keeps RootInteractive's numbers; "dfdraw" gives
    # dfdraw's statistics (std with n - 1, the weighted formulas, signed weights; unbinned projections only)
    statistics = Enum("classic", "dfdraw", default="classic")
    # the kind of each weight series, {series: "unweighted" | "weighted"}; a series not listed: "unweighted" without a
    # weight, "weighted" with one
    if nullable_available:
        series_kind = Nullable(Dict(String, Enum("unweighted", "weighted")), default=None)
    else:
        series_kind = Dict(String, Enum("unweighted", "weighted"))
    # PHASE_5_6 delivery 2 v0.2, the grid's selections and weights: see HistoNdProfile.ts
    conditions = List(Any, help="[series, column that must hold a condition, the selection's name, menu, entry of the menu]")
    unweighted_entries = List(Any, help="[series, menu of weights, [the entries that mean no weight]]")
    chosen = List(Any, help="[menu, its chosen entry]")
    # PHASE_5_6, the memory work: how the quantiles of dfdraw's statistics are found; see checkQuantileAlgorithm
    quantile_algorithm = Enum("automatic", "exact", "counted", default="automatic")
    quantile_steps = Int(default=1000, help="the number of steps of the range of Y for \"counted\"")
    # std and sem of a cell with one row in dfdraw's statistics: a missing value, as in dfdraw, or 0 (the Architect, 2027-01-01)
    one_row_std = Enum("missing", "zero", default="missing")
