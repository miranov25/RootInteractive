from bokeh.models.mappers import LinearColorMapper


class RowsColorMapper(LinearColorMapper):
    """Bokeh's linear colour scale, also for a figure whose table has no row left after a cut (an error in Bokeh 3.3)."""

    __implementation__ = "RowsColorMapper.ts"
