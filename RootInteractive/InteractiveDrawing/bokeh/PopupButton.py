from bokeh.models.widgets import Dropdown


class PopupButton(Dropdown):
    """PHASE_5_4 stage 1: the popup button of a range control - a Bokeh Dropdown usable by keyboard (ArrowDown opens
    and moves, ArrowUp moves, Enter chooses, Escape closes)."""
    __implementation__ = "PopupButton.ts"
