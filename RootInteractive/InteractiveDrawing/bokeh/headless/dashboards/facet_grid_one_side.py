"""PHASE_5_6 group C: the native grid's page and oracle for a grid with only facets, or only groups.

dashboards/facet_grid_native.py builds pages with both; it is one of the frozen files of the PHASE_5_4 speed
measurement (test_headless_phase5_4_speed_gate.py), so it stays unchanged. The missing side is given to it as one
variable with one bin, which is taken out again. With both sides given the functions are the ones of that file.
Author: Claude10.RI, 2026-12-24.
"""
from __future__ import annotations

from . import facet_grid_native as F

GRIDS = {
    "4 facets only": {"facets": [("fHadronicRate", 4, [0, 50])], "groups": []},
    "4x3 facets only": {"facets": [("fHadronicRate", 4, [0, 50]), ("aTgl", 3, [0, 1])], "groups": []},
    "5 groups only": {"facets": [], "groups": [("mdEdxExp", 5, [40, 100])]},
}
_MISSING = ("missing side", 1, [0, 1])


def _both(grid: dict) -> dict:
    return {side: grid[side] or [_MISSING] for side in ("facets", "groups")}


def native_arrays(grid: dict, *, extra=None, hist_extra=None, **kw) -> dict:
    """facet_grid_native.native_arrays, also for a grid with one side."""
    out = F.native_arrays(_both(grid), hist_extra=hist_extra, **kw)
    h, options = out["histograms"][0], out["figures"][0][2]
    keep = [i for i, v in enumerate(h["variables"]) if v != _MISSING[0]]
    for key in ("variables", "nbins", "range"):
        h[key] = [h[key][i] for i in keep]
    for key, side in (("facet_by", "facets"), ("group_by", "groups")):
        if not grid[side]:
            del options[key]
    options.update(extra or {})
    return out


def oracle_lines(ref: dict, grid: dict, **kw) -> dict:
    """facet_grid_native.oracle_lines, also for a grid with one side: one cell (0, 0), or one group 0."""
    return F.oracle_lines(ref, _both(grid), **kw)
