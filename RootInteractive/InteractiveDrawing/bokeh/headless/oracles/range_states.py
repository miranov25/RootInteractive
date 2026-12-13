"""Oracle for PHASE_5_4 stage 1: the rows a range control keeps in each state (proposal v0.4, section 6.1).

Written from the words of the table in 6.1, not from the filter's code. A value is "missing" when it is not a finite
number: NaN, +inf or -inf. "Inside" is the inclusive range low <= value <= high; it is asked only of finite values.

    state   label   rows the control keeps
    -----   -----   -----------------------------------------------------------
    "+0"    +∅      finite values inside the range, and missing values
    "-0"    −∅      finite values inside the range
    "~+0"   ¬+∅     finite values outside the range, and missing values
    "~-0"   ¬−∅     finite values outside the range
    "0"     ∅       missing values only
    "off"   off     all rows

Equal ends (low = high) make "inside" an equality cut. Crossed ends (low > high) make "inside" empty, so "outside" is
every finite value (proposal 6.5, decision P-D1 a).
"""
from __future__ import annotations

import numpy as np

STATES = ("+0", "-0", "~+0", "~-0", "0")             # the five states that are "on"; "off" is all rows
WORDS = {"+0": "inside, keep missing", "-0": "inside, remove missing", "~+0": "outside, keep missing",
         "~-0": "outside, remove missing", "0": "only missing", "off": "off"}
PROPERTIES = {"+0": ("include", False), "-0": ("reject", False), "~+0": ("include", True), "~-0": ("reject", True),
              "0": ("only", False)}                 # the filter's (missing, outside) for each state (proposal 6.4)


def missing(values) -> np.ndarray:
    return ~np.isfinite(np.asarray(values, dtype=np.float64))


def kept(values, low: float, high: float, state: str) -> np.ndarray:
    """The rows (True/False per row) that a range control keeps in `state`."""
    v = np.asarray(values, dtype=np.float64)
    m = missing(v)
    finite = ~m
    with np.errstate(invalid="ignore"):
        inside = finite & (v >= low) & (v <= high)
    outside = finite & ~inside
    if state == "off":
        return np.ones(len(v), dtype=bool)
    return {"+0": inside | m, "-0": inside, "~+0": outside | m, "~-0": outside, "0": m}[state]


def rows(values, low: float, high: float, state: str) -> list:
    return np.flatnonzero(kept(values, low, high, state)).tolist()
