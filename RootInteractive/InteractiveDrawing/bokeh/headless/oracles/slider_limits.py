"""The limits a control on a column must get (PHASE_5_4 proposal v0.4, section 6.7), computed independently with
NumPy and SciPy (Claude10.RI, 2026-12-13).

In plain words: a slider, range slider or spinner pair on a column gets a start, an end and a step from the column's
values. The proposal's rule: they come from the finite values only (NaN, +inf and -inf are left out), in float64; the
`sigmaTM` type uses SciPy's trimmed mean and trimmed standard deviation. This module computes the expected numbers
from the values with NumPy and SciPy directly. It is not a copy of RootInteractive's code: it does not call
`makeSliderParameters` or anything of RootInteractive.

    expected(values, kind, bins, sigma, limits)   -> (start, end, step) for one automatic type on ordinary data
    valid(start, end, step)                       -> the list of what is wrong with a set of limits (empty: valid)
    padding_problems(v, start, end)               -> what is wrong with the limits of a constant column of value v
    span_problems(fmin, fmax, start, end)         -> what is wrong with the display of a span [fmin, fmax]
"""
from __future__ import annotations

import math

import numpy as np

AUTOMATIC = ("auto", "minmax", "unique", "sigma", "sigmaMed", "sigmaTM")
BINS = 30
SIGMA = 4.0
LIMITS = (0.05, 0.05)
# a padding of "a few float spacings" (proposal 6.7, degenerate cases): at most this many on each side
PADDING_SPACINGS = 16


def finite(values) -> np.ndarray:
    """The finite values of a column, as float64."""
    v = np.asarray(values, dtype=np.float64)
    return v[np.isfinite(v)]


def expected(values, kind: str, bins: int = BINS, sigma: float = SIGMA, limits=LIMITS):
    """start, end, step of the automatic type `kind` on a column with at least two distinct finite values."""
    v = finite(values)
    if kind in ("auto", "minmax"):
        start, end = float(v.min()), float(v.max())
        return start, end, (end - start) / bins
    if kind == "unique":
        start, end = float(v.min()), float(v.max())
        return start, end, (end - start) / (np.unique(v).size - 1)
    if kind == "sigma":
        centre, spread = float(v.mean()), float(v.std(ddof=1))        # pandas' Series.std: ddof = 1
    elif kind == "sigmaMed":
        centre, spread = float(np.median(v)), float(v.std(ddof=1))
    elif kind == "sigmaTM":
        centre, spread = trimmed(v, limits)
    else:
        raise ValueError(f"unknown automatic type {kind!r}")
    start, end = centre - sigma * spread, centre + sigma * spread
    return start, end, (end - start) / bins


def trimmed(values, limits=LIMITS):
    """SciPy's trimmed mean and trimmed standard deviation of the finite values, with SciPy's other defaults.
    Returns (nan, nan) when the trimmed sample is empty (SciPy returns a masked value)."""
    from scipy.stats import mstats
    v = finite(values)
    m = mstats.trimmed_mean(v, limits=limits)
    s = mstats.trimmed_std(v, limits=limits)
    if np.ma.is_masked(m) or np.ma.is_masked(s):
        return float("nan"), float("nan")
    return float(m), float(s)


def scipy_refuses(limits) -> bool:
    """True when SciPy itself refuses these trim limits on an ordinary sample (an exception, not a masked result)."""
    from scipy.stats import mstats
    try:
        mstats.trimmed_mean(np.arange(100.0), limits=limits)
        mstats.trimmed_std(np.arange(100.0), limits=limits)
    except Exception:
        return True
    return False


def _is_number(x) -> bool:
    return isinstance(x, (int, float, np.integer, np.floating)) and not isinstance(x, bool)


# Bokeh 3.3: Spinner.step is a Float in [1e-16, inf]; a spinner on a span narrower than that has this step
SPINNER_MIN_STEP = 1e-16


def valid(start, end, step, spinner: bool = False) -> list:
    """What is wrong with these limits (proposal 6.7: finite, distinct start and end, a finite span, a positive step
    not wider than the span; a spinner's step may be Bokeh's smallest spinner step on a narrower span). An empty list
    means valid."""
    bad = []
    for name, x in (("start", start), ("end", end), ("step", step)):
        if not _is_number(x) or not math.isfinite(float(x)):
            bad.append(f"{name} {x!r} is not a finite number")
    if bad:
        return bad
    start, end, step = float(start), float(end), float(step)
    if not start < end:
        bad.append(f"start {start!r} is not below end {end!r}")
    elif not math.isfinite(end - start):
        bad.append(f"the span {end!r} - {start!r} is not finite")
    if not step > 0:
        bad.append(f"step {step!r} is not positive")
    elif start < end and step > end - start and not (spinner and step == SPINNER_MIN_STEP):
        bad.append(f"step {step!r} is wider than the span {end - start!r}")
    return bad


def padding_problems(v: float, start: float, end: float) -> list:
    """What is wrong with the limits of a column whose finite values are all v (proposal 6.7, degenerate cases):
    [v - 0.5, v + 0.5] when those two numbers differ; otherwise at most PADDING_SPACINGS float spacings on each side of
    v, one-sided (downwards at the largest double, upwards at the most negative one)."""
    v = float(v)
    lo, hi = v - 0.5, v + 0.5
    if lo != hi and math.isfinite(lo) and math.isfinite(hi):
        return [] if (start, end) == (lo, hi) else [f"not [v - 0.5, v + 0.5] = [{lo!r}, {hi!r}]: [{start!r}, {end!r}]"]
    bad = []
    if not start <= v <= end:
        bad.append(f"v {v!r} is not inside [{start!r}, {end!r}]")
    spacing = float(np.spacing(abs(v)))
    if not math.isfinite(spacing):                     # at the largest double: the spacing below it
        spacing = float(abs(v) - np.nextafter(abs(v), 0.0))
    if v - start > PADDING_SPACINGS * spacing or end - v > PADDING_SPACINGS * spacing:
        bad.append(f"the padding around v {v!r} is more than {PADDING_SPACINGS} float spacings ({spacing!r}): "
                   f"[{start!r}, {end!r}]")
    if v == np.finfo(np.float64).max and end != v:
        bad.append(f"at the largest double the padding must be downwards only: end {end!r}")
    if v == -np.finfo(np.float64).max and start != v:
        bad.append(f"at the most negative double the padding must be upwards only: start {start!r}")
    return bad


def span_problems(fmin: float, fmax: float, start: float, end: float) -> list:
    """What is wrong with the display of a column whose finite values span [fmin, fmax], fmin < fmax (proposal 6.7):
    the true ends; or, where the span is too small to divide into bins (adjacent subnormal values), a padding of at most
    PADDING_SPACINGS float spacings on each side. Both are accepted (review C10): neither is refused for its form."""
    fmin, fmax, start, end = float(fmin), float(fmax), float(start), float(end)
    if (start, end) == (fmin, fmax):
        return []
    spacing_lo = float(np.spacing(abs(fmin))) or float(np.nextafter(0.0, 1.0))
    spacing_hi = float(np.spacing(abs(fmax))) or float(np.nextafter(0.0, 1.0))
    if start <= fmin and end >= fmax and fmin - start <= PADDING_SPACINGS * spacing_lo \
            and end - fmax <= PADDING_SPACINGS * spacing_hi:
        return []
    return [f"[{start!r}, {end!r}] is neither the true ends [{fmin!r}, {fmax!r}] nor a padding of at most "
            f"{PADDING_SPACINGS} float spacings around them"]


def midpoint(start: float, end: float) -> float:
    """The display midpoint of 6.7, start/2 + end/2, which cannot overflow (not the sample mean)."""
    return start / 2 + end / 2
