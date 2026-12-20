"""PHASE_5_4 iteration 2a: the strict comparisons of the invariance tests (Claude10.RI, 2026-12-18).

In plain words: every comparison here first checks that both sides are what they claim to be (an array of the right
length, a histogram with the right bins and edges, a set of row ids without repeats or unknown ids), and only then
compares the values. Nothing is reshaped, broadcast or turned into True/False before that check, so a short array, an
extra bin, an absent histogram or an array of the wrong table cannot pass by accident (approval of the combined
proposal, section 3.1; review findings of GPT43.RI, GPT44.RI and GPT48.RI on the earlier helpers).

Every check has one of four results:
- PASS: checked, and right;
- FAIL: checked, and wrong (or a required input was absent);
- NOT_APPLICABLE: the rule does not apply here (for example monotonicity with signed weights), with the reason;
- TRIVIAL: the check ran, but a part it needs is empty on purpose (declared), so it proves nothing.
A `Ledger` lists the checks a test requires; a required check that did not run, or that is TRIVIAL or NOT_APPLICABLE
without being declared as allowed, makes the test fail (iteration 2c, review item 2C-07: NOT_APPLICABLE needed no
permission before).

Row ids: every table of the invariance pages has an integer column `rid`, a unique id per row. Rows are compared as
sets of ids, never by position and never through a 0/1 mask comparison.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence

import numpy as np

PASS, FAIL, NOT_APPLICABLE, TRIVIAL = "pass", "fail", "not applicable", "trivial"
KINDS = (PASS, FAIL, NOT_APPLICABLE, TRIVIAL)


class ComparisonError(AssertionError):
    """A comparison that found a wrong or malformed input; the message says what and where."""


@dataclass
class Result:
    name: str
    kind: str
    detail: str = ""

    def __post_init__(self):
        if self.kind not in KINDS:
            raise ValueError(f"unknown result kind {self.kind!r}")


@dataclass
class Ledger:
    """The checks a test requires, and what each one gave."""
    required: Sequence[str] = ()
    trivial_allowed: Sequence[str] = ()
    results: List[Result] = field(default_factory=list)
    not_applicable_allowed: Sequence[str] = ()

    def add(self, name: str, kind: str, detail: str = "") -> Result:
        r = Result(name, kind, detail)
        self.results.append(r)
        return r

    def run(self, name: str, fn, *args, **kwargs) -> Result:
        """Run one comparison: PASS when it returns, FAIL with its message when it raises ComparisonError."""
        try:
            fn(*args, **kwargs)
        except ComparisonError as exc:
            return self.add(name, FAIL, str(exc))
        return self.add(name, PASS)

    def problems(self) -> List[str]:
        out = [f"{r.name}: {r.detail}" for r in self.results if r.kind == FAIL]
        seen = {r.name for r in self.results}
        out += [f"{n}: required, but not run" for n in self.required if n not in seen]
        allowed = set(self.trivial_allowed)
        out += [f"{r.name}: trivial (an empty part) but not declared as allowed: {r.detail}"
                for r in self.results if r.kind == TRIVIAL and r.name not in allowed]
        na = set(self.not_applicable_allowed)
        out += [f"{r.name}: not applicable, but not declared as allowed: {r.detail}"
                for r in self.results if r.kind == NOT_APPLICABLE and r.name not in na]
        return out

    def counts(self) -> Dict[str, int]:
        return {k: sum(r.kind == k for r in self.results) for k in KINDS}

    def check(self, where: str) -> None:
        bad = self.problems()
        if bad:
            raise ComparisonError(f"{where}: {len(bad)} problems: " + "; ".join(bad[:8]))


# ------------------------------------------------------------------ arrays
def as_array(x, where: str, dtype=np.float64) -> np.ndarray:
    """An array that is really there: None, a scalar, or a 2-D array is refused."""
    if x is None:
        raise ComparisonError(f"{where}: absent (no array)")
    a = np.asarray(x)
    if a.ndim != 1:
        raise ComparisonError(f"{where}: {a.ndim}-dimensional, one-dimensional expected")
    return a.astype(dtype, copy=False)


def same_length(page, expected, where: str) -> None:
    if len(page) != len(expected):
        raise ComparisonError(f"{where}: {len(page)} values on the page, {len(expected)} expected")


def exact_values(page, expected, where: str) -> None:
    """Element by element, bit for bit (NaN equals NaN, 0.0 equals -0.0); the lengths first."""
    p, e = as_array(page, where + " (page)"), as_array(expected, where + " (expected)")
    same_length(p, e, where)
    both_nan = np.isnan(p) & np.isnan(e)
    bad = np.flatnonzero(~both_nan & (p != e))
    if bad.size:
        raise ComparisonError(f"{where}: {bad.size} of {p.size} values differ; the first (index, page, expected): "
                              + str([(int(i), float(p[i]), float(e[i])) for i in bad[:6]]))


def close_values(page, expected, where: str, rel: float) -> None:
    """|page - expected| <= rel * max(1, |expected|), the tolerance declared before the comparison; lengths first."""
    p, e = as_array(page, where + " (page)"), as_array(expected, where + " (expected)")
    same_length(p, e, where)
    tol = rel * np.maximum(1.0, np.abs(np.nan_to_num(e)))
    both_nan = np.isnan(p) & np.isnan(e)
    bad = np.flatnonzero(~both_nan & ~(np.abs(p - e) <= tol))
    if bad.size:
        raise ComparisonError(f"{where}: {bad.size} of {p.size} values differ by more than {rel:g} (relative); the "
                              f"first: {[(int(i), float(p[i]), float(e[i])) for i in bad[:6]]}")


# ------------------------------------------------------------------ rows as sets of ids
def id_set(ids, where: str, universe: Optional[np.ndarray] = None) -> np.ndarray:
    """A sorted array of unique integer row ids; repeated ids, non-integers and ids outside `universe` are refused."""
    a = np.asarray(ids)
    if a.ndim != 1:
        raise ComparisonError(f"{where}: the row ids are {a.ndim}-dimensional")
    if a.size and a.dtype.kind == "f":
        if not np.all(np.isfinite(a)) or not np.all(a == np.round(a)):
            raise ComparisonError(f"{where}: row ids that are not integers")
    if a.size and a.dtype.kind not in "iuf":
        raise ComparisonError(f"{where}: row ids of type {a.dtype}, integers expected")
    a = a.astype(np.int64)
    u, c = np.unique(a, return_counts=True)
    if (c > 1).any():
        raise ComparisonError(f"{where}: {int((c > 1).sum())} row ids repeated, the first: {u[c > 1][:6].tolist()}")
    if universe is not None:
        unknown = np.setdiff1d(u, universe, assume_unique=False)
        if unknown.size:
            raise ComparisonError(f"{where}: {unknown.size} row ids not in the table, the first: {unknown[:6].tolist()}")
    return u


def same_rows(page_ids, expected_ids, where: str, universe: Optional[np.ndarray] = None) -> None:
    """The same set of row ids: the rows the page selects but should not, and those it misses, are named."""
    p = id_set(page_ids, where + " (page)", universe)
    e = id_set(expected_ids, where + " (expected)", universe)
    extra, lost = np.setdiff1d(p, e), np.setdiff1d(e, p)
    if extra.size or lost.size:
        raise ComparisonError(f"{where}: the page selects {p.size} rows, the reference {e.size}; {extra.size} too many "
                              f"(first ids {extra[:6].tolist()}), {lost.size} missing (first ids {lost[:6].tolist()})")


def selected_ids(mask, rid, where: str, padding_selected: int = 0) -> np.ndarray:
    """The ids of the rows a page mask selects. The mask must have exactly one value per row, each exactly 0 or 1
    (booleans, or numbers equal to 0 or 1: iteration 2c, review item 2C-03 - before, 0.5 became 0 by the integer
    conversion, and texts were converted too), no row past the end of the table may be selected (the padding of the
    last 32-row word), and the row ids must be whole numbers (iteration 3) that do not repeat."""
    m = np.asarray(mask)
    r = np.asarray(rid)
    if m.ndim != 1 or r.ndim != 1:
        raise ComparisonError(f"{where}: the mask or the row ids are not one-dimensional")
    if m.size != r.size:
        raise ComparisonError(f"{where}: the mask has {m.size} values for {r.size} rows")
    if m.dtype.kind not in "biuf":
        raise ComparisonError(f"{where}: the mask is of type {m.dtype}, not booleans or numbers 0 and 1")
    if m.size and m.dtype.kind != "b" and not np.all((m == 0) | (m == 1)):
        bad = np.flatnonzero(~((m == 0) | (m == 1)))
        raise ComparisonError(f"{where}: the mask holds values other than 0 and 1, the first (row, value): "
                              f"{[(int(i), m[i].item()) for i in bad[:4]]}")
    if padding_selected:
        raise ComparisonError(f"{where}: {padding_selected} rows past the end of the table are selected")
    # iteration 3 (2C-03): row ids are whole numbers (10.5 is no row)
    if r.dtype.kind not in "iu" and not (r.dtype.kind == "f" and np.all(np.isfinite(r)) and np.all(r == np.round(r))):
        raise ComparisonError(f"{where}: the row ids are not whole numbers (type {r.dtype})")
    if r.size and np.unique(r).size != r.size:
        raise ComparisonError(f"{where}: the row ids repeat ({r.size - np.unique(r).size} repeated)")
    return r[m.astype(bool)]


@dataclass
class Part:
    """One part of a partition: its name, its row ids, and whether it may be empty on purpose."""
    name: str
    ids: np.ndarray
    may_be_empty: bool = False


def partition(parts: Sequence[Part], whole, where: str, universe: Optional[np.ndarray] = None) -> str:
    """The parts do not overlap and together are exactly `whole`, as sets of row ids. Returns TRIVIAL when an allowed
    part is empty, PASS otherwise; raises ComparisonError when a part that must hold rows is empty, when two parts
    overlap, or when their union is not the whole."""
    w = id_set(whole, where + " (whole)", universe)
    sets = [(p, id_set(p.ids, f"{where} (part {p.name})", universe)) for p in parts]
    for p, s in sets:
        if s.size == 0 and not p.may_be_empty:
            raise ComparisonError(f"{where}: the part {p.name} is empty, but it must hold witness rows")
    for i in range(len(sets)):
        for j in range(i + 1, len(sets)):
            both = np.intersect1d(sets[i][1], sets[j][1])
            if both.size:
                raise ComparisonError(f"{where}: the parts {sets[i][0].name} and {sets[j][0].name} share {both.size} "
                                      f"rows, the first ids {both[:6].tolist()}")
    union = np.concatenate([s for _p, s in sets]) if sets else np.zeros(0, np.int64)
    extra, lost = np.setdiff1d(union, w), np.setdiff1d(w, union)
    if extra.size or lost.size:
        raise ComparisonError(f"{where}: the parts hold {union.size} rows, the whole {w.size}; {extra.size} not in the "
                              f"whole (first {extra[:6].tolist()}), {lost.size} of the whole in no part "
                              f"(first {lost[:6].tolist()})")
    return TRIVIAL if any(s.size == 0 for _p, s in sets) else PASS


# ------------------------------------------------------------------ histograms
def geometry(h: Optional[dict], where: str) -> tuple:
    """(nbins, edges) of a histogram read from the page, checked: one edge array of nbins + 1 values per axis, strictly
    increasing, and a count array of prod(nbins) values. Iteration 2c (review item 2C-05): every number of bins must be
    a whole positive number (2.9 was taken as 2), and when the page's full edge fields are given ("bottoms" and "tops":
    per axis one lower and one upper edge per cell, first axis fastest), every cell's edges must be the edges of its bin
    on each axis - so an interior upper edge that does not meet the next lower edge, or a repeated cell of an
    N-dimensional histogram with another edge, is refused (before, the edges were rebuilt from the lower edges of the
    first cells and the last upper edge only)."""
    if h is None:
        raise ComparisonError(f"{where}: absent (no histogram)")
    for key in ("nbins", "edges", "count"):
        if key not in h or h[key] is None:
            raise ComparisonError(f"{where}: no {key}")
    for a, n in enumerate(h["nbins"]):
        if isinstance(n, (bool, np.bool_)) or not isinstance(n, (int, np.integer, float, np.floating)) \
                or float(n) != np.floor(float(n)) or float(n) < 1:
            raise ComparisonError(f"{where}: axis {a} has {n!r} bins, not a whole positive number")
    nbins = [int(n) for n in h["nbins"]]
    if len(h["edges"]) != len(nbins):
        raise ComparisonError(f"{where}: {len(h['edges'])} edge arrays for {len(nbins)} axes")
    for a, (n, e) in enumerate(zip(nbins, h["edges"])):
        e = as_array(e, f"{where}, edges of axis {a}")
        if n < 1 or e.size != n + 1:
            raise ComparisonError(f"{where}: axis {a} has {e.size} edges for {n} bins")
        if not np.all(np.diff(e) > 0):
            raise ComparisonError(f"{where}: the edges of axis {a} are not strictly increasing")
    c = as_array(h["count"], f"{where}, counts")
    if c.size != int(np.prod(nbins)):
        raise ComparisonError(f"{where}: {c.size} counts for {nbins} bins")
    edges = [np.asarray(e, np.float64) for e in h["edges"]]
    if h.get("bottoms") is not None or h.get("tops") is not None:
        cells = int(np.prod(nbins))
        for key in ("bottoms", "tops"):
            if h.get(key) is None or len(h[key]) != len(nbins):
                raise ComparisonError(f"{where}: the edge fields {key} are absent or not one per axis")
        stride = 1
        for a, n in enumerate(nbins):
            k = (np.arange(cells) // stride) % n                    # each cell's bin on axis a
            for key, want, what in (("bottoms", edges[a][k], "lower"), ("tops", edges[a][k + 1], "upper")):
                got = as_array(h[key][a], f"{where}, {what} edges of axis {a}")
                if got.size != cells:
                    raise ComparisonError(f"{where}: {got.size} {what} edges on axis {a} for {cells} cells")
                bad = np.flatnonzero(got != want)
                if bad.size:
                    i = int(bad[0])
                    raise ComparisonError(f"{where}: axis {a}, cell {i}: {what} edge {got[i]!r}, the edge of its bin "
                                          f"{want[i]!r} ({bad.size} cells differ)")
            stride *= n
    return tuple(nbins), edges


def same_geometry(a: dict, b: dict, where: str) -> None:
    na, ea = geometry(a, where + " (first)")
    nb, eb = geometry(b, where + " (second)")
    if na != nb:
        raise ComparisonError(f"{where}: {list(na)} bins against {list(nb)}")
    for k, (x, y) in enumerate(zip(ea, eb)):
        exact_values(x, y, f"{where}, the edges of axis {k}")


def same_histogram(page: dict, expected: dict, where: str, column: str = "count") -> None:
    """The same bins and edges bit for bit, then the same content of `column` in every bin."""
    same_geometry(page, expected, where)
    exact_values(page.get(column), expected.get(column), f"{where}, {column}")


def additive(parts: Sequence[dict], whole: dict, where: str, columns: Iterable[str] = ("count",)) -> None:
    """Histograms of the parts of a partition add up to the histogram of the whole, bin by bin and exactly, for each
    additive column (counts, weighted sums, a profile's entries and sums; never means, widths or quantiles). All of
    them must have the same geometry first."""
    if not parts:
        raise ComparisonError(f"{where}: no parts")
    for k, p in enumerate(parts):
        same_geometry(p, whole, f"{where}, part {k}")
    for c in columns:
        total = None
        for k, p in enumerate(parts):
            v = as_array(p.get(c), f"{where}, part {k}, {c}")
            same_length(v, as_array(whole.get(c), f"{where}, whole, {c}"), f"{where}, part {k}, {c}")
            total = v.copy() if total is None else total + v
        exact_values(total, whole.get(c), f"{where}, the sum of the parts' {c}")


def no_bin_grows(narrow: dict, wide: dict, where: str, column: str = "count") -> None:
    """A narrower cut (a true subset of rows) with nonnegative contributions never raises a bin."""
    same_geometry(narrow, wide, where)
    n, w = as_array(narrow.get(column), where), as_array(wide.get(column), where)
    bad = np.flatnonzero(n > w)
    if bad.size:
        raise ComparisonError(f"{where}: {bad.size} bins grow, the first (bin, narrow, wide): "
                              f"{[(int(i), float(n[i]), float(w[i])) for i in bad[:6]]}")


def changed(before, after, where: str) -> None:
    """An action that was asked to change something did change it."""
    if before == after:
        raise ComparisonError(f"{where}: the action changed nothing (still {str(after)[:80]})")


def exact_sum_bound(contributions, where: str, scale: int = 8) -> None:
    """Approval 3.4: an exact float64 sum needs a bound on the accumulated magnitude, not only on each value. With
    values that are integer multiples of 1/scale, the sum of |value * scale| must stay below 2**53."""
    v = np.asarray(contributions, np.float64)
    v = v[np.isfinite(v)]
    s = np.abs(v * scale)
    if not np.all(s == np.round(s)):
        raise ComparisonError(f"{where}: a value is not a multiple of 1/{scale}")
    total = int(np.sum(s.astype(np.int64))) if s.size else 0
    if total >= 2 ** 53:
        raise ComparisonError(f"{where}: the scaled sum {total} is not below 2**53; float64 sums may round")
