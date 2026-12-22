"""PHASE_5_4 stage 2: the rows a list control, a bit-mask control or the text query keeps in each state, computed with
numpy from the ORIGINAL values of the column (proposal v0.4, 7.1 - 7.3; Claude10.RI, 2026-12-17).

In plain words: a list control (`select`, `multiSelect`) shows the distinct values of a column; the user selects some.
Each state of its popup keeps:

    off    every row
    +∅     the selected values, and the rows with a missing value          (the default)
    −∅     the selected values only
    ¬+∅    every value that is not selected, and the rows with a missing value
    ¬−∅    every value that is not selected, without the missing ones
    ∅      only the rows with a missing value
    on, ¬  the same as +∅ and ¬+∅ on a column that has no missing value (three-item popup)

"Missing" is decided on the original value, never on the list the page shows:
- a number is missing when it is not finite: NaN, +inf and -inf;
- a text is missing when pandas says so (None, NaN); the literal texts "nan", "None", "inf" and "" are ordinary values.

With an author's list of choices (params[1:]), a value not in the list is "off-list": it is not missing and cannot be
selected, so +∅ and −∅ drop it, ¬ keeps it, ∅ does not count it.

A bit-mask control (`multiSelectBitmask`) works on raw integers, every one of them valid (0 and -1 too): its states are
off, on (its mode's rule) and ¬ (the opposite). The text query keeps the rows where the query is true (on) or false (¬,
which includes rows a missing value makes false).

This oracle never looks at the page's derived code columns: the page may encode the column as it likes.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

SIX = ["off", "+∅", "−∅", "¬+∅", "¬−∅", "∅"]
THREE = ["off", "on", "¬"]
# the popup texts of proposal 7.1
LIST_TEXTS = {"off": "off: all rows", "+∅": "the selected values, keep missing values",
              "−∅": "the selected values, remove missing values",
              "¬+∅": "all except the selected values, keep missing values",
              "¬−∅": "all except the selected values, remove missing values",
              "∅": "only the rows with missing values"}
QUERY_TEXTS = {"off": "off: all rows", "on": "the rows where the query is true",
               "¬": "the rows where the query is false (this includes rows where a missing value makes the query false)"}
# the filter's properties in each state (as for the range controls): (active, missing, outside); None: not checked
PROPERTIES = {"off": (False, None, None), "+∅": (True, "include", False), "−∅": (True, "reject", False),
              "¬+∅": (True, "include", True), "¬−∅": (True, "reject", True), "∅": (True, "only", None),
              "on": (True, None, False), "¬": (True, None, True)}


def missing(values) -> np.ndarray:
    """True where a value is missing: a number that is not finite; a text pandas calls missing."""
    a = np.asarray(values)
    if a.dtype.kind == "f":
        return ~np.isfinite(a)
    if a.dtype.kind in "iub":
        return np.zeros(len(a), dtype=bool)
    return np.asarray(pd.isna(pd.Series(a, dtype=object)), dtype=bool)


def label(v) -> str:
    """The text a list shows for a value: str of the value as numpy holds it (as the page builder shows it today)."""
    return str(v)


def labels(values) -> list:
    a = np.asarray(values)
    return [label(x) for x in (a.tolist() if a.dtype.kind == "O" else a)]


def entries(values, author_list=None) -> list:
    """The entries a list control should show: the labels of the distinct non-missing values (with an author's list:
    those values that are in it), without any synthetic entry for missing values."""
    a = np.asarray(values)
    keep = ~missing(a)
    if author_list is not None:
        keep &= in_list(a, author_list)
    return sorted(set(lab for lab, k in zip(labels(a), keep) if k))


def in_list(values, author_list) -> np.ndarray:
    a = np.asarray(values)
    allowed = list(author_list)
    out = np.zeros(len(a), dtype=bool)
    for i, x in enumerate(a.tolist()):
        out[i] = x is not None and x == x and x in allowed      # x == x: a NaN is in no list
    return out


def rows(values, state: str, selected_labels, author_list=None) -> list:
    """The rows a list control keeps in `state`, with the entries `selected_labels` selected."""
    a = np.asarray(values)
    miss = missing(a)
    lab = np.asarray(labels(a), dtype=object)
    ok = ~miss if author_list is None else ~miss & in_list(a, author_list)
    sel = ok & np.isin(lab, list(selected_labels))
    if state == "off":
        keep = np.ones(len(a), dtype=bool)
    elif state in ("+∅", "on"):
        keep = sel | miss
    elif state == "−∅":
        keep = sel
    elif state in ("¬+∅", "¬"):
        keep = (~sel & ~miss) | miss
    elif state == "¬−∅":
        keep = ~sel & ~miss
    elif state == "∅":
        keep = miss
    else:
        raise ValueError(f"unknown state {state!r}")
    return np.flatnonzero(keep).tolist()


def bitmask_rows(values, how: str, mapping: dict, selected, state: str, mask: int = -1) -> list:
    """The rows a bit-mask control keeps: its mode's rule on the raw integers (as MultiSelectFilter computes it, on
    32-bit integers), the opposite for ¬, every row for off."""
    x = np.asarray(values, dtype=np.int64).astype(np.int32)
    codes = [int(mapping[s]) for s in selected]
    m = np.int32(0)
    for c in codes:
        m |= np.int32(c)
    m &= np.int32(mask)
    if how == "whitelist":
        rule = np.isin(x, np.asarray(codes, dtype=np.int32))
    elif how == "any":
        rule = (x & m) != 0
    elif how == "all":
        rule = (x & m) == m
    elif how == "neither":
        rule = (x & m) == 0
    elif how == "eq":
        rule = x == m
    else:
        raise ValueError(f"unknown mode {how!r}")
    keep = {"off": np.ones(len(x), dtype=bool), "on": rule, "¬": ~rule}[state]
    return np.flatnonzero(keep).tolist()


def query_rows(truth, state: str) -> list:
    """The rows the text query keeps, given the query's value on each row (True/False)."""
    t = np.asarray(truth, dtype=bool)
    keep = {"off": np.ones(len(t), dtype=bool), "on": t, "¬": ~t}[state]
    return np.flatnonzero(keep).tolist()
