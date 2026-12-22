"""PHASE_5_4 stage 3: the statistics of the controls and of each table, computed with numpy from the rows each control
keeps (proposal v0.4, section 8; Claude10.RI, 2026-12-18).

In plain words. For a table of N rows and its own controls j (range, list, bit-mask and text-query controls; a control
that is off keeps every row):
- p_j(i) is 1 when control j keeps row i by its whole rule, 0 when not;
- r(i) is the number of controls that reject row i;
- the table keeps the rows with r(i) = 0 ("selected (table)");
- control j: selected = sum of p_j, rejected = N - selected, missing = the rows whose value in its column is missing
  (independent of its state; "n/a" for the text query and raw bit masks), "only here" = the rows with r(i) = 1 that
  control j rejects: the rows that come back when control j alone is switched off.

How the numbers are written (8.3):
- the table line: "<table>: <selected> / <N> selected", exact; digits may be grouped by spaces;
- a control's title row: "sel <selected> ∅<missing>", rounded; "∅..." only when the missing count is not zero; when the
  control is off, "sel" is not written;
- rounding: below 1000 the exact number; from 1000, three significant digits, rounded half up on the integer, with k
  (thousand) or M (million), the unit chosen after rounding (999 500 -> 1M, not 1000k), trailing zeros dropped
  (812 400 -> 812k, 3 100 -> 3.1k, 1 234 -> 1.23k, 1 235 -> 1.24k, 1 000 000 -> 1M).
"""
from __future__ import annotations

import re

import numpy as np


def counts(passes, missing_counts) -> dict:
    """passes: one boolean array per control (what it keeps by its whole rule, all True when off); missing_counts:
    one int or None ("n/a") per control. Returns the table's and each control's numbers."""
    p = [np.asarray(x, dtype=bool) for x in passes]
    n = len(p[0]) if p else 0
    r = np.sum([~x for x in p], axis=0) if p else np.zeros(n, dtype=int)
    one = r == 1
    controls = []
    for x, m in zip(p, missing_counts):
        sel = int(x.sum())
        controls.append({"selected": sel, "rejected": n - sel, "missing": m, "only_here": int((one & ~x).sum())})
    return {"all": n, "selected": int((r == 0).sum()), "controls": controls, "r1": int(one.sum())}


def round_count(n: int) -> str:
    """The rounding of 8.3, on integers (no floating point): three significant digits, half up; the unit is chosen
    after rounding."""
    n = int(n)
    if n < 1000:
        return str(n)
    drop = len(str(n)) - 3
    q, rem = divmod(n, 10 ** drop)
    if 2 * rem >= 10 ** drop:
        q += 1
    kept = q * 10 ** drop
    for unit, scale in (("k", 10 ** 3), ("M", 10 ** 6), ("G", 10 ** 9)):
        if kept < scale * 1000 or unit == "G":
            whole, frac = divmod(kept, scale)
            break
    tail = str(frac).rjust(len(str(scale)) - 1, "0").rstrip("0")
    return str(whole) + ("." + tail if tail else "") + unit


def title_text(selected: int, missing, off: bool) -> str:
    parts = [] if off else ["sel " + round_count(selected)]
    if missing:
        parts.append("∅" + round_count(missing))
    return " ".join(parts)


LINE = re.compile(r"^(?P<table>.+): (?P<selected>[0-9][0-9\s\u00a0\u202f]*) / (?P<all>[0-9][0-9\s\u00a0\u202f]*) selected$")


def parse_line(text: str):
    """(table, selected, all) from a table line, or None when it does not have the form of 8.3."""
    m = LINE.match(text or "")
    if not m:
        return None
    digits = lambda s: int(re.sub(r"[\s\u00a0\u202f]", "", s))
    return m.group("table"), digits(m.group("selected")), digits(m.group("all"))
