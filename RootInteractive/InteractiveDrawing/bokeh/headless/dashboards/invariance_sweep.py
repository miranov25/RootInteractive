"""PHASE_5_4 iteration 2a: the sweep of a control's popup states, with the invariants checked on the page itself and,
when a reference is given, against it (Claude10.RI, 2026-12-18; combined proposal v0.1, approval section 3).

In plain words: for one control, with every other control held in a background state, the sweep chooses each state
of the control's popup the way a click on the menu does, waits until the page has settled, and reads what the page
then shows: the selected rows of every table (as row ids), the histograms and the profile, the statistics and the
problems of the page's own self-check. From these snapshots it checks, with the strict comparisons of
invariance_compare:
- the partition: for a control with missing values, inside without missing + outside without missing + only missing
  = off, row by row; inside with missing = inside without missing + only missing, and the same outside; for a control
  without missing values (bit mask, text query), on + ¬ = off;
- the same for every histogram (counts and weighted sums) and for the profile's entries, bin by bin;
- every state was really applied (the popup shows it, the filter has its properties);
- the other tables did not change;
- the page's self-check reported no problem;
- back to the background state, every row and every bin is as before.
The background is set by the caller: "isolated" (every other control off) or "combined" (every other control at a
real cut). The same sweep serves the tests of page D4 (with the reference) and the command for any page
(ri_invariance_check.py, without a reference: there, consistency alone is no proof of correct results).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np

from . import invariance_compare as C

SIX = ("off", "+∅", "−∅", "¬+∅", "¬−∅", "∅")
THREE = ("off", "on", "¬")
# the filter's properties in each state (proposal v0.4, 6.4 and 7.1): (active, missing, outside); None: not checked
PROPERTIES = {"off": (False, None, None), "+∅": (True, "include", False), "−∅": (True, "reject", False),
              "¬+∅": (True, "include", True), "¬−∅": (True, "reject", True), "∅": (True, "only", None),
              "on": (True, None, False), "¬": (True, None, True)}
PROFILE_COLUMNS = ("entries", "mean", "std", "bin_bottom_0", "bin_top_0")


@dataclass
class Snap:
    label: str
    tables: Dict[str, dict]
    controls: Dict[str, dict]
    hists: Dict[str, dict]
    prof: Dict[str, dict]
    problems: List[str]
    seltab: Optional[dict] = None


def snapshot(page, label: str, hists: Sequence[str] = (), profs: Sequence[str] = ()) -> Snap:
    """What the page shows now: per table the selected row ids (strictly checked mask), the histograms and profiles."""
    ri = page.read_ri()
    tables = {}
    for t, v in ri["tables"].items():
        if "error" in v:
            raise C.ComparisonError(f"{label}: table {t}: {v['error']}")
        rid = v["rid"] if v["rid"] is not None else np.arange(v["n"], dtype=np.int64)
        if v["n"] is None or len(set(v["lengths"])) != 1:
            raise C.ComparisonError(f"{label}: table {t}: its filters read tables of lengths {v['lengths']}")
        ids = C.selected_ids(v["mask"], rid, f"{label}, table {t}", v["padding"])
        tables[t] = {"ids": ids, "rid": np.asarray(rid), "n": v["n"], "line": v["line"], "stable_ids": v["rid"] is not None}
    arrays = page.read(mask=False, hist1=[(h, []) for h in hists], prof=[(p, list(PROFILE_COLUMNS)) for p in profs]) \
        if (hists or profs) else {}
    hs = {h: arrays.get("hist:" + h) for h in hists}
    ps = {}
    for p in profs:
        got = arrays.get("prof:" + p)
        if got is None or got.get("bin_bottom_0") is None or got.get("bin_top_0") is None:
            ps[p] = None
            continue
        edges = np.append(got["bin_bottom_0"], got["bin_top_0"][-1:])
        ps[p] = {"nbins": [len(got["entries"])], "edges": [edges], "count": got["entries"],
                 **{c: got[c] for c in ("entries", "mean", "std")}}
    # a line, text or popup that the statistics model attaches to another model than the one named for it is a
    # problem of the page, as a problem of its self-check
    problems = list(ri["problems"]) + ["association: " + a for a in ri.get("association", [])]
    return Snap(label, tables, ri["controls"], hs, ps, problems, ri.get("seltab"))


def parts(states: Sequence[str]) -> List[tuple]:
    """The partitions of a control's states: (name, parts, whole)."""
    if tuple(states) == SIX:
        return [("partition", ["−∅", "¬−∅", "∅"], "off"),
                ("missing algebra inside", ["−∅", "∅"], "+∅"),
                ("missing algebra outside", ["¬−∅", "∅"], "¬+∅")]
    if tuple(states) == THREE:
        return [("partition", ["on", "¬"], "off")]
    raise ValueError(f"unknown popup states {states}")


@dataclass
class SweepResult:
    control: str
    mode: str
    snaps: Dict[str, Snap] = field(default_factory=dict)
    ledger: C.Ledger = field(default_factory=C.Ledger)

    def sizes(self, table: str) -> Dict[str, int]:
        return {s: int(v.tables[table]["ids"].size) for s, v in self.snaps.items()}


def sweep(page, control: str, table: str, states: Sequence[str], mode: str, hists: Sequence[str] = (),
          profs: Sequence[str] = (), may_be_empty: Sequence[str] = (), additive_hists: Sequence[str] = None,
          reference: Optional[Callable[[str], dict]] = None, back_state: Optional[str] = None,
          hist_tables: Dict[str, str] = None, prof_tables: Dict[str, str] = None) -> SweepResult:
    """Sweep the popup of `control` (on `table`) through `states`, the background being set already. `reference(state)`
    returns the expected {"ids": row ids of `table`, "hists": {name: histogram}, "prof": {name: profile},
    "stats": {...}}; without it only the invariants are checked. `may_be_empty`: the parts allowed to be empty (TRIVIAL
    then). `hist_tables`, `prof_tables`: the table of each histogram and profile (only those of `table` must add up;
    those of other tables must not change)."""
    res = SweepResult(control, mode)
    L = res.ledger
    where = f"{control} ({mode})"
    back_state = back_state or page.values().get(("popup", control))
    before = snapshot(page, f"{where}, background", hists, profs)
    res.snaps["background"] = before
    for s in states:
        page.apply(f"{where}: {s}", [["popup", control, s]])
        snap = snapshot(page, f"{where}, {s}", hists, profs)
        res.snaps[s] = snap
        got = snap.controls.get(control, {})
        active, missing, outside = PROPERTIES[s]
        want = {"label": s, "active": active, **({"missing": missing} if missing else {}),
                **({"outside": outside} if outside is not None else {})}
        have = {k: got.get(k) for k in want}
        L.add(f"{where}: state {s} applied", C.PASS if have == want else C.FAIL,
              "" if have == want else f"the page shows {have}, {want} expected")
        L.add(f"{where}: state {s}: no self-check problem", C.FAIL if snap.problems else C.PASS,
              "; ".join(snap.problems[:3]))
        for other, v in snap.tables.items():
            if other != table:
                L.run(f"{where}: state {s}: table {other} unchanged", C.same_rows, v["ids"],
                      before.tables[other]["ids"], f"{where}, {s}, table {other}")
        if reference is not None:
            ref = reference(s)
            L.run(f"{where}: state {s}: rows = reference", C.same_rows, snap.tables[table]["ids"], ref["ids"],
                  f"{where}, {s}, rows of {table}", snap.tables[table]["rid"])
            for h, e in ref.get("hists", {}).items():
                L.run(f"{where}: state {s}: histogram {h} = reference", C.same_histogram, snap.hists.get(h), e,
                      f"{where}, {s}, histogram {h}")
            for p, e in ref.get("prof", {}).items():
                L.run(f"{where}: state {s}: profile {p} entries = reference", C.same_histogram, snap.prof.get(p), e,
                      f"{where}, {s}, profile {p}", "entries")
                L.run(f"{where}: state {s}: profile {p} mean = reference", C.close_values,
                      (snap.prof.get(p) or {}).get("mean"), e["mean"], f"{where}, {s}, profile {p} mean", 1e-12)
                L.run(f"{where}: state {s}: profile {p} std = reference", C.close_values,
                      (snap.prof.get(p) or {}).get("std"), e["std"], f"{where}, {s}, profile {p} std", 1e-12)
    # the invariants of the page itself
    own = [h for h in hists if (hist_tables or {}).get(h, table) == table]
    own = own if additive_hists is None else [h for h in own if h in additive_hists]
    for name, ps, whole in parts(states):
        try:
            kind = C.partition([C.Part(p, res.snaps[p].tables[table]["ids"], p in may_be_empty) for p in ps],
                               res.snaps[whole].tables[table]["ids"], f"{where}: {name}", res.snaps[whole].tables[table]["rid"])
            L.add(f"{where}: {name}: rows", kind, "an allowed part is empty" if kind == C.TRIVIAL else "")
        except C.ComparisonError as exc:
            L.add(f"{where}: {name}: rows", C.FAIL, str(exc))
        for h in own:
            L.run(f"{where}: {name}: histogram {h} adds up", C.additive, [res.snaps[p].hists.get(h) for p in ps],
                  res.snaps[whole].hists.get(h), f"{where}: {name}, histogram {h}")
        for p in [p for p in profs if (prof_tables or {}).get(p, table) == table]:
            L.run(f"{where}: {name}: profile {p} entries add up", C.additive, [res.snaps[q].prof.get(p) for q in ps],
                  res.snaps[whole].prof.get(p), f"{where}: {name}, profile {p}", ("entries",))
    page.apply(f"{where}: back to {back_state}", [["popup", control, back_state]])
    back = snapshot(page, f"{where}, back", hists, profs)
    res.snaps["back"] = back
    for t, v in before.tables.items():
        L.run(f"{where}: back: table {t}", C.same_rows, back.tables[t]["ids"], v["ids"], f"{where}, back, table {t}")
    for h in hists:
        L.run(f"{where}: back: histogram {h}", C.same_histogram, back.hists.get(h), before.hists.get(h),
              f"{where}, back, histogram {h}")
    return res
