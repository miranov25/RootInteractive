"""PHASE_5_4 T38: the speed protocol is frozen, and its gate refuses what it must (Claude10.RI, 2026-12-14; review of
stage 1a, C02).

In plain words: the speed test itself runs only when asked and takes long (test_headless_phase5_4_speed.py). These
checks are quick and run with the ordinary tests:
- the protocol's bytes are the frozen ones (dashboards/phase5_4_speed.py, dashboards/phase5_4_start_tree.py and the
  PHASE_5_3 "drawn again" rule they reuse): a change of any of them changes the SHA-256 below, visibly in a review;
- the gate passes a complete, valid candidate run within the limit, and refuses each kind of bad run: a missing,
  doubled or foreign series, an invalid status, too few samples, a time that is not a finite positive number, the
  wrong role of popups, a start tree not at the merge, another machine, a changed protocol, an overridden setting,
  several processes, a diagnostic run, and a stage action over 1.5 times its comparator in median or in p95;
- the statistics: the 95th percentile is the ceil(0.95 n)-th smallest; a sample that is not finite gives NaN.
"""
from __future__ import annotations

import copy
import math

import pytest

from .dashboards import phase5_4_speed as sp

FROZEN_SHA256 = "f80ca71ff9107c0bdaa35a7ad8ec817e5f2049f8cb6ba4240cf74750a21b61ce"
UNIT = pytest.mark.headless_unit


def _good_run():
    series = []
    for (role, page, action), n in sp.inventory().items():
        series.append({"role": role, "page": page, "action": action, "samples": [50.0 + (k % 7) for k in range(n)],
                       "status": "VALID", "popups": role != "start"})
    meta = {"mode": "candidate", "overridden": False, "protocol": FROZEN_SHA256, "start_commit": sp.START_COMMIT,
            "host": "alma2", "processes": 1}
    return series, meta


@UNIT
@pytest.mark.feature("FILTER.range")
def test_t38_the_protocol_is_frozen():
    """The protocol executed by the speed test is the frozen one (before any timing of stage 1b)."""
    assert sp.protocol_digest() == FROZEN_SHA256, (
        f"the frozen speed protocol changed: {sp.protocol_digest()} != {FROZEN_SHA256}")


@UNIT
@pytest.mark.feature("FILTER.range")
def test_t38_the_inventory_of_a_complete_run():
    """The series of a complete candidate run (36 of the start commit on the synthetic pages plus 3 on the
    calibration page; 54 + 4 + 3 of the stage; 9 of the default +∅)."""
    inv = sp.inventory()
    by = lambda role: sum(1 for k in inv if k[0] == role)
    assert (by("start"), by("stage"), by("default")) == (39, 61, 9), (by("start"), by("stage"), by("default"))
    assert all(n == (5 if k[2] == "load" else 42 if k[2] == "on_off" else 21) for k, n in inv.items())


@UNIT
@pytest.mark.feature("FILTER.range")
def test_t38_the_statistics():
    s = sp.stats(range(1, 22))
    assert (s["median"], s["p95"]) == (11.0, 20.0)
    assert math.isnan(sp.stats([1.0, float("nan")])["median"])
    assert sp.within_limit({"median": 15.0, "p95": 30.0}, {"median": 10.0, "p95": 20.0})[0]
    assert not sp.within_limit({"median": 15.1, "p95": 30.0}, {"median": 10.0, "p95": 20.0})[0]
    assert not sp.within_limit({"median": 15.0, "p95": 30.1}, {"median": 10.0, "p95": 20.0})[0]


def _mutants():
    """(name, function that spoils a good run) - each must be refused."""
    def series(f):
        def g(s, m):
            f(s)
        return g

    def first(role, action=None):
        return lambda s: next(x for x in s if x["role"] == role and (action is None or x["action"] == action))

    return [
        ("a missing series", series(lambda s: s.pop(0))),
        ("a doubled series", series(lambda s: s.append(copy.deepcopy(s[0])))),
        ("a foreign series", series(lambda s: s.append({**copy.deepcopy(s[0]), "action": "spin"}))),
        ("an invalid series", series(lambda s: first("stage")(s).update(status="INVALID"))),
        ("too few samples", series(lambda s: first("stage", "cut")(s)["samples"].pop())),
        ("a NaN sample", series(lambda s: first("start", "cut")(s)["samples"].__setitem__(0, float("nan")))),
        ("an infinite sample", series(lambda s: first("stage", "reset")(s)["samples"].__setitem__(3, float("inf")))),
        ("a negative sample", series(lambda s: first("stage", "load")(s)["samples"].__setitem__(1, -5.0))),
        ("a stage without popups", series(lambda s: first("stage")(s).update(popups=False))),
        ("a start commit with popups", series(lambda s: first("start")(s).update(popups=True))),
        ("the start tree elsewhere", lambda s, m: m.update(start_commit="1edbd743")),
        ("another machine", lambda s, m: m.update(host="vm")),
        ("a changed protocol", lambda s, m: m.update(protocol="0" * 64)),
        ("an overridden setting", lambda s, m: m.update(overridden=True)),
        ("several processes", lambda s, m: m.update(processes=2)),
        ("a diagnostic run", lambda s, m: m.update(mode="diagnostic")),
        ("a slow median", series(lambda s: first("stage", "cut")(s).update(
            samples=[80.0] * 21))),
        ("a slow 95th percentile", series(lambda s: first("stage", "outside")(s).update(
            samples=[50.0] * 19 + [200.0, 200.0]))),
        ("a slow switch off", series(lambda s: first("stage", "on_off")(s).update(
            samples=[50.0] * 21 + [90.0] * 21))),
    ]


@UNIT
@pytest.mark.feature("FILTER.range")
def test_t38_the_gate_passes_a_good_run():
    series, meta = _good_run()
    assert sp.gate(series, meta, FROZEN_SHA256) == []


@UNIT
@pytest.mark.feature("FILTER.range")
@pytest.mark.parametrize("name,spoil", _mutants(), ids=[m[0].replace(" ", "_") for m in _mutants()])
def test_t38_the_gate_refuses_a_bad_run(name, spoil):
    """Review C02, negative controls: each kind of bad run is refused by the gate."""
    series, meta = _good_run()
    spoil(series, meta)
    assert sp.gate(series, meta, FROZEN_SHA256), f"the gate passed {name}"
