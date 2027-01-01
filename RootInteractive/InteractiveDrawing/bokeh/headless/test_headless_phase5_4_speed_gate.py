"""PHASE_5_4 T38: the speed protocol is frozen, its checks and its gate refuse what they must (Claude10.RI, 2026-12-14;
version 3 of 2026-12-15, after the review of stage 1a v0.2: D01 to D04; version 4 of 2026-12-17, after the review
of stage 1b v0.1: four matched pages and 3 loads, the manifest frozen again).

In plain words: the speed test itself runs only when asked and takes long (test_headless_phase5_4_speed.py). These
checks are quick and run with the ordinary tests:
- the files the measurement executes are the frozen ones (FROZEN_MANIFEST: the protocol, the timing driver, the page
  builders, the oracles and the browser harness, each by its SHA-256; FROZEN_SHA256 over all of them): a change of
  any of them is visible in a review; a changed driver changes the digest (review D03);
- the gate passes a complete, valid candidate run within the limit, and refuses each kind of bad run: a missing,
  doubled or foreign series, an invalid status, too few samples, a time that is not a finite positive number, wrong
  popups, a start tree that is not the clean merge d9e530c (before or after the run, or changed between), the code
  under test not identified, a version not recorded or different between the two builders, another machine, a
  changed protocol, an overridden setting, several processes, a diagnostic run, and a stage action over 1.5 times its
  comparator in median or in p95 - "off" and "on" each against its own direction (review D01);
- the checks of every load and every step (review D02): a swapped pair of rows, a wrong row in a later repeat, a
  wrong bin, a wrong weighted profile, a wrong line of the calibration page and a page built in another mode are
  each found; the browser's digest is numpy's;
- the start tree's check (review D04): a changed tracked file (staged or not), other production files or another
  HEAD are refused;
- the statistics: the 95th percentile is the ceil(0.95 n)-th smallest; a sample that is not finite gives NaN.
"""
from __future__ import annotations

import copy
import math
import shutil
import subprocess

import numpy as np
import pytest

from .dashboards import phase5_4_speed as sp
from .dashboards import phase5_4_start_tree as ST

# Re-frozen in PHASE_5_4 stage 4a (Claude10.RI 2026-12-18): conftest.py (the statistics checks: "full" in the tests,
# "basic" - the shipped default - in the speed tests, "off" in the fault-injection tests) and engine/runner.py (invariant
# 3: a statistics problem fails a test) changed; the pages, actions, statistics and gate of the protocol did not.
# Re-frozen in PHASE_5_4 iteration 2b (Claude10.RI 2026-12-19), for the Architect's acknowledgement: only
# engine/runner.py changed (review item S4-05: invariant 3 also fails on a statistics problem found during a step and
# cleared before its end, read from window.__RI_STATISTICS_SEEN, which RIStatistics fills only when it finds a problem;
# 9 added lines, no timing code). Stage 4a digest: 3e7884079076a802915197d724cb45f5779b84892e5c187b5a0d75f9deb6fa07.
FROZEN_MANIFEST = {
    "dashboards/phase5_4_speed.py":
        "fec54ccabc6650f7847309b317a0d6b0a29934e301a56e4aaadbda92f2af84ae",
    "test_headless_phase5_4_speed.py":
        "9b5732e2391da3bd486ba5e50c8a541228604e15d93378512f1d1904a21cc095",
    "dashboards/phase5_4_start_tree.py":
        "39078da53880837eab74c09c872445eb606a3e22a0fcd3f0a24edcb1542e862d",
    "dashboards/phase5_4_known_answer.py":
        "5a98ea0419ccfad872b8e4c4d94f360cf9b1a4512139da40921d82405ef525b4",
    "dashboards/facet_grid_native.py":
        "8f1acbe13d22b72e216b0ba82eacbdb119c78f3fc65342c419df3f5bc4053b67",
    "dashboards/benchmark_pages.py":
        "df6c45453733b625c201baaac2cba8705c85576bc82d056038ad9ec4dd111927",
    "dashboards/invariance_oracle.py":
        "31854a4425d76d9045e3bec77d214249a8ac1a3b19b92c4f5b3d282bdf93cec1",
    "oracles/histograms.py":
        "786c6d4a490ac71fee94c97e92adeae3206a6daee377973fbbe72a6f2b3f083e",
    "dashboards/benchmark_interaction.py":
        "96e47e96caaa5a38a4c09698f8081ea351b391ff7de46a83025a70ea3a90883f",
    "engine/runner.py":
        "f4627d85a182f19e6ef6d104a26bdfa8cdb95f05e7c2f177f472d338dcf94008",
    "engine/vendor.py":
        "7b0ae862cae924c0ea7ec67fdefdc2db205ba309e63ac134f3d873350104dd3b",
    "engine/compile_cache.py":
        "3674331d39f46eb891093091f29f425d1384b8528ab17340bfb8c4d1e3ea9e11",
    "conftest.py":
        "4dedaed09613f61c5176bcfcf4f1871e395093a537d32872313e4f08356d2446",
}
# version 5 (2027-01-01): in the reference of the calibration page, a cell with one row has no std and no sem (PHASE_5_7). The
# measurement reads its entries, medians and means only, so nothing that is measured or checked changed. Version 4 (2026-12-17) was
# 9c702b373e6edef52876128e2033403c2df80fb08bf656a59820cad891473312; version 3 was cd2f8e9266f4ad4f40a44aed5659f0c8f5ef65d5436094ae9b552645c9933165
FROZEN_SHA256 = "cd0c71285532d9889783c6965e6bc8e79b7f2c659fa537c870527d9c4a8d5666"
UNIT = pytest.mark.headless_unit


def _good_run():
    series = []
    for (role, page, action), n in sp.inventory().items():
        series.append({"role": role, "page": page, "action": action, "samples": [50.0 + (k % 7) for k in range(n)],
                       "status": "VALID", "popups": sp.expected_popups(role, page)})
    ident = {"tree": "/start", "head": sp.START_COMMIT, "clean": True, "changed": [],
             "production": ST.START_PRODUCTION}
    versions = {"python": "3.10.12", "numpy": "1.26.4", "pandas": "2.2.2", "bokeh": "3.3.2", "chromium": "140.0",
                "node": "v22.0.0"}
    meta = {"mode": "candidate", "overridden": False, "protocol": FROZEN_SHA256, "host": "alma2", "processes": 1,
            "versions": versions, "start_versions": {k: versions[k] for k in ("python", "numpy", "pandas", "bokeh")},
            "candidate": {"head": "a" * 40, "clean": True, "changed": [], "production": "b" * 64},
            "start_before": ident, "start_after": dict(ident)}
    return series, meta


# ====================================================================================================== frozen
@UNIT
@pytest.mark.feature("FILTER.range")
def test_t38_the_protocol_is_frozen():
    """Every file the measurement executes is the frozen one (before any timing of stage 1b), file by file."""
    got = sp.protocol_manifest()
    changed = [f for f in sp.PROTOCOL_FILES if got[f] != FROZEN_MANIFEST.get(f)]
    assert list(FROZEN_MANIFEST) == list(sp.PROTOCOL_FILES), "the list of frozen files changed"
    assert not changed, f"changed since the freeze: {changed}"
    assert sp.protocol_digest() == FROZEN_SHA256, (sp.protocol_digest(), FROZEN_SHA256)


@UNIT
@pytest.mark.feature("FILTER.range")
@pytest.mark.parametrize("file,old,new", [
    ("test_headless_phase5_4_speed.py", "bad = sp.check(page.evaluate, at_load, kind)", "bad = ''"),
    ("dashboards/phase5_4_speed.py", 'times.setdefault(name, []).append(m["ms"])',
     'times.setdefault(name, []).append(1.0)'),
    ("dashboards/phase5_4_known_answer.py", '"nbins": 20', '"nbins": 10'),
    ("engine/compile_cache.py", "def install", "def install_"),
], ids=["driver_without_its_check", "constant_times", "known_answer_page", "compile_helper"])
def test_t38_a_changed_driver_or_dependency_changes_the_digest(file, old, new):
    """Review D03, negative controls: the timing driver, the protocol, a page builder and the compile helper are each
    covered - removing the check of the loads, replacing the measured times, changing a page or the compile cache
    changes the digest."""
    data = (sp.headless_dir() / file).read_text(encoding="utf-8")
    assert old in data, f"{file}: the text to change is not there"
    assert sp.protocol_digest({file: data.replace(old, new, 1).encode()}) != FROZEN_SHA256


# ====================================================================================================== inventory
@UNIT
@pytest.mark.feature("FILTER.range")
def test_t38_the_inventory_of_a_complete_run():
    """The series of a complete candidate run of version 4: the start commit 3 synthetic pages x (load, cut, reset,
    on, off) + 3 on the calibration page = 18; the stage 3 x 7 + 3 = 24; the default +∅ 3 (load, cut, reset on 1M
    rows, 30 controls). "On" and "off" are separate series (review D01); 3 loads and 21 timed repeats per series:
    783 samples (version 3: 48, 71, 9 series, 5 loads, 2304 samples)."""
    inv = sp.inventory()
    by = lambda role: sum(1 for k in inv if k[0] == role)
    assert (by("start"), by("stage"), by("default")) == (18, 24, 3), (by("start"), by("stage"), by("default"))
    assert all(n == (3 if k[2] == "load" else 21) for k, n in inv.items())
    assert sum(inv.values()) == 783
    assert ("start", "synthetic:200000:30", "off") in inv and ("stage", "calibration:1000000:-", "reset") in inv
    assert not any(k[2] == "on_off" for k in inv)


@UNIT
@pytest.mark.feature("FILTER.range")
def test_t38_the_statistics():
    s = sp.stats(range(1, 22))
    assert (s["median"], s["p95"]) == (11.0, 20.0)
    assert math.isnan(sp.stats([1.0, float("nan")])["median"])
    assert sp.within_limit({"median": 15.0, "p95": 30.0}, {"median": 10.0, "p95": 20.0})[0]
    assert not sp.within_limit({"median": 15.1, "p95": 30.0}, {"median": 10.0, "p95": 20.0})[0]
    assert not sp.within_limit({"median": 15.0, "p95": 30.1}, {"median": 10.0, "p95": 20.0})[0]


# ====================================================================================================== the gate
def _mutants():
    """(name, function that spoils a good run) - each must be refused."""
    def series(f):
        def g(s, m):
            f(s)
        return g

    def first(role, action=None, page=None):
        return lambda s: next(x for x in s if x["role"] == role and (action is None or x["action"] == action)
                              and (page is None or x["page"] == page))

    def start(when, **kw):
        def g(s, m):
            m[when] = dict(m[when], **kw)
        return g

    return [
        ("a missing series", series(lambda s: s.pop(0))),
        ("a doubled series", series(lambda s: s.append(copy.deepcopy(s[0])))),
        ("a foreign series", series(lambda s: s.append({**copy.deepcopy(s[0]), "action": "spin"}))),
        ("a pooled on_off series", series(lambda s: s.append({**copy.deepcopy(first("stage", "on")(s)),
                                                               "action": "on_off"}))),
        ("an invalid series", series(lambda s: first("stage")(s).update(status="INVALID"))),
        ("too few samples", series(lambda s: first("stage", "cut")(s)["samples"].pop())),
        ("a NaN sample", series(lambda s: first("start", "cut")(s)["samples"].__setitem__(0, float("nan")))),
        ("an infinite sample", series(lambda s: first("stage", "reset")(s)["samples"].__setitem__(3, float("inf")))),
        ("a negative sample", series(lambda s: first("stage", "load")(s)["samples"].__setitem__(1, -5.0))),
        ("a boolean sample", series(lambda s: first("stage", "off")(s)["samples"].__setitem__(1, True))),
        ("a stage without popups", series(lambda s: first("stage")(s).update(popups=[]))),
        ("a stage with a popup too few", series(lambda s: first("stage", "cut")(s)["popups"].pop())),
        ("a stage with a popup twice", series(lambda s: first("stage", "cut")(s)["popups"].append(
            first("stage", "cut")(s)["popups"][0]))),
        ("a start commit with popups", series(lambda s: first("start")(s).update(popups=["popup:ctl_0"]))),
        ("the start tree elsewhere", start("start_before", head="1edbd743")),
        ("the start tree changed (staged or not)", start("start_before", clean=False, changed=["M  RangeFilter.ts"])),
        ("the start tree's production files differ", start("start_before", production="c" * 64)),
        ("the start tree edited during the run", start("start_after", clean=False, production="c" * 64)),
        ("the start tree's identity not recorded", lambda s, m: m.update(start_before=None)),
        ("the start tree not checked at the end", lambda s, m: m.update(start_after=None)),
        ("the code under test not committed", lambda s, m: m["candidate"].update(clean=False)),
        ("the code under test not identified", lambda s, m: m.update(candidate={})),
        ("a version not recorded", lambda s, m: m["versions"].update(chromium="")),
        ("no versions", lambda s, m: m.update(versions=None)),
        ("the start builder on another bokeh", lambda s, m: m["start_versions"].update(bokeh="3.4.0")),
        ("another machine", lambda s, m: m.update(host="vm")),
        ("a changed protocol", lambda s, m: m.update(protocol="0" * 64)),
        ("an overridden setting", lambda s, m: m.update(overridden=True)),
        ("the override not recorded", lambda s, m: m.pop("overridden")),
        ("several processes", lambda s, m: m.update(processes=2)),
        ("the processes not recorded", lambda s, m: m.pop("processes")),
        ("a diagnostic run", lambda s, m: m.update(mode="diagnostic")),
        ("a slow median", series(lambda s: first("stage", "cut")(s).update(samples=[80.0] * 21))),
        ("a slow 95th percentile", series(lambda s: first("stage", "outside")(s).update(
            samples=[50.0] * 19 + [200.0, 200.0]))),
        # review D01: the witnesses that a pooled on/off series hid
        ("a 2x slower switch off, all samples", series(lambda s: first("stage", "off")(s).update(
            samples=[100.0] * 21))),
        ("a 1.6x slower switch off on one page", series(lambda s: first("stage", "off", "synthetic:1000000:5")(s)
                                                        .update(samples=[80.0 + (k % 7) for k in range(21)]))),
        ("a slow tail of switch on", series(lambda s: first("stage", "on")(s).update(
            samples=[50.0] * 18 + [200.0] * 3))),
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
    """Reviews C02, D01, D03, D04, negative controls: each kind of bad run is refused by the gate."""
    series, meta = _good_run()
    spoil(series, meta)
    assert sp.gate(series, meta, FROZEN_SHA256), f"the gate passed {name}"


@UNIT
@pytest.mark.feature("FILTER.range")
def test_t38_a_slow_switch_off_hidden_in_a_pooled_series_is_refused():
    """Review D01, the witness of the review: all samples 50 ms, two samples of the switch off 100 ms. Pooled with the
    switch on (v0.2: 42 samples) the median and p95 stay 50 ms, within the limit; as its own series (21 samples) the
    switch off has p95 100 ms, twice the start commit's, and is refused."""
    series, meta = _good_run()
    for s in series:
        s["samples"] = [50.0] * len(s["samples"])
    off = next(s for s in series if s["role"] == "stage" and s["action"] == "off")
    on = next(s for s in series if s["role"] == "stage" and s["action"] == "on" and s["page"] == off["page"])
    off["samples"] = [50.0] * 19 + [100.0] * 2
    assert sp.within_limit(sp.stats(on["samples"] + off["samples"]), sp.stats([50.0] * 42))[0]   # pooled: hidden
    problems = sp.gate(series, meta, FROZEN_SHA256)
    assert any(off["page"] in p and " off over" in p for p in problems), problems


# ====================================================================================================== the checks
class _FakePage:
    """A page as run_plan sees it: the actions change `truth` (what the page really selects); the fingerprint is
    truth's, spoiled by `spoil(fingerprint, n)` at the n-th read (counting from 0)."""

    def __init__(self, truth, spoil=None):
        self.truth, self.spoil, self.reads = truth, spoil, 0

    def evaluate(self, js, arg=None):
        if js == sp.FINGERPRINT_JS:
            fp = copy.deepcopy(self.truth.fingerprint())
            if self.spoil:
                fp = self.spoil(fp, self.reads) or fp
            self.reads += 1
            return fp
        self.truth.apply(arg[0])
        return {"ms": 1.0, "reason": "", "late": []}


def _plan_problems(kind, rows, controls, spoil=None, truth_mode="matched", timed=3):
    truth = sp.Model(kind, rows, controls, True, truth_mode)
    model = sp.Model(kind, rows, controls, True, "matched")
    fake = _FakePage(truth, spoil)
    times, probs, kept = sp.run_plan(fake.evaluate, model, kind, True, "matched", timed, js="ACTION")
    return times, probs, kept, fake.reads


@UNIT
@pytest.mark.feature("FILTER.range")
def test_t38_every_repeat_of_every_step_is_checked():
    """Review D02: the page is read after every step of every repeat, warm-up included (v0.2: the first timed repeat
    only); a page that shows numpy's work passes."""
    times, probs, kept, reads = _plan_problems("synthetic", 2000, 5)
    steps = sum(len(seq) for seq in sp.plan("synthetic", True, "matched"))
    assert reads == steps * (sp.WARMUP + 3)
    assert not probs, probs
    assert {k: len(v) for k, v in times.items()} == {"cut": 3, "reset": 3, "on": 3, "off": 3, "back": 12,
                                                     "outside": 3, "only_missing": 3}
    assert kept["off"] == kept["reset"] and kept["on"] < kept["off"] and kept["cut"] < kept["reset"]


@UNIT
@pytest.mark.feature("FILTER.range")
def test_t38_a_wrong_row_in_a_later_reset_is_found():
    """Review D02, negative control: the 4th repeat's reset (a timed repeat, not the first) selects one row too many;
    the check of that step finds it."""
    steps = [name for seq in sp.plan("synthetic", True, "matched") for _ in range(sp.WARMUP + 3) for name, _ in seq]
    target = [k for k, n in enumerate(steps) if n == "reset"][3]

    def spoil(fp, n):
        if n == target:
            fp["count"] += 1
            fp["digest"] = [fp["digest"][0] ^ 1, fp["digest"][1]]
    _, probs, _, _ = _plan_problems("synthetic", 2000, 5, spoil)
    assert list(probs) == ["reset"] and "repeat 3" in probs["reset"][0], probs


@UNIT
@pytest.mark.feature("FILTER.range")
def test_t38_a_swapped_pair_of_rows_is_found():
    """Review D02, the witness of the review: at 200 000 rows and 5 controls at load, rows 27 and 78 removed and rows 2
    and 103 added keep the number, the sums and the histograms' bins - v0.2's fingerprint saw nothing. The digests
    differ."""
    m = sp.Model("synthetic", 200_000, 5, True, "matched")
    sel = m.selected()
    assert sel[27] and sel[78] and not sel[2] and not sel[103]
    bad = sel.copy()
    bad[[27, 78]] = False
    bad[[2, 103]] = True
    idx, jdx = np.flatnonzero(sel), np.flatnonzero(bad)
    old = lambda i: (i.size, int(i.sum()), int(((i * 2654435761) % 4294967296).sum()))
    assert old(idx) == old(jdx)                                      # v0.2's fingerprint: fooled
    good, wrong = m.fingerprint_of(sel), m.fingerprint_of(bad)
    assert good["hist:h0"] == wrong["hist:h0"] and good["hist:h1"] == wrong["hist:h1"]
    assert sp.compare(wrong, good) and "digest" in sp.compare(wrong, good)[0]


@UNIT
@pytest.mark.feature("FILTER.range")
def test_t38_a_page_built_in_the_other_mode_is_found():
    """Review D02, negative control: a page built with the default +∅ but checked as a matched −∅ page is refused."""
    _, probs, _, _ = _plan_problems("synthetic", 2000, 5, truth_mode="default")
    assert probs and all(probs.values()), probs


@UNIT
@pytest.mark.feature("FILTER.range")
@pytest.mark.parametrize("kind,key", [("synthetic", "hist:h1"), ("known_answer", "hist:hal"),
                                      ("known_answer", "profile:hbx_1:entries")])
def test_t38_a_wrong_figure_is_found(kind, key):
    """Review D02, negative control: the right rows but one wrong bin of a histogram, or of the known-answer page's
    weighted profile, are found."""
    def spoil(fp, n):
        if n == 5:
            fp[key][1] += 0.25
    _, probs, _, _ = _plan_problems(kind, 2000, 5 if kind == "synthetic" else None, spoil)
    assert probs and key in str(probs), probs


@UNIT
@pytest.mark.feature("FILTER.range")
@pytest.mark.parametrize("what", ["entries", "median", "line", "missing_line", "singleton"])
def test_t38_the_calibration_page_check_reads_dfdraws_numbers(what):
    """Review D02: on the calibration page (the facet grid 4 x 5) the check compares the shared histogram's projection
    (entries exactly, the median to 1e-9) and every drawn line with dfdraw's (the PHASE_5_3 oracle); each spoiled
    number is found, and a line of one value never stands for a whole line (no broadcasting, review D10)."""
    m = sp.Model("calibration", 20_000, None, True, "matched")
    m.apply({"kind": "slider", "field": "qMaxExpR0", "value": list(sp.CALIBRATION_CUT)})
    want = m.fingerprint()
    assert len(want["lines:grid1"]) == 20 and len(want["profile:hGrid_0:entries"]) == 200
    assert sum(want["profile:hGrid_0:entries"]) > 0
    got = copy.deepcopy(want)
    assert sp.compare(got, want) == []
    line = sorted(got["lines:grid1"])[3]
    if what == "entries":
        got["profile:hGrid_0:entries"][17] += 1
    elif what == "median":
        k = int(np.flatnonzero(np.isfinite(want["profile:hGrid_0:quantile_0"]))[0])
        got["profile:hGrid_0:quantile_0"][k] *= 1 + 1e-6
    elif what == "line":
        got["lines:grid1"][line]["y"][2] *= 1 + 1e-6
    elif what == "missing_line":
        got["lines:grid1"].pop(line)
    else:
        got["lines:grid1"][line]["y"] = got["lines:grid1"][line]["y"][:1]
    assert sp.compare(got, want), what


@UNIT
@pytest.mark.feature("FILTER.range")
def test_t38_the_browsers_digest_is_numpys():
    """The digest the page computes (DIGEST_JS, run by Node) equals numpy's on ascending indices with gaps, and
    changes when two rows are swapped for two others of the same sum."""
    node = shutil.which("node")
    if node is None:
        pytest.skip("no node on PATH")
    idx = np.flatnonzero(np.arange(300_000) % 7 != 3)
    other = idx.copy()
    other[[10, 20]] = other[[10, 20]] + np.array([1, -1])
    out = []
    for i in (idx, other):
        js = (f"const f = {sp.DIGEST_JS}; let t = ''; process.stdin.on('data', d => t += d);"
              " process.stdin.on('end', () => console.log(JSON.stringify(f(Uint32Array.from(JSON.parse(t))))))")
        r = subprocess.run([node, "-e", js], input=str(i.tolist()), capture_output=True, text=True, timeout=120)
        assert r.returncode == 0, r.stderr[-500:]
        out.append(eval(r.stdout))                               # noqa: S307 - a JSON list of two integers
    assert out[0] == sp.digest(idx) and out[1] == sp.digest(other) and out[0] != out[1], out


# ====================================================================================================== the start tree
def _git(tree, *args):
    r = subprocess.run(["git", "-C", str(tree), "-c", "core.hooksPath=/dev/null", "-c", "user.name=t",
                        "-c", "user.email=t@t", *args], capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr
    return r.stdout.strip()


@UNIT
@pytest.mark.feature("FILTER.range")
def test_t38_the_start_tree_check_refuses_a_changed_tree(tmp_path, monkeypatch):
    """Review D04, negative controls on a small git tree: accepted as committed; refused, before anything is built,
    with a changed tracked production file (not staged, then staged), with other production files, and at another
    HEAD. An untracked file (a test log) does not count."""
    if shutil.which("git") is None:
        pytest.skip("no git")
    tree = tmp_path / "start"
    bokeh = tree / ST.BOKEH
    bokeh.mkdir(parents=True)
    (tree / ST.TOOLS).mkdir(parents=True)
    (bokeh / "bokehDrawSA.py").write_text("x = 1\n")
    (bokeh / "RangeFilter.ts").write_text("// rule\n")
    (tree / ST.TOOLS / "compressArray.py").write_text("y = 2\n")
    _git(tree, "init", "-q")
    _git(tree, "add", "-A")
    _git(tree, "commit", "-q", "-m", "start")
    head, prod = _git(tree, "rev-parse", "HEAD"), ST.code_identity(tree)
    assert ST.problems(ST.identity(tree), head, prod) == []
    (tree / "test_logs").mkdir()
    (tree / "test_logs" / "run.log").write_text("untracked\n")
    assert ST.problems(ST.identity(tree), head, prod) == []
    (bokeh / "RangeFilter.ts").write_text("// edited rule\n")
    bad = ST.problems(ST.identity(tree), head, prod)
    assert any("changed" in p for p in bad) and any("production" in p for p in bad), bad
    _git(tree, "add", "-A")
    assert any("changed" in p for p in ST.problems(ST.identity(tree), head, prod))
    _git(tree, "commit", "-q", "-m", "edited")
    bad = ST.problems(ST.identity(tree), head, prod)
    assert any("HEAD" in p for p in bad) and not any("changed" in p for p in bad), bad
    monkeypatch.setenv(ST.ENV, str(tree))
    ST._CHECKED.clear()
    with pytest.raises(ST.StartTreeRefused, match="refused"):
        ST.start_tree()
    ST._CHECKED.clear()
