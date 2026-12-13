"""The arithmetic and the rules of the interaction benchmark (PHASE_5_3 stage 0), without a browser.

In plain words: the benchmark's numbers are only useful if its rules are right. These tests check, on given numbers:
the projection to 10^7 rows and its INCONCLUSIVE cases (review condition C2), the number of moves per size, mean,
median and MAD (the median of the absolute deviations from the median), the stability rule that turns an unsteady
run into INVALID (C4), the two baselines (C3: the first ever and the latest, alma2 and master's code only),
the gates "not slower than today" (T1) and "pages without a grid not slower than the baseline", and the results file.
Added by the revision of stage 0 (review of v0.1): the projection give or take one frame (decision D2a), the warm-up
moves, one slow move among 4 (C4), the pages of a run (C8), baselines only of the same method and of complete runs
(C5), and the fingerprint of the production code with "+dirty" (C1), on a small git repository made by the test.
"""
import hashlib
import math
import re
import subprocess
from pathlib import Path

import numpy as np
import pytest

from .dashboards import benchmark_interaction as bi
from .dashboards import benchmark_pages as bp

pytestmark = [pytest.mark.layer("unit"), pytest.mark.backend("python"), pytest.mark.headless_unit]


def test_the_projection_is_the_straight_line_through_the_two_sizes():
    p = bi.extrapolate(100.0, 200_000, 300.0, 1_000_000)
    assert math.isclose(p["projected_ms"], 12.25 * 300 - 11.25 * 100)          # the review's formula
    assert math.isclose(p["b_ms_per_row"], 200 / 800_000) and math.isclose(p["a_ms"], 50.0)
    assert p["status"] == "PROJECTED"


def test_a_projection_without_a_positive_slope_is_inconclusive():
    assert bi.extrapolate(300.0, 200_000, 300.0, 1_000_000)["status"] == "INCONCLUSIVE"
    assert bi.extrapolate(300.0, 200_000, 200.0, 1_000_000)["status"] == "INCONCLUSIVE"


@pytest.mark.parametrize("median, mean, verdict", [
    (800, 900, "PROJECTED BELOW TARGET"), (1100, 1300, "PROJECTED ABOVE TARGET"), (900, 1100, "INCONCLUSIVE")])
def test_the_one_second_target_is_judged_on_both_projections(median, mean, verdict):
    m = {"status": "PROJECTED", "projected_ms": median}
    q = {"status": "PROJECTED", "projected_ms": mean}
    assert bi.target_verdict(m, q) == verdict


def test_the_one_second_target_allows_for_one_frame_at_the_largest_size():
    # decision D2a: one frame (17 ms) more or less at the largest size moves the projection by this much
    assert math.isclose(bi.frame_resolution(50_000, 150_000), 17.0 * 99.5)              # 1.69 s at the fast level
    assert math.isclose(bi.frame_resolution(200_000, 1_000_000), 17.0 * 12.25)          # 0.21 s at the critical level
    m = {"status": "PROJECTED", "projected_ms": 700.0}
    assert bi.target_verdict(m, m, 0.0) == "PROJECTED BELOW TARGET"
    assert bi.target_verdict(m, m, 208.25) == "PROJECTED BELOW TARGET"                  # 908 < 1000
    assert bi.target_verdict(m, m, 1691.5) == "INCONCLUSIVE"                             # 700 +- 1692 straddles 1 s
    hi = {"status": "PROJECTED", "projected_ms": 17_500.0}
    assert bi.target_verdict(hi, hi, 1691.5) == "PROJECTED ABOVE TARGET"


def test_the_warm_up_moves():
    # review O1: the first two moves of a fast page are slower; 3 warm-up moves under 0.5 s, else 1
    assert bi.warmups(155.0) == 3 and bi.warmups(499.9) == 3
    assert bi.warmups(500.0) == 1 and bi.warmups(1815.0) == 1 and bi.warmups(float("nan")) == 1


def test_one_slow_move_among_four_is_unsteady():
    # review C4: the MAD of [100, 101, 102, 300] is 1 %, but the mean is 51 % above the median
    s = bi.summary([100.0, 101.0, 102.0, 300.0])
    assert s["mad_ms"] == 1.0 and s["status"] == "INVALID" and "a slow move: 300.0 ms" in s["note"]
    assert bi.summary([15.0, 15.0, 15.0, 315.0])["status"] == "INVALID"
    assert bi.summary([15.0, 15.0, 15.0, 30.0])["status"] == "VALID"          # within one frame


def test_the_number_of_moves_falls_with_the_rows():
    # the Architect, 2026-12-01: 4 + 10^5/rows, rounded
    assert [bi.moves(n) for n in (50_000, 100_000, 150_000, 200_000, 600_000, 1_000_000, 10_000_000)] == \
        [6, 5, 5, 5, 4, 4, 4]
    assert bi.moves(10_000) == 14


def test_mean_median_and_mad():
    s = bi.summary([10.0, 11.0, 12.0, 13.0, 40.0])
    assert s["median_ms"] == 12.0 and s["mean_ms"] == 17.2 and s["mad_ms"] == 1.0 and s["n"] == 5


def test_a_steady_run_is_valid_and_an_unsteady_one_invalid():
    assert bi.summary([100.0, 104.0, 98.0, 110.0, 101.0])["status"] == "VALID"           # MAD 3 % of the median
    s = bi.summary([100.0, 160.0, 60.0, 140.0, 70.0])                                     # MAD 40 ms, 40 %
    assert s["status"] == "INVALID" and "MAD" in s["note"]


def test_a_spread_within_one_animation_frame_is_not_unsteady():
    assert bi.summary([20.0, 33.0, 20.0, 33.0, 26.0])["status"] == "VALID"     # MAD 7 ms: 27 % but within a frame
    # under 10 frames (170 ms) two frames are allowed (review of v0.2, C10): MAD 20 ms is steady, MAD 40 ms is not
    assert bi.summary([20.0, 60.0, 20.0, 60.0, 40.0])["status"] == "VALID"
    assert bi.summary([10.0, 90.0, 10.0, 90.0, 50.0])["status"] == "INVALID"


def test_a_move_not_drawn_again_makes_the_result_invalid():
    s = bi.summary([10.0, float("nan"), 11.0])
    assert s["status"] == "INVALID" and "without a time" in s["note"]


def test_not_slower_than_today():
    old = {"median_ms": 100.0, "mean_ms": 120.0}
    assert bi.not_slower({"median_ms": 99.0, "mean_ms": 160.0}, old)[0]           # 160 <= 1.2 * 120 + 20
    assert not bi.not_slower({"median_ms": 101.0, "mean_ms": 110.0}, old)[0]       # median slower
    assert not bi.not_slower({"median_ms": 90.0, "mean_ms": 165.0}, old)[0]        # mean slower


def test_a_plain_page_against_its_baseline():
    # median <= 1.2 x the baseline's median + one frame (17 ms)
    assert bi.plain_not_slower({"median_ms": 137.0}, {"median_ms": 100.0})[0]
    assert not bi.plain_not_slower({"median_ms": 137.5}, {"median_ms": 100.0})[0]
    assert bi.plain_not_slower({"median_ms": 32.0}, {"median_ms": 15.0})[0]       # one frame later: not a failure
    assert not bi.plain_not_slower({"median_ms": 65.0}, {"median_ms": 15.0})[0]   # the 50 ms delay of self-check S1


def test_the_results_file_and_its_two_baselines(tmp_path):
    f = tmp_path / "r.tsv"
    common = {"backend": "chromium", "case": "P", "rows": 200000, "measurement": "move", "machine": "alma2",
              "status": "VALID", "n": 20, "method": bi.METHOD, "run_status": "COMPLETE"}
    bi.append([{**common, "date": "1", "commit": "aaa", "baseline": "yes", "median_ms": 10.0, "mean_ms": 12.0},
               {**common, "date": "2", "commit": "bbb", "baseline": "no", "median_ms": 50.0, "mean_ms": 60.0},
               {**common, "date": "3", "commit": "ccc", "baseline": "yes", "median_ms": 11.0, "mean_ms": 13.0},
               {**common, "date": "4", "commit": "ddd", "baseline": "yes", "machine": "laptop",
                "median_ms": 1.0, "mean_ms": 1.0},
               {**common, "date": "5", "commit": "eee", "baseline": "yes", "run_status": "INCOMPLETE",
                "median_ms": 2.0, "mean_ms": 2.0},
               {**common, "date": "6", "commit": "fff", "baseline": "yes", "method": "move-v1", "median_ms": 3.0,
                "mean_ms": 3.0}], f)
    b = bi.baselines(bi.read(f), "alma2", "chromium", "P", 200000, "move")
    # never a branch run, another machine, an incomplete run or another method (review C5)
    assert b["first"]["commit"] == "aaa" and b["latest"]["commit"] == "ccc"
    assert bi.baselines(bi.read(f), "alma2", "node", "P", 200000, "move") == {}


def test_the_cpu_summary_names_the_functions_with_the_most_own_time():
    prof = {"nodes": [{"id": 1, "callFrame": {"functionName": "f", "url": "a/x.js", "lineNumber": 3}},
                      {"id": 2, "callFrame": {"functionName": "", "url": "a/y.js", "lineNumber": 9}}],
            "samples": [1, 1, 2], "timeDeltas": [1000, 3000, 1000]}
    top = bi.cpu_summary(prof)
    assert top[0][0].startswith("f x.js:3") and top[0][1] == 4.0 and top[1][0].startswith("(anonymous)")


def test_the_levels_and_their_sizes(monkeypatch):
    monkeypatch.delenv("RI_BENCHMARK_ROWS", raising=False)
    monkeypatch.delenv("RI_BENCHMARK_LEVEL", raising=False)
    assert bi.sizes() == [50_000, 100_000, 150_000] and bi.node_sizes() == bi.sizes()           # fast, the default
    monkeypatch.setenv("RI_BENCHMARK_LEVEL", "critical")
    assert bi.sizes() == [200_000, 600_000, 1_000_000] and bi.node_sizes() == [200_000]
    monkeypatch.setenv("RI_BENCHMARK_ROWS", "1e4,2e4")
    assert bi.sizes() == [10_000, 20_000] and bi.node_sizes() == [10_000, 20_000]
    monkeypatch.setenv("RI_BENCHMARK_LEVEL", "huge")
    monkeypatch.delenv("RI_BENCHMARK_ROWS")
    with pytest.raises(ValueError):
        bi.sizes()


def test_linearity_of_three_points():
    assert bi.linearity([(200_000, 700.0), (600_000, 1900.0), (1_000_000, 3200.0)])[0]       # 1950 expected
    assert not bi.linearity([(200_000, 700.0), (600_000, 1200.0), (1_000_000, 3200.0)])[0]   # far below the line
    assert bi.linearity([(50_000, 20.0), (100_000, 35.0), (150_000, 21.0)])[0]                # within one frame
    assert bi.linearity([(1, 1.0), (2, 2.0)]) == (True, "linearity not checked (fewer than 3 sizes)")


def test_a_results_file_of_the_first_runs_is_rewritten_with_the_new_columns(tmp_path):
    # the first alma2 baseline (2026-12-01) was written with median and p95 only: its lines stay, and stay baselines
    f = tmp_path / "r.tsv"
    old_columns = bi.TSV_COLUMNS[:bi.TSV_COLUMNS.index("note") + 1]
    f.write_text("\t".join(old_columns) + "\n" + "\t".join(
        {"date": "1", "commit": "aaa", "machine": "alma2", "baseline": "yes", "backend": "chromium", "case": "P",
         "rows": "50000", "measurement": "move", "n": "20", "median_ms": "15.3", "p95_ms": "18.0",
         "status": "VALID"}.get(c, "") for c in old_columns) + "\n")
    bi.append([{"date": "2", "commit": "bbb", "machine": "alma2", "baseline": "yes", "backend": "chromium",
                "case": "P", "rows": 50000, "measurement": "move", "n": 6, "median_ms": 15.0, "mean_ms": 16.0,
                "mad_ms": 1.0, "status": "VALID"}], f)
    rows = bi.read(f)
    assert f.read_text().splitlines()[0].split("\t") == bi.TSV_COLUMNS and len(rows) == 2
    assert rows[0]["p95_ms"] == "18.0" and rows[0]["mean_ms"] == "" and rows[1]["mean_ms"] == "16.0"
    # the lines of the first runs carry no method: they are history, never a baseline of today's method (review C5)
    assert bi.baselines(rows, "alma2", "chromium", "P", 50000, "move") == {}


def test_the_pages_of_a_run(monkeypatch):
    # review C8: at 10^7 rows today's grid only when named; N at every size since PHASE_5_3 stage 2 (step 3)
    monkeypatch.delenv("RI_BENCHMARK_CASES", raising=False)
    assert bi.case_skip("G", 1_000_000) is None and bi.case_skip("TXYZ", 10_000_000) is None
    assert "RI_BENCHMARK_CASES" in bi.case_skip("G", 10_000_000)
    assert bi.case_skip("N", 50_000) is None and bi.case_skip("N", 10_000_000) is None
    monkeypatch.setenv("RI_BENCHMARK_CASES", "G,TXY")
    assert bi.case_skip("G", 10_000_000) is None and bi.case_skip("P", 50_000).startswith("not among")


def _repo(tmp_path):
    """A small git repository with a production file, a test file, MLpipeline, and a master branch."""
    root = tmp_path / "repo"
    for f in ("RootInteractive/core.py", "RootInteractive/InteractiveDrawing/bokeh/headless/t.py",
              "RootInteractive/MLpipeline/m.py"):
        (root / f).parent.mkdir(parents=True, exist_ok=True)
        (root / f).write_text("x = 1\n")
    g = lambda *a: subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", *a], cwd=root, check=True,
                                  capture_output=True)
    g("init", "-q", "-b", "master")
    g("add", "-A")
    g("commit", "-q", "-m", "one")
    g("switch", "-q", "-c", "work")
    return root, g


def test_the_fingerprint_of_the_production_code(tmp_path):
    # review C1: never the fingerprint of an empty listing; "+dirty" for a production file changed on disk
    empty = hashlib.sha256(b"").hexdigest()[:12]
    root, g = _repo(tmp_path)
    first = bi.code_id(root)
    assert first != empty and len(first) == 12
    (root / "RootInteractive/InteractiveDrawing/bokeh/headless/t.py").write_text("x = 2\n")
    (root / "RootInteractive/MLpipeline/m.py").write_text("x = 2\n")
    assert bi.code_id(root) == first                                          # tests and MLpipeline: not production
    (root / "RootInteractive/new.py").write_text("y = 1\n")
    assert bi.code_id(root) == first + "+dirty" and bi.dirty(root) == ["RootInteractive/new.py"]
    (root / "RootInteractive/new.py").unlink()
    (root / "RootInteractive/core.py").write_text("x = 3\n")
    assert bi.code_id(root) == first + "+dirty"
    g("commit", "-q", "-am", "two")
    assert bi.code_id(root) not in (first, first + "+dirty") and not bi.dirty(root)
    with pytest.raises(RuntimeError):
        bi.code_id(tmp_path / "not_a_repository_here")


def test_the_real_fingerprint_is_not_the_empty_text():
    # the fingerprint of the alma2 evidence of v0.1 was the SHA-256 of an empty text (review C1, Claude21.RI's probe)
    assert bi.code_id() != hashlib.sha256(b"").hexdigest()[:12]


def test_only_masters_production_code_unchanged_on_disk_may_be_a_baseline(tmp_path, monkeypatch):
    root, g = _repo(tmp_path)
    (root / "RootInteractive/InteractiveDrawing/bokeh/headless/t.py").write_text("x = 2\n")
    g("commit", "-q", "-am", "a test changes")
    assert bi.equals_master(root)                                             # tests only: still master's code
    (root / "RootInteractive/core.py").write_text("x = 4\n")
    assert not bi.equals_master(root)                                         # uncommitted production change
    monkeypatch.setenv("RI_BENCHMARK_BASELINE", "1")
    monkeypatch.setenv("RI_BENCHMARK_MACHINE", "alma2")                       # a name, never a baseline
    monkeypatch.setattr(bi.socket, "gethostname", lambda: "laptop.example")
    assert bi.baseline_allowed(root) == (False, "the machine is laptop, not alma2")
    monkeypatch.setattr(bi.socket, "gethostname", lambda: "alma2.example")
    assert not bi.baseline_allowed(root)[0]                                   # the change on disk
    g("checkout", "-q", "--", "RootInteractive/core.py")
    assert bi.baseline_allowed(root)[0]
    g("commit", "-q", "--allow-empty", "-m", "empty")
    (root / "RootInteractive/core.py").write_text("x = 5\n")
    g("commit", "-q", "-am", "a production change")
    assert not bi.baseline_allowed(root)[0]                                   # committed, but not master's
    monkeypatch.setenv("RI_BENCHMARK_BASELINE", "0")
    assert bi.baseline_allowed(root) == (False, "RI_BENCHMARK_BASELINE is not 1")


def test_the_spread_is_checked_for_each_slider_position():
    # the template's moves back to the full range (R0) take longer than those to the middle range (R1): two states
    times = [330.0, 470.0, 336.0, 522.0, 342.0, 530.0]
    positions = ["R1", "R0", "R1", "R0", "R1", "R0"]
    assert bi.summary(times)["status"] == "INVALID"                       # mixed: MAD 18 % of the median
    s = bi.summary(times, positions)
    # the median is the average of the positions' medians (R0 522, R1 336): an odd number of moves cannot tip it
    assert s["status"] == "VALID" and s["median_ms"] == 429.0 and math.isclose(s["mean_ms"], (336 + 1522 / 3) / 2)
    assert s["by_position"]["R0"]["median"] == 522.0 and "R1 median 336.0 ms" in s["note"]
    odd = bi.summary([479.0, 231.0, 535.0, 267.0, 495.0], ["R0", "R1", "R0", "R1", "R0"])     # alma2-like, 5 moves
    assert odd["status"] == "VALID" and odd["median_ms"] == (495.0 + 249.0) / 2
    bad = bi.summary([330.0, 470.0, 336.0, 300.0, 342.0, 700.0], positions)             # R0: 700 ms, 230 from 470
    assert bad["status"] == "INVALID" and "an extreme move" in bad["note"]


def test_two_moves_to_a_position_do_not_decide_alone():
    # alma2, 2026-12-02, the template's 3-D tab at 1.5*10^5 rows: R0 steady, the 2 moves to R1 about 120 ms apart; the
    # MAD of those 2 alone was 16 % and failed the series. Over all moves, each from its position's median: 1 %
    times = [385.6, 326.8, 385.6, 450.8, 386.0]
    positions = ["R0", "R1", "R0", "R1", "R0"]
    s = bi.summary(times, positions)
    assert s["status"] == "VALID" and s["mad_ms"] < 0.05 * s["median_ms"]
    # a real spike in a pair is still caught: 1000 ms against 389, more than half the median away
    assert bi.summary([385.6, 389.0, 385.6, 1000.0, 386.0], positions)["status"] == "INVALID"


def test_two_frames_of_spread_for_a_move_under_ten_frames():
    # review of v0.2, C10: alma2, the plain profile at 10^6 rows (critical level), the four archived moves R0/R1/R0/R1
    times, positions = [93.6, 69.0, 155.0, 81.1], ["R0", "R1", "R0", "R1"]
    s = bi.summary(times, positions)
    assert math.isclose(s["median_ms"], 99.675) and math.isclose(s["mad_ms"], 18.375)
    assert s["status"] == "VALID"                                             # 18.4 ms > 1 frame, < 2 frames
    assert bi.mad_floor(99.675) == 2 * bi.FRAME_MS and bi.mad_floor(170.0) == bi.FRAME_MS
    # a stall is still caught: 400 ms against 93.6 is more than half the median from its position's median
    assert bi.summary([93.6, 69.0, 400.0, 81.1], positions)["status"] == "INVALID"
    # from 10 frames on, one frame stays the floor: a MAD of 30 ms at a median of 180 ms (17 %) is unsteady, although
    # it is under two frames
    assert bi.summary([150.0, 150.0, 210.0, 210.0], positions)["status"] == "INVALID"


def test_a_complete_run_measured_every_expected_page_and_size(monkeypatch):
    # review of v0.2, C11: the set a run must contain before it may become a baseline
    monkeypatch.delenv("RI_BENCHMARK_CASES", raising=False)
    want = bi.expected_results(["G", "P", "N"], [50_000, 100_000], [50_000])
    assert ("chromium", "G", 100_000, "move") in want and ("node", "P", 50_000, "first") in want
    assert ("node", "G", 100_000, "move") not in want                         # Node only at its sizes
    assert ("chromium", "N", 100_000, "move") in want and ("node", "N", 50_000, "first") in want   # N since stage 2
    assert len(want) == 3 * 2 * 3 + 3 * 1 * 2
    assert not any(c == "G" for _, c, _, _ in bi.expected_results(["G"], [10_000_000], []))   # G skipped at 10^7


# ------------------------------------------- PHASE_5_3 stage 2, step 3, part 12: N's numbers, the data compressed
# The Architect's decisions of 2026-12-07: the pages may send their data compressed, as on his real pages (about one
# byte per value): G, P and N every float column relative 8 bits; the template T its four variables A, B, C, D in
# absolute steps of their range / 256, the products and the weights relative 8 bits. Integer columns are never
# rounded (RootInteractive's rule since PHASE_5 Batch 2A).
RELATIVE8 = [("relative", 8), ("code", 0), ("zip", 0), ("base64", 0)]
LOSSLESS = [("code", 0), ("zip", 0), ("base64", 0)]


def _first_rule(rules, column):
    """The actions RootInteractive's compressCDSPipe gives a column: those of the first rule whose regular expression
    matches its name (re.match); None if no rule matches (the column would not be sent)."""
    for regex, actions in rules:
        if re.match(regex, column):
            return list(actions)
    return None


def test_the_numbers_of_every_grid_page_are_checked():
    # part 11 measured N but compared only G's and P's numbers with numpy: the check named the two cases
    assert bi.NUMBER_CHECKED == ("G", "P", "N")
    src = (Path(__file__).parent / "test_headless_benchmark_interaction.py").read_text(encoding="utf-8")
    call = src.index("bad = _check_numbers(")
    guard = src[src.rindex("\n", 0, src.rindex("if ", 0, call)):call]
    assert "if case in bi.NUMBER_CHECKED:" in guard, guard


def test_the_self_checks_run_at_a_small_size_at_every_level():
    # at the 10^7 level the self-checks loaded the template at 10^7 rows (1.47 GB, more than the browser can read)
    assert bi.SELF_CHECK_ROWS == min(bi.LEVELS["fast"])
    src = (Path(__file__).parent / "test_headless_benchmark_interaction.py").read_text(encoding="utf-8")
    body = src[src.index("def test_self_checks_the_benchmark_can_fail"):]
    assert "rows = min(min(ROWS), bi.SELF_CHECK_ROWS)" in body[:body.index("_open_shown(")]


def test_the_compression_option(monkeypatch):
    monkeypatch.delenv("RI_BENCHMARK_COMPRESSION", raising=False)
    assert bi.compression() == "none" and bi.method() == bi.METHOD      # the default: as before, same baselines
    monkeypatch.setenv("RI_BENCHMARK_COMPRESSION", "lossy8")
    assert bi.compression() == "lossy8"
    assert bi.method().startswith(bi.METHOD) and bi.method() != bi.METHOD and "lossy8" in bi.method()
    monkeypatch.setenv("RI_BENCHMARK_COMPRESSION", "zip")
    with pytest.raises(ValueError, match="RI_BENCHMARK_COMPRESSION"):
        bi.compression()


def test_a_compressed_run_never_uses_the_baselines_of_an_uncompressed_one(tmp_path, monkeypatch):
    monkeypatch.setenv("RI_BENCHMARK_COMPRESSION", "lossy8")
    f = tmp_path / "r.tsv"
    common = {"backend": "chromium", "case": "P", "rows": 200000, "measurement": "move", "machine": "alma2",
              "status": "VALID", "n": 4, "run_status": "COMPLETE", "baseline": "yes", "median_ms": 10.0}
    bi.append([{**common, "date": "1", "commit": "aaa", "method": bi.METHOD},
               {**common, "date": "2", "commit": "bbb", "method": bi.method()}], f)
    assert bi.baselines(bi.read(f), "alma2", "chromium", "P", 200000, "move", bi.method())["first"]["commit"] == "bbb"
    assert bi.baselines(bi.read(f), "alma2", "chromium", "P", 200000, "move")["latest"]["commit"] == "aaa"
    src = (Path(__file__).parent / "test_headless_benchmark_interaction.py").read_text(encoding="utf-8")
    assert "bi.METHOD" not in src            # the run writes, prints and looks up its own method


@pytest.mark.parametrize("case", ["G", "P", "N"])
def test_the_grid_pages_send_every_float_column_relative_8_bits(case):
    assert bp.array_compression(case, "none") is None
    rules = bp.array_compression(case, "lossy8")
    for column in ["fFt0Occ", "qMaxExpR0", "fCutVar", "fHadronicRate", "aTgl", "mdEdxExp", "w_3_4", "cell"]:
        assert _first_rule(rules, column) == RELATIVE8, column


def test_the_template_sends_its_variables_in_absolute_steps_and_products_and_weights_relative():
    from .dashboards import invariance_dashboards as inv
    df = inv.weights_table(2000)
    assert bp.array_compression("T", "none", df) is None
    rules = bp.array_compression("T", "lossy8", df)
    for c in "ABCD":
        step = (float(df[c].max()) - float(df[c].min())) / 256
        assert step > 0 and _first_rule(rules, c) == [("delta", step)] + LOSSLESS, c
    for c in ["A*B", "B*A", "A+B", "B+A", "W", "W1", "W2", "Wsel", "A>8", "A<=8"]:
        assert _first_rule(rules, c) == RELATIVE8, c
    for c in ["cat", "cat.factor()", "DDC.factor()", "DDC", "AB", "Wx"]:
        assert _first_rule(rules, c) == LOSSLESS, c
    with pytest.raises(ValueError, match="compression"):
        bp.array_compression("T", "lossy4", df)


def test_the_numbers_are_checked_against_the_values_the_page_receives():
    from RootInteractive.Tools.compressArray import roundRelativeBinary
    df = bp.add_weights(bp.grid_table(3000))
    assert bp.grid_table_as_sent(df, "none") is df
    sent = bp.grid_table_as_sent(df, "lossy8")
    assert list(sent.columns) == list(df.columns)
    for c in df.columns:
        a, b = df[c].to_numpy(), sent[c].to_numpy()
        if a.dtype.kind == "f":
            assert b.dtype == a.dtype and np.array_equal(b, roundRelativeBinary(a, 8)), c
            assert not np.array_equal(a, b), c                    # really rounded
        else:                                                     # codes and 0/1 weights: never rounded
            assert np.array_equal(a, b), c
    assert np.array_equal(df["fCutVar"].to_numpy(), bp.grid_table(3000)["fCutVar"].to_numpy())   # input untouched


def _sent_columns(page):
    """{column: actionArray} of every compressed column of the page's document (Bokeh's JSON in the page)."""
    import html as html_
    import json
    text = page.read_text(encoding="utf-8")
    m = re.search(r'<script type="application/json" id="[^"]*">\s*(.*?)\s*</script>', text, re.S)
    found = {}

    def walk(o):
        if isinstance(o, dict):
            if o.get("name") == "CDSCompress" and "attributes" in o:
                data = o["attributes"].get("inputData")
                entries = data.get("entries") if isinstance(data, dict) and "entries" in data else (data or {}).items()
                for k, v in entries:
                    acts = v["entries"] if isinstance(v, dict) and "entries" in v else v.items()
                    acts = dict(acts)["actionArray"]
                    found[k] = [tuple(a) if isinstance(a, list) else a for a in acts]
            for v in o.values():
                walk(v)
        elif isinstance(o, list):
            for v in o:
                walk(v)
    walk(json.loads(html_.unescape(m.group(1))))
    return found


@pytest.mark.parametrize("case", ["G", "N", "T"])
def test_a_compressed_page_sends_each_column_as_decided(case, tmp_path):
    info = bp.build_page(case, tmp_path / f"{case}.html", 3000, compression="lossy8")
    assert info["compression"] == "lossy8"
    sent = _sent_columns(tmp_path / f"{case}.html")
    assert sent, "no compressed column on the page"
    from .dashboards import invariance_dashboards as inv
    rules = bp.array_compression(case, "lossy8", inv.weights_table(3000) if case == "T" else None)
    for column, actions in sent.items():
        want = [tuple(a) for a in _first_rule(rules, column)]
        if column in ("cat", "cat.factor()", "DDC.factor()") or column.startswith("w_"):
            want = [a for a in want if a[0] != "relative"]        # integers: never rounded (Batch 2A, B7)
        assert actions == want, (column, actions)
    if case == "T":
        assert {"A", "B", "C", "D", "A*B", "W", "Wsel"} <= set(sent)
    else:
        assert {"fFt0Occ", "qMaxExpR0", "fCutVar"} <= set(sent)
