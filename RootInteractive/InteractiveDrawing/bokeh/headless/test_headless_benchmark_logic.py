"""The arithmetic and the rules of the interaction benchmark (PHASE_5_3 stage 0), without a browser.

In plain words: the benchmark's numbers are only useful if its rules are right. These tests check, on given numbers:
the projection to 10^7 rows and its INCONCLUSIVE cases (review condition C2), the stability rule that turns an
unsteady run into INVALID (C4), the two baselines (C3: the first ever and the latest, alma2 and master's code only),
the gates "not slower than today" (T1) and "pages without a grid not slower than the baseline", and the results file.
"""
import math

import pytest

from .dashboards import benchmark_interaction as bi

pytestmark = [pytest.mark.layer("unit"), pytest.mark.backend("python"), pytest.mark.headless_unit]


def test_the_projection_is_the_straight_line_through_the_two_sizes():
    p = bi.extrapolate(100.0, 200_000, 300.0, 1_000_000)
    assert math.isclose(p["projected_ms"], 12.25 * 300 - 11.25 * 100)          # the review's formula
    assert math.isclose(p["b_ms_per_row"], 200 / 800_000) and math.isclose(p["a_ms"], 50.0)
    assert p["status"] == "PROJECTED"


def test_a_projection_without_a_positive_slope_is_inconclusive():
    assert bi.extrapolate(300.0, 200_000, 300.0, 1_000_000)["status"] == "INCONCLUSIVE"
    assert bi.extrapolate(300.0, 200_000, 200.0, 1_000_000)["status"] == "INCONCLUSIVE"


@pytest.mark.parametrize("median, p95, verdict", [
    (800, 900, "PROJECTED BELOW TARGET"), (1100, 1300, "PROJECTED ABOVE TARGET"), (900, 1100, "INCONCLUSIVE")])
def test_the_one_second_target_is_judged_on_both_projections(median, p95, verdict):
    m = {"status": "PROJECTED", "projected_ms": median}
    q = {"status": "PROJECTED", "projected_ms": p95}
    assert bi.target_verdict(m, q) == verdict


def test_a_steady_run_is_valid_and_an_unsteady_one_invalid():
    assert bi.summary([100.0] * 10 + [104.0] * 10)["status"] == "VALID"
    s = bi.summary([100.0] * 10 + [130.0] * 10)
    assert s["status"] == "INVALID" and "spread" in s["note"]


def test_a_difference_within_one_animation_frame_is_not_unsteady():
    assert bi.summary([20.0] * 10 + [33.0] * 10)["status"] == "VALID"      # 65 % but 13 ms: less than one frame
    assert bi.summary([20.0] * 10 + [40.0] * 10)["status"] == "INVALID"    # 20 ms: more than one frame


def test_a_move_not_drawn_again_makes_the_result_invalid():
    s = bi.summary([10.0, float("nan"), 11.0])
    assert s["status"] == "INVALID" and "not drawn again" in s["note"]


def test_median_and_95th_percentile():
    s = bi.summary(list(range(1, 21)))
    assert s["median_ms"] == 10.5 and s["p95_ms"] == 19


def test_not_slower_than_today():
    old = {"median_ms": 100.0, "p95_ms": 120.0}
    assert bi.not_slower({"median_ms": 99.0, "p95_ms": 160.0}, old)[0]           # 160 <= 1.2 * 120 + 20
    assert not bi.not_slower({"median_ms": 101.0, "p95_ms": 110.0}, old)[0]       # median slower
    assert not bi.not_slower({"median_ms": 90.0, "p95_ms": 165.0}, old)[0]        # p95 slower


def test_a_plain_page_against_its_baseline():
    assert bi.plain_not_slower({"p95_ms": 120.0}, {"p95_ms": 100.0})[0]
    assert not bi.plain_not_slower({"p95_ms": 121.0}, {"p95_ms": 100.0})[0]


def test_the_results_file_and_its_two_baselines(tmp_path):
    f = tmp_path / "r.tsv"
    common = {"backend": "chromium", "case": "P", "rows": 200000, "measurement": "move", "machine": "alma2",
              "status": "VALID", "n": 20}
    bi.append([{**common, "date": "1", "commit": "aaa", "baseline": "yes", "median_ms": 10.0, "p95_ms": 12.0},
               {**common, "date": "2", "commit": "bbb", "baseline": "no", "median_ms": 50.0, "p95_ms": 60.0},
               {**common, "date": "3", "commit": "ccc", "baseline": "yes", "median_ms": 11.0, "p95_ms": 13.0},
               {**common, "date": "4", "commit": "ddd", "baseline": "yes", "machine": "laptop",
                "median_ms": 1.0, "p95_ms": 1.0}], f)
    b = bi.baselines(bi.read(f), "alma2", "chromium", "P", 200000, "move")
    assert b["first"]["commit"] == "aaa" and b["latest"]["commit"] == "ccc"      # never a branch run, never another machine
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
