"""PHASE_5 group 8: the end of every invariance test must not hide a second failure (Claude10.RI, 2026-11-25).

In plain words: the twenty tests of each invariance dashboard share one page (dashboards/invariance_driver.py). At
the end of every test, `Page.case` sets every control back and checks the page. Two holes were found by the PHASE_5
closure audit (its findings C2 and C4):
- **H1:** when a test meets its registered defect (a strict expected failure), a second, unrelated problem found at
  the end of the test (a new page error, an array that does not come back) was only noted, and the test was still
  reported as the expected failure. A new defect could hide behind an old one.
- **H2:** the end of a test compared the page's arrays only, not its controls: a control left at another value (a
  tab, a list) went unnoticed as long as the arrays were the same.

Both are fixed in group 8: a problem at the end of a test that met its registered defect makes it an ordinary failure
unless the defect explains it (`KnownDefect.explains`, exact patterns), and the end of a test reads back every control
of the page, listed or not, hidden tabs included.

These tests run the real `Page.case` and `Page.restore` on a page without a browser: a small stand-in keeps the
controls, the arrays and the errors, and can be told to keep one control from going back (as a broken restore
would). The same two checks run on the live D1 page in test_headless_invariance_template.py (tests H1 and H2).

Words used: a **strict expected failure** fails with exactly its registered defect (the exception KnownDefect)
until the defect is fixed; any other failure is an **ordinary failure**.
"""
from __future__ import annotations

import pytest

from .dashboards import invariance_driver as drv

# fixed in PHASE_5 group 8 (Page.case and Page.restore); the exact results of the two holes are now regression checks
HARNESS_H1 = ("HARNESS-H1 (group 8, audit finding C2): a test that met its registered defect is still reported as "
              "that expected failure when the end of the test finds a second, unrelated problem")
HARNESS_H2 = ("HARNESS-H2 (group 8, audit finding C4): the end of a test does not read the controls back; a control "
              "left at another value passes when the arrays are the same")

LOAD = {("range", "A"): [0.5, 18.5], ("list", "cat"): ["0", "1", "2", "3"], ("tabs", "Invariances"): 0,
        ("off", 0): True}


class StandIn(drv.Page):
    """A page without a browser for `Page.case` and `Page.restore`: listed controls, one more control the tests do not
    list (a select of another tab), arrays that follow the controls, and page errors."""

    def __init__(self, sticky=()):
        self.kinds, self.controls = {}, list(LOAD)
        self.state = {k: (list(v) if isinstance(v, list) else v) for k, v in LOAD.items()}
        self.unlisted = {"p1": ["Select yAxisTransform", None]}    # a control of the page no test lists
        self.sticky = set(sticky)                                  # controls a broken restore does not set back
        self.errors, self.notes, self.expected_notes, self.timings = [], [], [], []
        self.test, self.reopened = "load", 0
        self.at_load = self.values()
        self.widgets_at_load = self.widget_state()
        self.fingerprint_spec = {}
        self.fingerprint_at_load = self.fingerprint()

    # what the real page reads from Chromium
    def values(self):
        return {k: (list(v) if isinstance(v, list) else v) for k, v in self.state.items()}

    def widget_state(self):
        out = {f"{kind} {key}": [f"{kind} {key}", list(v) if isinstance(v, list) else v] for (kind, key), v in self.state.items()}
        out.update({k: list(v) for k, v in self.unlisted.items()})
        return out

    def fingerprint(self):
        # the arrays depend on the cuts only (as on the page: a tab or a select of another tab changes no array)
        return {"mask": repr((self.state[("range", "A")], self.state[("list", "cat")], self.state[("off", 0)]))}

    def apply(self, label, changes):
        for kind, key, value in changes:
            if label == "restore" and (kind, key) in self.sticky:
                continue
            self.state[(kind, key)] = value
        return {"settled": True, "ms": 0.0}

    def reopen(self):
        # as the real page (Page._open): a page opened again starts a new, empty list of page errors (group 8 revision
        # 1, review finding G8-F1 / P2-1: the stand-in kept its list, so the unit tests could not see the lost errors)
        self.reopened += 1
        self.errors = []
        self.state = {k: (list(v) if isinstance(v, list) else v) for k, v in LOAD.items()}
        self.unlisted = {"p1": ["Select yAxisTransform", None]}


def _outcome(page, body):
    """Run `body(page)` inside `page.case`; return what came out of the case: None, or the exception."""
    try:
        with page.case("the test"):
            body(page)
    except BaseException as exc:                                  # noqa: B902 - the outcome is what is tested
        return exc
    return None


def _registered(page):
    raise drv.KnownDefect("XX-D1 (a registered defect, for this test)")


# ------------------------------------------------------------------ H1: a registered defect and a second problem
@pytest.mark.headless_unit
def test_h1_a_registered_defect_and_a_new_page_error_is_an_ordinary_failure():
    """The test meets its registered defect, and the page also logged a new, unrelated error: an ordinary failure,
    which names the error."""
    def body(p):
        p.errors.append("pageerror: TypeError: an unrelated new error")
        _registered(p)
    out = _outcome(StandIn(), body)
    drv.regression(isinstance(out, drv.KnownDefect), HARNESS_H1 + "; here the new page error")
    assert isinstance(out, AssertionError), f"the case gave {out!r}, an ordinary failure was expected"
    assert "an unrelated new error" in str(out), str(out)


@pytest.mark.headless_unit
def test_h1_a_registered_defect_and_an_array_that_does_not_come_back_is_an_ordinary_failure():
    """The test meets its registered defect, and a cut does not go back at the end (a broken restore): the arrays
    differ from those at load. An ordinary failure, which names the array."""
    def body(p):
        p.apply("cut", [["range", "A", [3.0, 9.0]]])
        _registered(p)
    out = _outcome(StandIn(sticky={("range", "A")}), body)
    drv.regression(isinstance(out, drv.KnownDefect), HARNESS_H1 + "; here the array mask")
    assert isinstance(out, AssertionError), f"the case gave {out!r}, an ordinary failure was expected"
    assert "mask" in str(out), str(out)


@pytest.mark.headless_unit
def test_control_h1_a_registered_defect_alone_stays_the_expected_failure():
    """Control: the registered defect and nothing else is the expected failure, KnownDefect itself; the page is clean,
    so it is not opened again."""
    page = StandIn()
    out = _outcome(page, _registered)
    assert type(out) is drv.KnownDefect, repr(out)
    assert page.reopened == 0 and page.notes == []


@pytest.mark.headless_unit
def test_control_h1_an_ordinary_failure_with_a_second_problem_stays_that_failure():
    """Control: an ordinary failure with a second problem is raised as it is; the second problem is kept for the last
    test of the page (`notes`)."""
    def body(p):
        p.errors.append("pageerror: TypeError: an unrelated new error")
        raise AssertionError("an ordinary wrong value")
    page = StandIn()
    out = _outcome(page, body)
    assert type(out) is AssertionError and "an ordinary wrong value" in str(out)
    assert any("an unrelated new error" in n for n in page.notes), page.notes


# ------------------------------------------------------------------ H2: the controls read back at the end
@pytest.mark.headless_unit
def test_h2_a_tab_that_does_not_come_back_fails_the_test():
    """A tab is clicked (index 2) and a broken restore leaves it there; the arrays are those at load (a tab changes no
    array). The test fails and names the tab."""
    def body(p):
        p.apply("tab", [["tabs", "Invariances", 2]])
    page = StandIn(sticky={("tabs", "Invariances")})
    out = _outcome(page, body)
    drv.regression(out is None and page.values()[("tabs", "Invariances")] == 2, HARNESS_H2 + "; here a tab at 2")
    assert isinstance(out, AssertionError) and "Invariances" in str(out), repr(out)


@pytest.mark.headless_unit
def test_h2_a_control_no_test_lists_that_changed_fails_the_test():
    """A test changes a control of the page that the module does not list (so the restore cannot set it back): the
    test fails and names the control, instead of leaving it changed for the next tests."""
    def body(p):
        p.unlisted["p1"][1] = "log"
    page = StandIn()
    out = _outcome(page, body)
    drv.regression(out is None, HARNESS_H2 + "; here a control no test lists")
    assert isinstance(out, AssertionError) and "yAxisTransform" in str(out), repr(out)


@pytest.mark.headless_unit
def test_control_h2_controls_that_come_back_pass():
    """Control: every control changed and set back by the restore: no failure, the page is not opened again."""
    def body(p):
        p.apply("change", [["range", "A", [3.0, 9.0]], ["list", "cat", ["1"]], ["tabs", "Invariances", 2],
                           ["off", 0, False]])
    page = StandIn()
    assert _outcome(page, body) is None
    assert page.values() == page.at_load and page.reopened == 0


@pytest.mark.headless_unit
def test_h1_a_problem_the_registered_defect_explains_keeps_the_expected_failure():
    """A registered defect may name what it leaves itself at the end of the test (`explains`, regular expressions):
    an array that does not come back because of that defect keeps the expected failure (the page is then opened
    again)."""
    page = StandIn()
    out = _outcome(page, _leaves_the_selection_wrong)
    assert type(out) is drv.KnownDefect, repr(out)
    assert page.reopened == 1, "precondition: the page left different is opened again"
    assert any("explained by the registered defect" in n for n in page.expected_notes), page.expected_notes


def _leaves_the_selection_wrong(p):
    p.apply("cut", [["range", "A", [3.0, 9.0]]])
    p.fingerprint = lambda: {"mask": "the selection the defect left"}    # every control comes back, not the rows
    raise drv.KnownDefect("XX-D1 (a registered defect that leaves the selection wrong)", explains=[r"^array mask$"])


HARNESS_H3 = ("HARNESS-H3 (group 8 revision 1, review findings G8-F1 and P2-1): when the end of a test opens the page "
              "again, the page errors the test produced are lost (the page opened again starts a new, empty list), so a "
              "new error next to a registered defect that explains the page left different stays hidden")


@pytest.mark.headless_unit
@pytest.mark.xfail(strict=True, raises=drv.KnownDefect, reason=HARNESS_H3)
def test_h3_a_new_page_error_is_reported_when_the_page_is_opened_again():
    """The test throws a new, unrelated page error, then meets its registered defect, which explains the one array it
    leaves different; the page is opened again. The test must be an ordinary failure that names the new error; the
    array the defect explains is not named as a second problem."""
    def body(p):
        p.errors.append("pageerror: TypeError: an unrelated new error")
        _leaves_the_selection_wrong(p)
    page = StandIn()
    out = _outcome(page, body)
    assert page.reopened == 1, "precondition: the page left different is opened again"
    drv.known_defect(type(out) is drv.KnownDefect, HARNESS_H3 + "; here on the stand-in page")
    assert type(out) is AssertionError and "an unrelated new error" in str(out), repr(out)
    assert "mask" not in str(out).split("also found")[1].split("The registered defect")[0], str(out)


@pytest.mark.headless_unit
@pytest.mark.xfail(strict=True, raises=drv.KnownDefect, reason=HARNESS_H3)
def test_h3_an_ordinary_failure_on_a_page_opened_again_still_names_its_page_errors():
    """A test that leaves the page different without a registered defect fails; its message also names the page
    errors the test produced, although the page is opened again (review finding P2-1, case 3)."""
    def body(p):
        p.errors.append("pageerror: TypeError: an unrelated new error")
        p.apply("cut", [["range", "A", [3.0, 9.0]]])
        p.fingerprint = lambda: {"mask": "a selection left wrong"}
    page = StandIn()
    out = _outcome(page, body)
    assert page.reopened == 1 and isinstance(out, AssertionError), repr(out)
    drv.known_defect("an unrelated new error" not in str(out), HARNESS_H3 + "; here an ordinary failure, no error named")
    assert "an unrelated new error" in str(out), str(out)
