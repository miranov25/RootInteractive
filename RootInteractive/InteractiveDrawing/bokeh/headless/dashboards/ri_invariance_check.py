"""PHASE_5_4 iteration 2a: check the invariants of any RootInteractive page with statistics, from the command line
(Claude10.RI, 2026-12-18; combined proposal v0.1, decision D-1 a: a test tool, nothing shipped in the pages).

In plain words: the page is opened in a private Chromium (the pinned local Bokeh files, no network), every control
that has a popup is found through the page's statistics model, and for each one the sweep of invariance_sweep.py runs
twice: with every other control off ("isolated") and with the page as it opened ("as opened"). It checks that the
states of each popup split the rows and every histogram exactly (inside + outside + only missing = off; on + ¬ = off),
that each state was really applied, that other tables do not change, that the page's own self-check finds nothing,
and that going back restores every row and bin. At the end every control is set back; a page that does not come back
is reported.

What it cannot do: without reference data, a page that is consistent can still be wrong in the same way in every
state. A pass here is not a proof of correct results; the tests of page D4 compare with numpy for that.

    python -m RootInteractive.InteractiveDrawing.bokeh.headless.dashboards.ri_invariance_check page.html [page2.html]
        [--controls a,b] [--modes isolated,as-opened] [--json report.json]

Each check is reported as pass, fail, trivial (a part is empty: nothing proven) or not applicable. Exit code: 0 when
nothing failed; 1 when a check failed, a control could not be swept, or the page did not come back; 2 when the page
has no statistics model or no control with a popup, or the request cannot be done (no mode, an unknown mode, a control
that is not on the page): nothing could be checked, never a success.

Iteration 2c (review item 2C-13): a request the command cannot do is refused by name (before, no mode passed with no
check, an unknown mode was taken as "as opened", an unknown control was left out silently). The report says its
scope: what was requested and swept, which arrays were checked when the page was set back (the statistics model's
view and every 1-D histogram found), and what the command does not cover.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import invariance_compare as C
from . import invariance_driver as drv
from . import invariance_sweep as SW

DISCOVER_JS = r"""() => {
  const st = window.__riH.models().filter(m => m.type === 'RIStatistics');
  if (st.length !== 1) return {error: st.length + ' statistics models (one expected)'};
  const s = st[0], doc = Bokeh.documents[0];
  const controls = s.control_names.map((c, k) => {
    const p = s.popups[k] ? doc.get_model_by_id(s.popups[k]) : null;
    return {name: c, table: s.table_names[s.control_tables[k]], popup: p ? p.name : null, label: p ? p.label : null,
            states: p ? p.menu.filter(e => e != null).map(e => Array.isArray(e) ? e[1] : e) : []} });
  // the table of each 1-D histogram: the first table whose filters read its source (or the source that source reads)
  const tableSources = s.intersections.map(id => { const x = doc.get_model_by_id(id); const ids = new Set();
    for (const f of (x ? x.filters : [])) for (let m = f.source; m != null; m = m.source) ids.add(m.id);
    return ids });
  const tableOf = h => { for (let m = h.source; m != null; m = m.source) { const k = tableSources.findIndex(ids => ids.has(m.id));
    if (k >= 0) return s.table_names[k] } return null };
  const hists = window.__riH.models().filter(m => m.type === 'HistogramCDS' && m.name).map(m => [m.name, tableOf(m)]);
  return {controls, hists, tables: s.table_names} }"""


MODES = ("isolated", "as opened")
# what the command does not check (reported with every result, so that a pass is not read as more than it is)
NOT_COVERED = ("profiles (their entries, means and widths are not swept)",
               "N-dimensional histograms (only the 1-D histograms are found and checked)",
               "relations between tables (a joined view, a parent cut acting on a child table)",
               "weighted sums whose exact addition is not guaranteed (non-dyadic weights): compared bit for bit as counts",
               "correctness against a reference: without one, a page wrong in the same way in every state passes")


def check_request(modes, only=None) -> None:
    """Iteration 2c (2C-13): a request that cannot be done is refused before any work, by name."""
    modes = list(modes or ())
    if not modes:
        raise ValueError("no mode requested: give one or more of " + ", ".join(repr(m) for m in MODES))
    unknown = [m for m in modes if m not in MODES]
    if unknown:
        raise ValueError(f"unknown mode {', '.join(repr(m) for m in unknown)}: the modes are " + ", ".join(repr(m) for m in MODES))
    if only is not None and any(not c for c in only):
        raise ValueError("an empty control name was requested")


class _Session:
    def __init__(self, browser):
        self.browser = browser


def check_page(session, html: Path, only=None, modes=("isolated", "as opened"), out_dir: Path = None,
               before_js: str = None) -> dict:
    """Sweep every control with a popup of `html`; returns {"controls": {...}, "failed": n, "trivial": n, ...}.
    `before_js`: a function run in the page once it is open (the tests use it to put a fault into the page)."""
    check_request(modes, only)
    out_dir = Path(out_dir or Path(html).parent)
    page = drv.Page(session, Path(html), {}, [], fingerprint_spec={"ri": True}, probes=[], out_dir=out_dir)
    if before_js:
        page.pg.evaluate(before_js)
    report = {"page": str(html), "controls": {}, "failed": 0, "trivial": 0, "passed": 0, "not_applicable": 0,
              "errors": [], "restored": None,
              "scope": {"requested": {"controls": list(only) if only else "every control with a popup",
                                      "modes": list(modes)},
                        "swept": [], "restored": [], "not_covered": list(NOT_COVERED)}}
    try:
        found = page.pg.evaluate(DISCOVER_JS)
        if "error" in found:
            report["errors"].append(found["error"])
            report["status"] = "nothing checked"
            return report
        if only:
            absent = [c for c in only if c not in {x["name"] for x in found["controls"] if x["popup"]}]
            if absent:
                raise ValueError(f"control {', '.join(repr(c) for c in absent)} is not on the page (or has no popup); the "
                                 f"controls with a popup: {[x['name'] for x in found['controls'] if x['popup']]}")
        controls = [c for c in found["controls"] if c["popup"] and (not only or c["name"] in only)]
        if not controls:
            report["errors"].append("no control with a popup")
            report["status"] = "nothing checked"
            return report
        page.controls = [("popup", c["name"]) for c in found["controls"] if c["popup"]]
        hists = [h for h, _t in found["hists"]]
        # iteration 2c (2C-13): the histograms checked are part of the state that must come back
        page.fingerprint_spec = {"ri": True, "hist1": [[h, []] for h in hists]}
        page.at_load = page.values()
        page.widgets_at_load = page.widget_state()
        page.fingerprint_at_load = page.fingerprint()
        report["scope"]["restored"] = ["the statistics model's view (rows, controls, lines, selection table)"] + \
            [f"histogram {h}" for h in hists]
        hist_tables = {h: t for h, t in found["hists"]}
        for c in controls:
            for mode in modes:
                where = f"{c['name']} ({mode})"
                try:
                    if mode == "isolated":
                        page.apply(f"{where}: others off", [["popup", o["name"], "off"] for o in found["controls"]
                                                             if o["popup"] and o["name"] != c["name"]])
                    else:
                        page.apply(f"{where}: as opened", [["popup", k, v] for (_kind, k), v in page.at_load.items()])
                    res = SW.sweep(page, c["name"], c["table"], c["states"], mode, hists, (),
                                   may_be_empty=c["states"], back_state=page.at_load[("popup", c["name"])],
                                   hist_tables=hist_tables)
                    # without a reference an empty part is reported (trivial: nothing proven), not failed
                    res.ledger.trivial_allowed = [r.name for r in res.ledger.results if r.kind == C.TRIVIAL]
                    counts = res.ledger.counts()
                    report["controls"][where] = {"counts": counts, "parts": res.sizes(c["table"]),
                                                 "problems": res.ledger.problems()}
                    report["scope"]["swept"].append(where)
                    report["failed"] += counts[C.FAIL]
                    report["trivial"] += counts[C.TRIVIAL]
                    report["passed"] += counts[C.PASS]
                    report["not_applicable"] += counts[C.NOT_APPLICABLE]
                except Exception as exc:                        # noqa: BLE001 - reported, never a pass
                    report["controls"][where] = {"error": str(exc)[:500]}
                    report["failed"] += 1
        dirty = page.restore()
        report["restored"] = not dirty
        if dirty:
            report["errors"].append("the page did not come back to its state at opening: " + "; ".join(dirty[:5]))
        report["errors"] += page.errors
        report["status"] = "failed" if (report["failed"] or dirty or page.errors) else "passed"
        return report
    finally:
        page.close()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("pages", nargs="+")
    ap.add_argument("--controls", default="", help="only these controls (comma-separated names)")
    ap.add_argument("--modes", default="isolated,as opened")
    ap.add_argument("--json", default="", help="write the report to this file")
    a = ap.parse_args(argv)
    from playwright.sync_api import sync_playwright
    only = [x for x in a.controls.split(",") if x]
    modes = [x.strip() for x in a.modes.split(",") if x.strip()]
    try:                                                # iteration 2c (2C-13): refused before the browser starts
        check_request(modes, only)
    except ValueError as exc:
        print(f"refused: {exc}")
        return 2
    reports = []
    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        try:
            for html in a.pages:
                try:
                    r = check_page(_Session(browser), Path(html), only, modes)
                except ValueError as exc:
                    print(f"== {Path(html).name}: refused: {exc}")
                    reports.append({"page": html, "status": "nothing checked", "errors": [str(exc)]})
                    continue
                reports.append(r)
                print(f"== {Path(html).name}: {r['status']}; checks passed {r['passed']}, failed {r['failed']}, "
                      f"trivial {r['trivial']}, not applicable {r['not_applicable']}")
                for where, v in r["controls"].items():
                    if "error" in v:
                        print(f"   FAIL {where}: {v['error']}")
                    else:
                        print(f"   {'FAIL' if v['problems'] else 'ok  '} {where}: parts {v['parts']}")
                        for p in v["problems"][:4]:
                            print(f"        {p[:300]}")
                for e in r["errors"][:5]:
                    print(f"   error: {e[:300]}")
                print(f"   scope: swept {r['scope']['swept']}; not covered: {'; '.join(r['scope']['not_covered'])}")
        finally:
            browser.close()
    if a.json:
        Path(a.json).write_text(json.dumps(reports, indent=1, default=str), encoding="utf-8")
    if any(r["status"] == "nothing checked" for r in reports):
        return 2
    return 0 if all(r["status"] == "passed" for r in reports) else 1


if __name__ == "__main__":
    sys.exit(main())
