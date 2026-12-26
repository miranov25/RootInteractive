# Invariance tests of RootInteractive pages: catalogue and register crosswalk (PHASE_5_4 iterations 2a, 2b)

Claude10.RI, 2026-12-18. Combined implementation proposal v0.1 (MD5 `17842f3a…`), approved 6/6 on 2026-12-18
(GPT42.RI consolidated approval, binding checklist items 1–7).

## In plain words

- An **invariant** is a statement that must hold on any data, checked on the page itself. For example, for one
  control with the others fixed: inside without missing + outside without missing + only missing = off, row by row
  and bin by bin.
- An invariant cannot see a result that is wrong in the same way in every state. So the D4 tests also compare every
  state with an **independent reference**: numpy on the original typed data and the requested settings.
- A check is reported as **pass**, **fail**, **trivial** (a part is empty, so nothing is proven) or **not
  applicable** (the rule does not apply, for example monotony with signed weights). A required check that did not run
  fails.
- The first proposal's probe run on four example pages (Claude3.RI) gave **42** checks, not 46. Five of them were
  histogram checks on a page without histograms. That run was exploratory evidence, not 42 independent scientific
  validations.

## The nine families

| Family | Statements | Where tested now | Deferred, and why |
|---|---|---|---|
| S, selection | S1 off keeps all; S2 partition; S3 missing algebra; S4 AND of filters per table; S5 order of cuts; S6 restore; S7 narrower cut is a subset; S8 equivalent controls | D4: S1–S4, S6, S7 in every popup state, isolated and combined (`test_headless_invariance_missing.py`); S5, S8 in D1 (T06, T07, T09, T10) | — |
| F, figures add up | F1 partition of counts, weighted sums, profile entries; F2 facets and groups; F3 projections; F4 several Y | D4: F1 (counts, nonnegative and signed weights, rows by id, profile entries); F3 in D1 (T12, T13) | F2, F4 on the native grid: see the next section; on compiled pages: PHASE_3 (Claude3.RI / Claude20.RI) |
| B, binning | B1 total conserved; B2 merging; B3 edges fixed | D4: B1, B3 and the number of bins really changing; B2 in D1 (T11) | — |
| A, alias arithmetic | A+B = B+A and others, on bounded domains | D1 (T01–T05, T15, T16) | no new case in 2a; a derived-column revision case only if the closing register needs one |
| W, weights | weight 1, weight c, indicator weight | D2; D4 adds a signed-weight counterexample to monotony | — |
| J, joins | a child follows its parent's cut | D3 (J01–J11) | popup states on a joined page: the D3 page has no RootInteractive controls (its sliders are the generator's own); planned with the stage 3 item 3/5 work in 2b |
| R, representation | R3 row order; R4 a replaced table | D4: a table replaced (N, N′, 33, 0, 33, N) | R1/R2 compression: existing compression tests and PHASE_5_5 |
| C, counters | C1 line; C2 title; C3 missing; C4 the full self-check | D4: in every state, the title texts, the lines and the selection table against the reference, with the full self-check on | — |
| K, compiler | K1 compile twice; K2 style changes; K3 dfdraw reference | — | PHASE_3 compiled invariance group (Claude3.RI / Claude20.RI) |

## The native facet and group grid (PHASE_5_6 delivery 2, 2026-12-26)

Claude10.RI; idea and priorities: Marian Ivanov. File: `test_headless_invariance_facet_grid.py`, in Node, about 2 minutes. The
selections and the ways of the controls are random with fixed seeds. The rows of every drawn line are compared bin by bin:
number of rows, sum of weights and of squared weights, mean, standard deviation, its error, median.

| Family | What must be equal | Tests |
|---|---|---|
| S, selections | a + not a = all rows; b and a = a and b; not (a and b) = not a or not b; Python = browser; before and after a cut; the bits of a number | `test_s_random_selections` (12 seeds), `test_s_bits_of_a_number`, `test_s_columns_of_32_bits`, `test_s_where_python_calculates_with_64_bits` |
| S8, equivalent controls | a number = a slider = an entry of a menu (also of weights) = the same cut on the page, also on 32-bit columns; "in" = "or" | `test_s8_…` |
| A, aliases | an alias = its expression; a missing value given as `null`, `NaN` or nothing; a column of another table or of a join = the column itself | `test_a_…` |
| W, weights | three times the weight; weight 1; weight 0 or 1 = selection; weight 3 = the row three times; two weights add up | `test_w_…` |
| F2, facets and groups | the sum over them = the plot without them; facet and group, or two facet variables, exchanged | `test_f2_…` |
| F4, several Y | a curve alone = the same curve beside others, in three orders of the list | `test_f4_…` |
| Y and X | 2 Y + 1 gives 2 mean + 1 and doubled errors; two fine X bins = one coarse bin | `test_y_…`, `test_x_…` |
| R3, data | another order of the rows; every row twice | `test_r3_…` |
| S6, controls | the page depends on where the controls stand, not on the way there; all moved back = the start | `test_s6_…` |

**Found by them:** a column of 32-bit numbers, compared in the browser, gave other rows than Python (corrected in the same
delivery); the page's range slider did the same (corrected in v0.4).

**Not covered yet:** two group variables, counts and histograms on the grid. Each gets its rows here with its delivery.

## Page D4 and the tools

- `invariance_missing.py` holds the page, its data and the reference:
  - 20,011 rows, so the last 32-row word holds 11 rows;
  - a stable row id `rid` and hand-built witness rows;
  - one control of each kind: range, slider, spinner pair, select, multiSelect, bit mask and text query, plus a range
    on a second table of the same length.
- `invariance_compare.py` holds the strict comparisons. Shapes are checked first; rows are compared as sets of ids;
  the four result kinds are recorded in a ledger.
- `invariance_sweep.py` holds the sweep of one control's popup states. The tests and the command share it.
- `ri_invariance_check.py` is the command for any page with statistics (decision D-1 a: a test tool, nothing shipped
  in the pages). Exit codes: 0 nothing failed, 1 a failure, 2 nothing could be checked.
- The driver (`invariance_driver.py`) has new pieces:
  - the control kinds `popup` and `vslider`;
  - `riRead`, which reads every table, line, control and association through the statistics model, and lines and
    texts by their own names;
  - restore checks that include the popups.

## Register crosswalk

Iteration 2 means 2a (the tests) and then 2b (the fixes). In 2a each item of iteration 2 was a strict expected
failure with its exact signature; in 2b the defect is fixed and the test is an ordinary passing test that names the
defect if it comes back ("fixed in 2b").

Owner: Claude10.RI unless named.

| Item | Short | Test | Iteration | Disposition |
|---|---|---|---|---|
| Stage 1 A1 | NumPy int8 limits overflow | `test_a1_explicit_int8_limits_do_not_overflow` (register file) | 2 | fixed in 2b |
| Stage 1 A2 | infinite step, span ±1e308, bins=1 | — | 3 | kept as registered (slider already disabled) |
| Stage 1 A3 | invalid `missing` from JavaScript half-applied | — | 3 | kept as registered |
| Stage 1 A4 | editor keeps old limits after a column change | — | 3 | kept as registered |
| Stage 1 B1 | the one speed gate | final gate | 3 | unchanged |
| Stage 1 B2 | capability outcome record | `feature_taxonomy.py` (FILTER.invariance_missing planned) | 3 | record at closure |
| Stage 1 B3 | stage 1b take-back logs | final packet | 3 | evidence |
| Stage 1 C1–C4 | wording | — | 3 | wording |
| Stage 2 item 1 | "" taken for no selection (select) | `test_s2_1_…_in_a_select`; D4 `test_d4_the_page_at_load_equals_the_reference` | 2 | fixed in 2b (the multiSelect control case passed already) |
| Stage 2 item 2 | signed whitelist value lost | `test_s2_2_a_negative_raw_value_in_a_whitelist_is_kept` | 2 | fixed in 2b: exact membership for raw values, no table indexed by the value (so no 2**30 allocation) |
| Stage 2 item 3 | typed lists [1] / ['1'] share a column | `test_s2_3_…[int_first, text_first]` | 2 | fixed in 2b: own columns for typed lists; the values 1 and '1' in one list refused by name (`test_s2_3_two_values_with_the_same_text_are_refused_by_name`) |
| Stage 2 item 4 | restricted select default | `test_s2_4_…` | 2 | fixed in 2b |
| Stage 2 item 5 | stale rows after a source revision | D4 `test_d4_a_replaced_table_is_followed` (Claude20's 0 → 33 case, reconstructed and labelled); `test_s2_5_a_query_follows_a_replaced_column` (control case, passes) | 2 | fixed in 2b (a filter is counted only once its pass covers the table); the source-reference rebinding witness (GPT43) is still to be taken |
| Stage 2 item 6 | phantom missing choice (author's inf) | `test_s2_6_no_choice_for_a_missing_value` | 2 | fixed in 2b |
| Stage 2 item 7 | intersection-test helpers accept empty counts | closure `test_2c07_the_stage_2_intersection_helper_is_strict` | 2c | fixed in 2c-b: one record per step, one count per row required |
| Stage 2 item 8 | numeric list encoding at build (7.1 s at 6M rows) | — | 2b if possible (Claude3's wish), else 3 | short matched 1M-row diagnostic |
| Stage 2 item 9 | small-category list loop | — | 2b if possible, else 3 | list-loop diagnostic |
| Stage 2 item 10 | query editor empty | `test_s2_10_the_query_editor_shows_the_active_query` | 2 | fixed in 2b |
| Stage 2 item 11 | wording, receipts | — | 3 | documents |
| Stage 3 item 1 | missing count stale after a marker change | `test_headless_phase5_4_consistency.py` (stage 4) | done in 4b | regression kept; S4-01 is the remaining cache case |
| Stage 3 item 2 | "Is active" column | `test_s3_2_the_selection_table_has_no_is_active_column` | 2 | fixed in 2b |
| Stage 3 item 3 | lines in the first tab | D4 `test_d4_each_table_line_is_in_the_tab_of_its_own_controls` | 2 | fixed in 2b |
| Stage 3 item 4 | null model ids cached | ids check of stage 4 | done in 4b | the association part goes with S4-03 |
| Stage 3 item 5 | two equal-length tables, known answer | D4 sweeps of `other.a2` and "other table unchanged" in every sweep | 2a (test) | passes; the parent/child relation part goes with the D3 work in 2b |
| Stage 3 item 6 | cache scans and invalidation | stage 4 tests | done in 4b | see S4-01 |
| Stage 3 item 7 | truncated snapshot lists | closure `test_2c07_the_stage_3_statistics_helper_is_strict` | 2c | fixed in 2c-b: row ids, the control set and the requested popup states checked; one record per step |
| Stage 3 item 8 | longest numbers, layout | — | 3 | layout check |
| S4-01 | shared column changed in place | `test_s4_01_…` | 2 | fixed in 2b; the 2a test did not share the array (assigning new data copies it): corrected in 2b |
| S4-02 | short selection vector not found | `test_s4_02_…` | 2 | fixed in 2b |
| S4-03 | wrong model association | driver association check (lines and texts read by name); D4 fault 6 caught; closure `test_2c11_counts_are_never_taken_from_another_table_of_the_same_length` | 2c | fixed in 2c-b: the page checks the intersection's type and that each control's filter is in it (2C-11) |
| S4-04 | stale unmarked line | `test_s4_04_…` | 2 | fixed in 2b |
| S4-05 | problem lost before the test ends | `test_s4_05_…` | 2 | fixed in 2b |
| S4-06 | stronger focused tests | this crosswalk; strict comparisons | 2 | in 2a and 2b |
| S4-07 | redundant scans in basic | — | 3 | before the gate |
| S4-08 | modes and exemptions | — | 2–3 | preflight |
| S4-09 | documentation | — | 3 | documents |

## Faults put into the page (approval 3.3)

Each fault is put into the open D4 page and must be caught in the isolated and in the combined mode where it applies.
The `test_d4_a_fault_put_into_the_page_is_caught` cases are:
1. an outside range loses a row;
2. "remove missing" keeps a missing row;
3. a negated list drops a row;
4. a histogram loses an entry;
5. a histogram has a wrong edge;
6. lines are attached to the wrong tables;
7. a bin slider is not connected;
8. a histogram has a wrong interior upper edge (iteration 2c, 2C-05; missed before 2c-b);
9. a profile has a wrong interior upper edge (iteration 2c, 2C-05; missed before 2c-b).

From iteration 2c, a fault counts as caught only when the failure names it (`FAULT_REASONS`, 2C-08): a page error or
a page that did not settle is not the fault caught.

## Iteration 2c: the closing items of the iteration 2 review (GPT42.RI, 2026-12-19)

The review closed iteration 2 with 13 items (2C-01 to 2C-13). 2c-a adds a failing witness for each (a strict expected
failure with its exact signature, `KnownDefect`); 2c-b makes them pass. Files: `test_headless_phase5_4_closure.py`
(closure), `test_headless_invariance_missing.py` (D4).

| Item | What was wrong | Witness (2c-a) | Kind |
|---|---|---|---|
| 2C-01 | an unfinished filter shown as a valid selection; a filter given another table keeps the old one | closure `test_2c01_an_unfinished_filter_…[same table, length]`, `test_2c01_a_filter_given_another_table_follows_it`; D4 `test_d4_replacements_of_equal_word_count_and_with_every_control_off` (passes) | page |
| 2C-02 | damaged counts, vector or row list not found with every control off; two packed-length rules | closure `test_2c02_damaged_counts_…` (3), `test_2c02_the_intersection_and_the_checks_admit_…` (2); T20 n = 64 (passes) | page |
| 2C-03 | a raw selection converted before it is checked | closure `test_2c03_…`; D4 `test_d4_a_malformed_selection_is_refused_by_the_read` | test tools |
| 2C-04 | own rows of a control not compared in the combined mode | D4 `test_d4_each_controls_own_rows_are_compared_in_the_combined_mode` | test tools |
| 2C-05 | fractional bins; edges rebuilt from lower edges only; ND cells | closure `test_2c05_…`; D4 faults 8 and 9 | test tools |
| 2C-06 | the "all controls" rows of the selection table not checked | closure `test_2c06_…` | test tools |
| 2C-07 | NOT_APPLICABLE without permission; missing reference keys; state after a sweep; stage 2 and 3 helpers | closure `test_2c07_…` (3; FakePage, a page without a browser) | test tools |
| 2C-08 | an acknowledgement that clears everything; any failure counted as a fault caught | closure `test_2c08_…` (2); the shared `acknowledge(patterns)` of the statistics tests | test tools |
| 2C-09 | numeric infinities in a mixed list; pd.NA as a choice | closure `test_2c09_…` (2); the text '<NA>' and the sparse 2**30 whitelist (pass) | page |
| 2C-10 | the query shown is not the query applied | closure `test_2c10_…[conflicting, options only]`; value only and both equal pass | page |
| 2C-11 | old numbers left when a table cannot be counted; counts from another table | closure `test_2c11_…` (2) | page |
| 2C-12 | a table line in one tab only; a table without a figure; a control on a joined view | closure `test_2c12_…` (3); native linked tables (passes) | page |
| 2C-13 | the command for real pages reports success for no work | D4 `test_d4_the_command_refuses_work_it_cannot_do_and_reports_its_scope` | test tools |

What 2c-b changed, item by item (the closure receipt names the tests): the statistics model names an incomplete table
("incomplete: ...") and marks it, in every mode, checks the association of every table with its intersection and of
every control with it, shows "n/a" and "⚠" instead of old numbers, checks counts that do not cover the table and the
cached list of selected rows; the intersection admits exactly the packed lengths the checks admit and follows tables
given to its filters later; the text query's filter follows a new table; the builder gives a table without figures its
tables and line, a line view in every tab of a table's controls, one query shown and applied (two different ones
refused), missing values of mixed lists and pandas' NA, a named refusal of a control on a joined view; the test tools
check the raw selection, own rows, full edge fields, whole numbers of bins, the selection table exactly, the state after
a sweep, NOT_APPLICABLE permissions, scoped acknowledgements and the reasons of deliberate faults; the command refuses
what it cannot do and reports its scope.

The D3 extension is done on native linked tables (collisions and tracks with a join), not on the ToyMC page D3, whose
sliders are the generator's own and carry no popups: each table keeps its own rows, the join keeps every child row with
its parent's columns (multiplicity three, one orphan), and no line is invented for the join.

All seven are caught. The same classes are taken back in the code with the fixes in 2b (take-back log).

## Iteration 3: the residuals of the 2c review and the register (Architect decision 2026-12-20, a)

The narrow review of iteration 2c (GPT42.RI consolidated, 2026-12-20) left six residual groups, A to F; iteration 3
closes them together with the items registered for it. Their witnesses are in `test_headless_phase5_4_final.py`
(iteration 3a: strict expected failures until the fixes of 3b).

| Group | Review item | What must hold | Witness |
|---|---|---|---|
| A | 2C-01 | an incomplete selection never looks complete: every number of the table marked, rows last complete or none | `test_a_an_incomplete_selection_never_looks_complete` |
| B | 2C-11 | a wrong or failed association (filters exchanged, a filter not in the page, an intersection that fails or is lost) names a problem and leaves no current-looking number, also with the checks off | `test_b_a_wrong_association_never_leaves_current_numbers` |
| C | 2C-03 | every decoder of the driver checks the raw selection; row ids are whole numbers | `test_c_every_decoder_checks_the_raw_selection_and_the_row_ids` |
| D | 2C-06 | the selection table's rows are checked for their table and every field | `test_d_the_selection_table_rows_are_checked_for_their_table_and_every_field` |
| E | 2C-07 | after a sweep the table lines and the selection table are as before | `test_e_after_a_sweep_the_lines_and_the_selection_table_are_as_before` |
| F | 2C-08 | a fault's acknowledgement names its table | `test_f_an_acknowledgement_names_its_table` |
