# RootInteractive/InteractiveDrawing/bokeh/feature_taxonomy.py
"""
Feature taxonomy for RootInteractive cross-backend testing.
Based on RDataFrameDSL pattern (Phase 13.6.B).

Usage:
    @pytest.mark.feature("DSL.arithmetic_expr")
    from feature_taxonomy import FEATURE_TAXONOMY

IMPORTANT: Feature IDs are IMMUTABLE. If renaming needed, use FEATURE_ALIASES.

Phase: 0.1.D
Date: 2026-02-07
Version: 1.2
"""

FEATURE_TAXONOMY_VERSION = "1.2"

# =============================================================================
# FEATURE ALIASES (for backward compatibility if renaming needed)
# =============================================================================
# Format: {"old_id": "new_id"}
# Usage: If feature ID must change, add mapping here instead of breaking tests
FEATURE_ALIASES = {}


# =============================================================================
# FEATURE TAXONOMY
# =============================================================================

FEATURE_TAXONOMY = {
    # =========================================================================
    # DSL Operations
    # =========================================================================
    "DSL.arithmetic_expr": {
        "name": "Arithmetic expressions",
        "description": "Basic arithmetic expressions (a + b * c)",
        "priority": "P0",
        "backends": ["python", "node"],
        "layer": "unit",
        "proof": "test_dsl_customjs.py::test_compileVarName",
    },
    "DSL.math_functions": {
        "name": "Math functions",
        "description": "Math functions (arctan2, sqrt, sin, cos, etc.)",
        "priority": "P1",
        "backends": ["python", "node"],
        "layer": "unit",
        "proof": "headless/test_headless_node_aliases.py",
    },
    "DSL.gather_operation": {
        "name": "Cross-table gather",
        "description": "Cross-table gather (dfB.a[i] syntax)",
        "priority": "P0",
        "backends": ["python", "node"],
        "layer": "integration",
        "proof": "test_dsl_customjs.py::test_compileVarName",
    },
    "DSL.custom_js_func": {
        "name": "CustomJS function execution",
        "description": "CustomJS function execution in browser/Node",
        "priority": "P0",
        "backends": ["node", "browser"],
        "layer": "integration",
        "proof": "test_dsl_customjs.py::test_compileVarName",
    },

    # =========================================================================
    # Encoding / Data Transfer
    # =========================================================================
    "ENC.base64.float64": {
        "name": "Float64Array encoding",
        "description": "Base64 Float64Array encoding/decoding",
        "priority": "P0",
        "backends": ["python", "node"],
        "layer": "unit",
        "proof": "test_dsl_customjs.py::test_compileVarName",
    },
    "ENC.base64.int32": {
        "name": "Int32Array encoding",
        "description": "Base64 Int32Array encoding/decoding",
        "priority": "P0",
        "backends": ["python", "node"],
        "layer": "unit",
        "proof": "test_dsl_customjs.py::test_compileVarName",
    },
    "ENC.compression.relative": {
        "name": "Relative compression",
        "description": "Relative compression round-trip (roundRelativeBinary)",
        "priority": "P1",
        "backends": ["python", "node"],
        "layer": "integration",
        "proof": None,
        "planned": True,
    },
    "ENC.compression.delta": {
        "name": "Delta/Absolute compression",
        "description": "Fixed-step quantization round-trip (roundAbsolute)",
        "priority": "P1",
        "backends": ["python", "node"],
        "layer": "integration",
        "proof": "test_compression_integration.py::test_serializationutils",
        "planned": False,
    },
    "ENC.compression.sinh": {
        "name": "Sinh/Sqrt scaling compression",
        "description": "Arcsinh transform compression round-trip (roundSqrtScaling)",
        "priority": "P1",
        "backends": ["python", "node"],
        "layer": "integration",
        "proof": None,
        "planned": True,
    },
    "ENC.compression.zip": {
        "name": "ZIP compression",
        "description": "ZIP compression round-trip (zlib)",
        "priority": "P2",
        "backends": ["python", "node"],
        "layer": "integration",
        "proof": None,
        "planned": True,
    },
    "ENC.compression.roundtrip": {
        "name": "Compression roundtrip",
        "description": "Full compression pipeline Python->JS invariance",
        "priority": "P0",
        "backends": ["python", "node"],
        "layer": "invariance",
        "proof": None,
        "planned": True,
    },
    "ENC.cds_compress.page_decode": {
        "name": "Compressed table in a page (CDSCompress): lossless decoding",
        "description": "A page built with lossless compression (zip, base64) decodes every column exactly (NaN, +-inf, "
                       "-0 kept), only when the column is read, and reuses the decoded array; a weighted histogram on "
                       "the compressed table follows a range filter, an empty range and the full range again",
        "priority": "P1",
        "backends": ["node"],
        "layer": "integration",
        "proof": "headless/test_headless_node_d1p2_transport.py",
    },
    "ENC.cds_compress.data_replace": {
        "name": "Compressed table: replacing its data in a live page",
        "description": "After inputData is replaced, every column and the histogram show the new data (known defect "
                       "TR-D1: columns decoded before the replacement keep their old values)",
        "priority": "P1",
        "backends": ["node"],
        "layer": "integration",
        "proof": "headless/test_headless_node_d1p2_transport.py",
    },
    "ENC.cds_compress.length_guard": {
        "name": "Compressed table: a column of the wrong length is refused",
        "description": "Reading a column whose decoded length differs from the table's raises 'Corrupted length of "
                       "column ...' on every read (the defect TR-D2, refused only on the first read, is fixed in "
                       "PHASE_5 Group 1)",
        "priority": "P2",
        "backends": ["node"],
        "layer": "integration",
        "proof": "headless/test_headless_node_d1p2_transport.py",
    },

    # =========================================================================
    # Join Operations
    # =========================================================================
    "JOIN.cdsjoin.basic": {
        "name": "Basic CDSJoin",
        "description": "Basic CDSJoin index join",
        "priority": "P0",
        "backends": ["browser", "node"],
        "layer": "integration",
        "proof": "test_ClientSideJoin.py::test_join",
    },
    "JOIN.cdsjoin.index0": {
        "name": "CDSJoin index-0 regression",
        "description": "CDSJoin with index 0 (regression test for x>=0 fix)",
        "priority": "P0",
        "backends": ["browser", "node"],
        "layer": "integration",
        "proof": "test_ClientSideJoin.py::test_join",
        "regression": "PR-371",
    },
    "JOIN.cdsjoin.outer": {
        "name": "CDSJoin outer join",
        "description": "CDSJoin outer join with null handling",
        "priority": "P1",
        "backends": ["browser", "node"],
        "layer": "integration",
        "proof": None,
        "planned": True,
    },
    "JOIN.cross_table": {
        "name": "Multi-CDS cross-table",
        "description": "Multi-CDS function with cross-table access",
        "priority": "P0",
        "backends": ["python", "node"],
        "layer": "integration",
        "proof": "test_dsl_customjs.py::test_compileVarName",
    },
    # PHASE_4_5 A4: three tables linked by row numbers on one real page (headless/test_headless_a4_multitable.py)
    "JOIN.multi_table_chain": {
        "name": "Three linked tables on one page (V0 -> track -> event)",
        "description": "Filters on own and looked-up columns, weighted histograms, a weight parameter, an alias "
                       "histogram, a 2-D histogram and its profile; every state equals an independent reference "
                       "(GPT24 shared oracle v0.2), in Node and with real input in Chromium",
        "priority": "P1",
        "backends": ["node", "browser"],
        "layer": "integration",
        "proof": "headless/test_headless_a4_multitable.py",
    },
    # PHASE_4_3 J4: production CDSJoin in Node against pandas (headless/test_headless_node_joins.py); the join test
    # contract C-1..C-9 and its crosswalk: PHASE_4_3_Joins_Contract_Crosswalk (docs).
    "JOIN.cdsjoin.reverse_index": {
        "name": "CDSJoin reverse index join",
        "description": "Index join where the right table holds the left row numbers (contract C-3)",
        "priority": "P1",
        "backends": ["node"],
        "layer": "integration",
        "proof": "headless/test_headless_node_joins.py",
    },
    "JOIN.recursive": {
        "name": "Recursive joins",
        "description": "Joins of joins: V0 -> track -> event, cascade -> (V0, track) -> event; association order (C-6, C-7)",
        "priority": "P0",
        "backends": ["node"],
        "layer": "integration",
        "proof": "headless/test_headless_node_joins.py",
    },
    "JOIN.change_propagation": {
        "name": "Join change propagation",
        "description": "A change of an inner table (values, mapping, rows added or removed) reaches the outer join (C-8)",
        "priority": "P0",
        "backends": ["node"],
        "layer": "integration",
        "proof": "headless/test_headless_node_joins.py",
    },
    "JOIN.prototype_parity": {
        "name": "Join prototype parity",
        "description": "Production joins agree with the joins/ prototype on the AO2D-shaped fixture's forward index path (C-9)",
        "priority": "P1",
        "backends": ["node"],
        "layer": "integration",
        "proof": "headless/test_headless_node_joins.py",
    },

    # =========================================================================
    # Histogram Operations
    # =========================================================================
    "HIST.histogram_1d": {
        "name": "1D histogram",
        "description": "1D histogram binning (HistogramCDS)",
        "priority": "P1",
        "backends": ["browser", "node"],
        "layer": "integration",
        "proof": "headless/test_headless_node_histograms.py",
    },
    "HIST.histogram_nd": {
        "name": "N-D histogram",
        "description": "N-dimensional histogram (HistoNdCDS)",
        "priority": "P2",
        "backends": ["browser", "node"],
        "layer": "integration",
        "proof": "headless/test_headless_node_histograms.py",
    },

    "HIST.profile": {
        "name": "Histogram profile",
        "description": "Profile of an N-D histogram along one axis: mean, sigma, quantiles per bin (HistoNdProfile)",
        "priority": "P2",
        "backends": ["browser", "node"],
        "layer": "integration",
        "proof": "headless/test_headless_node_histograms.py",
    },
    # PHASE_4_5 A2: unbinned profile statistics (headless/test_headless_node_histograms.py; B4, B5, B5b)
    "HIST.profile_unbinned": {
        "name": "Unbinned profile statistics",
        "description": "Profile statistics from the rows' raw values (unbinned_projections): mean, sigma, quantiles",
        "priority": "P1",
        "backends": ["node"],
        "layer": "integration",
        "proof": "headless/test_headless_node_histograms.py",
    },
    # PHASE_4_6 C1 (GPT28.RI candidate, integrated by Claude20.RI): headless/test_headless_node_stats.py
    "HIST.stack": {
        "name": "Stacked histograms (CDSStack)",
        "description": "Histograms whose weights (or variable) are chosen by a multi-select parameter, one part per "
                       "selected option, labelled by _source_index; a single-select weight parameter recomputes",
        "priority": "P1",
        "backends": ["node"],
        "layer": "integration",
        "proof": "headless/test_headless_node_stats.py",
    },
    "STAT.histogram_table": {
        "name": "Histogram statistics table (HistoStatsCDS)",
        "description": "tableHisto: entries, mean, std, isOK, quantiles and sum_range integrals per histogram, "
                       "columnwise and rowwise, following filters and weight parameters",
        "priority": "P1",
        "backends": ["node"],
        "layer": "integration",
        "proof": "headless/test_headless_node_stats.py",
    },
    "STAT.linear_fit": {
        "name": "Client-side linear fit (ClientLinearFitter)",
        "description": "linearFit in jsFunctionArray: least squares (weighted, ridge) and the fitted alias, refit on "
                       "data and predictor changes",
        "priority": "P1",
        "backends": ["node"],
        "layer": "integration",
        "proof": "headless/test_headless_node_stats.py",
    },
    "STAT.sum_range": {
        "name": "Integral and efficiency columns (sum_range)",
        "description": "Integral of a histogram over an interval (uniform density in each bin) and its fraction of "
                       "the entries, in profiles and in the statistics table",
        "priority": "P2",
        "backends": ["node"],
        "layer": "integration",
        "proof": "headless/test_headless_node_stats.py",
    },

    # =========================================================================
    # Selection filters (PHASE_4 stage 4.2c-2b: identifiers used by the headless tests; evidence enters in 4.7)
    # =========================================================================
    "FILTER.range": {
        "name": "Range filter",
        "description": "Row selection by a range control (RangeFilter): inclusive limits on the finite values; rows "
                       "with a missing value (NaN, +inf, -inf) kept, removed or kept alone; the finite values outside "
                       "the range instead; one popup per control (mouse and keyboard) for these states and off; limits "
                       "from the finite values (sigmaTM by SciPy), also for columns computed in the browser "
                       "(PHASE_5_4 stage 1)",
        "priority": "P1",
        "backends": ["browser", "node"],
        "layer": "integration",
        "proof": "headless/test_headless_phase5_4_controls.py",
    },

    # PHASE_4_6 C2 (GPT27.RI candidate, revised by GPT26.RI, integrated by Claude20.RI): headless/test_headless_display.py
    "FILTER.text_query": {
        "name": "Text query (textQuery widget, ColumnFilter)",
        "description": "Rows selected by a typed JavaScript condition over the table's columns, with real typing in "
                       "Chromium; its popup: off, the rows where it is true, the rows where it is false (PHASE_5_4 "
                       "stage 2)",
        "priority": "P1",
        "backends": ["node", "browser"],
        "layer": "integration",
        "proof": "headless/test_headless_display.py",
    },
    # PHASE_5_4 stage 2: the list controls, with the popup and the missing-value rule
    "FILTER.select": {
        "name": "Select filter",
        "description": "Row selection by a one-value list control (select, MultiSelectFilter on a derived column): "
                       "the popup states off, keep or remove the missing rows, all except the selected value, only "
                       "the missing rows; missingness from the original values; off-list values kept apart "
                       "(PHASE_5_4 stage 2)",
        "priority": "P1",
        "backends": ["node"],
        "layer": "integration",
        "proof": "headless/test_headless_phase5_4_list_rule.py",
    },
    "FILTER.multiSelect": {
        "name": "Multi-select filter",
        "description": "Row selection by a several-value list control (multiSelect): the states of FILTER.select, in "
                       "the one-bit and the code encoding (PHASE_5_4 stage 2)",
        "priority": "P1",
        "backends": ["node"],
        "layer": "integration",
        "proof": "headless/test_headless_phase5_4_list_rule.py",
    },
    "FILTER.multiSelectBitmask": {
        "name": "Bit-mask filter",
        "description": "Row selection on raw integer bit masks (multiSelectBitmask) in the modes any, all, whitelist, "
                       "neither, eq; the popup states off, on and all except (PHASE_5_4 stage 2)",
        "priority": "P1",
        "backends": ["node"],
        "layer": "integration",
        "proof": "headless/test_headless_phase5_4_list_rule.py",
    },
    # PHASE_5_4 stage 3: the statistics (RIStatistics.ts)
    "FILTER.statistics": {
        "name": "Selection statistics",
        "description": "How many rows each control and each table keeps: one line per table with controls of its own, "
                       "the numbers on each control's title row, the selection table's Missing, Selected, Rejected and "
                       "Only here; the option controlCounts (PHASE_5_4 stage 3)",
        "priority": "P1",
        "backends": ["node", "browser"],
        "layer": "integration",
        "proof": "headless/test_headless_phase5_4_statistics.py",
    },
    # PHASE_5_4 stage 4: the self-consistency checks of the statistics (RIStatistics.ts)
    "FILTER.statistics_checks": {
        "name": "Self-consistency checks of the statistics",
        "description": "The row counts computed a second way and compared after each refresh: basic checks on every "
                       "page, full checks as a debug mode and in the tests, none when off; a problem is written to the "
                       "console, marked on the table line and fails a test (PHASE_5_4 stage 4)",
        "priority": "P1",
        "backends": ["node"],
        "layer": "integration",
        "proof": "headless/test_headless_phase5_4_consistency.py",
    },
    # PHASE_5_4 iteration 2a: the invariance page D4 and the register tests (tests first); 2b: the defects they name fixed
    "FILTER.invariance_missing": {
        "name": "Invariance tests of the missing values and popups",
        "description": "Page D4 (20,011 rows, one control of each kind with its popup, two tables of the same length): "
                       "every popup state in the isolated and the combined mode against a numpy reference (row ids, "
                       "histograms, profile, title numbers, table lines, selection table) and against itself (the "
                       "partition and the missing algebra, row by row and bin by bin; restore); a replaced table; real "
                       "clicks and keys (PHASE_5_4 iteration 2a)",
        "priority": "P0",
        "backends": ["browser"],
        "layer": "invariance",
        "proof": "headless/test_headless_invariance_missing.py",
    },
    "FILTER.intersection": {
        "name": "Filter intersection",
        "description": "Intersection of several filters on one table (LazyIntersectionFilter): filters inverted from "
                       "code in any history, one byte or one number per row, nested intersections, a table whose "
                       "length changes (PHASE_5_4 stage 2)",
        "priority": "P1",
        "backends": ["node"],                # PHASE_5 Batch 1 (A4 review F2): every test of it runs in Node
        "layer": "integration",
        "proof": "headless/test_headless_phase5_4_intersection.py",
    },

    # =========================================================================
    # Display (PHASE_4_6 C2): what is drawn, tabs, labels - headless/test_headless_display.py
    # =========================================================================
    "DISPLAY.downsampler": {
        "name": "Downsampled scatter (DownsamplerCDS)",
        "description": "At most nPointRender of the selected rows, in source order, deterministic per table, following "
                       "filter and nPointRender changes; selections map back to the source rows",
        "priority": "P1",
        "backends": ["node"],
        "layer": "integration",
        "proof": "headless/test_headless_display.py",
    },
    "DASHBOARD.histogram_only": {
        "name": "Example dashboard: histograms only (testBokehClientHistogramOnlyHisto)",
        "description": "An oracle test dashboard: RootInteractive's own example dashboard, built by its original "
                       "function on a reproducible table, in Chromium: the A range slider moved with the keyboard, the "
                       "Cumulative tab opened and closed, everything restored; selected rows, all histoA bins, "
                       "cumulative and CDF, and the drawn plots (x and y values, labels, painted positions, visible "
                       "or hidden) equal numpy at every step; live faults in the page are caught",
        "priority": "P0",
        "backends": ["browser"],
        "layer": "e2e",
        "proof": "headless/test_headless_oracle_dashboards.py",
    },
    "DASHBOARD.weights_reference": {
        "name": "Example dashboard: analysis weights against reference weights (test_interactiveTemplateWeightsRef)",
        "description": "An oracle test dashboard: RootInteractive's WeightsRef template dashboard, built by its original "
                       "function on a reproducible table, in Chromium with real input (tab click, weight and transform "
                       "selects, bin spinner, A slider keys, restore): the selected rows, both sides' weighted 2-D "
                       "counts, the analysis and reference profiles (entries, mean, std, quantiles), all drawn series, "
                       "the comparison curves and the error bars of the means equal numpy at every step, by the "
                       "Architect's decisions; known defects WR-D1, WT-D14 (WT-D6 fixed in PHASE_5 Batch 1); "
                       "live faults are caught",
        "priority": "P0",
        "backends": ["browser"],
        "layer": "e2e",
        "proof": "headless/test_headless_oracle_weightsref.py",
    },
    "DISPLAY.graph3d": {
        "name": "3D graph (BokehVisJSGraph3D, vis.js)",
        "description": "The 3D graph takes x, y, z and style from the right columns and rows of a public-builder page "
                       "(also reordered and under a widget filter); in Chromium the view hands exactly those points to "
                       "vis.js, a real mouse drag turns the view, and a data change reaches vis.js and redraws",
        "priority": "P2",
        "backends": ["node", "browser"],
        "layer": "integration",
        "proof": "headless/test_headless_visualization_d3.py",
    },
    "DISPLAY.lazy_tabs": {
        "name": "Lazy tabs (LazyTabs)",
        "description": "Plots in a hidden tab are not recomputed until the tab opens, then show the current selection; "
                       "real tab click in Chromium",
        "priority": "P2",
        "backends": ["node", "browser"],
        "layer": "integration",
        "proof": "headless/test_headless_display.py",
    },
    "DISPLAY.legend": {
        "name": "Legend on a column (legend_field)",
        "description": "The legend of a profile of several weights, of a stacked histogram and of a figure with the "
                       "option legend_field: built and loaded without a Bokeh validation error, the entries follow "
                       "the selection with the colours of their series, a weight's display text from its column's "
                       "metadata (AxisTitle)",
        "priority": "P2",
        "backends": ["node"],
        "layer": "integration",
        "proof": "headless/test_headless_legend_computed_columns.py",
    },
    "DISPLAY.line": {
        "name": "Line through the points of a profile (visualization_type line, scatter+line)",
        "description": "A line through the bins of a histogram projection in bin order, alone or with markers and "
                       "error bars; the filter drops bins and the line joins the rest, NaN breaks it; one line per "
                       "weight series that follows the weight selection, coloured as its markers; line_style (dash, "
                       "width, colour, alpha); a wrong style or a line on a table is refused by name; also BR-RI-1, "
                       "an unknown histogram type refused by name (PHASE_5_2 stage 1)",
        "priority": "P2",
        "backends": ["node", "browser"],
        "layer": "integration",
        "proof": "headless/test_headless_phase5_2_lines.py",
    },
    "DISPLAY.text_braces": {
        "name": "Text with braces in titles and axis titles (as written)",
        "description": "{name} is replaced as before (parameter value that follows its widget, AxisTitle, name); "
                       "{{ and }} are written braces; TeX ($$...$$, \\(...\\), \\[...\\]) is kept as written; "
                       "unpaired braces stay; figures, histogram figures, both axes, in Python, Node and Chromium "
                       "(PHASE_5_2 stage 2)",
        "priority": "P2",
        "backends": ["node", "browser"],
        "layer": "integration",
        "proof": "headless/test_headless_phase5_2_braces.py",
    },
    "DISPLAY.band": {
        "name": "Filled band between two columns of a profile (visualization_type band)",
        "description": "The area between the Y column and the option upper, at the X of the rows in row order; the "
                       "filter drops bins, NaN breaks it; one band per weight series following the selection; "
                       "band_style (colour, alpha, legend label); per-column types and styles so nested bands and a "
                       "line share a figure, drawn in the order given; a wrong band refused by name "
                       "(PHASE_5_2 stage 3)",
        "priority": "P2",
        "backends": ["node", "browser"],
        "layer": "integration",
        "proof": "headless/test_headless_phase5_2_band.py",
    },
    "DISPLAY.quantile_lines": {
        "name": "Lines at the exact quantiles of a histogram's selected rows (quantile_lines)",
        "description": "Vertical lines at dfdraw's quantiles (linear; weighted inverted_cdf or linear) of all the "
                       "selected finite rows, independent of the histogram's bins and range; only inside the shown "
                       "range; median solid, others dashed; legend per level; optional text; horizontal with "
                       "flipped axes; 2-D and wrong options refused by name (PHASE_5_2 stage 4); the lines of each "
                       "curve of a histogram of several curves, from its own rows, while it is selected, in its "
                       "colour, and in a facet grid's legend (stage 6)",
        "priority": "P2",
        "backends": ["node", "browser"],
        "layer": "integration",
        "proof": "headless/test_headless_phase5_2_quantile_lines.py, headless/test_headless_phase5_2_quantile_lines_curves.py",
    },
    "DISPLAY.quantile_curves": {
        "name": "Quantile curves on a 2-D heatmap with boxed labels (quantile_curves)",
        "description": "Per level, the quantile of the second variable in each bin of the first over the selected rows "
                       "(a profile with these levels; exact with unbinned_projections), drawn over the heatmap in "
                       "dfdraw's colours and dashes, with a legend entry and a label in a white box at one X; wrong "
                       "options, a 1-D histogram, another drawing and several curves refused by name (PHASE_5_2 "
                       "stage 7, option (y))",
        "priority": "P2",
        "backends": ["node", "browser"],
        "layer": "integration",
        "proof": "headless/test_headless_phase5_2_quantile_curves.py",
    },
    "DISPLAY.facet_grid": {
        "name": "A facet grid with its titles, one legend and a footer (facetGrid layout element)",
        "description": "Cells in rows and columns with shared ranges and equal frames; a title over the grid, a strip "
                       "legend for the whole grid (cell legends hidden; entries follow the selection), column and "
                       "row headings or cell titles, one X title under and one vertical Y title left of the grid, "
                       "tick labels on the outer cells only, a footer; wrong keys and counts refused by name "
                       "(PHASE_5_2 stage 5)",
        "priority": "P2",
        "backends": ["python", "browser"],
        "layer": "integration",
        "proof": "headless/test_headless_phase5_2_facet_grid.py",
    },
    # PHASE_5_3 stage 1: the tests written before the code (strict expected failures until stage 2)
    "HIST.facet_grid_native": {
        "name": "A facet grid with groups drawn from one histogram (facet_by, group_by)",
        "description": "One histogram over Y, X, the facet and the group variables, cut in regular bins; one figure "
                       "entry with facet_by and group_by expanded into the cells (chosen by bin_index) and one line "
                       "per group with one legend; a group control that only shows and hides lines; each row keeps "
                       "its bin when the selection changes; wrong descriptions refused by name (PHASE_5_3)",
        "priority": "P1",
        "backends": ["python", "node", "browser"],
        "layer": "integration",
        "proof": "headless/test_headless_facet_grid_native.py",
    },
    # PHASE_5_6 step 1.1: the style table of the native ND grid (tests first)
    "DISPLAY.nd_grid_style": {
        "name": "The style table of the native ND grid (dfdraw's style keys and defaults)",
        "description": "One table of style values with dfdraw's key names and defaults, compared with dfdraw where it "
                       "is installed, and RootInteractive's own safeguards (grid.max_cells); the order of priority "
                       "given value, then style, then default (None, 0 and False count as given); unknown keys refused "
                       "by name; points converted once to CSS pixels; dfdraw's matplotlib markers and line styles "
                       "mapped to Bokeh's; the grid's default colours taken from the table (PHASE_5_6 step 1.1)",
        "priority": "P1",
        "backends": ["python"],
        "layer": "unit",
        "proof": "test_styleTable.py",
    },
    # PHASE_5_6 group B: dfdraw's profile drawing on the native ND grid (tests first)
    "DISPLAY.nd_grid_drawing": {
        "name": "dfdraw's profile drawing on the native ND grid (markers joined by lines, error bars, min_entries)",
        "description": "visualization_type scatter+line: per group a marker joined by a line on the same points; error "
                       "sem or std as bars with caps; min_entries as a number or a slider (dfdraw's rule on rows); "
                       "colours and markers by group rank from the style table, tab20 beyond 10 groups, group_colors "
                       "and group_markers; the entry's style; a group shown and hidden with its markers and bars; the "
                       "old types unchanged; wrong options refused by name (PHASE_5_6 group B)",
        "priority": "P1",
        "backends": ["python", "node"],
        "layer": "integration",
        "proof": "headless/test_headless_facet_grid_native_drawing.py",
    },
    # PHASE_5_6 group C: the layout around the cells of the native ND grid (tests first)
    "DISPLAY.nd_grid_layout": {
        "name": "the layout around the cells of the native ND grid, by dfdraw's common rule",
        "description": "logarithmic axes; facets only and groups only; one facet variable wrapped into rows (ncols); "
                       "ranges common to all cells, a row or a column, with the axis numbers where no neighbour shows "
                       "them; title, selection, legend and axis labels (PHASE_5_6 group C)",
        "priority": "P1",
        "backends": ["python", "node", "browser"],
        "layer": "integration",
        "proof": "headless/test_headless_facet_grid_native_layout_corrections.py, "
                 "headless/test_headless_facet_grid_native_layout.py",
    },
    # PHASE_5_6 group C, fourth part: figures and controls on one screen (tests first)
    "DISPLAY.page_layout": {
        "name": "the figures and the controls of a page on one screen (page_layout='window')",
        "description": "plots as high as the window allows, small distances, dfdraw's subplot_spacing and "
                       "figure_margins; a tab of figures scrolls only as the last resort and for itself, controls never; "
                       "numbers that do not touch (PHASE_5_6 group C)",
        "priority": "P1",
        "backends": ["python", "node", "browser"],
        "layer": "integration",
        "proof": "headless/test_headless_page_layout.py",
    },
    # PHASE_5_6_1: snapshots (tests first)
    "DISPLAY.page_states": {
        "name": "the state of a page saved, restored and continued (the option snapshots, the tab Snapshots)",
        "description": "the values of all controls and parameters under a name, in the browser, in a JSON file or in a new "
                       "page; restored whatever was on the page before; what does not fit is reported (PHASE_5_6_1)",
        "priority": "P1",
        "backends": ["python", "browser"],
        "layer": "integration",
        "proof": "headless/test_headless_snapshots.py",
    },
    "DISPLAY.axis_label": {
        "name": "Parametric axis label (ConcatenatedString)",
        "description": "Axis title from a template with a parameter, option metadata (AxisTitle) and None; follows "
                       "the widget, in Node and in Chromium",
        "priority": "P2",
        "backends": ["node", "browser"],
        "layer": "integration",
        "proof": "headless/test_headless_display.py",
    },
    "DISPLAY.axis_transform": {
        "name": "Axis transform (x_transform, y_transform; the template's tab Transform)",
        "description": "A function of the plotted values chosen live for X or Y (square root, log, a lambda with a "
                       "parameter, a lambda of both coordinates): every transformed plot draws numpy's function of "
                       "its column, in Chromium (group 8)",
        "priority": "P1",
        "backends": ["browser"],
        "layer": "integration",
        "proof": "headless/test_headless_invariance_template.py",
    },

    # =========================================================================
    # Alias Operations
    # =========================================================================
    "ALIAS.cdsalias": {
        "name": "CDSAlias",
        "description": "CDSAlias column aliasing",
        "priority": "P1",
        "backends": ["browser", "node"],
        "layer": "integration",
        "proof": "headless/test_headless_node_aliases.py",
    },
    # PHASE_4_5 A1: production aliases in Node against numpy, built through bokehDrawSA.fromArray
    # (headless/test_headless_node_aliases.py)
    "ALIAS.chain": {
        "name": "Alias of an alias",
        "description": "An alias computed from another alias: expression form, function form, gathers of aliases",
        "priority": "P0",
        "backends": ["node"],
        "layer": "integration",
        "proof": "headless/test_headless_node_aliases.py",
    },
    "ALIAS.context": {
        "name": "Alias of a secondary table",
        "description": "An alias declared on a table of sourceArray (the third element of the alias tuple)",
        "priority": "P1",
        "backends": ["node"],
        "layer": "integration",
        "proof": "headless/test_headless_node_aliases.py",
    },
    "ALIAS.parameter": {
        "name": "Aliases with parameters",
        "description": "Parameters in alias expressions and functions; a widget change recomputes; column-selector parameters",
        "priority": "P0",
        "backends": ["node"],
        "layer": "integration",
        "proof": "headless/test_headless_node_aliases.py",
    },
    "ALIAS.change_propagation": {
        "name": "Alias change propagation",
        "description": "A change (parameter, table values, gathered table) recomputes exactly the dependent aliases",
        "priority": "P0",
        "backends": ["node"],
        "layer": "integration",
        "proof": "headless/test_headless_node_aliases.py",
    },
    "DSL.server_client_parity": {
        "name": "One expression, one result",
        "description": "An expression computed in the browser (alias) and on the server (shown directly) gives the same column",
        "priority": "P0",
        "backends": ["python", "node"],
        "layer": "integration",
        "proof": "headless/test_headless_node_aliases.py",
    },

    # =========================================================================
    # WASM Operations (Phase 0.1.D)
    # =========================================================================
    "WASM.cross_backend_invariance": {
        "name": "WASM cross-backend invariance",
        "description": "WASM results match numpy reference at IEEE-754 precision",
        "priority": "P0",
        "backends": ["python", "node"],
        "layer": "invariance",
        "proof": "test_wasm_invariance.py::test_wasm_correctness",
    },
    "WASM.scalar_vector_consistency": {
        "name": "WASM scalar-vector consistency",
        "description": "WASM scalar and vector modes produce bit-identical results",
        "priority": "P0",
        "backends": ["node"],
        "layer": "invariance",
        "proof": "test_wasm_invariance.py::test_wasm_scalar_vector_consistency",
    },
    "WASM.special_values": {
        "name": "WASM IEEE-754 special values",
        "description": "NaN/±Inf handling in WASM matches numpy",
        "priority": "P1",
        "backends": ["python", "node"],
        "layer": "invariance",
        "proof": "test_wasm_invariance.py::test_wasm_special_values",
    },
    "WASM.compile": {
        "name": "WASM compilation",
        "description": "C++ to WASM compilation via emscripten",
        "priority": "P0",
        "backends": ["native"],
        "layer": "build",
        "proof": "wasm/Makefile",
    },
    "WASM.integration": {                       # PHASE_4_4 W2
        "name": "WASM in RootInteractive",
        "description": "CustomWasmModule loads a WASM binary; CustomWasmFunc applies its functions to table columns",
        "priority": "P0",
        "backends": ["node"],
        "layer": "integration",
        "proof": "test_wasm_integration.py",
    },
    "WASM.scalar.arithmetic": {
        "name": "WASM scalar arithmetic",
        "description": "Scalar evaluation of basic arithmetic (fun1, fun2)",
        "priority": "P0",
        "backends": ["node"],
        "layer": "unit",
        "proof": "test_wasm_invariance.py::test_wasm_correctness[scalar-fun1]",
    },
    "WASM.scalar.transcendental": {
        "name": "WASM scalar transcendental",
        "description": "Scalar evaluation of transcendentals (fun3, fun5)",
        "priority": "P0",
        "backends": ["node"],
        "layer": "unit",
        "proof": "test_wasm_invariance.py::test_wasm_correctness[scalar-fun3]",
    },
    "WASM.scalar.conditional": {
        "name": "WASM scalar conditional",
        "description": "Scalar evaluation of conditionals (fun4)",
        "priority": "P0",
        "backends": ["node"],
        "layer": "unit",
        "proof": "test_wasm_invariance.py::test_wasm_correctness[scalar-fun4]",
    },
    "WASM.vector.arithmetic": {
        "name": "WASM vector arithmetic",
        "description": "Vector evaluation of basic arithmetic via WASM memory",
        "priority": "P0",
        "backends": ["node"],
        "layer": "unit",
        "proof": "test_wasm_invariance.py::test_wasm_correctness[vector-fun1]",
    },
    "WASM.vector.transcendental": {
        "name": "WASM vector transcendental",
        "description": "Vector evaluation of transcendentals via WASM memory",
        "priority": "P0",
        "backends": ["node"],
        "layer": "unit",
        "proof": "test_wasm_invariance.py::test_wasm_correctness[vector-fun3]",
    },
    "WASM.vector.conditional": {
        "name": "WASM vector conditional",
        "description": "Vector evaluation of conditionals via WASM memory",
        "priority": "P0",
        "backends": ["node"],
        "layer": "unit",
        "proof": "test_wasm_invariance.py::test_wasm_correctness[vector-fun4]",
    },
    "WASM.benchmark.scalar_overhead": {
        "name": "WASM benchmark scalar overhead",
        "description": "Per-call scalar overhead measurement (ns/call)",
        "priority": "P2",
        "backends": ["node"],
        "layer": "benchmark",
        "proof": "bench_wasm_vs_js.mjs",
    },
    "WASM.benchmark.vector_crossover": {
        "name": "WASM benchmark vector crossover",
        "description": "N-based JS/WASM crossover measurement",
        "priority": "P2",
        "backends": ["node"],
        "layer": "benchmark",
        "proof": "bench_wasm_vs_js.mjs",
    },
    "WASM.benchmark.memory_fraction": {
        "name": "WASM benchmark memory fraction",
        "description": "Memory copy fraction of total WASM time",
        "priority": "P2",
        "backends": ["node"],
        "layer": "benchmark",
        "proof": "bench_wasm_vs_js.mjs",
    },

    # =========================================================================
    # ONNX Inference (Phase 0.1.E)
    # =========================================================================
    "ONNX.export.linear": {
        "name": "ONNX export linear models",
        "description": "sklearn Ridge/LogisticRegression → ONNX via skl2onnx (LinearRegressor/LinearClassifier operators)",
        "priority": "P0",
        "backends": ["python"],
        "layer": "export",
        "proof": "onnx/generate_models.py",
    },
    "ONNX.export.tree_ensemble": {
        "name": "ONNX export tree ensembles",
        "description": "sklearn RandomForest Regressor/Classifier → ONNX (TreeEnsembleRegressor/Classifier operators)",
        "priority": "P0",
        "backends": ["python"],
        "layer": "export",
        "proof": "onnx/generate_models.py",
    },
    "ONNX.export.neural_net": {
        "name": "ONNX export neural networks",
        "description": "sklearn MLP Regressor/Classifier → ONNX (MatMul, Relu, Add, Softmax operators)",
        "priority": "P0",
        "backends": ["python"],
        "layer": "export",
        "proof": "onnx/generate_models.py",
    },
    "ONNX.invariance.sklearn_vs_ort": {
        "name": "ONNX sklearn↔ORT invariance",
        "description": "sklearn predictions match Python onnxruntime within float32 tolerance for all 7 models",
        "priority": "P0",
        "backends": ["python"],
        "layer": "invariance",
        "proof": "onnx/test_invariance_onnx.py::test_regression_sklearn_vs_python_ort",
    },
    "ONNX.invariance.cross_runtime": {
        "name": "ONNX cross-runtime invariance",
        "description": "Python ORT and Node.js ORT produce identical results (within float32 ULP) for same .onnx model",
        "priority": "P0",
        "backends": ["python", "node"],
        "layer": "invariance",
        "proof": "onnx/test_invariance_onnx.py::test_regression_python_ort_vs_nodejs_ort",
    },
    "ONNX.invariance.classification": {
        "name": "ONNX classification invariance",
        "description": "Classification labels (exact) and probabilities (float32 tolerance) match across all 3 backends",
        "priority": "P0",
        "backends": ["python", "node"],
        "layer": "invariance",
        "proof": "onnx/test_invariance_onnx.py::test_classification_labels_sklearn_vs_python_ort",
    },
    "ONNX.special_values": {
        "name": "ONNX IEEE-754 special values",
        "description": "NaN/±Inf handling verified across backends — linear propagation, tree cross-backend match, MLP NaN propagation",
        "priority": "P1",
        "backends": ["python", "node"],
        "layer": "invariance",
        "proof": "onnx/test_invariance_onnx.py::test_special_values_mixed_all_models",
    },
    "ONNX.benchmark.load_time": {
        "name": "ONNX model load time",
        "description": "Cold and warm model load time for all 7 models (all <36ms cold, <1ms warm)",
        "priority": "P2",
        "backends": ["node"],
        "layer": "benchmark",
        "proof": "onnx/bench_inference_onnx.mjs",
    },
    "ONNX.benchmark.inference": {
        "name": "ONNX inference latency",
        "description": "Per-model inference latency N=1 to 1M. Linear: interactive at N=1M (<10ms). Tree/MLP: batch at N=1M.",
        "priority": "P1",
        "backends": ["node"],
        "layer": "benchmark",
        "proof": "onnx/bench_inference_onnx.mjs",
    },
}


# =============================================================================
# KNOWN LIMITATIONS
# =============================================================================

KNOWN_LIMITATIONS = {
    # Add limitations as they are discovered
    # Format follows RDataFrameDSL pattern:
    # "L1": {
    #     "name": "Limitation name",
    #     "status": "⚠️ Partial",
    #     "description": "Description of the limitation",
    #     "workaround": "How to work around it",
    #     "resolution": None,  # or description of fix
    # },
}


# =============================================================================
# HELPER FUNCTIONS
# =============================================================================

def get_feature_ids():
    """Return sorted list of all feature IDs."""
    return sorted(FEATURE_TAXONOMY.keys())


def get_features_by_category(prefix: str) -> dict:
    """Get all features with a given prefix (e.g., 'DSL', 'ENC')."""
    return {k: v for k, v in FEATURE_TAXONOMY.items() if k.startswith(prefix + ".")}


def get_features_by_priority(priority: str) -> dict:
    """Get all features with a given priority."""
    return {k: v for k, v in FEATURE_TAXONOMY.items() if v.get("priority") == priority}


def get_all_categories() -> list:
    """Get list of all category prefixes."""
    categories = set()
    for feature_id in FEATURE_TAXONOMY:
        if "." in feature_id:
            categories.add(feature_id.split(".")[0])
    return sorted(categories)


def validate_feature_id(feature_id: str) -> bool:
    """Check if feature ID is valid (including aliases)."""
    if feature_id in FEATURE_TAXONOMY:
        return True
    if feature_id in FEATURE_ALIASES:
        return True
    return False


def resolve_feature_id(feature_id: str) -> str:
    """Resolve alias to canonical feature ID."""
    return FEATURE_ALIASES.get(feature_id, feature_id)


def get_planned_features() -> dict:
    """Get all features marked as planned."""
    return {k: v for k, v in FEATURE_TAXONOMY.items() if v.get("planned")}


def get_implemented_features() -> dict:
    """Get all features not marked as planned."""
    return {k: v for k, v in FEATURE_TAXONOMY.items() if not v.get("planned")}
