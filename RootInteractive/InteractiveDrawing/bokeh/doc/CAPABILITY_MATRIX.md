# CAPABILITY_MATRIX

**Generated:** 2026-12-22 16:32:45

**Generator:** `scripts/generate_capability_matrix.py`

**Phase:** 0.1.A

> This matrix shows test coverage for RootInteractive features.
> Status is derived from pytest outcomes using `pytest-json-report`.

---

## ALIAS

*Column aliasing operations*

| Feature | Priority | Status | Backend | Layer | Tests |
|---------|----------|--------|---------|-------|-------|
| `ALIAS.cdsalias` | P1 | ✅ Working | browser, node | integration | 15 tests, 32 cases |
| `ALIAS.chain` | P0 | ✅ Working | node | integration | 4 tests, 4 cases |
| `ALIAS.change_propagation` | P0 | ✅ Working | node | integration | 4 tests, 4 cases |
| `ALIAS.context` | P1 | ✅ Working | node | integration | 2 tests, 2 cases |
| `ALIAS.parameter` | P0 | ✅ Working | node | integration | 8 tests, 8 cases |


## DASHBOARD

| Feature | Priority | Status | Backend | Layer | Tests |
|---------|----------|--------|---------|-------|-------|
| `DASHBOARD.histogram_only` | P0 | ✅ Working | browser | e2e | 8 tests, 8 cases |
| `DASHBOARD.weights_reference` | P0 | ⚠️ Known Issue | browser | e2e | 5 tests, 5 cases |


## DISPLAY

| Feature | Priority | Status | Backend | Layer | Tests |
|---------|----------|--------|---------|-------|-------|
| `DISPLAY.axis_label` | P2 | ✅ Working | node, browser | integration | 5 tests, 9 cases |
| `DISPLAY.axis_transform` | P1 | ✅ Working | browser | integration | 2 tests, 2 cases |
| `DISPLAY.band` | P2 | ✅ Working | node, browser | integration | 7 tests, 11 cases |
| `DISPLAY.downsampler` | P1 | ✅ Working | node | integration | 10 tests, 15 cases |
| `DISPLAY.facet_grid` | P2 | ✅ Working | python, browser | integration | 35 tests, 62 cases |
| `DISPLAY.graph3d` | P2 | ✅ Working | node, browser | integration | 13 tests, 13 cases |
| `DISPLAY.lazy_tabs` | P2 | ✅ Working | node, browser | integration | 8 tests, 8 cases |
| `DISPLAY.legend` | P2 | ✅ Working | node | integration | 2 tests, 3 cases |
| `DISPLAY.line` | P2 | ✅ Working | node, browser | integration | 21 tests, 28 cases |
| `DISPLAY.quantile_curves` | P2 | ✅ Working | node, browser | integration | 8 tests, 17 cases |
| `DISPLAY.quantile_lines` | P2 | ✅ Working | node, browser | integration | 11 tests, 21 cases |
| `DISPLAY.text_braces` | P2 | ✅ Working | node, browser | integration | 7 tests, 18 cases |


## DSL

*Domain-Specific Language operations*

| Feature | Priority | Status | Backend | Layer | Tests |
|---------|----------|--------|---------|-------|-------|
| `DSL.arithmetic_expr` | P0 | ✅ Working | python, node | unit | 3 tests, 18 cases |
| `DSL.custom_js_func` | P0 | ✅ Working | node, browser | integration | 8 tests, 8 cases |
| `DSL.gather_operation` | P0 | ✅ Working | python, node | integration | 11 tests, 12 cases |
| `DSL.math_functions` | P1 | ✅ Working | python, node | unit | 4 tests, 20 cases |
| `DSL.server_client_parity` | P0 | ⚠️ Known Issue | python, node | integration | 4 tests, 13 cases |


## ENC

*Encoding and data transfer*

| Feature | Priority | Status | Backend | Layer | Tests |
|---------|----------|--------|---------|-------|-------|
| `ENC.base64.float64` | P0 | ✅ Working | python, node | unit | 6 tests, 6 cases |
| `ENC.base64.int32` | P0 | ✅ Working | python, node | unit | 6 tests, 6 cases |
| `ENC.cds_compress.data_replace` | P1 | ✅ Working | node | integration | 3 tests, 3 cases |
| `ENC.cds_compress.length_guard` | P2 | ✅ Working | node | integration | 4 tests, 4 cases |
| `ENC.cds_compress.page_decode` | P1 | ✅ Working | node | integration | 3 tests, 3 cases |
| `ENC.compression.delta` | P1 | ✅ Working | python, node | integration | 4 tests, 4 cases |
| `ENC.compression.relative` | P1 | ✅ Working | python, node | integration | 2 tests, 2 cases |
| `ENC.compression.roundtrip` | P0 | ✅ Working | python, node | invariance | 5 tests, 5 cases |
| `ENC.compression.sinh` | P1 | ✅ Working | python, node | integration | 3 tests, 3 cases |
| `ENC.compression.zip` | P2 | ✅ Working | python, node | integration | 6 tests, 6 cases |


## FILTER

| Feature | Priority | Status | Backend | Layer | Tests |
|---------|----------|--------|---------|-------|-------|
| `FILTER.intersection` | P1 | 🧨 Broken | node | integration | 739 tests, 57 cases |
| `FILTER.invariance_missing` | P0 | ✅ Working | browser | invariance | 15 tests, 37 cases |
| `FILTER.multiSelect` | P1 | ✅ Working | node | integration | 11 tests, 15 cases |
| `FILTER.multiSelectBitmask` | P1 | ✅ Working | node | integration | 4 tests, 12 cases |
| `FILTER.range` | P1 | ❓ Partly verified (not every test ran) | browser, node | integration | 157 tests, 846 cases |
| `FILTER.select` | P1 | ✅ Working | node | integration | 15 tests, 43 cases |
| `FILTER.statistics` | P1 | ✅ Working | node, browser | integration | 22 tests, 39 cases |
| `FILTER.statistics_checks` | P1 | ✅ Working | node | integration | 5 tests, 5 cases |
| `FILTER.text_query` | P1 | ⚠️ Known Issue | node, browser | integration | 71 tests, 140 cases |


## HIST

*Histogram operations*

| Feature | Priority | Status | Backend | Layer | Tests |
|---------|----------|--------|---------|-------|-------|
| `HIST.facet_grid_native` | P1 | ❌ No Tests | python, node, browser | integration | - |
| `HIST.histogram_1d` | P1 | 🧨 Broken | browser, node | integration | 41 tests, 55 cases |
| `HIST.histogram_nd` | P2 | 🧨 Broken | browser, node | integration | 796 tests, 99 cases |
| `HIST.profile` | P2 | ❓ Partly verified (response only) | browser, node | integration | 18 tests, 18 cases |
| `HIST.profile_unbinned` | P1 | ✅ Working | node | integration | 25 tests, 33 cases |
| `HIST.stack` | P1 | ✅ Working | node | integration | 7 tests, 7 cases |


## JOIN

*Join and cross-table operations*

| Feature | Priority | Status | Backend | Layer | Tests |
|---------|----------|--------|---------|-------|-------|
| `JOIN.cdsjoin.basic` | P0 | ✅ Working | browser, node | integration | 42 tests, 181 cases |
| `JOIN.cdsjoin.index0` | P0 | ✅ Working | browser, node | integration | 4 tests, 4 cases |
| `JOIN.cdsjoin.outer` | P1 | ✅ Working | browser, node | integration | 7 tests, 66 cases |
| `JOIN.cdsjoin.reverse_index` | P1 | ✅ Working | node | integration | 4 tests, 8 cases |
| `JOIN.change_propagation` | P0 | ✅ Working | node | integration | 9 tests, 17 cases |
| `JOIN.cross_table` | P0 | ✅ Working | python, node | integration | 1 test, 1 case |
| `JOIN.multi_table_chain` | P1 | ✅ Working | node, browser | integration | 6 tests, 9 cases |
| `JOIN.prototype_parity` | P1 | ✅ Working | node | integration | 5 tests, 5 cases |
| `JOIN.recursive` | P0 | ⚠️ Known Issue | node | integration | 52 tests, 111 cases |


## ONNX

| Feature | Priority | Status | Backend | Layer | Tests |
|---------|----------|--------|---------|-------|-------|
| `ONNX.benchmark.inference` | P1 | ❌ No Tests | node | benchmark | - |
| `ONNX.benchmark.load_time` | P2 | ❌ No Tests | node | benchmark | - |
| `ONNX.export.linear` | P0 | ✅ Working | python | export | 3 tests, 8 cases |
| `ONNX.export.neural_net` | P0 | ✅ Working | python | export | 3 tests, 8 cases |
| `ONNX.export.tree_ensemble` | P0 | ✅ Working | python | export | 3 tests, 8 cases |
| `ONNX.invariance.classification` | P0 | 🧨 Broken | python, node | invariance | 6 tests, 18 cases |
| `ONNX.invariance.cross_runtime` | P0 | 🧨 Broken | python, node | invariance | 2 tests, 8 cases |
| `ONNX.invariance.sklearn_vs_ort` | P0 | 🧨 Broken | python | invariance | 8 tests, 24 cases |
| `ONNX.special_values` | P1 | 🧨 Broken | python, node | invariance | 12 tests, 22 cases |


## STAT

| Feature | Priority | Status | Backend | Layer | Tests |
|---------|----------|--------|---------|-------|-------|
| `STAT.histogram_table` | P1 | ✅ Working | node | integration | 8 tests, 9 cases |
| `STAT.linear_fit` | P1 | ✅ Working | node | integration | 23 tests, 48 cases |
| `STAT.sum_range` | P2 | ✅ Working | node | integration | 1 test, 4 cases |


## WASM

| Feature | Priority | Status | Backend | Layer | Tests |
|---------|----------|--------|---------|-------|-------|
| `WASM.benchmark.memory_fraction` | P2 | ❌ No Tests | node | benchmark | - |
| `WASM.benchmark.scalar_overhead` | P2 | ❌ No Tests | node | benchmark | - |
| `WASM.benchmark.vector_crossover` | P2 | ❌ No Tests | node | benchmark | - |
| `WASM.compile` | P0 | ✅ Working | native | build | 7 tests, 15 cases |
| `WASM.cross_backend_invariance` | P0 | ✅ Working | python, node | invariance | 2 tests, 11 cases |
| `WASM.integration` | P0 | ⚠️ Known Issue | node | integration | 6 tests, 6 cases |
| `WASM.scalar.arithmetic` | P0 | ✅ Working | node | unit | 1 test, 10 cases |
| `WASM.scalar.conditional` | P0 | ✅ Working | node | unit | 1 test, 10 cases |
| `WASM.scalar.transcendental` | P0 | ✅ Working | node | unit | 1 test, 10 cases |
| `WASM.scalar_vector_consistency` | P0 | ✅ Working | node | invariance | 1 test, 1 case |
| `WASM.special_values` | P1 | ✅ Working | python, node | invariance | 1 test, 10 cases |
| `WASM.vector.arithmetic` | P0 | ✅ Working | node | unit | 1 test, 10 cases |
| `WASM.vector.conditional` | P0 | ✅ Working | node | unit | 1 test, 10 cases |
| `WASM.vector.transcendental` | P0 | ✅ Working | node | unit | 1 test, 10 cases |


---

## 🧨 Broken Features Detail

**ONNX classification invariance:**
- `RootInteractive/onnx/test_invariance_onnx.py::test_classification_labels_sklearn_vs_nodejs_ort[logistic]`
- `RootInteractive/onnx/test_invariance_onnx.py::test_classification_labels_sklearn_vs_nodejs_ort[mlp_clf]`
- `RootInteractive/onnx/test_invariance_onnx.py::test_classification_labels_sklearn_vs_nodejs_ort[rf_clf]`
- `RootInteractive/onnx/test_invariance_onnx.py::test_classification_proba_python_ort_vs_nodejs_ort[logistic]`
- `RootInteractive/onnx/test_invariance_onnx.py::test_classification_proba_python_ort_vs_nodejs_ort[mlp_clf]`
- ... and 7 more

**ONNX cross-runtime invariance:**
- `RootInteractive/onnx/test_invariance_onnx.py::test_regression_python_ort_vs_nodejs_ort[mlp]`
- `RootInteractive/onnx/test_invariance_onnx.py::test_regression_python_ort_vs_nodejs_ort[rf10]`
- `RootInteractive/onnx/test_invariance_onnx.py::test_regression_python_ort_vs_nodejs_ort[rf50]`
- `RootInteractive/onnx/test_invariance_onnx.py::test_regression_python_ort_vs_nodejs_ort[ridge]`
- `RootInteractive/onnx/test_onnx_invariance.py::test_regression_python_ort_vs_nodejs_ort[mlp]`
- ... and 3 more

**ONNX sklearn↔ORT invariance:**
- `RootInteractive/onnx/test_invariance_onnx.py::test_regression_sklearn_vs_nodejs_ort[mlp]`
- `RootInteractive/onnx/test_invariance_onnx.py::test_regression_sklearn_vs_nodejs_ort[rf10]`
- `RootInteractive/onnx/test_invariance_onnx.py::test_regression_sklearn_vs_nodejs_ort[rf50]`
- `RootInteractive/onnx/test_invariance_onnx.py::test_regression_sklearn_vs_nodejs_ort[ridge]`
- `RootInteractive/onnx/test_onnx_invariance.py::test_regression_sklearn_vs_nodejs_ort[mlp]`
- ... and 3 more

**ONNX IEEE-754 special values:**
- `RootInteractive/onnx/test_invariance_onnx.py::test_special_values_tree_nan[rf10]`
- `RootInteractive/onnx/test_invariance_onnx.py::test_special_values_tree_nan[rf_clf]`
- `RootInteractive/onnx/test_invariance_onnx.py::test_special_values_tree_inf[rf10]`
- `RootInteractive/onnx/test_invariance_onnx.py::test_special_values_tree_inf[rf_clf]`
- `RootInteractive/onnx/test_invariance_onnx.py::test_special_values_mixed_all_models`
- ... and 5 more

---

## Test Coverage Details

Tests per feature (for traceability). Approval logic: Feature = ✅ Working iff **ALL** tests pass.

<details>
<summary><strong>ALIAS.cdsalias</strong> — CDSAlias (15 tests)</summary>

- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_group6_small_fixes.py::test_control_debug_with_the_switch_on_the_timing_calls_are_made`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_group6_small_fixes.py::test_debug_the_models_print_nothing_unless_the_switch_is_on`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_invariance_template.py::test_t01_a_plus_b_normalized_to_b_plus_a_is_exactly_0_or_1_in_every_row_bin_and_profile`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_invariance_template.py::test_t02_a_times_b_normalized_to_b_times_a_is_exactly_0_or_1`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_invariance_template.py::test_t03_a_plus_b_minus_b_normalized_to_a_is_exactly_0_or_1`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_invariance_template.py::test_t04_a_variable_against_itself_and_against_its_double`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_invariance_template.py::test_t05_the_two_sides_swapped`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_invariance_template.py::test_t15_a_custom_function_normalized_to_the_same_variable`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_invariance_weights.py::test_w10_a_plus_b_against_b_plus_a_with_weights`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_node_aliases.py::test_an_alias_that_is_not_a_column_expression_is_refused_by_name`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_node_aliases.py::test_control_a_d2_the_renamed_column_last_costs_only_itself`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_node_aliases.py::test_every_plain_alias_form_has_its_own_value_and_follows_its_parameter`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_node_aliases.py::test_expression_alias_equals_numpy` (16 cases)
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_node_aliases.py::test_function_forms_agree_with_the_expression_and_numpy`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_node_aliases.py::test_strict_every_alias_of_the_list_is_usable` (3 cases)

</details>

<details>
<summary><strong>ALIAS.chain</strong> — Alias of an alias (4 tests)</summary>

- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_node_aliases.py::test_an_alias_inside_a_function_and_read_through_an_index`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_node_aliases.py::test_chain_through_the_function_form`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_node_aliases.py::test_strict_alias_of_an_alias_equals_numpy`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_node_aliases.py::test_strict_gather_of_an_alias_of_another_table`

</details>

<details>
<summary><strong>ALIAS.change_propagation</strong> — Alias change propagation (4 tests)</summary>

- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_node_aliases.py::test_a_change_of_the_table_recomputes_every_alias`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_node_aliases.py::test_a_parameter_change_invalidates_exactly_its_dependents`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_node_aliases.py::test_strict_a_gather_alias_follows_the_gathered_table`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_node_aliases.py::test_strict_an_alias_with_automatic_fields_follows_its_input`

</details>

<details>
<summary><strong>ALIAS.context</strong> — Alias of a secondary table (2 tests)</summary>

- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_invariance_toymc.py::test_j09_the_masses_from_the_joined_tracks_agree_under_cuts`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_node_aliases.py::test_alias_of_a_secondary_table`

</details>

<details>
<summary><strong>ALIAS.parameter</strong> — Aliases with parameters (8 tests)</summary>

- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_group6_small_fixes.py::test_control_g11_an_alias_of_two_columns_is_computed`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_group6_small_fixes.py::test_g11_a_parameter_among_the_variables_of_an_alias_takes_its_value_and_follows_its_widget`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_invariance_template.py::test_t16_a_parameter_in_a_variable_is_followed`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_node_aliases.py::test_column_selector_parameter_shown_directly`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_node_aliases.py::test_control_a_muted_widget_leaves_stale_values_and_the_check_sees_it`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_node_aliases.py::test_every_plain_alias_form_has_its_own_value_and_follows_its_parameter`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_node_aliases.py::test_parameter_change_recomputes_the_alias`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_node_aliases.py::test_strict_column_selector_in_an_expression`

</details>

<details>
<summary><strong>DASHBOARD.histogram_only</strong> — Example dashboard: histograms only (testBokehClientHistogramOnlyHisto) (8 tests)</summary>

- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_group6_small_fixes.py::test_control_g6_the_template_with_a_normalization_keeps_its_figures_and_layout`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_group6_small_fixes.py::test_g6_an_unknown_normalization_is_refused_by_name`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_group6_small_fixes.py::test_g6_the_template_without_a_normalization_has_no_normalized_plots_and_builds_a_page`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_oracle_dashboards.py::test_control_h01_d1_end_key_and_mouse_drag_restore_the_full_range`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_oracle_dashboards.py::test_h01_d1_arrow_keys_back_to_the_end_keep_the_largest_A`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_oracle_dashboards.py::test_h01_histogram_dashboard_follows_the_A_range_and_the_cumulative_tab_and_restores`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_oracle_dashboards.py::test_h01_live_faults_in_the_browser_are_caught`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_oracle_dashboards.py::test_h01_page_is_the_original_dashboard_on_the_reproducible_table`

</details>

<details>
<summary><strong>DASHBOARD.weights_reference</strong> — Example dashboard: analysis weights against reference weights (test_interactiveTemplateWeightsRef) (5 tests)</summary>

- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_oracle_weightsref.py::test_wr1_control_weighted_counts_and_analysis_side_equal_numpy`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_oracle_weightsref.py::test_wr1_live_faults_in_the_browser_are_caught`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_oracle_weightsref.py::test_wr1_log_ratio_and_live_changes_of_the_analysis_weight_equal_numpy`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_oracle_weightsref.py::test_wr1_page_is_the_original_dashboard_on_the_reproducible_table`
- ⚠️ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_oracle_weightsref.py::test_wr1_weights_reference_dashboard_follows_weights_transform_bins_and_range_and_restores`

</details>

<details>
<summary><strong>DISPLAY.axis_label</strong> — Parametric axis label (ConcatenatedString) (5 tests)</summary>

- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_display.py::test_browser_real_widget_change_updates_axis_label_and_redraws` (3 cases)
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_display.py::test_control_cs_d1_after_each_change_the_value_and_the_axis_follow` (2 cases)
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_display.py::test_node_axis_label_parameter_value_and_target` (2 cases)
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_2_braces.py::test_a_parametric_title_with_tex_and_braces_follows_its_slider`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_2_braces.py::test_control_the_transform_axis_title_follows_its_select`

</details>

<details>
<summary><strong>DISPLAY.axis_transform</strong> — Axis transform (x_transform, y_transform; the template's tab Transform) (2 tests)</summary>

- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_invariance_template.py::test_t21_the_tab_transform_draws_numpys_function_of_the_values`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_invariance_template.py::test_t23_the_error_bars_follow_the_y_transform`

</details>

<details>
<summary><strong>DISPLAY.band</strong> — Filled band between two columns of a profile (visualization_type band) (7 tests)</summary>

- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_2_band.py::test_a_band_keeps_the_nan_of_an_empty_bin`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_2_band.py::test_a_band_on_a_table_is_refused_by_name`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_2_band.py::test_a_wrong_band_is_refused_by_name` (3 cases)
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_2_band.py::test_browser_a_band_breaks_at_nan_and_the_line_is_drawn_on_top`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_2_band.py::test_nested_bands_and_a_line_on_one_figure_are_built_and_valid` (2 cases)
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_2_band.py::test_the_band_edges_equal_the_quantile_columns_and_numpy_for_each_series` (2 cases)
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_2_legend_shared.py::test_browser_bands_keep_their_markers_colour_when_the_selection_changes`

</details>

<details>
<summary><strong>DISPLAY.downsampler</strong> — Downsampled scatter (DownsamplerCDS) (10 tests)</summary>

- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_batch1_selection.py::test_strict_adf_page_follows_every_selection_state` (6 cases)
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_display.py::test_control_ds_d1_when_the_selection_grows_the_columns_match_the_length`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_display.py::test_node_downsampler_exact_invariants_after_changes`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_display.py::test_node_downsampler_seeded_page_reproducibility`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_display.py::test_node_downsampler_selection_maps_back_without_losing_hidden_rows`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_display.py::test_strict_after_the_selection_shrinks_every_column_has_get_length_entries`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_invariance_template.py::test_t18_a_hidden_tab_shows_the_current_selection_when_opened`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_invariance_toymc.py::test_j08_cuts_do_not_change_joined_values_and_the_plots_draw_the_selection`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_invariance_toymc.py::test_j09_the_masses_from_the_joined_tracks_agree_under_cuts`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_invariance_toymc.py::test_j16_a_hidden_tab_shows_the_current_selection_when_opened`

</details>

<details>
<summary><strong>DISPLAY.facet_grid</strong> — A facet grid with its titles, one legend and a footer (facetGrid layout element) (35 tests)</summary>

- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_2_facet_grid.py::test_a_wrong_grid_is_refused_by_name` (6 cases)
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_2_facet_grid.py::test_browser_the_grid_geometry_one_legend_and_shared_ranges`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_2_facet_grid.py::test_browser_the_grid_legend_follows_the_weights_shown_in_the_cells` (2 cases)
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_2_facet_grid.py::test_the_grid_is_built_with_its_titles_shared_ranges_and_one_legend`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_2_legend_groups.py::test_browser_cells_drawn_differently_stay_apart` (2 cases)
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_2_legend_groups.py::test_browser_one_high_and_one_low_in_their_colours_and_markers` (2 cases)
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_2_legend_groups.py::test_each_cells_markers_follow_its_own_weight_columns`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_2_legend_groups.py::test_one_display_name_in_two_colours_keeps_the_cells_apart`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_2_legend_groups.py::test_the_grid_legend_has_one_entry_for_the_groups_of_both_cells`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_2_legend_live.py::test_a_group_is_drawn_alike_in_every_cell` (2 cases)
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_2_legend_live.py::test_a_weighted_profile_takes_its_default_colours_from_its_own_weight_parameter`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_2_legend_live.py::test_a_weights_look_does_not_depend_on_the_selection`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_2_legend_live.py::test_browser_the_compilers_page_without_a_page_weights_parameter`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_2_legend_live.py::test_browser_the_grid_legend_draws_the_cells_looks_after_the_weights_selection_changes`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_2_legend_live.py::test_equal_colour_maps_listed_in_another_order_are_one_entry` (2 cases)
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_2_legend_live.py::test_reversed_factors_with_the_same_palette_stay_two_entries` (2 cases)
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_2_legend_live.py::test_without_display_names_the_kth_weight_of_each_cell_looks_alike`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_2_legend_looks.py::test_browser_each_cells_colours_are_in_the_grid_legend`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_2_legend_looks.py::test_colour_maps_are_compared_by_content` (2 cases)
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_2_legend_looks.py::test_the_same_label_with_different_palettes_gives_two_entries`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_2_legend_shared.py::test_a_cell_text_is_in_the_cell_asked_for_only`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_2_legend_shared.py::test_a_cell_whose_map_lists_a_group_twice_joins_by_its_first_listing`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_2_legend_shared.py::test_a_shared_group_drawn_differently_keeps_the_cells_apart`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_2_legend_shared.py::test_a_value_listed_twice_draws_as_its_first_listing` (6 cases)
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_2_legend_shared.py::test_a_wrong_cell_text_is_refused_by_name` (4 cases)
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_2_legend_shared.py::test_an_entry_joins_the_first_earlier_entry_it_agrees_with`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_2_legend_shared.py::test_browser_a_cell_text_stays_in_the_middle_of_its_cell` (2 cases)
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_2_legend_shared.py::test_browser_cells_that_share_some_groups_list_each_group_once`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_2_legend_shared.py::test_cells_that_share_groups_but_differ_in_another_look_stay_apart`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_2_legend_shared.py::test_cells_that_share_some_groups_are_one_entry`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_2_legend_shared.py::test_cells_with_no_group_in_common_are_one_entry`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_2_legend_shared.py::test_maps_that_differ_only_after_the_first_listing_are_one_entry` (6 cases)
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_2_legend_shared.py::test_named_and_unnamed_weights_on_one_page_never_share_a_look`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_2_quantile_curves.py::test_in_a_facet_grid_every_cell_reads_the_shared_range`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_2_quantile_lines_curves.py::test_browser_quantile_lines_in_a_facet_grid_legend` (2 cases)

</details>

<details>
<summary><strong>DISPLAY.graph3d</strong> — 3D graph (BokehVisJSGraph3D, vis.js) (13 tests)</summary>

- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_group6_small_fixes.py::test_3d_a_graph_without_data_can_be_dragged_and_shows_the_rows_that_arrive_later`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_visualization_d3.py::test_control_g3_d1_the_same_graph_with_a_colour_variable_is_built`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_visualization_d3.py::test_control_g3_d2_a_partial_selection_reaches_vis_exactly`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_visualization_d3.py::test_d3_browser_real_vis_render_source_change_and_mouse_drag`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_visualization_d3.py::test_d3_node_options_and_model_identity`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_visualization_d3.py::test_d3_node_public_page_graph_follows_a_range_filter`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_visualization_d3.py::test_d3_node_public_page_mapping_under_row_reorder`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_visualization_d3.py::test_d3_node_public_page_maps_four_fields_to_production_source`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_visualization_d3.py::test_strict_a_3d_graph_with_an_empty_table_at_load_is_created_and_shows_later_data`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_visualization_d3.py::test_strict_a_3d_graph_without_colour_draws_its_points`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_visualization_d3.py::test_strict_a_3d_graph_without_colour_is_built`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_visualization_d3.py::test_strict_an_empty_selection_leaves_no_points_in_the_3d_graph`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_visualization_d3.py::test_strict_the_3d_graph_follows_a_sequence_of_empty_and_non_empty_selections`

</details>

<details>
<summary><strong>DISPLAY.lazy_tabs</strong> — Lazy tabs (LazyTabs) (8 tests)</summary>

- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_display.py::test_browser_lazy_tabs_real_tab_click_refreshes_hidden_plot`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_display.py::test_node_lazy_tabs_watched_and_catchup_after_hidden_filter_moves`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_invariance_template.py::test_t18_a_hidden_tab_shows_the_current_selection_when_opened`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_invariance_toymc.py::test_j16_a_hidden_tab_shows_the_current_selection_when_opened`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_invariance_weights.py::test_w11_bins_and_weight_changed_together_and_back`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_invariance_weights.py::test_w16_a_hidden_tab_shows_the_current_weights_when_opened`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_invariance_weights.py::test_w17_the_histograms_of_a_variable_list`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_invariance_weights.py::test_w21_a_series_chosen_again_shows_the_current_cuts_bins_and_weights`

</details>

<details>
<summary><strong>DISPLAY.legend</strong> — Legend on a column (legend_field) (2 tests)</summary>

- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_2_lines.py::test_a_line_only_figure_lists_the_shown_series_in_its_legend`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_2_lines_series.py::test_a_single_line_has_its_own_legend_label` (2 cases)

</details>

<details>
<summary><strong>DISPLAY.line</strong> — Line through the points of a profile (visualization_type line, scatter+line) (21 tests)</summary>

- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_2_lines.py::test_a_line_is_built_with_line_renderers_and_is_valid` (2 cases)
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_2_lines.py::test_a_line_on_a_table_is_refused_by_name`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_2_lines.py::test_a_line_only_figure_lists_the_shown_series_in_its_legend`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_2_lines.py::test_a_line_without_a_filter_keeps_the_nan_of_an_empty_bin`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_2_lines.py::test_a_wrong_line_style_is_refused_by_name` (4 cases)
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_2_lines.py::test_browser_a_nan_breaks_the_drawn_line_into_two_segments`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_2_lines.py::test_control_an_unknown_figure_type_is_refused_by_name`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_2_lines.py::test_control_the_markers_of_each_weight_equal_the_numpy_oracle`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_2_lines.py::test_control_the_markers_of_the_profile_equal_the_numpy_oracle`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_2_lines.py::test_control_the_table_has_the_sparse_bins_it_claims`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_2_lines.py::test_each_line_has_the_colour_of_its_markers_and_follows_the_selection`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_2_lines.py::test_markers_and_line_are_built_together` (2 cases)
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_2_lines.py::test_markers_line_and_error_bars_draw_the_same_points`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_2_lines.py::test_one_line_per_weight_series_with_only_its_own_points`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_2_lines.py::test_the_line_points_equal_the_projection_and_the_numpy_oracle`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_2_lines.py::test_the_line_style_is_given_to_the_line`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_2_lines_series.py::test_a_legend_label_of_ones_own_on_weight_series_is_refused`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_2_lines_series.py::test_a_single_line_has_its_own_legend_label` (2 cases)
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_2_lines_series.py::test_control_the_weights_legend_field_on_a_weighted_profile_is_accepted`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_2_lines_series.py::test_each_line_keeps_its_weights_colour_from_the_figures_own_colour_mapper` (2 cases)
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_2_lines_series.py::test_groups_of_another_legend_field_column_are_refused_not_joined`

</details>

<details>
<summary><strong>DISPLAY.quantile_curves</strong> — Quantile curves on a 2-D heatmap with boxed labels (quantile_curves) (8 tests)</summary>

- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_2_quantile_curves.py::test_a_histogram_of_several_curves_is_refused_by_name`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_2_quantile_curves.py::test_a_wrong_option_is_refused_by_name` (9 cases)
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_2_quantile_curves.py::test_browser_curves_labels_and_legend_are_drawn` (2 cases)
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_2_quantile_curves.py::test_each_curve_is_the_levels_quantile_of_b_in_each_a_bin_of_the_selected_rows`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_2_quantile_curves.py::test_in_a_facet_grid_every_cell_reads_the_shared_range`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_2_quantile_curves.py::test_the_boxed_labels_stand_at_one_x_on_their_curves`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_2_quantile_curves.py::test_the_curves_follow_the_histograms_weights_chosen_by_a_select`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_2_quantile_curves.py::test_the_look_dfdraws_colours_dashes_legend_and_the_options`

</details>

<details>
<summary><strong>DISPLAY.quantile_lines</strong> — Lines at the exact quantiles of a histogram's selected rows (quantile_lines) (11 tests)</summary>

- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_2_quantile_lines.py::test_a_2d_histogram_is_refused_by_name`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_2_quantile_lines.py::test_a_negative_or_non_finite_weight_or_no_positive_weight_draws_no_line` (3 cases)
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_2_quantile_lines.py::test_a_wrong_option_is_refused_by_name` (5 cases)
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_2_quantile_lines.py::test_browser_the_lines_texts_legend_follow_the_slider_and_flip` (2 cases)
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_2_quantile_lines.py::test_edge_cases_nan_inf_levels_0_and_1_one_row_empty_equal_values_duplicates`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_2_quantile_lines.py::test_the_feature_requests_example_all_selected_rows_not_the_bins`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_2_quantile_lines.py::test_weighted_quantiles_follow_dfdraws_definitions` (3 cases)
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_2_quantile_lines_curves.py::test_a_curve_deselected_draws_no_line_and_comes_back`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_2_quantile_lines_curves.py::test_browser_quantile_lines_in_a_facet_grid_legend` (2 cases)
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_2_quantile_lines_curves.py::test_each_curve_has_the_quantiles_of_its_own_rows_not_of_the_pooled_rows`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_2_quantile_lines_curves.py::test_the_colour_of_each_curves_lines_and_one_legend_entry_per_curve`

</details>

<details>
<summary><strong>DISPLAY.text_braces</strong> — Text with braces in titles and axis titles (as written) (7 tests)</summary>

- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_2_braces.py::test_a_histogram_figure_shows_braces_and_tex_as_written`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_2_braces.py::test_a_parametric_title_with_tex_and_braces_follows_its_slider`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_2_braces.py::test_browser_a_tex_title_and_a_braced_axis_title_are_drawn_and_follow_the_slider`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_2_braces.py::test_control_the_default_titles_are_unchanged`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_2_braces.py::test_control_the_transform_axis_title_follows_its_select`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_2_braces.py::test_control_titles_that_do_not_change` (8 cases)
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_2_braces.py::test_titles_and_axis_titles_show_braces_and_tex_as_written` (5 cases)

</details>

<details>
<summary><strong>DSL.arithmetic_expr</strong> — Arithmetic expressions (3 tests)</summary>

- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_node_aliases.py::test_expression_alias_equals_numpy` (16 cases)
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_node_aliases.py::test_integer_and_boolean_columns`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/test_dsl_customjs.py::test_compileVarName`

</details>

<details>
<summary><strong>DSL.custom_js_func</strong> — CustomJS function execution (8 tests)</summary>

- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_group2_template_median_debug_output.py::test_control_the_first_two_custom_functions_follow_their_text_boxes`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_group2_template_median_debug_output.py::test_control_the_templates_have_three_custom_functions_each_and_the_first_two_name_their_text_boxes`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_group2_template_median_debug_output.py::test_every_custom_function_of_a_template_names_one_of_its_text_boxes`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_group2_template_median_debug_output.py::test_the_third_custom_function_follows_its_text_box`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_invariance_template.py::test_t15_a_custom_function_normalized_to_the_same_variable`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_node_aliases.py::test_chain_through_the_function_form`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_node_aliases.py::test_function_forms_agree_with_the_expression_and_numpy`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/test_dsl_customjs.py::test_compileVarName`

</details>

<details>
<summary><strong>DSL.gather_operation</strong> — Cross-table gather (11 tests)</summary>

- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_a4_multitable.py::test_node_every_state_after_load_equals_the_reference` (2 cases)
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_batch1_selection.py::test_control_t1_with_the_monopole_widget_at_full_range_equals_pandas`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_batch1_selection.py::test_strict_t1_acceptance_page_equals_pandas_in_every_state`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_node_aliases.py::test_an_alias_inside_a_function_and_read_through_an_index`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_node_aliases.py::test_gather_of_a_column_equals_numpy_indexing`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_node_aliases.py::test_strict_a_gather_alias_alone_equals_numpy_indexing`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_node_aliases.py::test_strict_a_gather_alias_follows_the_gathered_table`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_node_aliases.py::test_strict_gather_of_an_alias_of_another_table`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/test_ClientSideJoin.py::test_gather`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/test_ClientSideJoin.py::test_gather_realistic`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/test_dsl_customjs.py::test_compileVarName`

</details>

<details>
<summary><strong>DSL.math_functions</strong> — Math functions (4 tests)</summary>

- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_node_aliases.py::test_an_alias_inside_a_function_and_read_through_an_index`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_node_aliases.py::test_math_function_alias_equals_numpy` (17 cases)
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_node_aliases.py::test_strict_server_cosh_equals_numpy`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/test_dsl_customjs.py::test_mathutils`

</details>

<details>
<summary><strong>DSL.server_client_parity</strong> — One expression, one result (4 tests)</summary>

- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_node_aliases.py::test_control_where_the_semantics_agree_both_paths_agree` (4 cases)
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_node_aliases.py::test_signature_a_d8_python_operators_differ_in_the_browser` (4 cases)
- ⚠️ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_node_aliases.py::test_strict_one_expression_one_result` (4 cases)
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_node_aliases.py::test_strict_server_cosh_equals_numpy`

</details>

<details>
<summary><strong>ENC.base64.float64</strong> — Float64Array encoding (6 tests)</summary>

- ✅ `RootInteractive/InteractiveDrawing/bokeh/test_compression_integration.py::test_compression_code`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/test_compression_integration.py::test_compression_delta`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/test_compression_integration.py::test_compression_relative16`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/test_compression_integration.py::test_compression_simple`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/test_compression_integration.py::test_compression_sinh`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/test_dsl_customjs.py::test_compileVarName`

</details>

<details>
<summary><strong>ENC.base64.int32</strong> — Int32Array encoding (6 tests)</summary>

- ✅ `RootInteractive/InteractiveDrawing/bokeh/test_compression_integration.py::test_compression_code`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/test_compression_integration.py::test_compression_delta`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/test_compression_integration.py::test_compression_relative16`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/test_compression_integration.py::test_compression_simple`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/test_compression_integration.py::test_compression_sinh`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/test_dsl_customjs.py::test_compileVarName`

</details>

<details>
<summary><strong>ENC.cds_compress.data_replace</strong> — Compressed table: replacing its data in a live page (3 tests)</summary>

- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_node_d1p2_transport.py::test_control_tr_d1_replacement_before_any_read_gives_the_new_table`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_node_d1p2_transport.py::test_d1p2_real_compressed_source_inputdata_replacement_invalidates_cache`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_node_d1p2_transport.py::test_tr_d1_columns_decoded_before_a_replacement_come_out_new`

</details>

<details>
<summary><strong>ENC.cds_compress.length_guard</strong> — Compressed table: a column of the wrong length is refused (4 tests)</summary>

- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_group6_small_fixes.py::test_length_a_corrupted_first_column_is_refused_and_the_good_columns_are_read`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_node_d1p2_transport.py::test_control_tr_d2_a_column_of_the_right_length_is_cached_and_reused`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_node_d1p2_transport.py::test_d1p2_real_compressed_source_rejects_mismatched_column_length`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_node_d1p2_transport.py::test_strict_a_column_of_the_wrong_length_is_refused_on_every_read`

</details>

<details>
<summary><strong>ENC.cds_compress.page_decode</strong> — Compressed table in a page (CDSCompress): lossless decoding (3 tests)</summary>

- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_node_d1p2_transport.py::test_d1p2_real_cdscompress_decodes_a_column_only_when_it_is_read`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_node_d1p2_transport.py::test_d1p2_real_cdscompress_lazy_decode_and_cache`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_node_d1p2_transport.py::test_d1p2_real_compressed_source_histogram_filter_restoration`

</details>

<details>
<summary><strong>ENC.compression.delta</strong> — Delta/Absolute compression (4 tests)</summary>

- ✅ `RootInteractive/InteractiveDrawing/bokeh/test_Compression.py::test_CompressionSampleDelta`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/test_Compression.py::test_CompressionSampleDeltaCode`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/test_compression_integration.py::test_compression_delta`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/test_compression_integration.py::test_serializationutils`

</details>

<details>
<summary><strong>ENC.compression.relative</strong> — Relative compression (2 tests)</summary>

- ✅ `RootInteractive/InteractiveDrawing/bokeh/test_compression_integration.py::test_compression_code`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/test_compression_integration.py::test_compression_relative16`

</details>

<details>
<summary><strong>ENC.compression.roundtrip</strong> — Compression roundtrip (5 tests)</summary>

- ✅ `RootInteractive/InteractiveDrawing/bokeh/test_compression_integration.py::test_compression_code`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/test_compression_integration.py::test_compression_delta`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/test_compression_integration.py::test_compression_relative16`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/test_compression_integration.py::test_compression_simple`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/test_compression_integration.py::test_compression_sinh`

</details>

<details>
<summary><strong>ENC.compression.sinh</strong> — Sinh/Sqrt scaling compression (3 tests)</summary>

- ✅ `RootInteractive/InteractiveDrawing/bokeh/test_Compression.py::test_CompressionSampleSinh`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/test_compression_integration.py::test_compression_sinh`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/test_compression_integration.py::test_serializationutils`

</details>

<details>
<summary><strong>ENC.compression.zip</strong> — ZIP compression (6 tests)</summary>

- ✅ `RootInteractive/InteractiveDrawing/bokeh/test_compression_integration.py::test_compression_code`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/test_compression_integration.py::test_compression_delta`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/test_compression_integration.py::test_compression_relative16`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/test_compression_integration.py::test_compression_simple`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/test_compression_integration.py::test_compression_sinh`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/test_compression_integration.py::test_serializationutils`

</details>

<details>
<summary><strong>FILTER.intersection</strong> — Filter intersection (739 tests)</summary>

- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_batch1_selection.py::test_c1_the_intersection_of_active_filters_selects_only_the_tables_rows` (4 cases)
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_batch1_selection.py::test_control_lossless_page_at_full_range_selects_and_bins_like_numpy`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_batch1_selection.py::test_falsifier_a_muted_widget_is_neither_green_nor_a_known_defect`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_batch1_selection.py::test_falsifier_c2_the_held_buffer_written_by_the_intersection_is_caught`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_batch1_selection.py::test_strict_adf_page_follows_every_selection_state` (6 cases)
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_batch1_selection.py::test_strict_b1_two_widgets_narrower_at_load_select_their_intersection`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_batch1_selection.py::test_strict_c2_disabling_a_filter_keeps_its_own_cached_selection` (4 cases)
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_batch1_selection.py::test_strict_t1_acceptance_page_equals_pandas_in_every_state`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_display.py::test_browser_the_dashboard_template_selects_with_a_slider_categories_and_a_query_together`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_group8_filters.py::test_wg_d3_a_filter_of_true_false_values_switched_on_after_a_range_keeps_the_range` (2 cases)
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_group8_filters.py::test_wg_d3_the_counts_keep_what_they_hold_when_they_grow`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_invariance_template.py::test_t07_a_category_list_and_the_same_text_query_select_the_same_rows`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_invariance_template.py::test_t08_the_selection_grid_and_an_empty_selection`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_invariance_template.py::test_t09_the_order_of_cuts_and_their_removal`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_invariance_template.py::test_t19_every_figure_counts_the_same_selected_rows`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_invariance_template.py::test_t20_the_whole_sequence_leaves_no_trace`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_invariance_toymc.py::test_j04_the_order_of_cuts_does_not_matter`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_invariance_toymc.py::test_j05_a_table_switched_off_and_on`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_invariance_toymc.py::test_j11_nothing_acts_upwards`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_invariance_toymc.py::test_j14_four_tables_cut_at_once_in_sixteen_states`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_invariance_weights.py::test_w14_the_selection_grid_with_weights`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_invariance_weights.py::test_w15_real_slider_keys_and_list_with_weights`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_4_intersection.py::test_t35_a_nested_intersection_follows_the_same_rule` (2 cases)
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_4_intersection.py::test_t35_every_filter_rejects_every_row` (6 cases)
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_4_intersection.py::test_t35_one_filter_inverted_from_code` (2 cases)
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_4_intersection.py::test_t35_the_check_catches_wrong_rows_negative_counts_and_a_changed_child`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_4_intersection.py::test_t36_every_control_off_and_the_table_changes_length` (6 cases)
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_4_intersection.py::test_t36_one_control_on_while_the_table_changes_length` (6 cases)
- ✅ headless scenario `families/b1_sweep_n100_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n100_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n101_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n101_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n102_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n102_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n103_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n103_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n104_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n104_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n105_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n105_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n106_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n106_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n107_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n107_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n108_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n108_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n109_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n109_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n10_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n10_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n110_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n110_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n111_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n111_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n112_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n112_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n113_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n113_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n114_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n114_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n115_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n115_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n116_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n116_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n117_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n117_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n118_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n118_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n119_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n119_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n11_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n11_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n120_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n120_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n121_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n121_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n122_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n122_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n123_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n123_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n124_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n124_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n125_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n125_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n126_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n126_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n127_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n127_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n128_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n128_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n129_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n129_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n12_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n12_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n130_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n130_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n131_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n131_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n132_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n132_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n133_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n133_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n134_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n134_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n135_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n135_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n136_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n136_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n137_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n137_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n138_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n138_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n139_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n139_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n13_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n13_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n140_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n140_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n141_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n141_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n142_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n142_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n143_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n143_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n144_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n144_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n145_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n145_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n146_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n146_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n147_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n147_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n148_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n148_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n149_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n149_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n14_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n14_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n150_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n150_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n151_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n151_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n152_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n152_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n153_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n153_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n154_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n154_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n155_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n155_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n156_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n156_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n157_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n157_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n158_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n158_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n159_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n159_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n15_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n15_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n160_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n160_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n161_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n161_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n162_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n162_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n163_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n163_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n164_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n164_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n165_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n165_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n166_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n166_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n167_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n167_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n168_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n168_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n169_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n169_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n16_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n16_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n170_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n170_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n171_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n171_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n172_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n172_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n173_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n173_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n174_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n174_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n175_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n175_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n176_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n176_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n177_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n177_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n178_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n178_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n179_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n179_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n17_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n17_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n180_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n180_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n181_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n181_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n182_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n182_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n183_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n183_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n184_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n184_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n185_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n185_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n186_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n186_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n187_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n187_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n188_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n188_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n189_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n189_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n18_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n18_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n190_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n190_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n191_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n191_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n192_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n192_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n193_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n193_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n194_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n194_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n195_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n195_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n196_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n196_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n197_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n197_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n198_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n198_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n199_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n199_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n19_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n19_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n1_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n1_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n200_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n200_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n20_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n20_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n21_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n21_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n22_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n22_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n23_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n23_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n24_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n24_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n25_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n25_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n26_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n26_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n27_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n27_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n28_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n28_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n29_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n29_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n2_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n2_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n30_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n30_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n31_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n31_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n32_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n32_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n33_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n33_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n34_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n34_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n35_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n35_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n36_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n36_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n37_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n37_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n38_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n38_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n39_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n39_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n3_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n3_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n40_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n40_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n41_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n41_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n42_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n42_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n43_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n43_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n44_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n44_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n45_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n45_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n46_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n46_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n47_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n47_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n48_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n48_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n49_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n49_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n4_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n4_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n50_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n50_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n51_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n51_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n52_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n52_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n53_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n53_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n54_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n54_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n55_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n55_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n56_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n56_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n57_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n57_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n58_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n58_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n59_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n59_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n5_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n5_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n60_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n60_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n61_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n61_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n62_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n62_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n63_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n63_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n64_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n64_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n65_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n65_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n66_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n66_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n67_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n67_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n68_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n68_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n69_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n69_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n6_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n6_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n70_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n70_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n71_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n71_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n72_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n72_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n73_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n73_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n74_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n74_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n75_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n75_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n76_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n76_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n77_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n77_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n78_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n78_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n79_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n79_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n7_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n7_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n80_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n80_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n81_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n81_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n82_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n82_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n83_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n83_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n84_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n84_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n85_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n85_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n86_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n86_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n87_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n87_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n88_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n88_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n89_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n89_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n8_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n8_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n90_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n90_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n91_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n91_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n92_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n92_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n93_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n93_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n94_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n94_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n95_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n95_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n96_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n96_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n97_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n97_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n98_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n98_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n99_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n99_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n9_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n9_first_nan` (node)
- ✅ headless scenario `families/filters_k2_n20000_order_ab` (node)
- ✅ headless scenario `families/filters_k2_n20001_order_ab` (node)
- ✅ headless scenario `families/filters_k2_n32_order_ab` (node)
- ✅ headless scenario `families/filters_k2_n32_order_ba` (node)
- ✅ headless scenario `families/filters_k2_n33_order_ab` (node)
- ✅ headless scenario `families/filters_k2_n33_order_ba` (node)
- ✅ headless scenario `families/filters_k3_n32_order_abc` (node)
- ✅ headless scenario `families/filters_k3_n32_order_acb` (node)
- ✅ headless scenario `families/filters_k3_n32_order_bac` (node)
- ✅ headless scenario `families/filters_k3_n32_order_bca` (node)
- ✅ headless scenario `families/filters_k3_n32_order_cab` (node)
- ✅ headless scenario `families/filters_k3_n32_order_cba` (node)
- ✅ headless scenario `families/filters_k3_n33_order_abc` (node)
- ✅ headless scenario `families/filters_k3_n33_order_acb` (node)
- ✅ headless scenario `families/filters_k3_n33_order_bac` (node)
- ✅ headless scenario `families/filters_k3_n33_order_bca` (node)
- ✅ headless scenario `families/filters_k3_n33_order_cab` (node)
- ✅ headless scenario `families/filters_k3_n33_order_cba` (node)
- ✅ headless scenario `families/filters_k4_n32_order_abcd` (node)
- ✅ headless scenario `families/filters_k4_n32_order_abdc` (node)
- ✅ headless scenario `families/filters_k4_n32_order_acbd` (node)
- ✅ headless scenario `families/filters_k4_n32_order_acdb` (node)
- ✅ headless scenario `families/filters_k4_n32_order_adbc` (node)
- ✅ headless scenario `families/filters_k4_n32_order_adcb` (node)
- ✅ headless scenario `families/filters_k4_n32_order_bacd` (node)
- ✅ headless scenario `families/filters_k4_n32_order_badc` (node)
- ✅ headless scenario `families/filters_k4_n32_order_bcad` (node)
- ✅ headless scenario `families/filters_k4_n32_order_bcda` (node)
- ✅ headless scenario `families/filters_k4_n32_order_bdac` (node)
- ✅ headless scenario `families/filters_k4_n32_order_bdca` (node)
- ✅ headless scenario `families/filters_k4_n32_order_cabd` (node)
- ✅ headless scenario `families/filters_k4_n32_order_cadb` (node)
- ✅ headless scenario `families/filters_k4_n32_order_cbad` (node)
- ✅ headless scenario `families/filters_k4_n32_order_cbda` (node)
- ✅ headless scenario `families/filters_k4_n32_order_cdab` (node)
- ✅ headless scenario `families/filters_k4_n32_order_cdba` (node)
- ✅ headless scenario `families/filters_k4_n32_order_dabc` (node)
- ✅ headless scenario `families/filters_k4_n32_order_dacb` (node)
- ✅ headless scenario `families/filters_k4_n32_order_dbac` (node)
- ✅ headless scenario `families/filters_k4_n32_order_dbca` (node)
- ✅ headless scenario `families/filters_k4_n32_order_dcab` (node)
- ✅ headless scenario `families/filters_k4_n32_order_dcba` (node)
- ✅ headless scenario `families/filters_k4_n33_order_abcd` (node)
- ✅ headless scenario `families/filters_k4_n33_order_abdc` (node)
- ✅ headless scenario `families/filters_k4_n33_order_acbd` (node)
- ✅ headless scenario `families/filters_k4_n33_order_acdb` (node)
- ✅ headless scenario `families/filters_k4_n33_order_adbc` (node)
- ✅ headless scenario `families/filters_k4_n33_order_adcb` (node)
- ✅ headless scenario `families/filters_k4_n33_order_bacd` (node)
- ✅ headless scenario `families/filters_k4_n33_order_badc` (node)
- ✅ headless scenario `families/filters_k4_n33_order_bcad` (node)
- ✅ headless scenario `families/filters_k4_n33_order_bcda` (node)
- ✅ headless scenario `families/filters_k4_n33_order_bdac` (node)
- ✅ headless scenario `families/filters_k4_n33_order_bdca` (node)
- ✅ headless scenario `families/filters_k4_n33_order_cabd` (node)
- ✅ headless scenario `families/filters_k4_n33_order_cadb` (node)
- ✅ headless scenario `families/filters_k4_n33_order_cbad` (node)
- ✅ headless scenario `families/filters_k4_n33_order_cbda` (node)
- ✅ headless scenario `families/filters_k4_n33_order_cdab` (node)
- ✅ headless scenario `families/filters_k4_n33_order_cdba` (node)
- ✅ headless scenario `families/filters_k4_n33_order_dabc` (node)
- ✅ headless scenario `families/filters_k4_n33_order_dacb` (node)
- ✅ headless scenario `families/filters_k4_n33_order_dbac` (node)
- ✅ headless scenario `families/filters_k4_n33_order_dbca` (node)
- ✅ headless scenario `families/filters_k4_n33_order_dcab` (node)
- ✅ headless scenario `families/filters_k4_n33_order_dcba` (node)
- ✅ headless scenario `families/filters_k5_n32_order_abcde` (node)
- ✅ headless scenario `families/filters_k5_n32_order_abced` (node)
- ✅ headless scenario `families/filters_k5_n32_order_abdce` (node)
- ✅ headless scenario `families/filters_k5_n32_order_abdec` (node)
- ✅ headless scenario `families/filters_k5_n32_order_abecd` (node)
- ✅ headless scenario `families/filters_k5_n32_order_abedc` (node)
- ✅ headless scenario `families/filters_k5_n32_order_acbde` (node)
- ✅ headless scenario `families/filters_k5_n32_order_acbed` (node)
- ✅ headless scenario `families/filters_k5_n32_order_acdbe` (node)
- ✅ headless scenario `families/filters_k5_n32_order_acdeb` (node)
- ✅ headless scenario `families/filters_k5_n32_order_acebd` (node)
- ✅ headless scenario `families/filters_k5_n32_order_acedb` (node)
- ✅ headless scenario `families/filters_k5_n32_order_adbce` (node)
- ✅ headless scenario `families/filters_k5_n32_order_adbec` (node)
- ✅ headless scenario `families/filters_k5_n32_order_adcbe` (node)
- ✅ headless scenario `families/filters_k5_n32_order_adceb` (node)
- ✅ headless scenario `families/filters_k5_n32_order_adebc` (node)
- ✅ headless scenario `families/filters_k5_n32_order_adecb` (node)
- ✅ headless scenario `families/filters_k5_n32_order_aebcd` (node)
- ✅ headless scenario `families/filters_k5_n32_order_aebdc` (node)
- ✅ headless scenario `families/filters_k5_n32_order_aecbd` (node)
- ✅ headless scenario `families/filters_k5_n32_order_aecdb` (node)
- ✅ headless scenario `families/filters_k5_n32_order_aedbc` (node)
- ✅ headless scenario `families/filters_k5_n32_order_aedcb` (node)
- ✅ headless scenario `families/filters_k5_n32_order_bacde` (node)
- ✅ headless scenario `families/filters_k5_n32_order_baced` (node)
- ✅ headless scenario `families/filters_k5_n32_order_badce` (node)
- ✅ headless scenario `families/filters_k5_n32_order_badec` (node)
- ✅ headless scenario `families/filters_k5_n32_order_baecd` (node)
- ✅ headless scenario `families/filters_k5_n32_order_baedc` (node)
- ✅ headless scenario `families/filters_k5_n32_order_bcade` (node)
- ✅ headless scenario `families/filters_k5_n32_order_bcaed` (node)
- ✅ headless scenario `families/filters_k5_n32_order_bcdae` (node)
- ✅ headless scenario `families/filters_k5_n32_order_bcdea` (node)
- ✅ headless scenario `families/filters_k5_n32_order_bcead` (node)
- ✅ headless scenario `families/filters_k5_n32_order_bceda` (node)
- ✅ headless scenario `families/filters_k5_n32_order_bdace` (node)
- ✅ headless scenario `families/filters_k5_n32_order_bdaec` (node)
- ✅ headless scenario `families/filters_k5_n32_order_bdcae` (node)
- ✅ headless scenario `families/filters_k5_n32_order_bdcea` (node)
- ✅ headless scenario `families/filters_k5_n32_order_bdeac` (node)
- ✅ headless scenario `families/filters_k5_n32_order_bdeca` (node)
- ✅ headless scenario `families/filters_k5_n32_order_beacd` (node)
- ✅ headless scenario `families/filters_k5_n32_order_beadc` (node)
- ✅ headless scenario `families/filters_k5_n32_order_becad` (node)
- ✅ headless scenario `families/filters_k5_n32_order_becda` (node)
- ✅ headless scenario `families/filters_k5_n32_order_bedac` (node)
- ✅ headless scenario `families/filters_k5_n32_order_bedca` (node)
- ✅ headless scenario `families/filters_k5_n32_order_cabde` (node)
- ✅ headless scenario `families/filters_k5_n32_order_cabed` (node)
- ✅ headless scenario `families/filters_k5_n32_order_cadbe` (node)
- ✅ headless scenario `families/filters_k5_n32_order_cadeb` (node)
- ✅ headless scenario `families/filters_k5_n32_order_caebd` (node)
- ✅ headless scenario `families/filters_k5_n32_order_caedb` (node)
- ✅ headless scenario `families/filters_k5_n32_order_cbade` (node)
- ✅ headless scenario `families/filters_k5_n32_order_cbaed` (node)
- ✅ headless scenario `families/filters_k5_n32_order_cbdae` (node)
- ✅ headless scenario `families/filters_k5_n32_order_cbdea` (node)
- ✅ headless scenario `families/filters_k5_n32_order_cbead` (node)
- ✅ headless scenario `families/filters_k5_n32_order_cbeda` (node)
- ✅ headless scenario `families/filters_k5_n32_order_cdabe` (node)
- ✅ headless scenario `families/filters_k5_n32_order_cdaeb` (node)
- ✅ headless scenario `families/filters_k5_n32_order_cdbae` (node)
- ✅ headless scenario `families/filters_k5_n32_order_cdbea` (node)
- ✅ headless scenario `families/filters_k5_n32_order_cdeab` (node)
- ✅ headless scenario `families/filters_k5_n32_order_cdeba` (node)
- ✅ headless scenario `families/filters_k5_n32_order_ceabd` (node)
- ✅ headless scenario `families/filters_k5_n32_order_ceadb` (node)
- ✅ headless scenario `families/filters_k5_n32_order_cebad` (node)
- ✅ headless scenario `families/filters_k5_n32_order_cebda` (node)
- ✅ headless scenario `families/filters_k5_n32_order_cedab` (node)
- ✅ headless scenario `families/filters_k5_n32_order_cedba` (node)
- ✅ headless scenario `families/filters_k5_n32_order_dabce` (node)
- ✅ headless scenario `families/filters_k5_n32_order_dabec` (node)
- ✅ headless scenario `families/filters_k5_n32_order_dacbe` (node)
- ✅ headless scenario `families/filters_k5_n32_order_daceb` (node)
- ✅ headless scenario `families/filters_k5_n32_order_daebc` (node)
- ✅ headless scenario `families/filters_k5_n32_order_daecb` (node)
- ✅ headless scenario `families/filters_k5_n32_order_dbace` (node)
- ✅ headless scenario `families/filters_k5_n32_order_dbaec` (node)
- ✅ headless scenario `families/filters_k5_n32_order_dbcae` (node)
- ✅ headless scenario `families/filters_k5_n32_order_dbcea` (node)
- ✅ headless scenario `families/filters_k5_n32_order_dbeac` (node)
- ✅ headless scenario `families/filters_k5_n32_order_dbeca` (node)
- ✅ headless scenario `families/filters_k5_n32_order_dcabe` (node)
- ✅ headless scenario `families/filters_k5_n32_order_dcaeb` (node)
- ✅ headless scenario `families/filters_k5_n32_order_dcbae` (node)
- ✅ headless scenario `families/filters_k5_n32_order_dcbea` (node)
- ✅ headless scenario `families/filters_k5_n32_order_dceab` (node)
- ✅ headless scenario `families/filters_k5_n32_order_dceba` (node)
- ✅ headless scenario `families/filters_k5_n32_order_deabc` (node)
- ✅ headless scenario `families/filters_k5_n32_order_deacb` (node)
- ✅ headless scenario `families/filters_k5_n32_order_debac` (node)
- ✅ headless scenario `families/filters_k5_n32_order_debca` (node)
- ✅ headless scenario `families/filters_k5_n32_order_decab` (node)
- ✅ headless scenario `families/filters_k5_n32_order_decba` (node)
- ✅ headless scenario `families/filters_k5_n32_order_eabcd` (node)
- ✅ headless scenario `families/filters_k5_n32_order_eabdc` (node)
- ✅ headless scenario `families/filters_k5_n32_order_eacbd` (node)
- ✅ headless scenario `families/filters_k5_n32_order_eacdb` (node)
- ✅ headless scenario `families/filters_k5_n32_order_eadbc` (node)
- ✅ headless scenario `families/filters_k5_n32_order_eadcb` (node)
- ✅ headless scenario `families/filters_k5_n32_order_ebacd` (node)
- ✅ headless scenario `families/filters_k5_n32_order_ebadc` (node)
- ✅ headless scenario `families/filters_k5_n32_order_ebcad` (node)
- ✅ headless scenario `families/filters_k5_n32_order_ebcda` (node)
- ✅ headless scenario `families/filters_k5_n32_order_ebdac` (node)
- ✅ headless scenario `families/filters_k5_n32_order_ebdca` (node)
- ✅ headless scenario `families/filters_k5_n32_order_ecabd` (node)
- ✅ headless scenario `families/filters_k5_n32_order_ecadb` (node)
- ✅ headless scenario `families/filters_k5_n32_order_ecbad` (node)
- ✅ headless scenario `families/filters_k5_n32_order_ecbda` (node)
- ✅ headless scenario `families/filters_k5_n32_order_ecdab` (node)
- ✅ headless scenario `families/filters_k5_n32_order_ecdba` (node)
- ✅ headless scenario `families/filters_k5_n32_order_edabc` (node)
- ✅ headless scenario `families/filters_k5_n32_order_edacb` (node)
- ✅ headless scenario `families/filters_k5_n32_order_edbac` (node)
- ✅ headless scenario `families/filters_k5_n32_order_edbca` (node)
- ✅ headless scenario `families/filters_k5_n32_order_edcab` (node)
- ✅ headless scenario `families/filters_k5_n32_order_edcba` (node)
- ✅ headless scenario `families/filters_k5_n33_order_abcde` (node)
- ✅ headless scenario `families/filters_k5_n33_order_abced` (node)
- ✅ headless scenario `families/filters_k5_n33_order_abdce` (node)
- ✅ headless scenario `families/filters_k5_n33_order_abdec` (node)
- ✅ headless scenario `families/filters_k5_n33_order_abecd` (node)
- ✅ headless scenario `families/filters_k5_n33_order_abedc` (node)
- ✅ headless scenario `families/filters_k5_n33_order_acbde` (node)
- ✅ headless scenario `families/filters_k5_n33_order_acbed` (node)
- ✅ headless scenario `families/filters_k5_n33_order_acdbe` (node)
- ✅ headless scenario `families/filters_k5_n33_order_acdeb` (node)
- ✅ headless scenario `families/filters_k5_n33_order_acebd` (node)
- ✅ headless scenario `families/filters_k5_n33_order_acedb` (node)
- ✅ headless scenario `families/filters_k5_n33_order_adbce` (node)
- ✅ headless scenario `families/filters_k5_n33_order_adbec` (node)
- ✅ headless scenario `families/filters_k5_n33_order_adcbe` (node)
- ✅ headless scenario `families/filters_k5_n33_order_adceb` (node)
- ✅ headless scenario `families/filters_k5_n33_order_adebc` (node)
- ✅ headless scenario `families/filters_k5_n33_order_adecb` (node)
- ✅ headless scenario `families/filters_k5_n33_order_aebcd` (node)
- ✅ headless scenario `families/filters_k5_n33_order_aebdc` (node)
- ✅ headless scenario `families/filters_k5_n33_order_aecbd` (node)
- ✅ headless scenario `families/filters_k5_n33_order_aecdb` (node)
- ✅ headless scenario `families/filters_k5_n33_order_aedbc` (node)
- ✅ headless scenario `families/filters_k5_n33_order_aedcb` (node)
- ✅ headless scenario `families/filters_k5_n33_order_bacde` (node)
- ✅ headless scenario `families/filters_k5_n33_order_baced` (node)
- ✅ headless scenario `families/filters_k5_n33_order_badce` (node)
- ✅ headless scenario `families/filters_k5_n33_order_badec` (node)
- ✅ headless scenario `families/filters_k5_n33_order_baecd` (node)
- ✅ headless scenario `families/filters_k5_n33_order_baedc` (node)
- ✅ headless scenario `families/filters_k5_n33_order_bcade` (node)
- ✅ headless scenario `families/filters_k5_n33_order_bcaed` (node)
- ✅ headless scenario `families/filters_k5_n33_order_bcdae` (node)
- ✅ headless scenario `families/filters_k5_n33_order_bcdea` (node)
- ✅ headless scenario `families/filters_k5_n33_order_bcead` (node)
- ✅ headless scenario `families/filters_k5_n33_order_bceda` (node)
- ✅ headless scenario `families/filters_k5_n33_order_bdace` (node)
- ✅ headless scenario `families/filters_k5_n33_order_bdaec` (node)
- ✅ headless scenario `families/filters_k5_n33_order_bdcae` (node)
- ✅ headless scenario `families/filters_k5_n33_order_bdcea` (node)
- ✅ headless scenario `families/filters_k5_n33_order_bdeac` (node)
- ✅ headless scenario `families/filters_k5_n33_order_bdeca` (node)
- ✅ headless scenario `families/filters_k5_n33_order_beacd` (node)
- ✅ headless scenario `families/filters_k5_n33_order_beadc` (node)
- ✅ headless scenario `families/filters_k5_n33_order_becad` (node)
- ✅ headless scenario `families/filters_k5_n33_order_becda` (node)
- ✅ headless scenario `families/filters_k5_n33_order_bedac` (node)
- ✅ headless scenario `families/filters_k5_n33_order_bedca` (node)
- ✅ headless scenario `families/filters_k5_n33_order_cabde` (node)
- ✅ headless scenario `families/filters_k5_n33_order_cabed` (node)
- ✅ headless scenario `families/filters_k5_n33_order_cadbe` (node)
- ✅ headless scenario `families/filters_k5_n33_order_cadeb` (node)
- ✅ headless scenario `families/filters_k5_n33_order_caebd` (node)
- ✅ headless scenario `families/filters_k5_n33_order_caedb` (node)
- ✅ headless scenario `families/filters_k5_n33_order_cbade` (node)
- ✅ headless scenario `families/filters_k5_n33_order_cbaed` (node)
- ✅ headless scenario `families/filters_k5_n33_order_cbdae` (node)
- ✅ headless scenario `families/filters_k5_n33_order_cbdea` (node)
- ✅ headless scenario `families/filters_k5_n33_order_cbead` (node)
- ✅ headless scenario `families/filters_k5_n33_order_cbeda` (node)
- ✅ headless scenario `families/filters_k5_n33_order_cdabe` (node)
- ✅ headless scenario `families/filters_k5_n33_order_cdaeb` (node)
- ✅ headless scenario `families/filters_k5_n33_order_cdbae` (node)
- ✅ headless scenario `families/filters_k5_n33_order_cdbea` (node)
- ✅ headless scenario `families/filters_k5_n33_order_cdeab` (node)
- ✅ headless scenario `families/filters_k5_n33_order_cdeba` (node)
- ✅ headless scenario `families/filters_k5_n33_order_ceabd` (node)
- ✅ headless scenario `families/filters_k5_n33_order_ceadb` (node)
- ✅ headless scenario `families/filters_k5_n33_order_cebad` (node)
- ✅ headless scenario `families/filters_k5_n33_order_cebda` (node)
- ✅ headless scenario `families/filters_k5_n33_order_cedab` (node)
- ✅ headless scenario `families/filters_k5_n33_order_cedba` (node)
- ✅ headless scenario `families/filters_k5_n33_order_dabce` (node)
- ✅ headless scenario `families/filters_k5_n33_order_dabec` (node)
- ✅ headless scenario `families/filters_k5_n33_order_dacbe` (node)
- ✅ headless scenario `families/filters_k5_n33_order_daceb` (node)
- ✅ headless scenario `families/filters_k5_n33_order_daebc` (node)
- ✅ headless scenario `families/filters_k5_n33_order_daecb` (node)
- ✅ headless scenario `families/filters_k5_n33_order_dbace` (node)
- ✅ headless scenario `families/filters_k5_n33_order_dbaec` (node)
- ✅ headless scenario `families/filters_k5_n33_order_dbcae` (node)
- ✅ headless scenario `families/filters_k5_n33_order_dbcea` (node)
- ✅ headless scenario `families/filters_k5_n33_order_dbeac` (node)
- ✅ headless scenario `families/filters_k5_n33_order_dbeca` (node)
- ✅ headless scenario `families/filters_k5_n33_order_dcabe` (node)
- ✅ headless scenario `families/filters_k5_n33_order_dcaeb` (node)
- ✅ headless scenario `families/filters_k5_n33_order_dcbae` (node)
- ✅ headless scenario `families/filters_k5_n33_order_dcbea` (node)
- ✅ headless scenario `families/filters_k5_n33_order_dceab` (node)
- ✅ headless scenario `families/filters_k5_n33_order_dceba` (node)
- ✅ headless scenario `families/filters_k5_n33_order_deabc` (node)
- ✅ headless scenario `families/filters_k5_n33_order_deacb` (node)
- ✅ headless scenario `families/filters_k5_n33_order_debac` (node)
- ✅ headless scenario `families/filters_k5_n33_order_debca` (node)
- ✅ headless scenario `families/filters_k5_n33_order_decab` (node)
- ✅ headless scenario `families/filters_k5_n33_order_decba` (node)
- ✅ headless scenario `families/filters_k5_n33_order_eabcd` (node)
- ✅ headless scenario `families/filters_k5_n33_order_eabdc` (node)
- ✅ headless scenario `families/filters_k5_n33_order_eacbd` (node)
- ✅ headless scenario `families/filters_k5_n33_order_eacdb` (node)
- ✅ headless scenario `families/filters_k5_n33_order_eadbc` (node)
- ✅ headless scenario `families/filters_k5_n33_order_eadcb` (node)
- ✅ headless scenario `families/filters_k5_n33_order_ebacd` (node)
- ✅ headless scenario `families/filters_k5_n33_order_ebadc` (node)
- ✅ headless scenario `families/filters_k5_n33_order_ebcad` (node)
- ✅ headless scenario `families/filters_k5_n33_order_ebcda` (node)
- ✅ headless scenario `families/filters_k5_n33_order_ebdac` (node)
- ✅ headless scenario `families/filters_k5_n33_order_ebdca` (node)
- ✅ headless scenario `families/filters_k5_n33_order_ecabd` (node)
- ✅ headless scenario `families/filters_k5_n33_order_ecadb` (node)
- ✅ headless scenario `families/filters_k5_n33_order_ecbad` (node)
- ✅ headless scenario `families/filters_k5_n33_order_ecbda` (node)
- ✅ headless scenario `families/filters_k5_n33_order_ecdab` (node)
- ✅ headless scenario `families/filters_k5_n33_order_ecdba` (node)
- ✅ headless scenario `families/filters_k5_n33_order_edabc` (node)
- ✅ headless scenario `families/filters_k5_n33_order_edacb` (node)
- ✅ headless scenario `families/filters_k5_n33_order_edbac` (node)
- ✅ headless scenario `families/filters_k5_n33_order_edbca` (node)
- ✅ headless scenario `families/filters_k5_n33_order_edcab` (node)
- ✅ headless scenario `families/filters_k5_n33_order_edcba` (node)
- ✅ headless scenario `histograms/claude10_two_ranges_alternating_moves` (browser, node)
- ✅ headless scenario `known_defects/b1_two_filters_missing_values` (browser, node)
- ✅ headless scenario `known_defects/claude3_b1_three_filters_missing_values` (browser, node)
- 🧨 headless scenario `known_defects/vehicle_b1_two_filters_missing_values__b1_reintroduced` (browser, node)
- 🧨 headless scenario `known_defects/vehicle_claude3_b1_three_filters_missing_values__b1_reintroduced` (node)

</details>

<details>
<summary><strong>FILTER.invariance_missing</strong> — Invariance tests of the missing values and popups (15 tests)</summary>

- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_invariance_missing.py::test_d4_a_fault_put_into_the_page_is_caught` (9 cases)
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_invariance_missing.py::test_d4_a_malformed_selection_is_refused_by_the_read`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_invariance_missing.py::test_d4_a_narrower_cut_keeps_a_subset_and_signed_weights_break_monotony`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_invariance_missing.py::test_d4_a_replaced_table_is_followed`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_invariance_missing.py::test_d4_each_controls_own_rows_are_compared_in_the_combined_mode`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_invariance_missing.py::test_d4_each_table_line_is_in_the_tab_of_its_own_controls`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_invariance_missing.py::test_d4_real_clicks_on_a_popup_and_keys_on_a_slider`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_invariance_missing.py::test_d4_replacements_of_equal_word_count_and_with_every_control_off`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_invariance_missing.py::test_d4_restore_after_an_exception_and_the_conditioned_state`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_invariance_missing.py::test_d4_sweep_combined` (8 cases)
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_invariance_missing.py::test_d4_sweep_isolated` (8 cases)
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_invariance_missing.py::test_d4_the_command_for_real_pages_reports_coverage_and_fails_on_a_fault`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_invariance_missing.py::test_d4_the_command_refuses_work_it_cannot_do_and_reports_its_scope`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_invariance_missing.py::test_d4_the_number_of_bins_changes_the_bins_not_the_total`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_invariance_missing.py::test_d4_the_page_at_load_equals_the_reference`

</details>

<details>
<summary><strong>FILTER.multiSelect</strong> — Multi-select filter (11 tests)</summary>

- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_4_closure.py::test_2c09_numeric_infinities_in_a_mixed_list_are_missing`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_4_closure.py::test_2c09_pd_na_in_the_authors_list_is_no_choice`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_4_closure.py::test_2c09_the_text_na_is_an_ordinary_value`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_4_list_rule.py::test_t32_a_restricted_list_keeps_off_list_values_apart`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_4_list_rule.py::test_t32_a_select_and_a_multiselect_on_one_column`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_4_list_rule.py::test_t32_multiselect_every_state_with_29_to_32_values` (4 cases)
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_4_list_rule.py::test_t32_two_lists_of_choices_on_one_column`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_4_register.py::test_s2_1_the_empty_text_can_be_selected_in_a_multiselect`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_4_register.py::test_s2_3_lists_of_different_types_on_one_column_keep_their_own_rows` (2 cases)
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_4_register.py::test_s2_3_two_values_with_the_same_text_are_refused_by_name`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_4_register.py::test_s2_6_no_choice_for_a_missing_value`

</details>

<details>
<summary><strong>FILTER.multiSelectBitmask</strong> — Bit-mask filter (4 tests)</summary>

- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_4_closure.py::test_2c09_a_sparse_signed_whitelist_keeps_its_exact_rows`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_4_list_rule.py::test_t33_bitmask_off_on_and_not_in_every_mode` (5 cases)
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_4_list_rule.py::test_t6_the_bitmask_default_keeps_todays_rows` (5 cases)
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_4_register.py::test_s2_2_a_negative_raw_value_in_a_whitelist_is_kept`

</details>

<details>
<summary><strong>FILTER.range</strong> — Range filter (157 tests)</summary>

- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_batch1_selection.py::test_control_b1_one_widget_narrower_at_load_selects_its_rows`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_batch1_selection.py::test_control_b2_after_a_move_and_the_restore_the_1d_histogram_follows`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_batch1_selection.py::test_control_t1_with_the_monopole_widget_at_full_range_equals_pandas`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_batch1_selection.py::test_control_wt_d6_the_same_widget_on_a_lossless_column_keeps_every_row`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_batch1_selection.py::test_falsifier_c1_phantom_rows_put_back_are_caught_by_the_general_check`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_batch1_selection.py::test_falsifier_the_general_check_also_runs_after_a_plain_read`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_batch1_selection.py::test_strict_c1_a_disabled_toggleable_range_alone_selects_exactly_the_tables_rows` (7 cases)
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_batch1_selection.py::test_strict_c4_slider_ends_follow_the_half_step_rule`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_batch1_selection.py::test_strict_wt_d6_a_full_range_widget_keeps_every_exported_row`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_batch1_selection.py::test_the_general_check_failing_itself_is_a_failure`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_batch1_selection.py::test_the_general_check_never_decodes_a_compressed_table`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_batch1_selection.py::test_the_general_check_reports_a_current_filter_it_cannot_read`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_batch1_selection.py::test_the_selection_table_still_shows_the_widget_values`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_group6_small_fixes.py::test_control_g5_the_automatic_sliders_of_a_table_with_rows_span_its_values`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_group6_small_fixes.py::test_g5_a_table_without_rows_and_automatic_sliders_is_built_with_a_neutral_range`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_invariance_template.py::test_t06_a_slider_and_the_same_text_query_select_the_same_rows_and_bins`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_invariance_template.py::test_t08_the_selection_grid_and_an_empty_selection`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_invariance_toymc.py::test_j01_a_collision_cut_acts_through_the_joins`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_invariance_toymc.py::test_j02_a_track_cut_acts_on_both_tracks_of_a_v0_and_on_the_bachelor`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_invariance_toymc.py::test_j03_pos_and_neg_are_separate_and_together_equal_the_tracks_cut_for_v0s`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_invariance_toymc.py::test_j06_a_sliders_own_switch_off_equals_the_slider_at_full_range`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_invariance_toymc.py::test_j13_a_cascade_follows_the_cut_on_its_v0`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_invariance_toymc.py::test_j17_the_mouse_and_the_keyboard_move_the_selection`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_invariance_weights.py::test_w15_real_slider_keys_and_list_with_weights`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_node_histograms.py::test_histograms_follow_a_range_filter_and_its_restoration` (4 cases)
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_4_closure.py::test_2c12_a_control_on_a_joined_view_is_refused_by_name`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_4_controls.py::test_t10_a_zero_step_never_switches_the_filter_or_remove_missing_off`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_4_controls.py::test_t10_live_edits_of_the_spinner_pair` (20 cases)
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_4_controls.py::test_t12_a_control_on_an_alias_never_cuts_by_a_neutral_interval` (7 cases)
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_4_controls.py::test_t12_after_a_revision_the_tables_figures_count_the_controls_rows` (6 cases)
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_4_controls.py::test_t12_an_alias_without_a_finite_value_fails_safely` (3 cases)
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_4_controls.py::test_t12_explicit_limits_on_an_alias_build` (2 cases)
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_4_controls.py::test_t12_sigma_types_on_an_alias_are_refused_at_page_build` (9 cases)
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_4_controls.py::test_t13_a_non_numeric_range_column_is_refused_by_name` (3 cases)
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_4_controls.py::test_t13_a_page_value_is_accepted_on_a_page_without_controls` (2 cases)
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_4_controls.py::test_t13_a_parameter_control_gets_no_popup` (2 cases)
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_4_controls.py::test_t13_an_invalid_page_value_is_refused_by_name` (2 cases)
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_4_controls.py::test_t13_an_invalid_page_value_is_refused_on_a_page_without_controls`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_4_controls.py::test_t13_an_unknown_local_missing_value_is_refused_by_name` (3 cases)
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_4_controls.py::test_t13_missing_on_a_bitmask_control_is_refused`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_4_controls.py::test_t13_missing_on_the_text_query_is_refused`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_4_controls.py::test_t13_missing_or_outside_on_a_parameter_control_is_refused` (4 cases)
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_4_controls.py::test_t13_only_on_a_column_proven_without_missing_values_is_refused` (6 cases)
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_4_controls.py::test_t13_outside_must_be_true_or_false` (3 cases)
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_4_controls.py::test_t13_the_filter_model_refuses_an_invalid_value` (3 cases)
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_4_controls.py::test_t17_a_named_control_keeps_its_layout_name` (3 cases)
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_4_controls.py::test_t17_toggleable_starts_the_control_off_and_the_old_button_is_gone` (6 cases)
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_4_controls.py::test_t4_t5_every_control_keeps_numpys_rows_on_the_page` (7 cases)
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_4_controls.py::test_t4_t5_the_local_setting_wins_over_the_page_default` (7 cases)
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_4_controls.py::test_t8_a_span_too_wide_to_represent_is_refused_by_name` (18 cases)
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_4_controls.py::test_t8_automatic_limits_come_from_the_finite_values` (90 cases)
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_4_controls.py::test_t8_degenerate_columns_get_valid_limits_and_stay_on` (180 cases)
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_4_controls.py::test_t8_extreme_limits_reach_the_page_as_finite_numbers` (15 cases)
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_4_controls.py::test_t8_extreme_spans_keep_their_true_ends` (12 cases)
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_4_controls.py::test_t8_integer_like_bins_are_accepted` (2 cases)
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_4_controls.py::test_t8_invalid_explicit_limits_are_refused_by_name` (12 cases)
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_4_controls.py::test_t8_invalid_settings_are_refused_by_name` (39 cases)
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_4_controls.py::test_t8_sigma_tm_follows_scipy` (15 cases)
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_4_controls.py::test_t8_sigma_tm_small_and_empty_trimmed_samples` (3 cases)
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_4_controls.py::test_t8_the_display_midpoint_is_not_the_mean`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_4_controls.py::test_t8_the_extreme_cut_check_requires_half_a_step` (4 cases)
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_4_controls.py::test_t8_the_scipy_oracle_gives_the_measured_numbers`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_4_controls.py::test_t8_the_spinner_pair_takes_the_columns_limits_even_when_limits_are_written`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_4_controls.py::test_t8_valid_custom_settings_are_used` (18 cases)
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_4_controls.py::test_t9_t17_each_popup_choice_sets_the_state_with_one_signal` (3 cases)
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_4_controls.py::test_t9_the_choice_check_catches_a_lost_cut_and_a_wrong_state`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_4_controls.py::test_t9_the_popup_items_follow_what_the_column_can_contain` (21 cases)
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_4_controls.py::test_t9_the_start_state_follows_the_precedence` (42 cases)
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_4_controls.py::test_t9_the_start_state_keeps_numpys_rows` (14 cases)
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_4_controls.py::test_t9_the_start_state_on_a_column_without_missing_values` (12 cases)
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_4_controls.py::test_t9_the_three_choices_on_a_column_without_missing_values` (3 cases)
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_4_corrections.py::test_h01_a_filter_on_a_missing_column_stops_with_an_error_that_names_it`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_4_corrections.py::test_h03_explicit_limits_on_a_text_column_are_refused_by_name` (3 cases)
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_4_corrections.py::test_h03_explicit_limits_wider_than_the_largest_double_are_refused_by_name` (3 cases)
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_4_corrections.py::test_h03_explicit_subnormal_limits_get_a_positive_step` (3 cases)
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_4_corrections.py::test_h05_an_explicit_missing_none_is_refused_by_name` (3 cases)
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_4_corrections.py::test_h05_the_filter_in_the_browser_refuses_an_invalid_missing_option`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_4_corrections.py::test_h06_a_new_table_of_the_filter_shows_its_limits_and_keeps_the_open_cut`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_4_corrections.py::test_h06_the_spinner_pair_follows_the_data_without_moving_the_entered_cut`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_4_figures.py::test_e03_classic_profile_errors_with_other_weights_in_each_state_of_b` (3 cases)
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_4_figures.py::test_e03_the_load_check_refuses_wrong_classic_errors` (5 cases)
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_4_figures.py::test_ka_the_known_answers_are_those_of_the_table` (2 cases)
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_4_figures.py::test_ka_the_page_builds_with_its_controls_figures_and_explanation`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_4_figures.py::test_ka_the_standalone_check_compares_every_bin_without_broadcasting` (5 cases)
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_4_figures.py::test_t11_missing_values_stay_missing_after_decoding` (2 cases)
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_4_figures.py::test_t11_t14_the_states_of_b_on_plain_and_compressed_pages` (3 cases)
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_4_figures.py::test_t14_signed_and_not_finite_weights_with_a_minimum_of_rows_draw_dfdraws_lines`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_4_figures.py::test_t14_the_facet_grid_profile_of_the_controls_own_column_follows_dfdraw` (2 cases)
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_4_figures.py::test_t14_the_scatter_samples_the_rows_with_a_missing_b_and_draws_no_point_there`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_4_figures.py::test_t14_the_signed_weight_check_refuses_empty_curves_and_wrong_statistics` (5 cases)
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_4_figures.py::test_t14_the_signed_weight_fixture_keeps_and_hides_points_in_each_curve`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_4_figures.py::test_t1_at_load_every_row_is_selected_and_each_figure_counts_its_eligible_rows` (3 cases)
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_4_figures.py::test_t1_the_load_check_refuses_a_profile_of_one_value`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_4_popup_browser.py::test_t14_the_scatter_draws_no_point_for_a_missing_b`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_4_popup_browser.py::test_t15_a_missing_tab_and_a_legend_in_one_tab_only_are_refused`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_4_popup_browser.py::test_t15_an_overlap_of_texts_already_at_the_start_commit_is_not_this_stages`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_4_popup_browser.py::test_t15_the_button_sits_on_the_title_row_and_no_control_grows` (6 cases)
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_4_popup_browser.py::test_t15_the_label_check_catches_an_ellipsis_and_a_narrow_button`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_4_popup_browser.py::test_t15_the_layout_helpers_pass_a_correct_control`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_4_popup_browser.py::test_t15_the_layout_helpers_refuse_a_wrong_control` (7 cases)
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_4_popup_browser.py::test_t15_the_open_menu_lies_over_the_page` (2 cases)
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_4_popup_browser.py::test_t15_the_page_width_is_compared_with_the_start_commits` (7 cases)
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_4_popup_browser.py::test_t15_the_popup_by_click_keys_escape_and_a_click_outside` (3 cases)
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_4_popup_browser.py::test_t15_the_reconstruction_of_the_start_commit_is_its_builder` (2 cases)
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_4_popup_browser.py::test_t15_the_tab_check_catches_a_button_out_of_the_tab_order`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_4_range_rule.py::test_t10_equal_and_crossed_ends_in_every_state_and_back` (2 cases)
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_4_range_rule.py::test_t16_a_row_window_set_before_the_first_read_is_kept_by_both_accessors` (3 cases)
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_4_range_rule.py::test_t16_the_shape_checks_catch_wrong_outputs`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_4_range_rule.py::test_t16_the_two_caches_agree_after_every_change` (7 cases)
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_4_range_rule.py::test_t17_one_change_signal_per_direct_property_change_with_the_final_rows`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_4_range_rule.py::test_t17_the_warning_range_empty_follows_the_rows_kept` (2 cases)
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_4_range_rule.py::test_t2_t3_t9_every_state_keeps_numpys_rows` (10 cases)
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_4_range_rule.py::test_t6_invariance_a_column_without_missing_values_selects_todays_rows`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_4_range_rule.py::test_t7_the_default_state_keeps_the_rows_with_a_missing_value` (6 cases)
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_4_range_rule.py::test_t9_off_keeps_the_saved_range_and_switching_on_gives_it_back`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_4_register.py::test_a1_explicit_int8_limits_do_not_overflow`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_4_render_cost.py::test_h07_an_action_costs_no_more_drawing_than_on_the_start_commit` (2 cases)
- ⏭️ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_4_speed.py::test_t38_preflight_the_start_tree_and_one_small_page`
- ⏭️ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_4_speed.py::test_t38_the_default_keep_missing_on_one_page`
- ⏭️ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_4_speed.py::test_t38_the_limit_against_the_start_commit`
- ⏭️ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_4_speed.py::test_t38_the_start_commit_and_the_stage_on_one_page` (4 cases)
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_4_speed_gate.py::test_t38_a_changed_driver_or_dependency_changes_the_digest` (4 cases)
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_4_speed_gate.py::test_t38_a_page_built_in_the_other_mode_is_found`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_4_speed_gate.py::test_t38_a_slow_switch_off_hidden_in_a_pooled_series_is_refused`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_4_speed_gate.py::test_t38_a_swapped_pair_of_rows_is_found`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_4_speed_gate.py::test_t38_a_wrong_figure_is_found` (3 cases)
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_4_speed_gate.py::test_t38_a_wrong_row_in_a_later_reset_is_found`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_4_speed_gate.py::test_t38_every_repeat_of_every_step_is_checked`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_4_speed_gate.py::test_t38_the_browsers_digest_is_numpys`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_4_speed_gate.py::test_t38_the_calibration_page_check_reads_dfdraws_numbers` (5 cases)
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_4_speed_gate.py::test_t38_the_gate_passes_a_good_run`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_4_speed_gate.py::test_t38_the_gate_refuses_a_bad_run` (37 cases)
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_4_speed_gate.py::test_t38_the_inventory_of_a_complete_run`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_4_speed_gate.py::test_t38_the_protocol_is_frozen`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_4_speed_gate.py::test_t38_the_start_tree_check_refuses_a_changed_tree`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_4_speed_gate.py::test_t38_the_statistics`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_widgets.py::test_chromium_real_keyboard_on_range_slider_updates_histogram`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_widgets.py::test_chromium_wg_d1_the_page_loads_and_shows_the_widget`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_widgets.py::test_control_wg_d1_with_a_second_active_filter_the_page_loads`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_widgets.py::test_control_wg_d2_the_same_range_without_toggle_selects_its_rows` (2 cases)
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_widgets.py::test_node_range_slider_selection_and_weighted_histogram` (2 cases)
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_widgets.py::test_node_range_slider_updates_nd_profile_after_each_move`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_widgets.py::test_node_scalar_slider_selection_and_histogram`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_widgets.py::test_node_scratch_muted_widget_callback_is_caught`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_widgets.py::test_node_spinner_range_each_endpoint_callback_and_histogram`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_widgets.py::test_node_toggleable_range_activation_and_restore`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_widgets.py::test_strict_wg_d2_an_enabled_toggleable_range_selects_its_rows` (2 cases)
- ✅ headless scenario `chain/deep_widget_filter_alias_stack_profile` (browser, node)
- ✅ headless scenario `histograms/gpt24_empty_selection_shifted_range` (browser, node)
- ✅ headless scenario `histograms/plain_1d_2d_one_range_two_moves` (browser, node)
- ✅ headless scenario `known_defects/b8_1d_histogram_counts_nan_in_bin0` (browser, node)
- ✅ headless scenario `known_defects/claude10_b8_weighted_1d_histogram_nan_in_bin0` (browser, node)
- ✅ headless scenario `known_defects/claude3_b8_weighted_1d_histogram` (browser, node)
- ✅ headless scenario `known_defects/vehicle_b8_1d_histogram_counts_nan_in_bin0__b8_reintroduced` (node)
- ✅ headless scenario `known_defects/vehicle_claude10_b8_weighted_1d_histogram_nan_in_bin0__b8_reintroduced` (node)
- ✅ headless scenario `known_defects/vehicle_claude3_b8_weighted_1d_histogram__b8_reintroduced` (node)
- ✅ headless scenario `selection/rb1_nan_excluded_at_full_bounds` (browser, node)

</details>

<details>
<summary><strong>FILTER.select</strong> — Select filter (15 tests)</summary>

- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_4_list_popup_browser.py::test_t37_every_item_of_every_list_popup_by_clicks`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_4_list_popup_browser.py::test_t37_no_control_is_taller_than_at_the_start_commit`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_4_list_popup_browser.py::test_t37_the_select_popup_by_keys_escape_and_a_click_outside`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_4_list_rule.py::test_t13_list_options_are_refused_by_name` (2 cases)
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_4_list_rule.py::test_t13_t17_the_start_state_of_a_list_control` (16 cases)
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_4_list_rule.py::test_t13_the_list_filter_refuses_an_invalid_missing_value_before_anything_changes`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_4_list_rule.py::test_t31_an_old_nan_default_is_translated_or_refused_by_name`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_4_list_rule.py::test_t31_select_every_state_keeps_numpys_rows` (3 cases)
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_4_list_rule.py::test_t31_t32_a_column_without_missing_values_has_three_items` (2 cases)
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_4_list_rule.py::test_t31_t32_empty_and_all_missing_columns_are_safe` (4 cases)
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_4_list_rule.py::test_t31_t32_the_list_has_no_synthetic_entry` (6 cases)
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_4_list_rule.py::test_t6_a_list_control_without_missing_values_keeps_todays_rows` (2 cases)
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_4_list_rule.py::test_the_oracle_gives_the_rows_of_the_proposals_fixture`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_4_register.py::test_s2_1_the_empty_text_can_be_selected_in_a_select`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_4_register.py::test_s2_4_a_restricted_select_without_default_starts_at_a_present_value`

</details>

<details>
<summary><strong>FILTER.statistics</strong> — Selection statistics (22 tests)</summary>

- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_4_closure.py::test_2c07_the_stage_3_statistics_helper_is_strict`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_4_closure.py::test_2c11_numbers_of_a_table_that_cannot_be_counted_are_not_left_standing`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_4_closure.py::test_2c12_a_table_line_in_every_tab_of_its_controls`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_4_closure.py::test_2c12_a_table_with_controls_and_no_figure_has_its_line`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_4_closure.py::test_2c12_linked_tables_each_keep_their_own_rows_and_the_join_follows_its_relation`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_4_final.py::test_the_longest_numbers_fit_on_their_title_rows`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_4_register.py::test_s3_2_the_selection_table_has_no_is_active_column`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_4_register.py::test_s4_01_a_shared_column_changed_in_place_is_counted_again`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_4_statistics.py::test_t18_only_here_is_what_comes_back_when_the_control_alone_is_switched_off`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_4_statistics.py::test_t18_t19_t27_t29_every_number_after_every_action`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_4_statistics.py::test_t20_both_counting_forms_and_lengths_across_the_32_row_words` (12 cases)
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_4_statistics.py::test_t21_other_bits_with_the_same_table_rows`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_4_statistics.py::test_t21_the_numbers_refresh_when_the_intersection_says_nothing`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_4_statistics.py::test_t22_the_four_configurations` (4 cases)
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_4_statistics.py::test_t22_without_control_counts_the_selection_table_still_counts`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_4_statistics.py::test_t24_a_filter_inverted_from_code_is_counted_by_its_inverted_rows`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_4_statistics.py::test_t25_two_tables_each_count_their_own_rows`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_4_statistics.py::test_t28_the_oracles_rounding_gives_the_proposals_examples`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_4_statistics.py::test_t28_the_rounding_of_the_title_row`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_4_statistics_browser.py::test_t26_a_long_title_is_shortened_and_the_cut_kept`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_4_statistics_browser.py::test_t26_no_control_is_taller_than_at_the_start_commit` (2 cases)
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_4_statistics_browser.py::test_t26_the_numbers_shown_after_clicks` (3 cases)

</details>

<details>
<summary><strong>FILTER.statistics_checks</strong> — Self-consistency checks of the statistics (5 tests)</summary>

- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_4_closure.py::test_2c11_counts_are_never_taken_from_another_table_of_the_same_length`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_4_final.py::test_s4_07_the_basic_check_counts_each_pass_once`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_4_register.py::test_s4_02_a_short_selection_vector_is_found`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_4_register.py::test_s4_04_a_line_without_its_table_is_marked`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_4_register.py::test_s4_05_a_problem_gone_before_the_end_still_fails_the_test`

</details>

<details>
<summary><strong>FILTER.text_query</strong> — Text query (textQuery widget, ColumnFilter) (71 tests)</summary>

- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_display.py::test_a_change_of_the_parameters_after_the_function_is_built_is_checked_again`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_display.py::test_a_column_named_like_an_argument_of_the_vector_function_is_refused_by_name` (2 cases)
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_display.py::test_a_column_written_with_escapes_is_given_to_the_query`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_display.py::test_a_corrected_query_clears_the_red_field`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_display.py::test_a_function_that_uses_a_column_whose_name_is_not_plain_ascii_is_refused_by_name` (2 cases)
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_display.py::test_a_function_that_uses_a_parameter_that_cannot_be_passed_is_refused`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_display.py::test_a_function_using_eval_built_with_such_a_column_works` (5 cases)
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_display.py::test_a_model_with_a_scalar_and_a_vector_function_uses_the_same_fields_for_both`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_display.py::test_a_name_only_inside_a_regular_expression_is_not_used_and_is_not_refused`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_display.py::test_a_name_only_mentioned_is_not_used_and_is_not_refused` (6 cases)
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_display.py::test_a_parameter_name_that_is_not_plain_ascii_is_refused_when_the_page_is_built`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_display.py::test_a_query_that_cannot_be_built_is_red_and_says_why`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_display.py::test_a_query_that_cannot_be_built_when_the_page_loads_is_red_at_load`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_display.py::test_a_query_that_fails_on_row_3_keeps_the_previous_selection_whole`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_display.py::test_a_query_that_fails_while_computing_is_red_and_keeps_the_previous_selection`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_display.py::test_a_query_that_uses_a_column_whose_name_is_not_plain_ascii_is_refused_on_a_page`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_display.py::test_a_query_that_writes_its_parameter_with_escapes_follows_it`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_display.py::test_a_query_using_a_name_that_is_both_a_column_and_a_parameter_is_refused`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_display.py::test_a_query_whose_text_contains_the_name_of_such_a_column_works` (2 cases)
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_display.py::test_a_query_with_a_typing_error_keeps_the_previous_selection_and_says_why` (2 cases)
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_display.py::test_a_refused_query_is_red_and_says_why`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_display.py::test_a_use_hidden_from_group_5b_reading_is_refused` (10 cases)
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_display.py::test_a_use_that_a_simple_reading_misses_is_found_and_the_query_is_refused` (12 cases)
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_display.py::test_a_vector_function_hiding_a_use_from_group_5b_reading_is_refused` (10 cases)
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_display.py::test_a_vector_function_that_hides_its_use_of_a_name_is_refused` (12 cases)
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_display.py::test_after_a_typing_error_that_removes_the_parameter_the_kept_query_follows_it`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_display.py::test_browser_a_query_that_cannot_be_built_when_the_page_loads_shows_red_and_its_reason`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_display.py::test_browser_a_red_field_without_a_title_shows_its_reason`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_display.py::test_browser_a_text_query_shows_typing_and_failure_in_colour_and_applies_with_enter`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_display.py::test_browser_textquery_real_typed_input_updates_weighted_histogram`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_display.py::test_browser_the_dashboard_template_shows_the_state_of_its_six_text_fields`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_display.py::test_browser_the_template_query_shows_its_reason_and_hides_it_when_switched_off`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_display.py::test_columns_listed_by_hand_whose_names_cannot_be_variables_are_refused_by_name` (2 cases)
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_display.py::test_control_a_name_used_in_other_forms_is_refused` (4 cases)
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_display.py::test_control_a_parameter_named_like_a_column_the_query_does_not_use_changes_nothing`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_display.py::test_control_a_query_reading_its_parameter_through_eval_follows_it`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_display.py::test_control_a_query_that_does_not_use_the_column_whose_name_is_not_plain_ascii_works`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_display.py::test_control_a_shared_name_is_refused_on_a_page_with_such_a_column`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_display.py::test_control_a_valid_query_after_a_typing_error_selects_again`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_display.py::test_control_a_valid_query_shows_no_state`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_display.py::test_control_after_a_typing_error_the_kept_query_follows_its_parameter`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_display.py::test_control_divisions_are_not_read_as_regular_expressions`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_display.py::test_control_the_same_forms_without_a_shared_name_are_computed` (5 cases)
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_display.py::test_control_tq_d1_with_the_parameter_in_scope_the_query_computes_it`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_display.py::test_control_tq_d2_a_toggle_with_the_query_shown_logs_nothing`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_display.py::test_eval_reads_a_column_whose_name_is_built_at_run_time`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_display.py::test_eval_works_on_a_page_with_a_column_named_like_a_word_of_javascript` (4 cases)
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_display.py::test_node_textquery_disconnected_callback_mutant_is_detected`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_display.py::test_node_textquery_exact_masks_and_weighted_bins` (3 cases)
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_display.py::test_node_textquery_parameter_changed_after_input`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_display.py::test_node_textquery_toggle_with_second_filter`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_display.py::test_parameters_whose_names_cannot_be_variables_do_not_break_a_query`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_display.py::test_strict_a_query_follows_its_parameter`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_display.py::test_strict_a_toggleable_text_query_alone_loads_and_selects_every_row`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_display.py::test_strict_clearing_and_retyping_a_query_logs_nothing`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_display.py::test_the_text_widget_of_an_alias_is_red_when_its_text_cannot_be_built`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_invariance_template.py::test_t06_a_slider_and_the_same_text_query_select_the_same_rows_and_bins`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_invariance_template.py::test_t07_a_category_list_and_the_same_text_query_select_the_same_rows`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_invariance_template.py::test_t09_the_order_of_cuts_and_their_removal`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_invariance_template.py::test_t10_a_selection_and_its_complement_add_up_to_the_whole`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_invariance_template.py::test_t17_a_query_that_cannot_be_built_keeps_the_selection`
- ⚠️ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_invariance_toymc.py::test_j18_a_text_query_on_a_join_selects_its_rows`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_invariance_toymc.py::test_j18_control_an_unrelated_missing_name_is_not_accepted`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_invariance_weights.py::test_w06_a_weight_of_0_or_1_equals_a_selection`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_4_closure.py::test_2c10_the_query_shown_is_the_query_applied` (4 cases)
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_4_list_rule.py::test_t17_the_text_query_toggleable_starts_off_and_has_no_disable_button`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_4_list_rule.py::test_t34_an_empty_query_keeps_every_row_and_its_opposite_none`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_4_list_rule.py::test_t34_an_invalid_query_keeps_its_marking_in_every_state`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_4_list_rule.py::test_t34_the_text_query_off_on_and_not`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_4_register.py::test_s2_10_the_query_editor_shows_the_active_query`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_4_register.py::test_s2_5_a_query_follows_a_replaced_column`

</details>

<details>
<summary><strong>HIST.facet_grid_native</strong> — A facet grid with groups drawn from one histogram (facet_by, group_by) (0 tests)</summary>

*No tests with @pytest.mark.feature marker*

</details>

<details>
<summary><strong>HIST.histogram_1d</strong> — 1D histogram (41 tests)</summary>

- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_a4_multitable.py::test_node_live_weight_switch_follows_the_parameter`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_a4_multitable.py::test_strict_the_load_state_equals_the_reference`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_batch1_selection.py::test_control_b2_after_a_move_and_the_restore_the_1d_histogram_follows`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_batch1_selection.py::test_control_lossless_page_at_full_range_selects_and_bins_like_numpy`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_batch1_selection.py::test_strict_adf_page_follows_every_selection_state` (6 cases)
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_batch1_selection.py::test_strict_b2_the_1d_histogram_follows_a_widget_narrower_at_load`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_batch1_selection.py::test_strict_c1_a_disabled_toggleable_range_alone_selects_exactly_the_tables_rows` (7 cases)
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_group6_small_fixes.py::test_a_slider_range_with_two_equal_ends_gives_the_numpy_histogram`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_group6_small_fixes.py::test_control_h_range_an_ordinary_slider_range_gives_numpy_histograms`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_group6_small_fixes.py::test_the_automatic_range_of_a_column_with_one_value_is_numpys`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_group6_small_fixes.py::test_the_bin_centre_is_the_middle_of_the_numpy_edges`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_group8_bin_edges.py::test_h_be2_a_range_a_few_float_steps_wide_is_drawn_around_its_middle` (4 cases)
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_group8_bin_edges.py::test_h_be2_the_limit_a_range_too_narrow_even_around_its_middle_is_refused_by_name` (3 cases)
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_invariance_toymc.py::test_j07_a_partition_of_the_collisions_adds_up_through_the_joins`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_invariance_toymc.py::test_j12_every_histogram_of_the_joins_equals_numpy_under_combined_cuts`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_invariance_toymc.py::test_j20_the_whole_sequence_leaves_no_trace`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_invariance_weights.py::test_w17_the_histograms_of_a_variable_list`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_invariance_weights.py::test_w19_the_invariance_tab_holds_under_cuts`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_invariance_weights.py::test_w20_the_whole_sequence_leaves_no_trace`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_invariance_weights.py::test_w21_a_series_chosen_again_shows_the_current_cuts_bins_and_weights`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_node_histograms.py::test_histogram_counts_weights_and_projections_equal_numpy` (3 cases)
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_node_histograms.py::test_histograms_follow_a_range_filter_and_its_restoration` (4 cases)
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_2_lines.py::test_br_ri_1_an_unknown_histogram_type_is_refused_by_name` (8 cases)
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_2_lines.py::test_control_br_ri_1_the_accepted_histogram_types_draw_their_glyph` (4 cases)
- ✅ headless scenario `families/histograms_node_claude3_b10_6_fast` (node)
- ✅ headless scenario `families/histograms_node_claude3_b10_6_full` (node)
- ✅ headless scenario `families/histograms_node_odd_7_fast` (node)
- ✅ headless scenario `families/histograms_node_odd_7_full` (node)
- ✅ headless scenario `families/histograms_node_unit_10_fast` (node)
- ✅ headless scenario `families/histograms_node_unit_10_full` (node)
- ✅ headless scenario `histograms/claude10_two_ranges_alternating_moves` (browser, node)
- ✅ headless scenario `histograms/gpt24_empty_selection_shifted_range` (browser, node)
- ✅ headless scenario `histograms/plain_1d_2d_one_range_two_moves` (browser, node)
- ✅ headless scenario `known_defects/b2_1d_histogram_ignores_selection_at_load` (browser, node)
- ✅ headless scenario `known_defects/b8_1d_histogram_counts_nan_in_bin0` (browser, node)
- ✅ headless scenario `known_defects/claude10_b8_weighted_1d_histogram_nan_in_bin0` (browser, node)
- ✅ headless scenario `known_defects/claude3_b8_weighted_1d_histogram` (browser, node)
- 🧨 headless scenario `known_defects/vehicle_b2_1d_histogram_ignores_selection_at_load__b2_reintroduced` (node)
- 🧨 headless scenario `known_defects/vehicle_b8_1d_histogram_counts_nan_in_bin0__b8_reintroduced` (node)
- 🧨 headless scenario `known_defects/vehicle_claude10_b8_weighted_1d_histogram_nan_in_bin0__b8_reintroduced` (node)
- 🧨 headless scenario `known_defects/vehicle_claude3_b8_weighted_1d_histogram__b8_reintroduced` (node)

</details>

<details>
<summary><strong>HIST.histogram_nd</strong> — N-D histogram (796 tests)</summary>

- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_a4_multitable.py::test_control_b2_the_2d_histogram_and_the_profile_follow_the_selection_from_load`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_batch1_selection.py::test_control_b1_one_widget_narrower_at_load_selects_its_rows`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_batch1_selection.py::test_control_lossless_page_at_full_range_selects_and_bins_like_numpy`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_batch1_selection.py::test_control_wt_d6_the_same_widget_on_a_lossless_column_keeps_every_row`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_batch1_selection.py::test_strict_adf_page_follows_every_selection_state` (6 cases)
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_batch1_selection.py::test_strict_b1_two_widgets_narrower_at_load_select_their_intersection`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_batch1_selection.py::test_strict_c1_a_disabled_toggleable_range_alone_selects_exactly_the_tables_rows` (7 cases)
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_batch1_selection.py::test_strict_wt_d6_a_full_range_widget_keeps_every_exported_row`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_group6_small_fixes.py::test_a_slider_range_with_two_equal_ends_gives_the_numpy_histogram`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_group6_small_fixes.py::test_control_debug_with_the_switch_on_the_timing_calls_are_made`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_group6_small_fixes.py::test_control_h_range_an_ordinary_slider_range_gives_numpy_histograms`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_group6_small_fixes.py::test_debug_the_models_print_nothing_unless_the_switch_is_on`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_group6_small_fixes.py::test_the_automatic_range_of_a_column_with_one_value_is_numpys`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_group6_small_fixes.py::test_the_bin_centre_is_the_middle_of_the_numpy_edges`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_group6_small_fixes.py::test_the_range_check_of_a_histogram_names_axis_range_value_and_tolerance`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_group8_bin_edges.py::test_h_be2_a_range_a_few_float_steps_wide_is_drawn_around_its_middle` (4 cases)
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_group8_bin_edges.py::test_h_be2_the_limit_a_range_too_narrow_even_around_its_middle_is_refused_by_name` (3 cases)
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_invariance_template.py::test_t01_a_plus_b_normalized_to_b_plus_a_is_exactly_0_or_1_in_every_row_bin_and_profile`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_invariance_template.py::test_t02_a_times_b_normalized_to_b_times_a_is_exactly_0_or_1`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_invariance_template.py::test_t03_a_plus_b_minus_b_normalized_to_a_is_exactly_0_or_1`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_invariance_template.py::test_t04_a_variable_against_itself_and_against_its_double`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_invariance_template.py::test_t05_the_two_sides_swapped`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_invariance_template.py::test_t08_the_selection_grid_and_an_empty_selection`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_invariance_template.py::test_t10_a_selection_and_its_complement_add_up_to_the_whole`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_invariance_template.py::test_t11_finer_and_coarser_bins`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_invariance_template.py::test_t12_a_2d_histogram_summed_over_y_gives_the_entries_of_its_profile`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_invariance_template.py::test_t13_a_3d_histogram_summed_over_z_gives_the_2d_histogram`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_invariance_template.py::test_t19_every_figure_counts_the_same_selected_rows`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_invariance_template.py::test_t20_the_whole_sequence_leaves_no_trace`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_invariance_template.py::test_t22_the_z_maps_median_and_mean_per_cell_equal_numpy`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_invariance_weights.py::test_w01_each_weight_alone_equals_numpy`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_invariance_weights.py::test_w02_unit_weights_give_the_counts`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_invariance_weights.py::test_w03_doubled_weights_double_the_sums_and_keep_the_mean`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_invariance_weights.py::test_w04_weighted_2d_and_3d_histograms_equal_numpy_under_cuts`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_invariance_weights.py::test_w05_a_partition_by_weights_adds_up`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_invariance_weights.py::test_w06_a_weight_of_0_or_1_equals_a_selection`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_invariance_weights.py::test_w08_several_weights_at_once`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_invariance_weights.py::test_w09_changing_the_weight_and_back`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_invariance_weights.py::test_w10_a_plus_b_against_b_plus_a_with_weights`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_invariance_weights.py::test_w11_bins_and_weight_changed_together_and_back`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_invariance_weights.py::test_w12_finer_and_coarser_bins_with_weights`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_invariance_weights.py::test_w13_the_weighted_3d_histogram_summed_over_z_gives_the_2d_one`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_invariance_weights.py::test_w14_the_selection_grid_with_weights`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_invariance_weights.py::test_w17_the_histograms_of_a_variable_list`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_invariance_weights.py::test_w18_a_multi_list_histogram_equals_the_templates_own`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_invariance_weights.py::test_w20_the_whole_sequence_leaves_no_trace`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_invariance_weights.py::test_w21_a_series_chosen_again_shows_the_current_cuts_bins_and_weights`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_node_histograms.py::test_histogram_counts_weights_and_projections_equal_numpy` (3 cases)
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_node_histograms.py::test_histograms_follow_a_range_filter_and_its_restoration` (4 cases)
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_widgets.py::test_browser_distinct_widget_input_updates_dependent_state` (8 cases)
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_widgets.py::test_chromium_real_keyboard_on_range_slider_updates_histogram`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_widgets.py::test_control_wg_d1_with_a_second_active_filter_the_page_loads`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_widgets.py::test_control_wg_d2_the_same_range_without_toggle_selects_its_rows` (2 cases)
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_widgets.py::test_node_categorical_multiselect_selection_and_histogram`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_widgets.py::test_node_multiselect_real_widget_callback_and_histogram` (2 cases)
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_widgets.py::test_node_parameter_widget_updates_nd_histogram_nbins` (3 cases)
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_widgets.py::test_node_range_slider_selection_and_weighted_histogram` (2 cases)
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_widgets.py::test_node_range_slider_updates_nd_profile_after_each_move`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_widgets.py::test_node_scalar_slider_selection_and_histogram`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_widgets.py::test_node_scratch_muted_widget_callback_is_caught`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_widgets.py::test_node_select_selection_callback_and_histogram`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_widgets.py::test_node_spinner_range_each_endpoint_callback_and_histogram`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_widgets.py::test_node_toggle_parameter_updates_legend_and_keeps_histogram`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_widgets.py::test_node_toggleable_range_activation_and_restore`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_widgets.py::test_strict_wg_d2_an_enabled_toggleable_range_selects_its_rows` (2 cases)
- ✅ headless scenario `chain/deep_widget_filter_alias_stack_profile` (browser, node)
- ✅ headless scenario `families/b1_sweep_n100_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n100_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n101_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n101_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n102_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n102_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n103_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n103_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n104_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n104_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n105_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n105_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n106_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n106_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n107_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n107_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n108_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n108_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n109_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n109_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n10_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n10_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n110_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n110_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n111_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n111_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n112_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n112_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n113_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n113_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n114_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n114_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n115_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n115_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n116_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n116_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n117_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n117_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n118_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n118_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n119_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n119_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n11_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n11_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n120_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n120_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n121_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n121_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n122_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n122_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n123_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n123_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n124_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n124_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n125_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n125_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n126_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n126_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n127_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n127_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n128_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n128_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n129_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n129_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n12_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n12_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n130_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n130_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n131_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n131_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n132_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n132_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n133_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n133_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n134_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n134_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n135_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n135_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n136_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n136_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n137_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n137_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n138_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n138_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n139_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n139_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n13_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n13_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n140_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n140_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n141_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n141_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n142_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n142_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n143_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n143_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n144_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n144_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n145_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n145_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n146_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n146_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n147_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n147_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n148_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n148_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n149_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n149_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n14_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n14_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n150_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n150_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n151_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n151_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n152_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n152_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n153_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n153_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n154_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n154_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n155_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n155_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n156_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n156_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n157_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n157_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n158_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n158_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n159_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n159_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n15_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n15_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n160_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n160_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n161_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n161_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n162_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n162_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n163_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n163_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n164_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n164_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n165_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n165_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n166_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n166_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n167_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n167_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n168_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n168_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n169_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n169_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n16_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n16_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n170_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n170_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n171_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n171_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n172_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n172_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n173_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n173_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n174_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n174_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n175_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n175_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n176_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n176_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n177_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n177_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n178_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n178_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n179_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n179_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n17_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n17_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n180_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n180_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n181_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n181_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n182_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n182_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n183_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n183_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n184_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n184_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n185_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n185_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n186_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n186_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n187_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n187_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n188_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n188_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n189_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n189_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n18_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n18_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n190_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n190_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n191_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n191_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n192_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n192_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n193_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n193_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n194_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n194_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n195_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n195_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n196_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n196_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n197_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n197_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n198_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n198_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n199_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n199_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n19_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n19_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n1_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n1_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n200_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n200_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n20_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n20_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n21_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n21_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n22_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n22_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n23_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n23_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n24_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n24_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n25_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n25_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n26_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n26_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n27_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n27_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n28_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n28_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n29_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n29_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n2_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n2_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n30_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n30_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n31_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n31_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n32_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n32_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n33_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n33_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n34_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n34_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n35_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n35_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n36_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n36_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n37_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n37_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n38_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n38_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n39_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n39_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n3_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n3_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n40_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n40_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n41_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n41_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n42_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n42_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n43_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n43_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n44_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n44_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n45_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n45_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n46_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n46_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n47_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n47_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n48_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n48_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n49_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n49_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n4_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n4_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n50_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n50_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n51_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n51_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n52_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n52_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n53_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n53_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n54_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n54_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n55_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n55_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n56_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n56_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n57_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n57_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n58_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n58_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n59_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n59_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n5_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n5_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n60_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n60_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n61_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n61_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n62_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n62_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n63_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n63_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n64_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n64_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n65_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n65_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n66_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n66_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n67_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n67_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n68_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n68_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n69_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n69_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n6_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n6_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n70_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n70_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n71_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n71_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n72_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n72_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n73_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n73_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n74_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n74_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n75_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n75_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n76_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n76_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n77_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n77_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n78_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n78_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n79_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n79_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n7_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n7_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n80_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n80_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n81_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n81_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n82_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n82_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n83_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n83_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n84_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n84_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n85_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n85_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n86_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n86_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n87_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n87_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n88_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n88_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n89_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n89_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n8_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n8_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n90_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n90_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n91_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n91_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n92_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n92_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n93_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n93_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n94_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n94_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n95_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n95_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n96_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n96_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n97_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n97_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n98_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n98_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n99_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n99_first_nan` (node)
- ✅ headless scenario `families/b1_sweep_n9_first_finite` (node)
- ✅ headless scenario `families/b1_sweep_n9_first_nan` (node)
- ✅ headless scenario `families/filters_k2_n20000_order_ab` (node)
- ✅ headless scenario `families/filters_k2_n20001_order_ab` (node)
- ✅ headless scenario `families/filters_k2_n32_order_ab` (node)
- ✅ headless scenario `families/filters_k2_n32_order_ba` (node)
- ✅ headless scenario `families/filters_k2_n33_order_ab` (node)
- ✅ headless scenario `families/filters_k2_n33_order_ba` (node)
- ✅ headless scenario `families/filters_k3_n32_order_abc` (node)
- ✅ headless scenario `families/filters_k3_n32_order_acb` (node)
- ✅ headless scenario `families/filters_k3_n32_order_bac` (node)
- ✅ headless scenario `families/filters_k3_n32_order_bca` (node)
- ✅ headless scenario `families/filters_k3_n32_order_cab` (node)
- ✅ headless scenario `families/filters_k3_n32_order_cba` (node)
- ✅ headless scenario `families/filters_k3_n33_order_abc` (node)
- ✅ headless scenario `families/filters_k3_n33_order_acb` (node)
- ✅ headless scenario `families/filters_k3_n33_order_bac` (node)
- ✅ headless scenario `families/filters_k3_n33_order_bca` (node)
- ✅ headless scenario `families/filters_k3_n33_order_cab` (node)
- ✅ headless scenario `families/filters_k3_n33_order_cba` (node)
- ✅ headless scenario `families/filters_k4_n32_order_abcd` (node)
- ✅ headless scenario `families/filters_k4_n32_order_abdc` (node)
- ✅ headless scenario `families/filters_k4_n32_order_acbd` (node)
- ✅ headless scenario `families/filters_k4_n32_order_acdb` (node)
- ✅ headless scenario `families/filters_k4_n32_order_adbc` (node)
- ✅ headless scenario `families/filters_k4_n32_order_adcb` (node)
- ✅ headless scenario `families/filters_k4_n32_order_bacd` (node)
- ✅ headless scenario `families/filters_k4_n32_order_badc` (node)
- ✅ headless scenario `families/filters_k4_n32_order_bcad` (node)
- ✅ headless scenario `families/filters_k4_n32_order_bcda` (node)
- ✅ headless scenario `families/filters_k4_n32_order_bdac` (node)
- ✅ headless scenario `families/filters_k4_n32_order_bdca` (node)
- ✅ headless scenario `families/filters_k4_n32_order_cabd` (node)
- ✅ headless scenario `families/filters_k4_n32_order_cadb` (node)
- ✅ headless scenario `families/filters_k4_n32_order_cbad` (node)
- ✅ headless scenario `families/filters_k4_n32_order_cbda` (node)
- ✅ headless scenario `families/filters_k4_n32_order_cdab` (node)
- ✅ headless scenario `families/filters_k4_n32_order_cdba` (node)
- ✅ headless scenario `families/filters_k4_n32_order_dabc` (node)
- ✅ headless scenario `families/filters_k4_n32_order_dacb` (node)
- ✅ headless scenario `families/filters_k4_n32_order_dbac` (node)
- ✅ headless scenario `families/filters_k4_n32_order_dbca` (node)
- ✅ headless scenario `families/filters_k4_n32_order_dcab` (node)
- ✅ headless scenario `families/filters_k4_n32_order_dcba` (node)
- ✅ headless scenario `families/filters_k4_n33_order_abcd` (node)
- ✅ headless scenario `families/filters_k4_n33_order_abdc` (node)
- ✅ headless scenario `families/filters_k4_n33_order_acbd` (node)
- ✅ headless scenario `families/filters_k4_n33_order_acdb` (node)
- ✅ headless scenario `families/filters_k4_n33_order_adbc` (node)
- ✅ headless scenario `families/filters_k4_n33_order_adcb` (node)
- ✅ headless scenario `families/filters_k4_n33_order_bacd` (node)
- ✅ headless scenario `families/filters_k4_n33_order_badc` (node)
- ✅ headless scenario `families/filters_k4_n33_order_bcad` (node)
- ✅ headless scenario `families/filters_k4_n33_order_bcda` (node)
- ✅ headless scenario `families/filters_k4_n33_order_bdac` (node)
- ✅ headless scenario `families/filters_k4_n33_order_bdca` (node)
- ✅ headless scenario `families/filters_k4_n33_order_cabd` (node)
- ✅ headless scenario `families/filters_k4_n33_order_cadb` (node)
- ✅ headless scenario `families/filters_k4_n33_order_cbad` (node)
- ✅ headless scenario `families/filters_k4_n33_order_cbda` (node)
- ✅ headless scenario `families/filters_k4_n33_order_cdab` (node)
- ✅ headless scenario `families/filters_k4_n33_order_cdba` (node)
- ✅ headless scenario `families/filters_k4_n33_order_dabc` (node)
- ✅ headless scenario `families/filters_k4_n33_order_dacb` (node)
- ✅ headless scenario `families/filters_k4_n33_order_dbac` (node)
- ✅ headless scenario `families/filters_k4_n33_order_dbca` (node)
- ✅ headless scenario `families/filters_k4_n33_order_dcab` (node)
- ✅ headless scenario `families/filters_k4_n33_order_dcba` (node)
- ✅ headless scenario `families/filters_k5_n32_order_abcde` (node)
- ✅ headless scenario `families/filters_k5_n32_order_abced` (node)
- ✅ headless scenario `families/filters_k5_n32_order_abdce` (node)
- ✅ headless scenario `families/filters_k5_n32_order_abdec` (node)
- ✅ headless scenario `families/filters_k5_n32_order_abecd` (node)
- ✅ headless scenario `families/filters_k5_n32_order_abedc` (node)
- ✅ headless scenario `families/filters_k5_n32_order_acbde` (node)
- ✅ headless scenario `families/filters_k5_n32_order_acbed` (node)
- ✅ headless scenario `families/filters_k5_n32_order_acdbe` (node)
- ✅ headless scenario `families/filters_k5_n32_order_acdeb` (node)
- ✅ headless scenario `families/filters_k5_n32_order_acebd` (node)
- ✅ headless scenario `families/filters_k5_n32_order_acedb` (node)
- ✅ headless scenario `families/filters_k5_n32_order_adbce` (node)
- ✅ headless scenario `families/filters_k5_n32_order_adbec` (node)
- ✅ headless scenario `families/filters_k5_n32_order_adcbe` (node)
- ✅ headless scenario `families/filters_k5_n32_order_adceb` (node)
- ✅ headless scenario `families/filters_k5_n32_order_adebc` (node)
- ✅ headless scenario `families/filters_k5_n32_order_adecb` (node)
- ✅ headless scenario `families/filters_k5_n32_order_aebcd` (node)
- ✅ headless scenario `families/filters_k5_n32_order_aebdc` (node)
- ✅ headless scenario `families/filters_k5_n32_order_aecbd` (node)
- ✅ headless scenario `families/filters_k5_n32_order_aecdb` (node)
- ✅ headless scenario `families/filters_k5_n32_order_aedbc` (node)
- ✅ headless scenario `families/filters_k5_n32_order_aedcb` (node)
- ✅ headless scenario `families/filters_k5_n32_order_bacde` (node)
- ✅ headless scenario `families/filters_k5_n32_order_baced` (node)
- ✅ headless scenario `families/filters_k5_n32_order_badce` (node)
- ✅ headless scenario `families/filters_k5_n32_order_badec` (node)
- ✅ headless scenario `families/filters_k5_n32_order_baecd` (node)
- ✅ headless scenario `families/filters_k5_n32_order_baedc` (node)
- ✅ headless scenario `families/filters_k5_n32_order_bcade` (node)
- ✅ headless scenario `families/filters_k5_n32_order_bcaed` (node)
- ✅ headless scenario `families/filters_k5_n32_order_bcdae` (node)
- ✅ headless scenario `families/filters_k5_n32_order_bcdea` (node)
- ✅ headless scenario `families/filters_k5_n32_order_bcead` (node)
- ✅ headless scenario `families/filters_k5_n32_order_bceda` (node)
- ✅ headless scenario `families/filters_k5_n32_order_bdace` (node)
- ✅ headless scenario `families/filters_k5_n32_order_bdaec` (node)
- ✅ headless scenario `families/filters_k5_n32_order_bdcae` (node)
- ✅ headless scenario `families/filters_k5_n32_order_bdcea` (node)
- ✅ headless scenario `families/filters_k5_n32_order_bdeac` (node)
- ✅ headless scenario `families/filters_k5_n32_order_bdeca` (node)
- ✅ headless scenario `families/filters_k5_n32_order_beacd` (node)
- ✅ headless scenario `families/filters_k5_n32_order_beadc` (node)
- ✅ headless scenario `families/filters_k5_n32_order_becad` (node)
- ✅ headless scenario `families/filters_k5_n32_order_becda` (node)
- ✅ headless scenario `families/filters_k5_n32_order_bedac` (node)
- ✅ headless scenario `families/filters_k5_n32_order_bedca` (node)
- ✅ headless scenario `families/filters_k5_n32_order_cabde` (node)
- ✅ headless scenario `families/filters_k5_n32_order_cabed` (node)
- ✅ headless scenario `families/filters_k5_n32_order_cadbe` (node)
- ✅ headless scenario `families/filters_k5_n32_order_cadeb` (node)
- ✅ headless scenario `families/filters_k5_n32_order_caebd` (node)
- ✅ headless scenario `families/filters_k5_n32_order_caedb` (node)
- ✅ headless scenario `families/filters_k5_n32_order_cbade` (node)
- ✅ headless scenario `families/filters_k5_n32_order_cbaed` (node)
- ✅ headless scenario `families/filters_k5_n32_order_cbdae` (node)
- ✅ headless scenario `families/filters_k5_n32_order_cbdea` (node)
- ✅ headless scenario `families/filters_k5_n32_order_cbead` (node)
- ✅ headless scenario `families/filters_k5_n32_order_cbeda` (node)
- ✅ headless scenario `families/filters_k5_n32_order_cdabe` (node)
- ✅ headless scenario `families/filters_k5_n32_order_cdaeb` (node)
- ✅ headless scenario `families/filters_k5_n32_order_cdbae` (node)
- ✅ headless scenario `families/filters_k5_n32_order_cdbea` (node)
- ✅ headless scenario `families/filters_k5_n32_order_cdeab` (node)
- ✅ headless scenario `families/filters_k5_n32_order_cdeba` (node)
- ✅ headless scenario `families/filters_k5_n32_order_ceabd` (node)
- ✅ headless scenario `families/filters_k5_n32_order_ceadb` (node)
- ✅ headless scenario `families/filters_k5_n32_order_cebad` (node)
- ✅ headless scenario `families/filters_k5_n32_order_cebda` (node)
- ✅ headless scenario `families/filters_k5_n32_order_cedab` (node)
- ✅ headless scenario `families/filters_k5_n32_order_cedba` (node)
- ✅ headless scenario `families/filters_k5_n32_order_dabce` (node)
- ✅ headless scenario `families/filters_k5_n32_order_dabec` (node)
- ✅ headless scenario `families/filters_k5_n32_order_dacbe` (node)
- ✅ headless scenario `families/filters_k5_n32_order_daceb` (node)
- ✅ headless scenario `families/filters_k5_n32_order_daebc` (node)
- ✅ headless scenario `families/filters_k5_n32_order_daecb` (node)
- ✅ headless scenario `families/filters_k5_n32_order_dbace` (node)
- ✅ headless scenario `families/filters_k5_n32_order_dbaec` (node)
- ✅ headless scenario `families/filters_k5_n32_order_dbcae` (node)
- ✅ headless scenario `families/filters_k5_n32_order_dbcea` (node)
- ✅ headless scenario `families/filters_k5_n32_order_dbeac` (node)
- ✅ headless scenario `families/filters_k5_n32_order_dbeca` (node)
- ✅ headless scenario `families/filters_k5_n32_order_dcabe` (node)
- ✅ headless scenario `families/filters_k5_n32_order_dcaeb` (node)
- ✅ headless scenario `families/filters_k5_n32_order_dcbae` (node)
- ✅ headless scenario `families/filters_k5_n32_order_dcbea` (node)
- ✅ headless scenario `families/filters_k5_n32_order_dceab` (node)
- ✅ headless scenario `families/filters_k5_n32_order_dceba` (node)
- ✅ headless scenario `families/filters_k5_n32_order_deabc` (node)
- ✅ headless scenario `families/filters_k5_n32_order_deacb` (node)
- ✅ headless scenario `families/filters_k5_n32_order_debac` (node)
- ✅ headless scenario `families/filters_k5_n32_order_debca` (node)
- ✅ headless scenario `families/filters_k5_n32_order_decab` (node)
- ✅ headless scenario `families/filters_k5_n32_order_decba` (node)
- ✅ headless scenario `families/filters_k5_n32_order_eabcd` (node)
- ✅ headless scenario `families/filters_k5_n32_order_eabdc` (node)
- ✅ headless scenario `families/filters_k5_n32_order_eacbd` (node)
- ✅ headless scenario `families/filters_k5_n32_order_eacdb` (node)
- ✅ headless scenario `families/filters_k5_n32_order_eadbc` (node)
- ✅ headless scenario `families/filters_k5_n32_order_eadcb` (node)
- ✅ headless scenario `families/filters_k5_n32_order_ebacd` (node)
- ✅ headless scenario `families/filters_k5_n32_order_ebadc` (node)
- ✅ headless scenario `families/filters_k5_n32_order_ebcad` (node)
- ✅ headless scenario `families/filters_k5_n32_order_ebcda` (node)
- ✅ headless scenario `families/filters_k5_n32_order_ebdac` (node)
- ✅ headless scenario `families/filters_k5_n32_order_ebdca` (node)
- ✅ headless scenario `families/filters_k5_n32_order_ecabd` (node)
- ✅ headless scenario `families/filters_k5_n32_order_ecadb` (node)
- ✅ headless scenario `families/filters_k5_n32_order_ecbad` (node)
- ✅ headless scenario `families/filters_k5_n32_order_ecbda` (node)
- ✅ headless scenario `families/filters_k5_n32_order_ecdab` (node)
- ✅ headless scenario `families/filters_k5_n32_order_ecdba` (node)
- ✅ headless scenario `families/filters_k5_n32_order_edabc` (node)
- ✅ headless scenario `families/filters_k5_n32_order_edacb` (node)
- ✅ headless scenario `families/filters_k5_n32_order_edbac` (node)
- ✅ headless scenario `families/filters_k5_n32_order_edbca` (node)
- ✅ headless scenario `families/filters_k5_n32_order_edcab` (node)
- ✅ headless scenario `families/filters_k5_n32_order_edcba` (node)
- ✅ headless scenario `families/filters_k5_n33_order_abcde` (node)
- ✅ headless scenario `families/filters_k5_n33_order_abced` (node)
- ✅ headless scenario `families/filters_k5_n33_order_abdce` (node)
- ✅ headless scenario `families/filters_k5_n33_order_abdec` (node)
- ✅ headless scenario `families/filters_k5_n33_order_abecd` (node)
- ✅ headless scenario `families/filters_k5_n33_order_abedc` (node)
- ✅ headless scenario `families/filters_k5_n33_order_acbde` (node)
- ✅ headless scenario `families/filters_k5_n33_order_acbed` (node)
- ✅ headless scenario `families/filters_k5_n33_order_acdbe` (node)
- ✅ headless scenario `families/filters_k5_n33_order_acdeb` (node)
- ✅ headless scenario `families/filters_k5_n33_order_acebd` (node)
- ✅ headless scenario `families/filters_k5_n33_order_acedb` (node)
- ✅ headless scenario `families/filters_k5_n33_order_adbce` (node)
- ✅ headless scenario `families/filters_k5_n33_order_adbec` (node)
- ✅ headless scenario `families/filters_k5_n33_order_adcbe` (node)
- ✅ headless scenario `families/filters_k5_n33_order_adceb` (node)
- ✅ headless scenario `families/filters_k5_n33_order_adebc` (node)
- ✅ headless scenario `families/filters_k5_n33_order_adecb` (node)
- ✅ headless scenario `families/filters_k5_n33_order_aebcd` (node)
- ✅ headless scenario `families/filters_k5_n33_order_aebdc` (node)
- ✅ headless scenario `families/filters_k5_n33_order_aecbd` (node)
- ✅ headless scenario `families/filters_k5_n33_order_aecdb` (node)
- ✅ headless scenario `families/filters_k5_n33_order_aedbc` (node)
- ✅ headless scenario `families/filters_k5_n33_order_aedcb` (node)
- ✅ headless scenario `families/filters_k5_n33_order_bacde` (node)
- ✅ headless scenario `families/filters_k5_n33_order_baced` (node)
- ✅ headless scenario `families/filters_k5_n33_order_badce` (node)
- ✅ headless scenario `families/filters_k5_n33_order_badec` (node)
- ✅ headless scenario `families/filters_k5_n33_order_baecd` (node)
- ✅ headless scenario `families/filters_k5_n33_order_baedc` (node)
- ✅ headless scenario `families/filters_k5_n33_order_bcade` (node)
- ✅ headless scenario `families/filters_k5_n33_order_bcaed` (node)
- ✅ headless scenario `families/filters_k5_n33_order_bcdae` (node)
- ✅ headless scenario `families/filters_k5_n33_order_bcdea` (node)
- ✅ headless scenario `families/filters_k5_n33_order_bcead` (node)
- ✅ headless scenario `families/filters_k5_n33_order_bceda` (node)
- ✅ headless scenario `families/filters_k5_n33_order_bdace` (node)
- ✅ headless scenario `families/filters_k5_n33_order_bdaec` (node)
- ✅ headless scenario `families/filters_k5_n33_order_bdcae` (node)
- ✅ headless scenario `families/filters_k5_n33_order_bdcea` (node)
- ✅ headless scenario `families/filters_k5_n33_order_bdeac` (node)
- ✅ headless scenario `families/filters_k5_n33_order_bdeca` (node)
- ✅ headless scenario `families/filters_k5_n33_order_beacd` (node)
- ✅ headless scenario `families/filters_k5_n33_order_beadc` (node)
- ✅ headless scenario `families/filters_k5_n33_order_becad` (node)
- ✅ headless scenario `families/filters_k5_n33_order_becda` (node)
- ✅ headless scenario `families/filters_k5_n33_order_bedac` (node)
- ✅ headless scenario `families/filters_k5_n33_order_bedca` (node)
- ✅ headless scenario `families/filters_k5_n33_order_cabde` (node)
- ✅ headless scenario `families/filters_k5_n33_order_cabed` (node)
- ✅ headless scenario `families/filters_k5_n33_order_cadbe` (node)
- ✅ headless scenario `families/filters_k5_n33_order_cadeb` (node)
- ✅ headless scenario `families/filters_k5_n33_order_caebd` (node)
- ✅ headless scenario `families/filters_k5_n33_order_caedb` (node)
- ✅ headless scenario `families/filters_k5_n33_order_cbade` (node)
- ✅ headless scenario `families/filters_k5_n33_order_cbaed` (node)
- ✅ headless scenario `families/filters_k5_n33_order_cbdae` (node)
- ✅ headless scenario `families/filters_k5_n33_order_cbdea` (node)
- ✅ headless scenario `families/filters_k5_n33_order_cbead` (node)
- ✅ headless scenario `families/filters_k5_n33_order_cbeda` (node)
- ✅ headless scenario `families/filters_k5_n33_order_cdabe` (node)
- ✅ headless scenario `families/filters_k5_n33_order_cdaeb` (node)
- ✅ headless scenario `families/filters_k5_n33_order_cdbae` (node)
- ✅ headless scenario `families/filters_k5_n33_order_cdbea` (node)
- ✅ headless scenario `families/filters_k5_n33_order_cdeab` (node)
- ✅ headless scenario `families/filters_k5_n33_order_cdeba` (node)
- ✅ headless scenario `families/filters_k5_n33_order_ceabd` (node)
- ✅ headless scenario `families/filters_k5_n33_order_ceadb` (node)
- ✅ headless scenario `families/filters_k5_n33_order_cebad` (node)
- ✅ headless scenario `families/filters_k5_n33_order_cebda` (node)
- ✅ headless scenario `families/filters_k5_n33_order_cedab` (node)
- ✅ headless scenario `families/filters_k5_n33_order_cedba` (node)
- ✅ headless scenario `families/filters_k5_n33_order_dabce` (node)
- ✅ headless scenario `families/filters_k5_n33_order_dabec` (node)
- ✅ headless scenario `families/filters_k5_n33_order_dacbe` (node)
- ✅ headless scenario `families/filters_k5_n33_order_daceb` (node)
- ✅ headless scenario `families/filters_k5_n33_order_daebc` (node)
- ✅ headless scenario `families/filters_k5_n33_order_daecb` (node)
- ✅ headless scenario `families/filters_k5_n33_order_dbace` (node)
- ✅ headless scenario `families/filters_k5_n33_order_dbaec` (node)
- ✅ headless scenario `families/filters_k5_n33_order_dbcae` (node)
- ✅ headless scenario `families/filters_k5_n33_order_dbcea` (node)
- ✅ headless scenario `families/filters_k5_n33_order_dbeac` (node)
- ✅ headless scenario `families/filters_k5_n33_order_dbeca` (node)
- ✅ headless scenario `families/filters_k5_n33_order_dcabe` (node)
- ✅ headless scenario `families/filters_k5_n33_order_dcaeb` (node)
- ✅ headless scenario `families/filters_k5_n33_order_dcbae` (node)
- ✅ headless scenario `families/filters_k5_n33_order_dcbea` (node)
- ✅ headless scenario `families/filters_k5_n33_order_dceab` (node)
- ✅ headless scenario `families/filters_k5_n33_order_dceba` (node)
- ✅ headless scenario `families/filters_k5_n33_order_deabc` (node)
- ✅ headless scenario `families/filters_k5_n33_order_deacb` (node)
- ✅ headless scenario `families/filters_k5_n33_order_debac` (node)
- ✅ headless scenario `families/filters_k5_n33_order_debca` (node)
- ✅ headless scenario `families/filters_k5_n33_order_decab` (node)
- ✅ headless scenario `families/filters_k5_n33_order_decba` (node)
- ✅ headless scenario `families/filters_k5_n33_order_eabcd` (node)
- ✅ headless scenario `families/filters_k5_n33_order_eabdc` (node)
- ✅ headless scenario `families/filters_k5_n33_order_eacbd` (node)
- ✅ headless scenario `families/filters_k5_n33_order_eacdb` (node)
- ✅ headless scenario `families/filters_k5_n33_order_eadbc` (node)
- ✅ headless scenario `families/filters_k5_n33_order_eadcb` (node)
- ✅ headless scenario `families/filters_k5_n33_order_ebacd` (node)
- ✅ headless scenario `families/filters_k5_n33_order_ebadc` (node)
- ✅ headless scenario `families/filters_k5_n33_order_ebcad` (node)
- ✅ headless scenario `families/filters_k5_n33_order_ebcda` (node)
- ✅ headless scenario `families/filters_k5_n33_order_ebdac` (node)
- ✅ headless scenario `families/filters_k5_n33_order_ebdca` (node)
- ✅ headless scenario `families/filters_k5_n33_order_ecabd` (node)
- ✅ headless scenario `families/filters_k5_n33_order_ecadb` (node)
- ✅ headless scenario `families/filters_k5_n33_order_ecbad` (node)
- ✅ headless scenario `families/filters_k5_n33_order_ecbda` (node)
- ✅ headless scenario `families/filters_k5_n33_order_ecdab` (node)
- ✅ headless scenario `families/filters_k5_n33_order_ecdba` (node)
- ✅ headless scenario `families/filters_k5_n33_order_edabc` (node)
- ✅ headless scenario `families/filters_k5_n33_order_edacb` (node)
- ✅ headless scenario `families/filters_k5_n33_order_edbac` (node)
- ✅ headless scenario `families/filters_k5_n33_order_edbca` (node)
- ✅ headless scenario `families/filters_k5_n33_order_edcab` (node)
- ✅ headless scenario `families/filters_k5_n33_order_edcba` (node)
- ✅ headless scenario `families/histograms_node_claude3_b10_6_fast` (node)
- ✅ headless scenario `families/histograms_node_claude3_b10_6_full` (node)
- ✅ headless scenario `families/histograms_node_odd_7_fast` (node)
- ✅ headless scenario `families/histograms_node_odd_7_full` (node)
- ✅ headless scenario `families/histograms_node_unit_10_fast` (node)
- ✅ headless scenario `families/histograms_node_unit_10_full` (node)
- ✅ headless scenario `histograms/claude10_two_ranges_alternating_moves` (browser, node)
- ✅ headless scenario `histograms/claude3_3d_widget_with_explicit_limits` (browser, node)
- ✅ headless scenario `histograms/gpt24_empty_selection_shifted_range` (browser, node)
- ✅ headless scenario `histograms/plain_1d_2d_one_range_two_moves` (browser, node)
- ✅ headless scenario `known_defects/b1_two_filters_missing_values` (browser, node)
- ✅ headless scenario `known_defects/b2_1d_histogram_ignores_selection_at_load` (browser, node)
- ✅ headless scenario `known_defects/b8_1d_histogram_counts_nan_in_bin0` (browser, node)
- ✅ headless scenario `known_defects/claude10_b8_weighted_1d_histogram_nan_in_bin0` (browser, node)
- ✅ headless scenario `known_defects/claude3_b1_three_filters_missing_values` (browser, node)
- ✅ headless scenario `known_defects/claude3_b8_weighted_1d_histogram` (browser, node)
- 🧨 headless scenario `known_defects/vehicle_b1_two_filters_missing_values__b1_reintroduced` (browser, node)
- ✅ headless scenario `known_defects/vehicle_b2_1d_histogram_ignores_selection_at_load__b2_reintroduced` (node)
- ✅ headless scenario `known_defects/vehicle_b8_1d_histogram_counts_nan_in_bin0__b8_reintroduced` (node)
- ✅ headless scenario `known_defects/vehicle_claude10_b8_weighted_1d_histogram_nan_in_bin0__b8_reintroduced` (node)
- 🧨 headless scenario `known_defects/vehicle_claude3_b1_three_filters_missing_values__b1_reintroduced` (node)
- ✅ headless scenario `known_defects/vehicle_claude3_b8_weighted_1d_histogram__b8_reintroduced` (node)
- ✅ headless scenario `selection/rb1_nan_excluded_at_full_bounds` (browser, node)
- ✅ headless scenario `widgets/gpt27_slider_profile_binned_mean` (node)

</details>

<details>
<summary><strong>HIST.profile</strong> — Histogram profile (18 tests)</summary>

- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_a4_multitable.py::test_control_b2_the_2d_histogram_and_the_profile_follow_the_selection_from_load`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_batch1_selection.py::test_control_lossless_page_at_full_range_selects_and_bins_like_numpy`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_batch1_selection.py::test_control_t1_with_the_monopole_widget_at_full_range_equals_pandas`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_batch1_selection.py::test_strict_t1_acceptance_page_equals_pandas_in_every_state`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_group2_template_median_debug_output.py::test_the_plots_named_median_of_the_weights_dashboard_draw_the_median`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_group2_template_median_debug_output.py::test_the_weights_dashboard_page_reads_the_median_column_for_its_median_plots`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_node_histograms.py::test_binned_profile_quantiles_interpolate_the_cumulative_count`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_node_histograms.py::test_binned_profile_uses_bin_moments_not_raw_values` (2 cases)
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_node_histograms.py::test_empty_profile_slice_reports_no_valid_statistic`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_2_lines.py::test_control_the_markers_of_each_weight_equal_the_numpy_oracle`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_2_lines.py::test_control_the_markers_of_the_profile_equal_the_numpy_oracle`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_2_lines.py::test_each_line_has_the_colour_of_its_markers_and_follows_the_selection`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_2_lines.py::test_one_line_per_weight_series_with_only_its_own_points`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_2_lines.py::test_the_line_points_equal_the_projection_and_the_numpy_oracle`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_2_lines_series.py::test_each_line_keeps_its_weights_colour_from_the_figures_own_colour_mapper` (2 cases)
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_widgets.py::test_node_range_slider_updates_nd_profile_after_each_move`
- ✅ headless scenario `chain/deep_widget_filter_alias_stack_profile` (browser, node)
- ✅ headless scenario `widgets/gpt27_slider_profile_binned_mean` (node)

</details>

<details>
<summary><strong>HIST.profile_unbinned</strong> — Unbinned profile statistics (25 tests)</summary>

- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_invariance_template.py::test_t01_a_plus_b_normalized_to_b_plus_a_is_exactly_0_or_1_in_every_row_bin_and_profile`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_invariance_template.py::test_t02_a_times_b_normalized_to_b_times_a_is_exactly_0_or_1`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_invariance_template.py::test_t03_a_plus_b_minus_b_normalized_to_a_is_exactly_0_or_1`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_invariance_template.py::test_t12_a_2d_histogram_summed_over_y_gives_the_entries_of_its_profile`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_invariance_template.py::test_t14_the_profile_equals_numpy_with_the_projects_estimators`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_invariance_template.py::test_t20_the_whole_sequence_leaves_no_trace`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_invariance_template.py::test_t22_the_z_maps_median_and_mean_per_cell_equal_numpy`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_invariance_toymc.py::test_j19_the_profile_through_the_joins_equals_numpy`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_invariance_toymc.py::test_j20_the_whole_sequence_leaves_no_trace`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_invariance_weights.py::test_w02_unit_weights_give_the_counts`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_invariance_weights.py::test_w03_doubled_weights_double_the_sums_and_keep_the_mean`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_invariance_weights.py::test_w07_the_weighted_profile_equals_numpy`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_invariance_weights.py::test_w18_a_multi_list_histogram_equals_the_templates_own`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_node_histograms.py::test_control_b4_a_zero_weight_after_the_first_row_is_harmless`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_node_histograms.py::test_strict_a_quantile_does_not_depend_on_the_row_order`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_node_histograms.py::test_strict_a_quantile_lies_among_its_bin_values_and_equals_the_definition`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_node_histograms.py::test_strict_zero_weight_rows_do_not_spoil_the_weighted_moments`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_node_histograms.py::test_unbinned_profile_moments_equal_numpy`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_node_histograms.py::test_unbinned_quantiles_in_a_bin_of_three_rows`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_node_stats.py::test_stat_unbinned_weighted_quantile_invariants` (4 cases)
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_2_band.py::test_a_negative_weight_gives_nan_and_a_cell_without_weight_gives_nan`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_2_band.py::test_a_wrong_quantile_method_is_refused_by_name` (2 cases)
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_2_band.py::test_linear_profile_quantiles_equal_numpy_for_any_sub_binning` (3 cases)
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_2_band.py::test_the_band_edges_equal_the_quantile_columns_and_numpy_for_each_series` (2 cases)
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_phase5_2_band.py::test_weighted_profile_quantiles_follow_dfdraws_definitions` (2 cases)

</details>

<details>
<summary><strong>HIST.stack</strong> — Stacked histograms (CDSStack) (7 tests)</summary>

- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_invariance_weights.py::test_w01_each_weight_alone_equals_numpy`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_invariance_weights.py::test_w08_several_weights_at_once`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_node_stats.py::test_stat_multiselect_stack_selection_change`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_node_stats.py::test_stat_multiselect_stack_tracks_range_filter`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_node_stats.py::test_stat_multiselect_weights_stack_and_reverse_order`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_node_stats.py::test_stat_real_page_mutation_falsifies_stack_oracle`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_node_stats.py::test_stat_single_select_weights_recomputes`

</details>

<details>
<summary><strong>JOIN.cdsjoin.basic</strong> — Basic CDSJoin (42 tests)</summary>

- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_batch4a_joins.py::test_control_every_parent_present_reads_floats_integers_and_text`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_batch4a_joins.py::test_control_key_join_child_order_right_today` (3 cases)
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_batch4a_joins.py::test_control_key_join_pairs_that_are_right_today` (5 cases)
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_batch4a_joins.py::test_strict_a_missing_parent_shows_nan_and_null_in_text`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_batch4a_joins.py::test_strict_a_row_number_past_the_end_is_refused_by_name` (2 cases)
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_batch4a_joins.py::test_strict_key_join_pairs_the_right_rows` (47 cases)
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_batch4a_joins.py::test_strict_key_join_rows_keep_the_childs_order` (23 cases)
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_batch4a_joins_calibration.py::test_control_one_sorted_complete_calibration_is_right_today` (4 cases)
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_batch4a_joins_calibration.py::test_strict_every_measurement_gets_its_calibration` (12 cases)
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_batch4a_joins_derived.py::test_control_derived_column_from_parent_columns_is_right_today`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_batch4a_joins_derived.py::test_control_histogram_of_a_parent_column_is_right_today`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_batch4a_joins_derived.py::test_strict_derived_column_from_a_child_and_a_parent_column`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_batch4a_joins_derived.py::test_strict_histogram_of_a_child_column`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_batch4b_joins.py::test_a_join_on_a_column_that_does_not_exist_is_empty` (3 cases)
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_batch4b_joins.py::test_a_key_join_on_a_real_dashboard_page`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_batch4b_joins.py::test_a_value_that_is_not_a_row_number_means_no_parent` (2 cases)
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_invariance_toymc.py::test_j08_cuts_do_not_change_joined_values_and_the_plots_draw_the_selection`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_invariance_toymc.py::test_j15_rows_whose_tracks_have_row_numbers_past_65536`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_node_joins.py::test_a_row_number_past_the_end_is_refused_by_name` (9 cases)
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_node_joins.py::test_c1_key_join_row_pairs_equal_pandas` (4 cases)
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_node_joins.py::test_c1_many_to_many_key_join_gives_every_combination` (4 cases)
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_node_joins.py::test_c1_multi_key_join_rows_equal_pandas_in_every_mode` (4 cases)
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_node_joins.py::test_c2_left_columns_correct` (4 cases)
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_node_joins.py::test_c2_right_columns_correct` (4 cases)
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_node_joins.py::test_c3_left_index_join_right_values`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_node_joins.py::test_c4_length_and_every_column` (4 cases)
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_node_joins.py::test_c5_row_order_within_equal_keys_does_not_change_the_join` (2 cases)
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_node_joins.py::test_control_j_d1_aligned_rows`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_node_joins.py::test_exact_row_pairs_multi_key_unmatched_key_inside` (4 cases)
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_node_joins.py::test_exact_row_pairs_with_an_unmatched_key_inside_the_tables` (4 cases)
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_node_joins.py::test_j_h1_exact_result_on_unsorted_keys_and_its_sorted_control`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_node_joins.py::test_multi_key_join_equals_pandas_in_both_sort_orders` (2 cases)
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_node_joins.py::test_prefixed_names_route_to_their_side`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_node_joins.py::test_strict_key_join_columns_are_correct` (4 cases)
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_node_joins.py::test_strict_key_join_with_an_unmatched_key_inside` (4 cases)
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_node_joins.py::test_strict_multi_key_join_with_an_unmatched_key_inside` (4 cases)
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_node_joins.py::test_strict_unsorted_keys_join_correctly_or_refuse_loudly`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_node_toymc_joins.py::test_tmc_five_single_gathers` (5 cases)
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_node_toymc_joins.py::test_tmc_orphan_left_gather_nan_fill`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_node_toymc_joins.py::test_tmc_strict_inner_keeps_event_zero`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_node_toymc_joins.py::test_tmc_strict_left_column_must_use_track_row`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/test_ClientSideJoin.py::test_join`

</details>

<details>
<summary><strong>JOIN.cdsjoin.index0</strong> — CDSJoin index-0 regression (4 tests)</summary>

- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_node_joins.py::test_control_j_d2_without_a_reference_to_row_0`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_node_joins.py::test_exact_inner_index_join`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_node_joins.py::test_strict_inner_index_join_is_correct`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/test_ClientSideJoin.py::test_join`

</details>

<details>
<summary><strong>JOIN.cdsjoin.outer</strong> — CDSJoin outer join (7 tests)</summary>

- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_batch4a_joins.py::test_strict_key_join_pairs_the_right_rows` (47 cases)
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_invariance_toymc.py::test_j10_rows_without_a_parent_are_shown_in_every_state`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_node_joins.py::test_c1_key_join_row_pairs_equal_pandas` (4 cases)
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_node_joins.py::test_c1_multi_key_join_rows_equal_pandas_in_every_mode` (4 cases)
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_node_joins.py::test_multi_key_join_equals_pandas_in_both_sort_orders` (2 cases)
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_node_joins.py::test_strict_key_join_with_an_unmatched_key_inside` (4 cases)
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_node_joins.py::test_strict_multi_key_join_with_an_unmatched_key_inside` (4 cases)

</details>

<details>
<summary><strong>JOIN.cdsjoin.reverse_index</strong> — CDSJoin reverse index join (4 tests)</summary>

- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_batch4b_joins.py::test_the_reverse_index_join_equals_the_same_relation_written_forward` (4 cases)
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_node_joins.py::test_control_j_d3_the_same_relation_in_the_supported_direction`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_node_joins.py::test_exact_reverse_index_join` (2 cases)
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_node_joins.py::test_strict_reverse_index_join_is_correct`

</details>

<details>
<summary><strong>JOIN.change_propagation</strong> — Join change propagation (9 tests)</summary>

- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_batch4a_joins_derived.py::test_control_a_changed_pointer_is_followed_in_parent_columns` (2 cases)
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_batch4a_joins_derived.py::test_strict_a_change_after_a_read_is_followed_in_child_columns` (3 cases)
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_batch4c_cascade_dashboard.py::test_node_a_change_of_the_collision_table_reaches_the_cascade_joins`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_node_joins.py::test_c8_a_change_of_the_innermost_table_reaches_the_outermost_join` (2 cases)
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_node_joins.py::test_c8_a_change_that_puts_a_row_number_past_the_end_is_refused_until_it_is_repaired`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_node_joins.py::test_c8_cache_invalidation_on_an_already_used_model` (2 cases)
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_node_joins.py::test_c8_rows_added_or_removed_reach_the_outermost_join` (4 cases)
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_node_toymc_joins.py::test_tmc_mutate_collision_vz_reaches_recursive_cascades`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_node_toymc_joins.py::test_tmc_warm_cache_recursive_cascade_update_on_same_document`

</details>

<details>
<summary><strong>JOIN.cross_table</strong> — Multi-CDS cross-table (1 tests)</summary>

- ✅ `RootInteractive/InteractiveDrawing/bokeh/test_dsl_customjs.py::test_compileVarName`

</details>

<details>
<summary><strong>JOIN.multi_table_chain</strong> — Three linked tables on one page (V0 -> track -> event) (6 tests)</summary>

- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_a4_multitable.py::test_browser_real_input_equals_the_reference_and_node`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_a4_multitable.py::test_control_a_muted_widget_is_caught_by_the_comparator` (3 cases)
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_a4_multitable.py::test_control_b2_the_2d_histogram_and_the_profile_follow_the_selection_from_load`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_a4_multitable.py::test_node_every_state_after_load_equals_the_reference` (2 cases)
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_a4_multitable.py::test_node_live_weight_switch_follows_the_parameter`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_a4_multitable.py::test_strict_the_load_state_equals_the_reference`

</details>

<details>
<summary><strong>JOIN.prototype_parity</strong> — Join prototype parity (5 tests)</summary>

- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_node_joins.py::test_j3_clusters_right_nested_event_per_cluster`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_node_joins.py::test_j3_inner_join_keeps_every_track_the_tracks_of_event_0_included`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_node_joins.py::test_j3_strict_clusters_left_nested_gives_each_cluster_its_event`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_node_joins.py::test_j3_strict_inner_join_keeps_the_tracks_of_event_0`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_node_joins.py::test_j3_tracks_to_events_three_references_agree`

</details>

<details>
<summary><strong>JOIN.recursive</strong> — Recursive joins (52 tests)</summary>

- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_batch4a_joins.py::test_strict_a_row_number_means_the_original_parent_table` (2 cases)
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_batch4a_joins.py::test_strict_every_level_of_a_chain_is_right` (14 cases)
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_batch4a_joins.py::test_strict_every_level_of_a_chain_with_missing_parents` (11 cases)
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_batch4a_joins_calibration.py::test_strict_every_measurement_gets_its_calibration` (12 cases)
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_batch4a_joins_derived.py::test_strict_v0_mass_from_both_joined_daughters` (2 cases)
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_batch4b_joins.py::test_a_row_number_means_the_original_table_through_two_levels_of_lost_rows` (2 cases)
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_batch4b_joins.py::test_a_row_number_past_the_end_of_the_original_table_is_refused_with_its_size`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_batch4c_cascade_dashboard.py::test_browser_the_cascade_chain_equals_the_plain_gather_and_the_reviewers_table`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_batch4c_cascade_dashboard.py::test_node_every_column_of_the_cascade_chain_equals_the_plain_gather` (2 cases)
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_batch4c_cascade_dashboard.py::test_node_rows_without_a_parent_show_nan_in_a_left_chain`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_batch4c_cascade_dashboard.py::test_node_the_cascade_chain_equals_the_reviewers_table`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_batch4c_cascade_dashboard.py::test_node_the_chain_on_about_twenty_thousand_tracks`
- ⚠️ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_batch4c_cascade_dashboard.py::test_strict_an_inner_chain_that_lost_a_row_keeps_the_original_row_numbers`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_batch4c_cascade_dashboard.py::test_strict_the_chain_needs_no_extra_figures`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_invariance_toymc.py::test_j01_a_collision_cut_acts_through_the_joins`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_invariance_toymc.py::test_j02_a_track_cut_acts_on_both_tracks_of_a_v0_and_on_the_bachelor`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_invariance_toymc.py::test_j03_pos_and_neg_are_separate_and_together_equal_the_tracks_cut_for_v0s`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_invariance_toymc.py::test_j04_the_order_of_cuts_does_not_matter`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_invariance_toymc.py::test_j05_a_table_switched_off_and_on`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_invariance_toymc.py::test_j06_a_sliders_own_switch_off_equals_the_slider_at_full_range`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_invariance_toymc.py::test_j07_a_partition_of_the_collisions_adds_up_through_the_joins`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_invariance_toymc.py::test_j08_cuts_do_not_change_joined_values_and_the_plots_draw_the_selection`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_invariance_toymc.py::test_j09_the_masses_from_the_joined_tracks_agree_under_cuts`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_invariance_toymc.py::test_j10_rows_without_a_parent_are_shown_in_every_state`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_invariance_toymc.py::test_j11_nothing_acts_upwards`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_invariance_toymc.py::test_j12_every_histogram_of_the_joins_equals_numpy_under_combined_cuts`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_invariance_toymc.py::test_j13_a_cascade_follows_the_cut_on_its_v0`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_invariance_toymc.py::test_j14_four_tables_cut_at_once_in_sixteen_states`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_invariance_toymc.py::test_j15_rows_whose_tracks_have_row_numbers_past_65536`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_invariance_toymc.py::test_j16_a_hidden_tab_shows_the_current_selection_when_opened`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_invariance_toymc.py::test_j17_the_mouse_and_the_keyboard_move_the_selection`
- ⚠️ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_invariance_toymc.py::test_j18_a_text_query_on_a_join_selects_its_rows`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_invariance_toymc.py::test_j19_the_profile_through_the_joins_equals_numpy`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_invariance_toymc.py::test_j20_the_whole_sequence_leaves_no_trace`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_node_joins.py::test_a_row_number_past_the_end_is_refused_by_name` (9 cases)
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_node_joins.py::test_c6_control_right_nested_identity_references`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_node_joins.py::test_c6_exact_cascade_v0_track_event` (2 cases)
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_node_joins.py::test_c6_exact_two_daughters_join_of_two_joins`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_node_joins.py::test_c6_exact_v0_track_event` (2 cases)
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_node_joins.py::test_c6_strict_cascade_v0_track_event_is_correct` (2 cases)
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_node_joins.py::test_c6_strict_v0_track_event_is_correct` (2 cases)
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_node_joins.py::test_c7_associativity_v0_track_event`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_node_joins.py::test_c7_control_clean_inner_key_joins_are_associative_and_correct` (2 cases)
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_node_joins.py::test_c7_exact_inner_key_joins_with_an_inner_gap_are_associative`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_node_joins.py::test_c7_strict_inner_key_joins_with_an_inner_gap_are_associative`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_node_joins.py::test_c7_strict_production_is_associative`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_node_joins.py::test_exact_key_join_of_joins_pairs_by_v0_id_when_one_join_lost_a_row`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_node_joins.py::test_left_nested_chain_is_complete_at_load_and_stays_complete`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_node_joins.py::test_strict_key_join_of_joins_pairs_by_v0_id`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_node_toymc_joins.py::test_tmc_right_nested_collision_vz` (5 cases)
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_node_toymc_joins.py::test_tmc_strict_left_nested_v0_track_collision`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_node_toymc_joins.py::test_tmc_track_pt_distinguishes_every_branch` (5 cases)

</details>

<details>
<summary><strong>ONNX.benchmark.inference</strong> — ONNX inference latency (0 tests)</summary>

*No tests with @pytest.mark.feature marker*

</details>

<details>
<summary><strong>ONNX.benchmark.load_time</strong> — ONNX model load time (0 tests)</summary>

*No tests with @pytest.mark.feature marker*

</details>

<details>
<summary><strong>ONNX.export.linear</strong> — ONNX export linear models (3 tests)</summary>

- ✅ `RootInteractive/onnx/test_invariance_onnx.py::test_classification_labels_sklearn_vs_python_ort` (3 cases)
- ✅ `RootInteractive/onnx/test_invariance_onnx.py::test_regression_sklearn_vs_python_ort` (4 cases)
- ✅ `RootInteractive/onnx/test_invariance_onnx.py::test_smoke_all_models`

</details>

<details>
<summary><strong>ONNX.export.neural_net</strong> — ONNX export neural networks (3 tests)</summary>

- ✅ `RootInteractive/onnx/test_invariance_onnx.py::test_classification_labels_sklearn_vs_python_ort` (3 cases)
- ✅ `RootInteractive/onnx/test_invariance_onnx.py::test_regression_sklearn_vs_python_ort` (4 cases)
- ✅ `RootInteractive/onnx/test_invariance_onnx.py::test_smoke_all_models`

</details>

<details>
<summary><strong>ONNX.export.tree_ensemble</strong> — ONNX export tree ensembles (3 tests)</summary>

- ✅ `RootInteractive/onnx/test_invariance_onnx.py::test_classification_labels_sklearn_vs_python_ort` (3 cases)
- ✅ `RootInteractive/onnx/test_invariance_onnx.py::test_regression_sklearn_vs_python_ort` (4 cases)
- ✅ `RootInteractive/onnx/test_invariance_onnx.py::test_smoke_all_models`

</details>

<details>
<summary><strong>ONNX.invariance.classification</strong> — ONNX classification invariance (6 tests)</summary>

- ❌ `RootInteractive/onnx/test_invariance_onnx.py::test_classification_labels_sklearn_vs_nodejs_ort` (3 cases)
- ✅ `RootInteractive/onnx/test_invariance_onnx.py::test_classification_labels_sklearn_vs_python_ort` (3 cases)
- ❌ `RootInteractive/onnx/test_invariance_onnx.py::test_classification_proba_python_ort_vs_nodejs_ort` (3 cases)
- ❌ `RootInteractive/onnx/test_onnx_invariance.py::test_classification_labels_sklearn_vs_nodejs_ort` (3 cases)
- ✅ `RootInteractive/onnx/test_onnx_invariance.py::test_classification_labels_sklearn_vs_python_ort` (3 cases)
- ❌ `RootInteractive/onnx/test_onnx_invariance.py::test_classification_proba_python_ort_vs_nodejs_ort` (3 cases)

</details>

<details>
<summary><strong>ONNX.invariance.cross_runtime</strong> — ONNX cross-runtime invariance (2 tests)</summary>

- ❌ `RootInteractive/onnx/test_invariance_onnx.py::test_regression_python_ort_vs_nodejs_ort` (4 cases)
- ❌ `RootInteractive/onnx/test_onnx_invariance.py::test_regression_python_ort_vs_nodejs_ort` (4 cases)

</details>

<details>
<summary><strong>ONNX.invariance.sklearn_vs_ort</strong> — ONNX sklearn↔ORT invariance (8 tests)</summary>

- ✅ `RootInteractive/onnx/test_invariance_onnx.py::test_classification_proba_sklearn_vs_python_ort` (3 cases)
- ✅ `RootInteractive/onnx/test_invariance_onnx.py::test_python_three_way_consistency`
- ❌ `RootInteractive/onnx/test_invariance_onnx.py::test_regression_sklearn_vs_nodejs_ort` (4 cases)
- ✅ `RootInteractive/onnx/test_invariance_onnx.py::test_regression_sklearn_vs_python_ort` (4 cases)
- ✅ `RootInteractive/onnx/test_onnx_invariance.py::test_classification_proba_sklearn_vs_python_ort` (3 cases)
- ✅ `RootInteractive/onnx/test_onnx_invariance.py::test_python_three_way_consistency`
- ❌ `RootInteractive/onnx/test_onnx_invariance.py::test_regression_sklearn_vs_nodejs_ort` (4 cases)
- ✅ `RootInteractive/onnx/test_onnx_invariance.py::test_regression_sklearn_vs_python_ort` (4 cases)

</details>

<details>
<summary><strong>ONNX.special_values</strong> — ONNX IEEE-754 special values (12 tests)</summary>

- ✅ `RootInteractive/onnx/test_invariance_onnx.py::test_special_values_linear_inf` (2 cases)
- ✅ `RootInteractive/onnx/test_invariance_onnx.py::test_special_values_linear_nan` (2 cases)
- ❌ `RootInteractive/onnx/test_invariance_onnx.py::test_special_values_mixed_all_models`
- ✅ `RootInteractive/onnx/test_invariance_onnx.py::test_special_values_mlp_nan` (2 cases)
- ❌ `RootInteractive/onnx/test_invariance_onnx.py::test_special_values_tree_inf` (2 cases)
- ❌ `RootInteractive/onnx/test_invariance_onnx.py::test_special_values_tree_nan` (2 cases)
- ✅ `RootInteractive/onnx/test_onnx_invariance.py::test_special_values_linear_inf` (2 cases)
- ✅ `RootInteractive/onnx/test_onnx_invariance.py::test_special_values_linear_nan` (2 cases)
- ❌ `RootInteractive/onnx/test_onnx_invariance.py::test_special_values_mixed_all_models`
- ✅ `RootInteractive/onnx/test_onnx_invariance.py::test_special_values_mlp_nan` (2 cases)
- ❌ `RootInteractive/onnx/test_onnx_invariance.py::test_special_values_tree_inf` (2 cases)
- ❌ `RootInteractive/onnx/test_onnx_invariance.py::test_special_values_tree_nan` (2 cases)

</details>

<details>
<summary><strong>STAT.histogram_table</strong> — Histogram statistics table (HistoStatsCDS) (8 tests)</summary>

- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_node_stats.py::test_control_st_d4_an_ascending_merged_list_is_correct`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_node_stats.py::test_stat_table_binned_stats_quantiles_integrals` (2 cases)
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_node_stats.py::test_stat_table_empty_histogram_reports_invalid`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_node_stats.py::test_stat_table_filter_changes_and_restores_exact_numbers`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_node_stats.py::test_stat_table_include_exclude_selects_named_histograms`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_node_stats.py::test_stat_table_mixed_quantile_requests_preserve_column_titles`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_node_stats.py::test_stat_table_nd_axes_have_independent_statistics_no_quantiles`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_node_stats.py::test_stat_table_weight_choice_updates`

</details>

<details>
<summary><strong>STAT.linear_fit</strong> — Client-side linear fit (ClientLinearFitter) (23 tests)</summary>

- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_node_stats.py::test_control_exactly_collinear_predictors_give_no_fit_or_the_right_fitted_values` (3 cases)
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_node_stats.py::test_control_fewer_rows_than_unknowns_exact_in_binary_give_no_fit`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_node_stats.py::test_control_fit_with_a_negative_weight_without_ridge_equals_the_exact_answer`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_node_stats.py::test_control_no_row_of_positive_weight_without_ridge_gives_no_fit` (2 cases)
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_node_stats.py::test_control_st_d2_one_predictor_fit_equals_numpy` (3 cases)
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_node_stats.py::test_control_st_d3_after_an_expression_alias_the_page_builds_and_follows_the_predictor`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_node_stats.py::test_control_st_d5_a_fit_that_cannot_be_solved_shows_no_fit`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_node_stats.py::test_control_st_d6_a_predictor_without_offset_is_fitted_exactly`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_node_stats.py::test_fewer_rows_than_unknowns_give_no_fit`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_node_stats.py::test_group1_reference_data_are_exact_and_the_old_solver_prediction_is_wrong_on_them`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_node_stats.py::test_group3_offset_reference_and_prediction`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_node_stats.py::test_group5_exact_ridge_reference_and_prediction`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_node_stats.py::test_ridge_fit_of_predictors_far_from_zero_equals_the_exact_answer` (4 cases)
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_node_stats.py::test_ridge_fit_of_two_predictors_near_1e9_equals_the_exact_answer` (2 cases)
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_node_stats.py::test_ridge_fit_whose_rotation_squares_overflow_equals_the_exact_answer`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_node_stats.py::test_ridge_fit_with_a_negative_weight_equals_the_exact_answer`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_node_stats.py::test_ridge_fit_without_a_row_of_positive_weight_gives_zero_coefficients` (2 cases)
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_node_stats.py::test_stat_client_fit_group1_cases_equal_numpy_and_the_true_coefficients` (8 cases)
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_node_stats.py::test_stat_client_fit_on_a_predictor_with_a_large_offset_equals_numpy` (5 cases)
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_node_stats.py::test_stat_client_fit_predictor_count_change_recomputes`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_node_stats.py::test_stat_client_fit_reacts_to_source_data_change` (2 cases)
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_node_stats.py::test_stat_client_linear_fit_matches_numpy` (3 cases)
- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_node_stats.py::test_strict_a_fit_on_a_page_as_a_user_writes_it_equals_numpy` (2 cases)

</details>

<details>
<summary><strong>STAT.sum_range</strong> — Integral and efficiency columns (sum_range) (1 tests)</summary>

- ✅ `RootInteractive/InteractiveDrawing/bokeh/headless/test_headless_node_stats.py::test_stat_profile_integral_efficiency_matches_uniform_bins` (4 cases)

</details>

<details>
<summary><strong>WASM.benchmark.memory_fraction</strong> — WASM benchmark memory fraction (0 tests)</summary>

*No tests with @pytest.mark.feature marker*

</details>

<details>
<summary><strong>WASM.benchmark.scalar_overhead</strong> — WASM benchmark scalar overhead (0 tests)</summary>

*No tests with @pytest.mark.feature marker*

</details>

<details>
<summary><strong>WASM.benchmark.vector_crossover</strong> — WASM benchmark vector crossover (0 tests)</summary>

*No tests with @pytest.mark.feature marker*

</details>

<details>
<summary><strong>WASM.compile</strong> — WASM compilation (7 tests)</summary>

- ✅ `RootInteractive/InteractiveDrawing/bokeh/test_wasm_invariance.py::test_wasm_invariance_all`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/test_wasm_provenance.py::test_w1_bokeh_functions_wasm_is_the_built_binary`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/test_wasm_provenance.py::test_w1_file_is_the_recorded_one` (5 cases)
- ✅ `RootInteractive/InteractiveDrawing/bokeh/test_wasm_provenance.py::test_w2_every_function_has_the_cpp_parameter_count_and_every_cpp_function_is_exported` (2 cases)
- ✅ `RootInteractive/InteractiveDrawing/bokeh/test_wasm_provenance.py::test_w2_exports_are_the_declared_functions_plus_the_runtime` (2 cases)
- ✅ `RootInteractive/InteractiveDrawing/bokeh/test_wasm_provenance.py::test_w2_fact_an_empty_import_object_cannot_instantiate_the_binary` (2 cases)
- ✅ `RootInteractive/InteractiveDrawing/bokeh/test_wasm_provenance.py::test_w2_imports_are_exactly_the_memory_growth_notification` (2 cases)

</details>

<details>
<summary><strong>WASM.cross_backend_invariance</strong> — WASM cross-backend invariance (2 tests)</summary>

- ✅ `RootInteractive/InteractiveDrawing/bokeh/test_wasm_invariance.py::test_wasm_correctness` (10 cases)
- ✅ `RootInteractive/InteractiveDrawing/bokeh/test_wasm_invariance.py::test_wasm_invariance_all`

</details>

<details>
<summary><strong>WASM.integration</strong> — WASM in RootInteractive (6 tests)</summary>

- ✅ `RootInteractive/InteractiveDrawing/bokeh/test_wasm_integration.py::test_signature_w_d1_custom_wasm_module_does_not_compile`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/test_wasm_integration.py::test_signature_w_d2_custom_wasm_func_does_not_compile`
- ⚠️ `RootInteractive/InteractiveDrawing/bokeh/test_wasm_integration.py::test_strict_custom_wasm_func_compiles`
- ⚠️ `RootInteractive/InteractiveDrawing/bokeh/test_wasm_integration.py::test_strict_custom_wasm_module_compiles`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/test_wasm_integration.py::test_w2_control_a_column_function_of_the_same_kind_compiles`
- ✅ `RootInteractive/InteractiveDrawing/bokeh/test_wasm_integration.py::test_w9_fact_no_rootinteractive_module_uses_the_wasm_classes`

</details>

<details>
<summary><strong>WASM.scalar.arithmetic</strong> — WASM scalar arithmetic (1 tests)</summary>

- ✅ `RootInteractive/InteractiveDrawing/bokeh/test_wasm_invariance.py::test_wasm_correctness` (10 cases)

</details>

<details>
<summary><strong>WASM.scalar.conditional</strong> — WASM scalar conditional (1 tests)</summary>

- ✅ `RootInteractive/InteractiveDrawing/bokeh/test_wasm_invariance.py::test_wasm_correctness` (10 cases)

</details>

<details>
<summary><strong>WASM.scalar.transcendental</strong> — WASM scalar transcendental (1 tests)</summary>

- ✅ `RootInteractive/InteractiveDrawing/bokeh/test_wasm_invariance.py::test_wasm_correctness` (10 cases)

</details>

<details>
<summary><strong>WASM.scalar_vector_consistency</strong> — WASM scalar-vector consistency (1 tests)</summary>

- ✅ `RootInteractive/InteractiveDrawing/bokeh/test_wasm_invariance.py::test_wasm_scalar_vector_consistency`

</details>

<details>
<summary><strong>WASM.special_values</strong> — WASM IEEE-754 special values (1 tests)</summary>

- ✅ `RootInteractive/InteractiveDrawing/bokeh/test_wasm_invariance.py::test_wasm_special_values` (10 cases)

</details>

<details>
<summary><strong>WASM.vector.arithmetic</strong> — WASM vector arithmetic (1 tests)</summary>

- ✅ `RootInteractive/InteractiveDrawing/bokeh/test_wasm_invariance.py::test_wasm_correctness` (10 cases)

</details>

<details>
<summary><strong>WASM.vector.conditional</strong> — WASM vector conditional (1 tests)</summary>

- ✅ `RootInteractive/InteractiveDrawing/bokeh/test_wasm_invariance.py::test_wasm_correctness` (10 cases)

</details>

<details>
<summary><strong>WASM.vector.transcendental</strong> — WASM vector transcendental (1 tests)</summary>

- ✅ `RootInteractive/InteractiveDrawing/bokeh/test_wasm_invariance.py::test_wasm_correctness` (10 cases)

</details>

---

## Summary

| Status | Count | Percentage |
|--------|-------|------------|
| ✅ Working | 64 | 76.2% |
| 🧨 Broken | 7 | 8.3% |
| ⚠️ Known Issue | 5 | 6.0% |
| 📋 Planned | 0 | 0.0% |
| ❌ No Tests | 6 | 7.1% |
| ❓ Unknown | 2 | 2.4% |
| **Total** | **84** | **100%** |

---

## Legend

| Status | Meaning |
|--------|---------|
| ✅ Working | All tests pass |
| 🧨 Broken | At least one test fails |
| ⚠️ Known Issue | Expected failure (xfail) |
| 📋 Planned | Feature planned, not yet tested |
| ❌ No Tests | No tests cover this feature |
| ❓ Unknown | Test status unclear |
| ❓ Partly verified | The tests that ran pass, but not every registered test or case ran (no result, or skipped), or a scenario checked only the response; counted with Unknown in the summary |

## Priority Levels

| Priority | Meaning |
|----------|---------|
| P0 | Critical - blocks release |
| P1 | Important - should fix before release |
| P2 | Nice to have - can defer |

---

*Auto-generated by `scripts/generate_capability_matrix.py`*

*Phase 0.1.A provides coverage accounting. Invariance validation requires Phase 0.1.B.*