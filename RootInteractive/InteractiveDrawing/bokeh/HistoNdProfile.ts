import {ColumnarDataSource} from "models/sources/columnar_data_source"
import {Model} from "model"
import * as p from "core/properties"
import { quantile, weighted_kth_value, sorted_with_weights, quantile_of_sorted } from "./MathUtils"
import { CellRows, cell_moments, cell_quantiles } from "./CellStatistics"

// the value of `key` in a dict property (a Map or a plain object in BokehJS), or undefined
function dict_get(d: any, key: string): any {
  if (d == null || typeof d === "string") return undefined
  return d instanceof Map ? d.get(key) : d[key]
}

// the sum of the bins up to a value of the axis, linear within a bin; up_to: the sums up to the end of each bin
function sum_up_to(up_to: number[], value: number, low: number, high: number): number {
  const scale = up_to.length / (high - low)
  const index = value * scale - low * scale
  if(index < 0) return 0
  if(index < 1) return index * up_to[0]
  if(index >= up_to.length) return up_to[up_to.length-1]
  const part = index % 1
  return up_to[(index|0)-1] * (1-part) + up_to[index|0] * part
}

export namespace HistoNdProfile {
  export type Attrs = p.AttrsOf<Props>

  export type Props = ColumnarDataSource.Props & {
    source: p.Property<any>
    axis_idx: p.Property<number>
    quantiles: p.Property<number[]>
    sum_range: p.Property<number[][]>
    unbinned: p.Property<boolean>
    weights: p.Property<(string | null)[] | string | null>
    weights_labels: p.Property<{[key: string]: string} | null>
    quantile_method: p.Property<string | {[key: string]: string}>
    statistics: p.Property<string>
    series_kind: p.Property<{[key: string]: string} | null>
    conditions: p.Property<any[]>
    unweighted_entries: p.Property<any[]>
    chosen: p.Property<any[]>
    quantile_algorithm: p.Property<string>
    quantile_steps: p.Property<number>
    one_row_std: p.Property<string>
  }
}

export interface HistoNdProfile extends HistoNdProfile.Attrs {}

export class HistoNdProfile extends ColumnarDataSource {
  properties: HistoNdProfile.Props

  _stale: boolean

  constructor(attrs?: Partial<HistoNdProfile.Attrs>) {
    super(attrs)
  }

  static __name__ = "HistoNdProfile"

  static {

    this.define<HistoNdProfile.Props>(({Any, Ref, Array, Number, Int, Boolean, String, Nullable, Or, Dict})=>({
      source:  [Ref(Model)],
      axis_idx: [Int, 0], // the averaged axis; -1: none, the counts of the histogram's own bins (dfdraw's statistics only)
      quantiles: [Array(Number), []], // This is the list of all quantiles to compute, length is NOT equal to CDS length
      sum_range: [Array(Array(Number)), []],
      unbinned: [Boolean, false],
      weights: [Nullable(Or(Array(Nullable(String)), String)), null],
      weights_labels: [Nullable(Dict(String)), null], // the display text of a weight column, for the legend
      // PHASE_5_2 stage 3: "subbin" (RootInteractive's present method, DEC-10), or dfdraw's "linear" or "inverted_cdf"
      // over all the rows of a cell (unbinned only); see MathUtils.quantile_of_sorted. PHASE_5_3 stage 2: also one
      // method per weight series {series: method} (the series "None" for no weight)
      quantile_method: [Or(String, Dict(String)), "subbin"],
      // PHASE_5_3 stage 2 (proposal v0.9, section 3.3): "classic" keeps RootInteractive's numbers; "dfdraw" gives
      // dfdraw's statistics, see CellStatistics.ts
      statistics: [String, "classic"],
      // the kind of each weight series, {series: "unweighted" | "weighted"}; not listed: "unweighted" without a weight,
      // "weighted" with one
      series_kind: [Nullable(Dict(String)), null],
      // PHASE_5_6 delivery 2 v0.2, the grid's selections and weights: the columns that must hold a condition, checked at
      // each calculation, [[series, column, the selection's name, menu or null, entry of the menu or null], ...]; the
      // entries of a menu of weights that mean "no weight", [[series, menu, [entry, ...]], ...]; and the chosen entry of
      // each menu, [[menu, entry], ...]
      conditions: [Array(Any), []],
      unweighted_entries: [Array(Any), []],
      chosen: [Array(Any), []],
      // PHASE_5_6, the memory work: how the quantiles of dfdraw's statistics are found (CellStatistics.cell_quantiles):
      // "automatic" (always exact), "exact", or "counted" in quantile_steps steps of the range of Y
      quantile_algorithm: [String, "automatic"],
      quantile_steps: [Int, 1000],
      // std and sem of a cell with one row in dfdraw's statistics: "missing" (NaN, as dfdraw) or "zero"
      one_row_std: [String, "missing"]
    }))
  }

  initialize(): void {
    super.initialize()

    this.data = {}
    this._stale = true
  }

  connect_signals(): void {
    super.connect_signals()

    this.connect(this.source.change, () => {
      if(!this.source.changed_histogram) return
      this._stale = true
      this.change.emit()
    })
    this.connect(this.properties.weights.change, () => {
      this._stale = true
      this.change.emit()
    })
    // PHASE_5_7: the page's tab "Statistics" asks for other levels
    this.connect(this.properties.quantiles.change, () => {
      if(this.statistics !== "dfdraw") this._stale = true
      for(const name of Object.keys(this.data)) if(name.startsWith("quantile_")) delete this.data[name]
      this.quantile_step = 0
      this.change.emit()
    })
    for(const property of [this.properties.quantile_algorithm, this.properties.quantile_steps]){
      this.connect(property.change, () => {
        this._forget_quantiles()
        this.change.emit()
      })
    }
  }

  // the names of the selections that are not a condition, of the last calculation
  not_conditions: string[] = []

  private _is_chosen(menu: string, entries: string[]): boolean {
    return this.chosen.some(([m, entry]: any[]) => m === menu && entries.includes(entry))
  }

  // PHASE_5_6 delivery 2 v0.2: whether a selection of this series holds something else than true, false, 1, 0 or a missing
  // value; its curve is then not drawn, and its name is kept for the cells
  private _is_refused(series: string): boolean {
    let refused = false
    for(const [of_series, column, name, menu, entry] of this.conditions){
      if(of_series !== series || (menu != null && !this._is_chosen(menu, [entry]))) continue
      const values = this.source.source.get_column(column) as ArrayLike<any>
      let ok = true
      for(let i = 0; ok && i < values.length; i++){
        const v = values[i]
        ok = v === 1 || v === 0 || v === true || v === false || v == null || v !== v
      }
      if(ok) continue
      refused = true
      if(!this.not_conditions.includes(name)) this.not_conditions.push(name)
    }
    return refused
  }

  update(): void {
        this.not_conditions = []
        const {source, axis_idx, unbinned, quantiles, sum_range, weights} = this
        if(this.statistics === "dfdraw" && unbinned){
          this.update_dfdraw()
          return
        }
        // PHASE_5_3 stage 2, focused review C2 (the Architect's decision of 2026-12-06: option a): dfdraw's statistics
        // read the rows of a cell, so they need the unbinned projections; a profile switched to binned by JavaScript
        // stops here, by name, instead of giving a mean of 0 (Python refuses this combination when the page is built)
        if(this.statistics === "dfdraw" && !unbinned){
          throw Error(`Profile "${this.name}": statistics "dfdraw" reads the rows of a cell, so it needs the unbinned ` +
                      `projections (unbinned = true); set unbinned = true, or statistics = "classic"`)
        }
        // PHASE_5 Batch 2B (ST-D4): the requested levels in ascending order (a stable sort of their positions)
        const order = quantiles.map((_q: number, i: number) => i).sort((a: number, b: number) => quantiles[a] - quantiles[b] || a - b)
        const mean_column = []
        const std_column = []
        const entries_column = []
        const isOK_column = []
        // PHASE_5_3 stage 2 (proposal v0.9, section 4.2): bin_index_j, the histogram's own bin number along each other axis j
        const cumulative_column: number[] = []
        const cdf_column = []
        let quantile_columns:Array<Array<number>> = []
        for (let i = 0; i < quantiles.length; i++) {
          quantile_columns.push([])
        }
        let integral_columns:Array<Array<number>> = []
        for (let i = 0; i < this.sum_range.length; i++) {
          integral_columns.push([])
        }
        let efficiency_columns:Array<Array<number>> = []
        for (let i = 0; i < this.sum_range.length; i++) {
          efficiency_columns.push([])
        }

        const stride_low = source.get_stride(axis_idx)
        const stride_high = source.get_stride(axis_idx+1)

        for(let i=0; i < source.dim; i++){
          if(i != axis_idx){
              this.data["bin_bottom_"+i] = []
              this.data["bin_center_"+i] =[]
              this.data["bin_top_"+i] = []
          }
        }

        const bin_index_filtered: Array<Array<number>> = []
        for (let i = 0; i < source.dim; i++) {
          bin_index_filtered.push([])
        }
        let bin_centers_all:Array<Array<number>> = []
        let bin_top_all:Array<Array<number>> = []
        let bin_bottom_all:Array<Array<number>> = []
        let bin_centers_filtered:Array<Array<number>> = []
        let bin_top_filtered:Array<Array<number>> = []
        let bin_bottom_filtered:Array<Array<number>> = []
        for (let i = 0; i < source.dim; i++) {
          bin_centers_all.push(source.get_column("bin_center_"+i) as number[])
          bin_centers_filtered.push([])
          bin_top_all.push(source.get_column("bin_top_"+i) as number[])
          bin_top_filtered.push([])
          bin_bottom_all.push(source.get_column("bin_bottom_"+i) as number[])
          bin_bottom_filtered.push([])
        }

        const axis_name = source.sample_variables[axis_idx]

        const global_cumulative_histogram = unbinned ? source.cumulative_histogram_noweights() : null
        // const sorted_indices = unbinned && source.compute_sorted_indices()

        const bin_centers = source.get_column("bin_center_"+axis_idx) as number[]
        const edges_left = source.get_column("bin_bottom_"+axis_idx) as number[]
        const edges_right = source.get_column("bin_top_"+axis_idx) as number[]

        const nbins_total = source.length

        let weights_array
        if(!Array.isArray(weights)){
          weights_array = [weights]
        } else {
          weights_array = weights
        }

        let sorted_entries = unbinned ? source.sorted_column_orig(axis_name) : null

        let first_series = true
        for(const current_weights of weights_array){
          if(!first_series && sorted_entries != null){
            // PHASE_5 Batch 2A (WT-D4): the quantiles of the series before reordered these values in place together
            // with that series' weights; this series pairs its own weights with the values in bin order again
            source.return_column_to_pool(sorted_entries)
            sorted_entries = source.sorted_column_orig(axis_name)
          }
          first_series = false
          const sorted_weights = unbinned && current_weights != null? source.sorted_column_orig(current_weights) : null
          const {refused, rule} = this._series(current_weights)
          if(refused && sorted_weights != null) sorted_weights.fill(0)

          let entries_total = 0
          const offset: number = cdf_column.length

          const bin_count = refused ? Array(nbins_total).fill(0) : source.histogram(current_weights) as number[]
  
          for(let x = 0; x < nbins_total; x += stride_high){
            for(let z = 0; z < stride_low; z ++){
        //      console.log(x)
        //      console.log(z)
              for(let i=0; i < source.dim; i++){
                if(i != axis_idx){
                    bin_bottom_filtered[i].push(bin_bottom_all[i][x+z])
                    bin_centers_filtered[i].push(bin_centers_all[i][x+z])
                    bin_top_filtered[i].push(bin_top_all[i][x+z])
                    bin_index_filtered[i].push((((x+z) % source.get_stride(i+1)) / source.get_stride(i)) | 0)
                }
              }
              if(bin_count === null || bin_centers === null ){
                mean_column.push(NaN)
                std_column.push(NaN)
                entries_column.push(NaN)
                isOK_column.push(false)
                cumulative_column.push(NaN)
                continue
              }
              let cumulative_histogram = []
              let entries = 0
              for(let y=0; y < stride_high; y += stride_low){
                entries += bin_count[x+y+z]
                cumulative_histogram.push(entries)
              }
              cumulative_column.push(entries_total + entries/2)
              entries_total += entries
              if(entries > 0){
                let mean = 0
		let std = 0
		let entries_ = 0
                if(unbinned){
		  let old_mean = 0
                  for (let y = 0; y < stride_high; y+= stride_low) {
                    const index_low = x+y+z ? global_cumulative_histogram![x+y+z-1] : 0
                    const index_high = global_cumulative_histogram![x+y+z]
                    if(sorted_weights == null){
                      for(let i=index_low; i < index_high; ++i){
                        if (isFinite(sorted_entries![i])){
				entries_ ++
				old_mean = mean
				mean += (sorted_entries![i] - mean) / entries_
				std += (sorted_entries![i] - mean) * (sorted_entries![i] - old_mean)
			}
                      }
                    } else {
                      for(let i=index_low; i < index_high; ++i){
                        // PHASE_5 Batch 2A (WT-D2): a row of weight 0 adds nothing; as the first row of a bin it made
                        // the running mean 0/0 = NaN
                        if (isFinite(sorted_entries![i]) && sorted_weights[i] !== 0){
				entries_ += sorted_weights[i]
				old_mean = mean
                        	mean += (sorted_entries![i] - mean) * sorted_weights[i] / entries_
				std += (sorted_entries![i] - mean) * (sorted_entries![i] - old_mean) * sorted_weights[i]
			}
                      }
                    }
                  }
                } else {
                  for (let y = 0; y < stride_high; y+= stride_low) {
                    mean += bin_count[x+y+z] * bin_centers[x+y+z]
                  }
		  mean /= entries
                   for (let y = 0; y < stride_high; y+= stride_low) {
                    std += (bin_centers[x+y+z] - mean) * (bin_centers[x+y+z] - mean) * bin_count[x+y+z]
                  }
                }
                std /= entries
                std = Math.sqrt(std)
                mean_column.push(mean)
                std_column.push(std)
                entries_column.push(entries)
                isOK_column.push(true)
                let low = 0
                let high = 0
                // PHASE_5 Batch 2B (ST-D4): the levels are found in ascending order, each written to its own column -
                // a request list in another order (.55, .15, ...) gave wrong values or "Quantile out of range"
                const cell_quantiles: number[] = Array(quantiles.length).fill(NaN)
                let iq = 0
                // Invalid quantiles - negative
                while(iq < order.length && quantiles[order[iq]] < 0){
                  iq++
                }
                if(unbinned && rule !== "subbin"){
                  // PHASE_5_2 stage 3: dfdraw's estimator over all the rows of the cell (finite values, weight > 0)
                  const indices: number[] = []
                  for (let y = 0; y < stride_high; y += stride_low) {
                    const index_low = x+y+z ? global_cumulative_histogram![x+y+z-1] : 0
                    for (let i = index_low; i < global_cumulative_histogram![x+y+z]; i++) indices.push(i)
                  }
                  const cell = sorted_with_weights(sorted_entries!, sorted_weights, indices)
                  for (let i = 0; i < quantiles.length; i++) {
                    cell_quantiles[i] = cell == null ? NaN : quantile_of_sorted(cell.xs, cell.ws, quantiles[i], rule)
                  }
                  iq = order.length
                }
                for (let j = 0; j < cumulative_histogram.length && iq < order.length; j++) {
                  const y = j*stride_low
                  high = cumulative_histogram[j]
                  if(unbinned){
                    const index_low = x+y+z ? global_cumulative_histogram![x+y+z-1] : 0
                    const index_high = global_cumulative_histogram![x+y+z]
                    if(sorted_weights == null){
                      // In this case maybe we could use kth value instead
                      while(iq < order.length && high > quantiles[order[iq]] * entries){
                        const q_scaled = (quantiles[order[iq]] * entries - low) / (high - low)
                        cell_quantiles[order[iq]] = quantile(sorted_entries!, q_scaled, index_low, index_high)
                        iq++
                      }
                    } else {
                      while(iq < order.length && high > quantiles[order[iq]] * entries){
                        const k = quantiles[order[iq]] * entries - low
                        const idx = weighted_kth_value(sorted_entries!, sorted_weights, k, index_low, index_high)
                        cell_quantiles[order[iq]] = sorted_entries![idx]
                        iq++
                      }
                    }
                  } else {
                    // Lerp within bin
                    while(iq < order.length && high > quantiles[order[iq]] * entries){
                      const m = (quantiles[order[iq]] * entries - low)/(high-low)
                      cell_quantiles[order[iq]] = edges_left[y]*(1-m)+edges_right[y]*m
                      iq++
                    }
                  }
                  low = high
                }
                // PHASE_5 Batch 2B (q = 1): "high > q * entries" is never true at q = 1 - the level is the maximum: of
                // the cell's values (unbinned), of its values with positive weight (weighted), or the upper edge of its
                // last non-empty sub-bin (binned). Levels above 1, and an empty cell, stay NaN.
                while(iq < order.length && quantiles[order[iq]] === 1){
                  let top = NaN
                  for (let j = 0; j < cumulative_histogram.length; j++) {
                    const y = j*stride_low
                    if(unbinned){
                      const index_low = x+y+z ? global_cumulative_histogram![x+y+z-1] : 0
                      const index_high = global_cumulative_histogram![x+y+z]
                      for(let i=index_low; i < index_high; ++i){
                        const v = sorted_entries![i]
                        if(isFinite(v) && (sorted_weights == null || sorted_weights[i] > 0) && !(v <= top)){
                          top = v
                        }
                      }
                    } else if(bin_count[x+y+z] > 0){
                      top = edges_right[y]
                    }
                  }
                  cell_quantiles[order[iq]] = top
                  iq++
                }
                for (let i = 0; i < quantiles.length; i++) {
                  quantile_columns[i].push(cell_quantiles[i])
                }
              } else {
                mean_column.push(NaN)
                std_column.push(NaN)
                entries_column.push(entries)
                isOK_column.push(false)
                for (let iQuantile = 0; iQuantile < quantile_columns.length; iQuantile++) {
                  quantile_columns[iQuantile].push(NaN)
                }
              }
              // XXX: This assumes uniform binning
              const low = edges_left[0]
              const high = edges_right[edges_right.length-1]
              const scale = cumulative_histogram.length / (high - low)
              const origin = -low * scale
              for (let iBox = 0; iBox < sum_range.length; iBox++) {
                const bounding_box = sum_range[iBox];
                const index_left = bounding_box[0] * scale + origin
                let val_left = 0
                let val_right = 0
                if(index_left < 0){
                  val_left = 0
                } else if(index_left < 1){
                  val_left = index_left * cumulative_histogram[0]
                } else if(index_left < cumulative_histogram.length){
                  const m_left = index_left % 1
                  val_left = cumulative_histogram[(index_left|0)-1] * (1-m_left) + cumulative_histogram[index_left|0] * m_left
                } else {
                  val_left = entries
                }
                const index_right = bounding_box[1] * scale + origin
                if(index_right < 0){
                  val_right = 0
                } else if(index_right < 1){
                  val_right = index_right * cumulative_histogram[0]
                } else if(index_right < cumulative_histogram.length){
                  const m_right = index_right % 1
                  val_right = cumulative_histogram[(index_right|0)-1] * (1-m_right) + cumulative_histogram[index_right|0] * m_right
                } else {
                  val_right = entries
                }
                const integral = val_right - val_left
                integral_columns[iBox].push(integral)
                efficiency_columns[iBox].push(integral/entries)
              }
            }
          }
          for(let i=offset; i<cumulative_column.length; ++i){
            cdf_column.push(cumulative_column[i] / entries_total)
          }
          if(sorted_weights != null){
            source.return_column_to_pool(sorted_weights)
          }
        }

        this.data["mean"] = mean_column
        this.data["std"] = std_column
        this.data["entries"] = entries_column
        this.data["isOK"] = isOK_column
        delete this.data["count"]
        delete this.data["sum_w2"]
        delete this.data["sem"]
        this._extra_stale = true
        this.data["cumulative"] = cumulative_column
        this.data["cdf"] = cdf_column
        for (let iQuantile = 0; iQuantile < quantile_columns.length; iQuantile++) {
          this.data["quantile_"+iQuantile] = quantile_columns[iQuantile]
        }
        for (let iBox = 0; iBox < integral_columns.length; iBox++) {
          this.data["sum_"+iBox] = integral_columns[iBox]
          this.data["sum_normed_"+iBox] = efficiency_columns[iBox]
        }
        for (let i = 0; i < this.source.dim; i++) {
          if(i != this.axis_idx){
              this.data["bin_bottom_"+i] = bin_bottom_filtered[i]
              this.data["bin_center_"+i] = bin_centers_filtered[i]
              this.data["bin_top_"+i] = bin_top_filtered[i]
              this.data["bin_index_"+i] = bin_index_filtered[i]
          }
        }
        this._stale = false
        if(sorted_entries != null){
          source.return_column_to_pool(sorted_entries)
        }
  }

  // PHASE_5_7, for the statistics box: the weights of a series, whether they are weights or a selection, whether it is no condition
  series_of(weights: any): {weights: string | null, kind: string, refused: boolean} {
    return this._series(Array.isArray(weights) ? weights[0] ?? null : weights)
  }

  // PHASE_5_3 stage 2: the kind and the median rule of one weight series, and whether a selection of it is no condition
  private _series(current_weights: string | null): {weights: string | null, kind: string, rule: string, refused: boolean} {
    const weights = current_weights == null || current_weights === "None" ? null : current_weights
    const key = weights ?? "None"
    const no_weight = this.unweighted_entries.some(([s, menu, entries]: any[]) => s === key && this._is_chosen(menu, entries))
    const kind = no_weight ? "unweighted" : dict_get(this.series_kind, key) ?? (weights == null ? "unweighted" : "weighted")
    const qm: any = this.quantile_method
    const of_series: string = typeof qm === "string" ? qm : (dict_get(qm, key) ?? "subbin")
    const given: string = no_weight && of_series === "inverted_cdf" ? "linear" : of_series
    // with dfdraw's statistics the median is exact (review R3: Python refuses "subbin" with dfdraw; a model made without
    // Python, whose default is "subbin", gets the kind's rule: numpy's "linear" or "inverted_cdf")
    const rule = this.statistics === "dfdraw" && given === "subbin" ? (kind === "unweighted" ? "linear" : "inverted_cdf") : given
    return {weights, kind, rule, refused: this._is_refused(key)}
  }

  // PHASE_5_6, the memory work: dfdraw's statistics. The numbers per cell come directly from the table's rows and the cells of
  // the rows, which the histograms of the table share (RowCells.ts, CellStatistics.ts): no row order and no copy of a
  // column is kept. The columns that most pages never read are calculated when one of them is read: the quantiles
  // (update_quantiles), and cumulative, cdf and the sums over ranges (update_binned).
  update_dfdraw(): void {
    const {source, axis_idx} = this
    const weights_array = Array.isArray(this.weights) ? this.weights : [this.weights]
    const first_bins = this._first_bins()
    const columns: Record<string, any[]> = {}
    for(const name of ["mean", "std", "sem", "entries", "count", "sum_w2", "isOK"]) columns[name] = []
    // PHASE_5_6 delivery 2, counts: dfdraw's error of a histogram's bin, the square root of the sum of the squared weights
    if(axis_idx < 0) for(const name of ["entries_error", "count_error"]) columns[name] = []
    for(let i = 0; i < source.dim; i++){
      if(i === axis_idx) continue
      for(const name of ["bin_bottom_", "bin_center_", "bin_top_", "bin_index_"]){
        const of_histogram = source.get_column(name + i) as number[]
        const of_cells = first_bins.map((bin: number) => of_histogram[bin])
        columns[name + i] = weights_array.flatMap(() => of_cells)
      }
    }
    for(const current_weights of weights_array){
      const {weights, kind, refused} = this._series(current_weights)
      const m = cell_moments(this._rows(refused ? null : weights, refused), kind === "weighted", this.one_row_std === "zero")
      for(const [name, values] of [["mean", m.mean], ["std", m.std], ["sem", m.sem], ["entries", m.entries],
                                   ["count", m.count], ["sum_w2", m.sum_w2], ["isOK", m.ok]] as [string, ArrayLike<any>][]){
        // a count of a selection that is no condition is not 0 rows: nothing is drawn
        for(let c = 0; c < values.length; c++) columns[name].push(axis_idx < 0 && refused ? NaN : values[c])
      }
      if(axis_idx < 0) for(let c = 0; c < m.count.length; c++){
        columns["entries_error"].push(Math.sqrt(m.sum_w2[c]))
        columns["count_error"].push(Math.sqrt(m.count[c]))
      }
    }
    for(const name of Object.keys(this.data)) delete this.data[name]
    Object.assign(this.data, columns)
    this._extra_stale = false
    this._stale = false
    this.quantile_step = 0
  }

  // the histogram's bin number of each cell's first bin along the averaged axis
  private _first_bins(): number[] {
    const {source, axis_idx} = this
    if(axis_idx < 0) return Array.from({length: source.length}, (_v: undefined, bin: number) => bin)
    const stride_low = source.get_stride(axis_idx)
    const stride_high = source.get_stride(axis_idx+1)
    const out: number[] = []
    for(let x = 0; x < source.length; x += stride_high){
      for(let z = 0; z < stride_low; z++) out.push(x + z)
    }
    return out
  }

  // what the statistics read; without_rows: a refused series has no rows
  private _rows(weights: string | null, without_rows: boolean = false): CellRows {
    const {source, axis_idx} = this
    const table = source.source
    const {cells, none, n_cells} = source.row_cells(axis_idx)
    const [range_min, range_max] = axis_idx < 0 ? [NaN, NaN] : source.axis_range(axis_idx)
    const of_weights = weights == null ? null : table.get_column(weights)
    if(weights != null && of_weights == null){
      throw ReferenceError("Column " + weights + " not found in " + table.name)
    }
    return {y: axis_idx < 0 ? null : table.get_column(source.sample_variables[axis_idx]), range_min, range_max, cells, none, n_cells,
            n_rows: without_rows ? 0 : cells.length, view: source.view, weights: of_weights}
  }

  // the largest possible difference between a shown quantile and the exact one; 0: exact, or no quantile was read
  quantile_step: number = 0

  private _forget_quantiles(): void {
    if(this.statistics !== "dfdraw") return
    this.quantiles.forEach((_q: number, k: number) => { delete this.data["quantile_"+k] })
    this.quantile_step = 0
  }

  update_quantiles(): void {
    const weights_array = Array.isArray(this.weights) ? this.weights : [this.weights]
    const count = this.data["count"] as number[]
    const n_cells = count.length / weights_array.length
    const out: number[][] = this.quantiles.map(() => [])
    this.quantile_step = 0
    weights_array.forEach((current_weights: string | null, i: number) => {
      const {weights, kind, rule, refused} = this._series(current_weights)
      const {values, step} = cell_quantiles(this._rows(refused ? null : weights, refused), count.slice(i*n_cells, (i+1)*n_cells),
                                            kind === "weighted", this.quantiles, rule, this.quantile_algorithm, this.quantile_steps)
      this.quantile_step = Math.max(this.quantile_step, step)
      values.forEach((of_level, k) => { for(let c = 0; c < n_cells; c++) out[k].push(of_level[c]) })
    })
    out.forEach((column, k) => { this.data["quantile_"+k] = column })
  }

  // cumulative, cdf and the sums over ranges of Y, from the numbers of the histogram's bins
  update_binned(): void {
    const {source, axis_idx, sum_range} = this
    const weights_array = Array.isArray(this.weights) ? this.weights : [this.weights]
    const first_bins = this._first_bins()
    const stride_low = source.get_stride(axis_idx)
    const stride_high = source.get_stride(axis_idx+1)
    const [low, high] = source.axis_range(axis_idx)
    const cumulative: number[] = []
    const cdf: number[] = []
    const sums: number[][] = sum_range.map(() => [])
    const sums_normed: number[][] = sum_range.map(() => [])
    for(const current_weights of weights_array){
      const {weights, refused} = this._series(current_weights)
      const bin_count = refused ? Array(source.length).fill(0) : source.histogram(weights) as number[]
      const first = cumulative.length
      let total = 0
      for(const bin of first_bins){
        const up_to: number[] = []
        let entries = 0
        for(let y = 0; y < stride_high; y += stride_low){
          entries += bin_count[bin+y]
          up_to.push(entries)
        }
        cumulative.push(total + entries/2)
        total += entries
        sum_range.forEach((range: number[], k: number) => {
          const integral = sum_up_to(up_to, range[1], low, high) - sum_up_to(up_to, range[0], low, high)
          sums[k].push(integral)
          sums_normed[k].push(integral/entries)
        })
      }
      for(let i = first; i < cumulative.length; i++) cdf.push(cumulative[i] / total)
    }
    this.data["cumulative"] = cumulative
    this.data["cdf"] = cdf
    sum_range.forEach((_r: number[], k: number) => {
      this.data["sum_"+k] = sums[k]
      this.data["sum_normed_"+k] = sums_normed[k]
    })
  }

  get_column(key: string){
    if(key == "weights"){
      return this.get_weights_label()
    }
    if(key == "weights_label"){
      // the same rows as "weights", each with its weight's display text where one is given
      const labels: any = this.weights_labels
      const text = (w: string): string => {
        const t = labels == null ? undefined : (labels instanceof Map ? labels.get(w) : labels[w])
        return t ?? w
      }
      return this.get_weights_label().map(text)
    }
    if(this._stale){
      this.update()
    }
    if(this._extra_stale && (key === "count" || key === "sum_w2" || key === "sem")){
      this.update_classic_extra()
    }
    if(this.statistics === "dfdraw" && this.data[key] === undefined){
      if(/^quantile_\d+$/.test(key) && Number(key.slice(9)) < this.quantiles.length){
        this.update_quantiles()
      } else if(/^(cumulative|cdf|sum_(normed_)?\d+)$/.test(key)){
        this.update_binned()
      }
    }
    return this.data[key]
  }

  // PHASE_5_3 stage 2 (proposal v0.9, section 4.2; review R1, the Architect's decision of 2026-12-06 on R6): the new
  // columns of the classic statistics, computed only when a page reads one of them, so that existing pages cost what
  // they cost before. For every profile row, in update()'s order: count = the rows of the series whose value and
  // weight are finite and whose weight is not 0 (decision F2 a), sum_w2 = the sum of their squared weights, and
  // sem = std / sqrt(entries) from the classic std and entries.
  private _extra_stale: boolean = false

  update_classic_extra(): void {
    const {source, axis_idx, weights} = this
    const count_column: number[] = []
    const sum_w2_column: number[] = []
    const stride_low = source.get_stride(axis_idx)
    const stride_high = source.get_stride(axis_idx+1)
    const nbins_total = source.length
    const weights_array = Array.isArray(weights) ? weights : [weights]
    for(const current_weights of weights_array){
      // the rows of a cell are the rows of its bins, binned or unbinned: one pass over the selected rows
      const [count, w2] = this._is_refused(current_weights ?? "None") ? [Array(nbins_total).fill(0), Array(nbins_total).fill(0)] :
        source.histogram_count_w2(current_weights === "None" ? null : current_weights)
      for(let x = 0; x < nbins_total; x += stride_high){
        for(let z = 0; z < stride_low; z++){
          let rows = 0
          let sum = 0
          for (let y = 0; y < stride_high; y += stride_low) {
            rows += count[x+y+z]
            sum += w2[x+y+z]
          }
          count_column.push(rows)
          sum_w2_column.push(sum)
        }
      }
    }
    const std = this.data["std"] as number[]
    const entries = this.data["entries"] as number[]
    this.data["count"] = count_column
    this.data["sum_w2"] = sum_w2_column
    this.data["sem"] = std.map((s: number, i: number) => entries[i] > 0 ? s / Math.sqrt(entries[i]) : NaN)
    this._extra_stale = false
  }

  get_weights_label(){
    const l = this.source.get_length() / (this.source.nbins[this.axis_idx] ?? 1)
    if(Array.isArray(this.weights)){
      return this.weights.flatMap((w: string | null) => Array(l).fill(w ?? "None"))
    } else if(this.weights != null){
      return Array(l).fill(this.weights)
    }
    return Array(l).fill("None")
  }

  get_length(){
    if(Array.isArray(this.weights)){
      return this.source.get_length() * this.weights.length / (this.source.nbins[this.axis_idx] ?? 1)
    }
    return this.source.get_length() / (this.source.nbins[this.axis_idx] ?? 1)
  }

}
