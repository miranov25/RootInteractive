import {Model} from "model"
import {Signal0} from "core/signaling"
import * as p from "core/properties"
import {cell_quantiles} from "./CellStatistics"

// PHASE_5_7: the numbers of the statistics boxes of one grid, from the rows of the table (PlotStatistics.py says the rules).
// They are calculated when a box is painted for the first time after a change, once for all plots of the grid. So a hidden box and
// a closed tab cost nothing.
type Curve = {profile: any, x: number, weight: string | null, name: string, renderers: any[]}
type Numbers = {[field: string]: number}

// Python's format ".4g"
export function g4(v: number): string {
  if (!Number.isFinite(v)) return "N/A"
  if (v == 0) return "0"
  const short = (t: string) => t.includes(".") ? t.replace(/\.?0+$/, "") : t
  let [digits, e] = v.toExponential(3).split("e")
  // exactly in the middle of two numbers: Python takes the even digit, the browser the larger number
  const [all, at] = v.toExponential(60).split("e"), cut = all.indexOf(".") + 4
  if (/^50*$/.test(all.slice(cut)) && Number(all[cut - 1]) % 2 == 0) { digits = all.slice(0, cut); e = at }
  const power = Number(e)
  if (power < -4 || power >= 4) return `${short(digits)}e${power < 0 ? "-" : "+"}${String(Math.abs(power)).padStart(2, "0")}`
  return short(Number(`${digits}e${power}`).toFixed(3 - power))
}

export namespace PlotStatistics {
  export type Attrs = p.AttrsOf<Props>
  export type Props = Model.Props & {
    curves: p.Property<any[]>
    facets: p.Property<number[]>
    groups: p.Property<number[]>
    fields: p.Property<string[]>
    show: p.Property<boolean>
    watched: p.Property<boolean>
  }
}

export interface PlotStatistics extends PlotStatistics.Attrs {}

export class PlotStatistics extends Model {
  properties: PlotStatistics.Props
  readonly changed = new Signal0(this, "changed")
  calculated = 0                                        // how often, for the tests
  private _texts: string[][] | null = null              // for each plot the lines of its box

  constructor(attrs?: Partial<PlotStatistics.Attrs>) {
    super(attrs)
  }

  override connect_signals(): void {
    super.connect_signals()
    const again = () => {
      this._texts = null
      if (this.show) this.changed.emit()
    }
    for (const profile of new Set((this.curves as Curve[]).map((c) => c.profile))) this.connect(profile.change, again)
    for (const r of new Set((this.curves as Curve[]).flatMap((c) => c.renderers))) this.connect(r.properties.visible.change, again)
    this.connect(this.properties.fields.change, again)
    this.connect(this.properties.show.change, () => {
      this._texts = null
      if (!this.show) for (const {profile} of this.curves as Curve[]) profile.source.release_cells(this)
      this.changed.emit()
    })
  }

  // the tabs of the page say whether the plots can be seen (LazyTabs): Bokeh paints the plots of a closed tab too, once at the start
  on_visible_change(): void {
    if (this.watched && this.show) this.changed.emit()
  }

  lines(cell: number): string[] {
    this._texts = this._texts ?? this._calculate()
    return this._texts[cell] ?? []
  }

  private _calculate(): string[][] {
    this.calculated++
    const curves = (this.curves as Curve[]).filter((c) => c.renderers.some((r) => r.visible)), out: string[][] = []
    let weighted = false
    curves.forEach((curve) => {
      const of_curve = this._of_curve(curve)
      if (of_curve == null) return                       // a selection that is no condition: the plot says it
      weighted = weighted || of_curve.weighted
      of_curve.numbers.forEach((numbers, cell) => {
        const lines = this.fields.filter((f) => f in numbers).map((f) => f == "n" ? `N = ${numbers.n.toLocaleString("en-US")}` :
          `${of_curve.two && f != "corr" && !/_[xy]$/.test(f) ? `${f}_y` : f} = ${g4(numbers[f])}`)
        out[cell] = [...(out[cell] ?? []), ...((this.curves as Curve[]).length > 1 ? [`${curve.name}:`] : []), ...lines]
      })
    })
    return weighted ? out.map((lines) => [...lines, "without weights"]) : out
  }

  private _of_curve(curve: Curve): {numbers: Numbers[], weighted: boolean, two: boolean} | null {
    const {profile} = curve, histogram = profile.source, table = histogram.source
    const {weights, kind, refused} = profile.series_of(curve.weight ?? profile.weights)
    if (refused) return null
    const axes = [...this.facets, ...this.groups].sort((a, b) => a - b), {cells, none, n_cells} = histogram.cells_over(axes, this)
    // each cell of facet and group -> its plot, where the group is shown
    const bins: number[] = histogram.nbins, size = (of: number[]) => of.reduce((n, a) => n * bins[a], 1), n_plots = size(this.facets)
    const plot_of = new Int32Array(n_cells)
    for (let c = 0; c < n_cells; c++) {
      const at: {[axis: number]: number} = {}
      let rest = c
      for (const a of axes) { at[a] = rest % bins[a]; rest = Math.floor(rest / bins[a]) }
      const number = (of: number[]) => of.reduce((n, a) => n * bins[a] + at[a], 0)
      plot_of[c] = curve.renderers[number(this.groups)].visible ? number(this.facets) : -1
    }
    const column = (name: string): ArrayLike<number> => {
      const values = table.get_column(name)
      if (values == null) throw ReferenceError(`Column ${name} not found in ${table.name}`)
      return values
    }
    const two = profile.axis_idx >= 0, x = column(histogram.sample_variables[curve.x])
    const v = two ? column(histogram.sample_variables[profile.axis_idx]) : x, w = weights == null ? null : column(weights), {view} = histogram
    const n_rows = cells.length, none_here = n_plots, plots = n_plots < 0xffff ? new Uint16Array(n_rows) : new Uint32Array(n_rows)
    const zeros = () => new Float64Array(n_plots), n = zeros(), sum = zeros(), sum_x = zeros(), low = zeros().fill(Infinity), high = zeros().fill(-Infinity)
    for (let i = 0; i < n_rows; i++) {
      const c = cells[i], q = c === none ? -1 : plot_of[c]
      // "a - a === 0": a finite number
      if (q < 0 || (view !== null && !view[i]) || !(v[i] - v[i] === 0) || (two && !(x[i] - x[i] === 0)) || (w !== null && (!(w[i] - w[i] === 0) || Number(w[i]) === 0))) {
        plots[i] = none_here
        continue
      }
      const value = Number(v[i])
      plots[i] = q
      n[q]++
      sum[q] += value
      if (two) sum_x[q] += Number(x[i])
      if (value < low[q]) low[q] = value
      if (value > high[q]) high[q] = value
    }
    const vv = zeros(), xx = zeros(), xv = zeros()
    for (let i = 0; i < n_rows; i++) {
      const q = plots[i]
      if (q === none_here) continue
      const d = v[i] - sum[q] / n[q]
      vv[q] += d * d
      if (!two) continue
      const e = x[i] - sum_x[q] / n[q]
      xx[q] += e * e
      xv[q] += d * e
    }
    // the median only when it is asked for: it needs the values of a plot together
    let median = zeros().fill(NaN), mad = zeros().fill(NaN)
    const asked = (name: string) => this.fields.includes(name) || this.fields.includes(`${name}_y`)
    if (asked("median") || asked("mad")) {
      const middle = (y: ArrayLike<number>) => cell_quantiles({y, range_min: -Infinity, range_max: Infinity, cells: plots, none: none_here, n_cells: n_plots,
                                                               n_rows, view: null, weights: null}, n, false, [0.5], "linear", "automatic", 0).values[0]
      median = middle(v)
      if (asked("mad")) {
        const away = new Float64Array(n_rows)
        for (let i = 0; i < n_rows; i++) if (plots[i] !== none_here) away[i] = Math.abs(v[i] - median[plots[i]])
        mad = middle(away)
      }
    }
    const numbers = Array.from(n, (n_, q): Numbers => {
      const own: Numbers = {n: n_, mean: sum[q] / n_, std: Math.sqrt(vv[q] / n_), median: median[q], mad: mad[q], min: n_ > 0 ? low[q] : NaN, max: n_ > 0 ? high[q] : NaN}
      return two ? {...own, mean_x: sum_x[q] / n_, mean_y: own.mean, std_x: Math.sqrt(xx[q] / n_), std_y: own.std, median_y: median[q], mad_y: mad[q],
                    corr: n_ > 1 ? xv[q] / Math.sqrt(xx[q] * vv[q]) : NaN} : own
    })
    return {numbers, weighted: kind === "weighted" && weights != null, two}
  }

  static g4 = g4

  static __name__ = "PlotStatistics"

  static {
    this.define<PlotStatistics.Props>(({Any, Array, Boolean, Int, String}) => ({
      curves: [Array(Any), []],
      facets: [Array(Int), []],
      groups: [Array(Int), []],
      fields: [Array(String), ["n", "mean", "std"]],
      show: [Boolean, false],
      watched: [Boolean, true],
    }))
  }
}
