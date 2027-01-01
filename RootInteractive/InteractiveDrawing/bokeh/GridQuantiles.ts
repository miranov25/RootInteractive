import {Model} from "model"
import {Signal0} from "core/signaling"
import * as p from "core/properties"

// PHASE_5_7: which quantiles a grid draws, and in which form; GridQuantiles.py says the rules (the same two functions are there)
export type Layout = {form: string, fits: boolean, lines: number[], pairs: [number, number][], left_out: [number, number][]}
export type Entry = {label: string, color: string, dash: any, marker: string | null, angle: number}

const MOST_PAIRS = 3, NEAR = 1e-12

// levels closer than NEAR are one level; those so close to 0.5 are 0.5, the median
export const distinct = (levels: number[]): number[] =>
  levels.map((q) => Math.abs(q - 0.5) < NEAR ? 0.5 : q).sort((a, b) => a - b).reduce((out: number[], q) => out.length > 0 && q - out[out.length - 1] < NEAR ? out : [...out, q], [])

export function quantileLayout(levels: number[], mode: string, grouped: boolean): Layout {
  const qs = [...levels].sort((a, b) => a - b), rest = qs.filter((q) => Math.abs(q - 0.5) >= NEAR)
  const lower = rest.filter((q) => q < 0.5), upper = rest.filter((q) => q > 0.5).reverse()
  const symmetric = lower.length == upper.length && lower.every((a, i) => Math.abs(a + upper[i] - 1) < 1e-9)
  const pairs = symmetric || (lower.length == 1 && upper.length == 1) ? lower.map((a, i): [number, number] => [a, upper[i]]) : []
  const auto = !symmetric || pairs.length == 0 ? "discrete" : pairs.length > 1 || qs.length == 3 ? "band" : "error_bars"
  const fits = mode == "discrete" || mode == "auto" ? true : mode == "error_bars" ? pairs.length == 1 : pairs.length > 0
  let form = mode == "auto" || !fits ? auto : mode == "nested_band" ? "band" : mode
  if (form == "error_bars" && grouped) form = "band"
  return {form, fits, lines: form == "discrete" ? qs : [], pairs: form == "discrete" ? [] : pairs.slice(0, MOST_PAIRS), left_out: form == "discrete" ? [] : pairs.slice(MOST_PAIRS)}
}

// the levels in percent: as short as in dfdraw, longer where two of them would have the same text
function percents(levels: number[]): (q: number) => string {
  const text = (digits: number) => (q: number): string => String(Number((100 * q).toPrecision(digits)))
  return new Set(levels.map(text(6))).size == levels.length ? text(6) : text(12)
}

export const dashOf = (pattern: number[], width: number): number[] => pattern.map((v) => Math.max(1, Math.floor(v * width + 0.5)))

export function quantileEntries(levels: number[], mode: string, grouped: boolean, dashes: number[][], line_width: number): Entry[] {
  const {form, lines, pairs} = quantileLayout(levels, mode, grouped), area = form == "band"
  const percent = percents(levels), levelName = (q: number): string => Math.abs(q - 0.5) < NEAR ? "median" : `q=${percent(q)}%`
  // of several areas the outer one is lighter, as in the plots
  const grey = (i: number) => "#" + (128 + Math.floor(90 * (1 - (i + 1) / pairs.length) + 0.5)).toString(16).repeat(3)
  return [...lines.map((q, i) => ({label: levelName(q), color: "gray", dash: dashOf(dashes[i % dashes.length], line_width), marker: null, angle: 0})),
          ...pairs.map(([a, b], i) => ({label: `${levelName(a)} to ${percent(b)}%`, color: grey(i), dash: area ? "none" : "solid", marker: area ? "square" : null, angle: 0}))]
}

// the column of a level in a profile, or null
export function columnOf(profile: any, level: number): string | null {
  const k = (profile.quantiles as number[]).findIndex((q) => Math.abs(q - level) < NEAR)
  return k < 0 ? null : `quantile_${k}`
}

export namespace GridQuantiles {
  export type Attrs = p.AttrsOf<Props>
  export type Props = Model.Props & {
    levels: p.Property<number[]>
    mode: p.Property<string>
    grouped: p.Property<boolean>
    alpha: p.Property<number>
    line_width: p.Property<number>
    capsize: p.Property<number>
    dashes: p.Property<number[][]>
    colors: p.Property<any>
    profiles: p.Property<any[]>
    counted: p.Property<boolean>
  }
}

export interface GridQuantiles extends GridQuantiles.Attrs {}

export class GridQuantiles extends Model {
  properties: GridQuantiles.Props
  readonly changed = new Signal0(this, "changed")

  constructor(attrs?: Partial<GridQuantiles.Attrs>) {
    super(attrs)
  }

  override connect_signals(): void {
    super.connect_signals()
    this.connect(this.change, () => this.changed.emit())
  }

  layout(): Layout { return quantileLayout(this.levels, this.mode, this.grouped) }

  static layout_of = quantileLayout
  static entries_of = quantileEntries

  static __name__ = "GridQuantiles"

  static {
    this.define<GridQuantiles.Props>(({Any, Array, Boolean, Number, String}) => ({
      levels: [Array(Number), []],
      mode: [String, "discrete"],
      grouped: [Boolean, false],
      alpha: [Number, 0.25],
      line_width: [Number, 2],
      capsize: [Number, 4],
      dashes: [Array(Array(Number)), []],
      colors: [Any, null],
      profiles: [Array(Any), []],
      counted: [Boolean, false],
    }))
  }
}
