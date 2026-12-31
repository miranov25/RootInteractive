import {Model} from "model"
import {Signal0} from "core/signaling"
import * as p from "core/properties"

// PHASE_5_7: which quantiles a grid draws, and in which form; GridQuantiles.py says the rules (the same two functions are there)
export type Layout = {form: string, fits: boolean, lines: number[], pairs: [number, number][]}
export type Entry = {label: string, color: string, dash: any, marker: string | null, angle: number}

export function quantileLayout(levels: number[], mode: string, grouped: boolean): Layout {
  const qs = [...levels].sort((a, b) => a - b), rest = qs.filter((q) => Math.abs(q - 0.5) > 1e-9)
  const lower = rest.filter((q) => q < 0.5), upper = rest.filter((q) => q > 0.5).reverse()
  const symmetric = lower.length == upper.length && lower.every((a, i) => Math.abs(a + upper[i] - 1) < 1e-9)
  const pairs = symmetric || (lower.length == 1 && upper.length == 1) ? lower.map((a, i): [number, number] => [a, upper[i]]).slice(0, 3) : []
  const auto = !symmetric || pairs.length == 0 ? "discrete" : pairs.length > 1 || qs.length == 3 ? "band" : "error_bars"
  const fits = mode == "discrete" || mode == "auto" ? true : mode == "error_bars" ? pairs.length == 1 : pairs.length > 0
  let form = mode == "auto" || !fits ? auto : mode == "nested_band" ? "band" : mode
  if (form == "error_bars" && grouped) form = "band"
  return {form, fits, lines: form == "discrete" ? qs : [], pairs: form == "discrete" ? [] : pairs}
}

const percent = (q: number): string => String(Number((100 * q).toPrecision(6)))
export const levelName = (q: number): string => Math.abs(q - 0.5) < 1e-9 ? "median" : `q=${percent(q)}%`

export const dashOf = (pattern: number[], width: number): number[] => pattern.map((v) => Math.max(1, Math.floor(v * width + 0.5)))

export function quantileEntries(levels: number[], mode: string, grouped: boolean, dashes: number[][], line_width: number): Entry[] {
  const {form, lines, pairs} = quantileLayout(levels, mode, grouped), area = form == "band"
  // of several areas the outer one is lighter, as in the plots
  const grey = (i: number) => "#" + (128 + Math.floor(90 * (1 - (i + 1) / pairs.length) + 0.5)).toString(16).repeat(3)
  return [...lines.map((q, i) => ({label: levelName(q), color: "gray", dash: dashOf(dashes[i % dashes.length], line_width), marker: null, angle: 0})),
          ...pairs.map(([a, b], i) => ({label: `${levelName(a)} to ${percent(b)}%`, color: grey(i), dash: area ? "none" : "solid", marker: area ? "square" : null, angle: 0}))]
}

// the column of a level in a profile, or null
export function columnOf(profile: any, level: number): string | null {
  const k = (profile.quantiles as number[]).findIndex((q) => Math.abs(q - level) < 1e-12)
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
