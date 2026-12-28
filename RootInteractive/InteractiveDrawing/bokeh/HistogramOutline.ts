import {ColumnDataSource} from "models/sources/column_data_source"
import {Model} from "model"
import * as p from "core/properties"

// PHASE_5_6 delivery 2: a histogram's bins as a line with steps and as an area under it. Bokeh 3.3 has no step that begins
// and ends at the outer edges of the first and the last bin. Columns: x, y (the line), base (the lower end of the area).
export namespace HistogramOutline {
  export type Attrs = p.AttrsOf<Props>

  export type Props = ColumnDataSource.Props & {
    source: p.Property<any>
    left: p.Property<string>
    right: p.Property<string>
    height: p.Property<string>
    bars: p.Property<boolean>
    log: p.Property<boolean>
    column_names: p.Property<string[]>
  }
}

export interface HistogramOutline extends HistogramOutline.Attrs {}

// a bin without a height (a missing value), and a gap between two bins, interrupt the line
export function outline(left: ArrayLike<number>, right: ArrayLike<number>, height: ArrayLike<number>, bars: boolean,
                        log: boolean): {x: number[], y: number[], base: number[]} {
  const x: number[] = [], y: number[] = []
  let low = 0
  if (log) {
    low = Infinity
    for (let i = 0; i < height.length; i++) if (height[i] > 0 && height[i] < low) low = height[i]
    low = Number.isFinite(low) ? low / 2 : NaN
  }
  let open = false
  const close = (at: number) => {
    if (open) { x.push(at); y.push(low) }
    open = false
  }
  const interrupt = () => { if (x.length > 0) { x.push(NaN); y.push(NaN) } }
  for (let i = 0; i < height.length; i++) {
    if (i > 0 && open && (bars || !Number.isFinite(height[i]) || left[i] !== right[i-1])) close(right[i-1])
    if (!Number.isFinite(height[i])) continue
    const h = log ? Math.max(height[i], low) : height[i]
    if (!open) {
      if (!(bars && i > 0 && left[i] === right[i-1])) interrupt()
      x.push(left[i])
      y.push(low)
      open = true
    }
    x.push(left[i], right[i])
    y.push(h, h)
  }
  if (height.length > 0) close(right[height.length - 1])
  return {x, y, base: x.map((v) => Number.isNaN(v) ? NaN : low)}
}

export class HistogramOutline extends ColumnDataSource {
  properties: HistogramOutline.Props

  private _dirty: boolean

  constructor(attrs?: Partial<HistogramOutline.Attrs>) {
    super(attrs)
  }

  static __name__ = "HistogramOutline"

  static {
    this.define<HistogramOutline.Props>(({Array, Boolean, Ref, String}) => ({
      source: [Ref(Model)],
      left: [String, ""],
      right: [String, ""],
      height: [String, ""],
      bars: [Boolean, false],
      log: [Boolean, false],
      column_names: [Array(String), ["x", "y", "base"]],
    }))
  }

  initialize(): void {
    super.initialize()
    this.data = {}
    this._dirty = true
  }

  connect_signals(): void {
    super.connect_signals()
    this.connect(this.source.change, () => {
      this._dirty = true
      this.change.emit()
    })
  }

  private _update(): void {
    if (!this._dirty) return
    this._dirty = false
    const {source} = this
    Object.assign(this.data, outline(source.get_column(this.left) ?? [], source.get_column(this.right) ?? [],
                                     source.get_column(this.height) ?? [], this.bars, this.log))
  }

  columns(): string[] {
    return this.column_names
  }

  get_column(name: string): any {
    this._update()
    return this.data[name] ?? null
  }

  get_length(): number {
    this._update()
    return (this.data.x as number[]).length
  }
}
