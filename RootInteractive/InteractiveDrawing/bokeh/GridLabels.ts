// PHASE_5_6 group C, the page layout (Claude10.RI, 2026-12-24): which numbers of an axis are written.
// The plots of a grid may be small (40 px) and stand close together (4 px). So a number is left out
// - when it would touch the number before it (nearer than min_distance), and
// - when it would reach beyond its own cell: there the neighbour cell cuts it off, or its numbers touch it.
// The ticks and the grid lines stay. Without a given plot only the first rule holds.
import {LabelingPolicy} from "models/policies/labeling"
import {Plot} from "models/plots/plot"
import {Indices} from "core/types"
import * as p from "core/properties"

type Box = {left: number, right: number, top: number, bottom: number}

// the numbers to keep: of the ones inside [0, size], every k-th with the smallest k that keeps them apart
export function numbersToWrite(boxes: Box[], size: number | null, vertical: boolean, min_distance: number): number[] {
  const low = (b: Box) => vertical ? b.top : b.left, high = (b: Box) => vertical ? b.bottom : b.right
  const inside: number[] = []
  boxes.forEach((b, i) => {
    if (size == null || (low(b) >= 0 && high(b) <= size)) inside.push(i)
  })
  const apart = (kept: number[]) => kept.every((i, k) => {
    if (k == 0) return true
    const a = boxes[kept[k - 1]], b = boxes[i]
    return Math.max(low(a), low(b)) - Math.min(high(a), high(b)) >= min_distance
  })
  for (let k = 1; k < inside.length; k++) {
    const kept = inside.filter((_, n) => n % k == 0)
    if (apart(kept)) return kept
  }
  return inside.slice(0, 1)
}

export namespace GridLabels {
  export type Attrs = p.AttrsOf<Props>
  export type Props = LabelingPolicy.Props & {
    plot: p.Property<Plot | null>
    vertical: p.Property<boolean>
    min_distance: p.Property<number>
  }
}

export interface GridLabels extends GridLabels.Attrs {}

export class GridLabels extends LabelingPolicy {
  properties: GridLabels.Props

  constructor(attrs?: Partial<GridLabels.Attrs>) {
    super(attrs)
  }

  filter(indices: Indices, bboxes: any[], _distance: any): Indices {
    const {plot, vertical, min_distance} = this
    // the size of the cell; Bokeh sets it with the first layout
    const property = plot == null ? null : vertical ? plot.properties.outer_height : plot.properties.outer_width
    const size = property == null || property.is_unset ? null : property.get_value()
    const kept = new Set(numbersToWrite(bboxes, size != null && size > 0 ? size : null, vertical, min_distance))
    for (const i of [...indices]) if (!kept.has(i)) indices.unset(i)
    return indices
  }

  static __name__ = "GridLabels"

  static {
    this.define<GridLabels.Props>(({Boolean, Nullable, Number, Ref}) => ({
      plot: [Nullable(Ref(Plot)), null],
      vertical: [Boolean, false],
      min_distance: [Number, 3],
    }))
  }
}
