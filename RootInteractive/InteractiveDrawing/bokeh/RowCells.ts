import {uniformInRangeBin} from "./HistogramBinEdges"

// PHASE_5_6, the memory work: the cell of each row, stored once for all histograms of a table that need the same cells.
// In plain words: a profile over X, facets and groups needs, for each row, the number of its cell (X bin, facet, group).
// Several Y of a drawing, selections, weights, and other drawings with the same axes need the same numbers. They are
// calculated once and kept once: 2 bytes per row up to 65535 cells, else 4. The variable that is averaged (Y) has no part
// in them, so a row without one Y still counts for the others.

export type CellAxis = {variable: string, nbins: number, range_min: number, range_max: number, scale: number,
                        origin: number, edges: Float64Array}

export class RowCells {
  // the number of each row's cell; `none` for a row outside one of the axes
  constructor(public cells: Uint16Array | Uint32Array, public none: number, public n_cells: number, public version: number) {}
}

const NONE_16 = 0xffff
const NONE_32 = 0xffffffff

// The axes in ascending order; the first changes fastest, as in the histogram. The rules of a row's bin are those of
// HistoNdCDS.compute_bins: outside the range or not finite: no cell; the maximum belongs to the last bin.
export function compute_cells(columns: ArrayLike<number>[], axes: CellAxis[], n_rows: number, version: number): RowCells {
  const n_cells = axes.reduce((n, a) => n * a.nbins, 1)
  const small = n_cells < NONE_16
  const none = small ? NONE_16 : NONE_32
  const cells = small ? new Uint16Array(n_rows) : new Uint32Array(n_rows)
  let stride = 1
  axes.forEach(({nbins, range_min, range_max, scale, origin, edges}, k) => {
    const column = columns[k]
    for (let i = 0; i < n_rows; i++) {
      if (cells[i] === none) continue
      const v = column[i]
      if (!(v >= range_min && v <= range_max) || v - v !== 0) cells[i] = none
      else cells[i] += (v === range_max ? nbins - 1 : uniformInRangeBin(v, scale, -origin, edges)) * stride
    }
    stride *= nbins
  })
  return new RowCells(cells, none, n_cells, version)
}

// The cells of one table's rows, by their axes. An entry is kept as long as a histogram uses it.
export class TableCells {
  // counts the changes of the table; a histogram asks for this object before it listens to the table itself, so the
  // number is already the new one when the histograms hear of a change
  version: number = 0
  private entries: Map<string, {cells: RowCells, users: Set<object>}> = new Map()

  constructor(source: any) {
    source.change.connect(() => { this.version++ })
  }

  get(user: object, key: string, n_rows: number, make: (version: number) => RowCells): RowCells {
    let entry = this.entries.get(key)
    if (entry == null || entry.cells.version !== this.version || entry.cells.cells.length !== n_rows) {
      const users = entry == null ? new Set<object>() : entry.users
      if (entry != null) this.entries.delete(key)                 // before the new array is made, the old one is free
      entry = {cells: make(this.version), users}
      this.entries.set(key, entry)
    }
    entry.users.add(user)
    return entry.cells
  }

  release(user: object, key: string): void {
    const entry = this.entries.get(key)
    if (entry == null) return
    entry.users.delete(user)
    if (entry.users.size === 0) this.entries.delete(key)
  }
}

const tables: WeakMap<object, TableCells> = new WeakMap()

export function cells_of_table(source: any): TableCells {
  let table = tables.get(source)
  if (table == null) {
    table = new TableCells(source)
    tables.set(source, table)
  }
  return table
}
