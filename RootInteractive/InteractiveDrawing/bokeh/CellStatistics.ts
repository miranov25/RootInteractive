import {lerp, quantile_of_sorted} from "./MathUtils"

// PHASE_5_6, the memory work: dfdraw's statistics of all cells of one weight series, directly from the table's rows.
// In plain words: the rows are read in their own order; nothing is sorted and no column is copied for the mean, the
// standard deviation and the error. A median needs the values of each cell together: they are put into one temporary
// buffer that the whole page shares and that is given back when the calculation has ended.

// What is read: y, the averaged column, only rows with range_min <= y <= range_max; cells, the cell of each row (`none`:
// no cell); view, the selected rows (null: all); weights (null: no weight). y null: a count without an averaged column.
export type CellRows = {y: ArrayLike<number> | null, range_min: number, range_max: number, cells: ArrayLike<number>, none: number,
                        n_cells: number, n_rows: number, view: ArrayLike<any> | null, weights: ArrayLike<number> | null}

export type CellMoments = {entries: Float64Array, count: Float64Array, sum_w2: Float64Array, mean: Float64Array,
                           std: Float64Array, sem: Float64Array, ok: boolean[]}

// dfdraw's statistics (PHASE_5_3, proposal v0.9, sections 2 and 3.3):
// - The rows of the series: finite value, finite weight, weight not 0 (decision F2 a); count = their number.
// - Unweighted: entries = count; mean = sum v / n; std with n - 1; sem = std / sqrt(n).
// - Weighted: entries = W = sum w; mean = sum w v / W; std = sqrt(sum w (v - mean)^2 / W); sem = std / sqrt(n_eff),
//   n_eff = W^2 / sum w^2; signed weights accepted (F5 a). In this order (review C7): W <= 0 gives NaN mean, std and sem,
//   even for one row; a negative variance gives NaN, not 0.
// - One row (with W > 0) has no spread: std and sem are missing, as in dfdraw; 0 with zero_for_one_row (the Architect, 2027-01-01).
// Without y (a histogram's counts) the mean, std and sem are missing values.
// Two passes (the mean, then the squares), as numpy and dfdraw compute them. "w - w === 0" is isFinite(w).
export function cell_moments(rows: CellRows, weighted: boolean, zero_for_one_row: boolean = false): CellMoments {
  const {y, range_min, range_max, cells, none, n_cells, n_rows, view, weights} = rows
  const count = new Float64Array(n_cells)
  const W = new Float64Array(n_cells)
  const W2 = new Float64Array(n_cells)
  const S = new Float64Array(n_cells)
  for (let i = 0; i < n_rows; i++) {
    const c = cells[i]
    if (c === none || (view !== null && !view[i])) continue
    const v = y === null ? 0 : y[i]
    if (y !== null && !(v >= range_min && v <= range_max)) continue
    if (weights === null) {
      count[c]++
      S[c] += v
      continue
    }
    const w = weights[i]
    if (w === 0 || w - w !== 0) continue
    count[c]++
    W2[c] += w * w
    if (weighted) {
      W[c] += w
      S[c] += w * v
    } else S[c] += v
  }
  const norm = weighted ? W : count
  if (y === null) {
    const nothing = new Float64Array(n_cells).fill(NaN)
    return {entries: norm, count, sum_w2: weights === null ? count : W2, mean: nothing, std: nothing, sem: nothing,
            ok: Array.from(count, (n) => n > 0)}
  }
  const mean = new Float64Array(n_cells)
  for (let c = 0; c < n_cells; c++) mean[c] = count[c] > 0 && norm[c] > 0 ? S[c] / norm[c] : NaN
  const squares = new Float64Array(n_cells)
  for (let i = 0; i < n_rows; i++) {
    const c = cells[i]
    if (c === none || (view !== null && !view[i])) continue
    const v = y[i]
    if (!(v >= range_min && v <= range_max)) continue
    const d = v - mean[c]
    if (weights === null) {
      squares[c] += d * d
      continue
    }
    const w = weights[i]
    if (w === 0 || w - w !== 0) continue
    squares[c] += weighted ? w * d * d : d * d
  }
  const std = new Float64Array(n_cells).fill(NaN)
  const sem = new Float64Array(n_cells).fill(NaN)
  const ok: boolean[] = []
  for (let c = 0; c < n_cells; c++) {
    const n = count[c]
    ok.push(n > 0 && norm[c] > 0)
    if (!ok[c]) continue
    if (n === 1) {
      if (zero_for_one_row) std[c] = sem[c] = 0
    } else if (weighted) {
      const variance = squares[c] / W[c]
      std[c] = variance >= 0 ? Math.sqrt(variance) : NaN
      sem[c] = std[c] / Math.sqrt(W[c] * W[c] / W2[c])
    } else {
      std[c] = Math.sqrt(squares[c] / (n - 1))
      sem[c] = std[c] / Math.sqrt(n)
    }
  }
  return {entries: weighted ? W : count, count, sum_w2: weights === null ? count : W2, mean, std, sem, ok}
}

// ------------------------------------------------------------------------------------------------- median and quantiles
// The temporary buffers of the exact quantiles: one pair for the whole page, given back after the present calculation.
let buffer_values: Float64Array | null = null
let buffer_weights: Float64Array | null = null
let giving_back = false

function buffer(n: number, of_weights: boolean): Float64Array {
  let found = of_weights ? buffer_weights : buffer_values
  if (found == null || found.length < n) {
    found = new Float64Array(n)
    if (of_weights) buffer_weights = found
    else buffer_values = found
  }
  if (!giving_back) {
    giving_back = true
    setTimeout(() => {
      buffer_values = null
      buffer_weights = null
      giving_back = false
    }, 0)
  }
  return found
}

// a[k] of the sorted a[low..high], in place; afterwards everything left of k is <= a[k] and everything right of it >= a[k]
function select(a: Float64Array, k: number, low: number, high: number): number {
  while (high > low) {
    const middle = (low + high) >>> 1
    const x = a[low], y = a[middle], z = a[high]
    const pivot = x < y ? (y < z ? y : (x < z ? z : x)) : (x < z ? x : (y < z ? z : y))
    let i = low
    let j = high
    while (i <= j) {
      while (a[i] < pivot) i++
      while (a[j] > pivot) j--
      if (i <= j) {
        const t = a[i]
        a[i] = a[j]
        a[j] = t
        i++
        j--
      }
    }
    if (k <= j) high = j
    else if (k >= i) low = i
    else break
  }
  return a[k]
}

// sorts a[low..high] by value, equal values by weight, the weights moved along (dfdraw's order, review R2 of PHASE_5_3)
function sort_pairs(a: Float64Array, w: Float64Array, low: number, high: number): void {
  while (high - low > 16) {
    const middle = (low + high) >>> 1
    let m = low
    // the middle one of three pairs
    const less = (p: number, q: number) => a[p] < a[q] || (a[p] === a[q] && w[p] < w[q])
    if (less(low, middle)) m = less(middle, high) ? middle : (less(low, high) ? high : low)
    else m = less(low, high) ? low : (less(middle, high) ? high : middle)
    const pa = a[m]
    const pw = w[m]
    let i = low
    let j = high
    while (i <= j) {
      while (a[i] < pa || (a[i] === pa && w[i] < pw)) i++
      while (a[j] > pa || (a[j] === pa && w[j] > pw)) j--
      if (i <= j) {
        const ta = a[i], tw = w[i]
        a[i] = a[j]
        w[i] = w[j]
        a[j] = ta
        w[j] = tw
        i++
        j--
      }
    }
    if (j - low < high - i) {
      sort_pairs(a, w, low, j)
      low = i
    } else {
      sort_pairs(a, w, i, high)
      high = j
    }
  }
  for (let i = low + 1; i <= high; i++) {
    const x = a[i], u = w[i]
    let j = i - 1
    while (j >= low && (a[j] > x || (a[j] === x && w[j] > u))) {
      a[j + 1] = a[j]
      w[j + 1] = w[j]
      j--
    }
    a[j + 1] = x
    w[j + 1] = u
  }
}

const is_valid_level = (q: number): boolean => q >= 0 && q <= 1

// Exact: the same numbers as dfdraw. The values of each cell are put together in the temporary buffer. Without a weight only
// the needed places of the order are found; with a weight each cell is sorted. A cell with a negative weight has NaN.
function exact_quantiles(rows: CellRows, count: ArrayLike<number>, weighted: boolean, levels: number[], rule: string): Float64Array[] {
  // a cell with count 0 is left out, also where it has rows
  const {range_min, range_max, cells, none, n_cells, n_rows, view, weights} = rows
  const y = rows.y!
  const out = levels.map(() => new Float64Array(n_cells).fill(NaN))
  const first = new Float64Array(n_cells + 1)
  for (let c = 0; c < n_cells; c++) first[c + 1] = first[c] + count[c]
  const total = first[n_cells]
  const place = first.slice()
  const values = buffer(total, false)
  const of_weights = weighted ? buffer(total, true) : null
  const negative = new Uint8Array(n_cells)
  for (let i = 0; i < n_rows; i++) {
    const c = cells[i]
    if (c === none || (view !== null && !view[i]) || count[c] === 0) continue
    const v = y[i]
    if (!(v >= range_min && v <= range_max)) continue
    if (weights !== null) {
      const w = weights[i]
      if (w === 0 || w - w !== 0) continue
      if (of_weights !== null) {
        of_weights[place[c]] = w
        if (w < 0) negative[c] = 1
      }
    }
    values[place[c]++] = v
  }
  for (let c = 0; c < n_cells; c++) {
    const n = count[c]
    if (n === 0 || negative[c]) continue
    const start = first[c]
    if (of_weights !== null) {
      sort_pairs(values, of_weights, start, start + n - 1)
      const xs = values.subarray(start, start + n)
      const ws = of_weights.subarray(start, start + n)
      for (let k = 0; k < levels.length; k++) out[k][c] = quantile_of_sorted(xs, ws, levels[k], rule)
      continue
    }
    for (let k = 0; k < levels.length; k++) {
      if (!is_valid_level(levels[k])) continue
      const [r0, part] = place_of_level(n, levels[k], rule)
      const x0 = select(values, start + r0, start, start + n - 1)
      if (part === 0) {
        out[k][c] = x0
        continue
      }
      // the next value in the order is the smallest one right of it
      let x1 = Infinity
      for (let i = start + r0 + 1; i < start + n; i++) if (values[i] < x1) x1 = values[i]
      out[k][c] = lerp(x0, x1, part)
    }
  }
  return out
}

// the place (from 0) of a level in n sorted values, and the part of the way to the next one: numpy's "linear" or
// "inverted_cdf", as MathUtils.quantile_of_sorted without weights
function place_of_level(n: number, q: number, rule: string): [number, number] {
  if (rule === "inverted_cdf") return [Math.max(Math.ceil(n * q) - 1, 0), 0]
  const h = (n - 1) * q
  const r0 = Math.floor(h)
  return [r0, h - r0]
}

// The steps in which "counted" counts: whole numbers one by one (width 0: a step is one value), else equal steps
type Steps = {first: number, width: number, n: number}

function steps_of(rows: CellRows, n_steps: number): Steps | null {
  const {y, range_min, range_max} = rows
  if (/^(Ui|I)nt(8|16|32)(Clamped)?Array$/.test(Object.prototype.toString.call(y).slice(8, -1))) {
    const first = Math.ceil(range_min)
    const n = Math.floor(range_max) - first + 1
    if (n >= 1 && (n_steps === 0 || n <= n_steps)) return {first, width: 0, n}
  }
  return n_steps > 0 && range_max > range_min ? {first: range_min, width: (range_max - range_min) / n_steps, n: n_steps} : null
}

// Counted: how many rows (or how much weight) each cell has in each step of Y; the quantile is found in these numbers.
// - Steps of one whole number: exact.
// - Else: within a step the rows are taken as equally spread; the result is less than one step away from the exact one.
// - Weights such as 0.1: their sum depends in its last digits on the order of the rows. Where the weight up to the end of a
//   step equals the level within this rounding, the step is not certain, and the cell is calculated exactly (reviews of
//   GPT43.RI and GPT44.RI). Sums of whole numbers have no rounding.
function counted_quantiles(rows: CellRows, count: ArrayLike<number>, steps: Steps, weighted: boolean, levels: number[], rule: string): Float64Array[] {
  const {range_min, range_max, cells, none, n_cells, n_rows, view, weights} = rows
  const y = rows.y!
  const {first, width, n: n_steps} = steps
  const out = levels.map(() => new Float64Array(n_cells).fill(NaN))
  const table = weighted ? new Float64Array(n_cells * n_steps) : new Uint32Array(n_cells * n_steps)
  const totals = new Float64Array(n_cells)
  const negative = new Uint8Array(n_cells)
  const rounded = new Uint8Array(n_cells)
  const uncertain = new Float64Array(n_cells)              // the number of rows of the cells that are calculated exactly
  let any_uncertain = false
  for (let i = 0; i < n_rows; i++) {
    const c = cells[i]
    if (c === none || (view !== null && !view[i])) continue
    const v = y[i]
    if (!(v >= range_min && v <= range_max)) continue
    let w = 1
    if (weights !== null) {
      w = weights[i]
      if (w === 0 || w - w !== 0) continue
      if (!weighted) w = 1
      else if (w < 0) negative[c] = 1
      else if (w % 1 !== 0) rounded[c] = 1
    }
    const step = width === 0 ? v - first : Math.min(n_steps - 1, Math.floor((v - first) / width))
    table[c * n_steps + step] += w
    totals[c] += w
  }
  for (let c = 0; c < n_cells; c++) {
    if (!(totals[c] > 0) || negative[c]) continue
    const start = c * n_steps
    // the value number r (from 0) of the cell's order
    const at = (r: number): number => {
      let before = 0
      let s = 0
      while (before + table[start + s] <= r) before += table[start + s++]
      return width === 0 ? first + s : first + width * (s + (r - before + .5) / table[start + s])
    }
    for (let k = 0; k < levels.length; k++) {
      const q = levels[k]
      if (!is_valid_level(q)) continue
      if (!weighted) {
        const [r0, part] = place_of_level(totals[c], q, rule)
        out[k][c] = part === 0 ? at(r0) : lerp(at(r0), at(r0 + 1), part)
        continue
      }
      // the first step with (weight up to its end) / total >= q
      let before = 0
      let s = 0
      let last = 0
      // whole weights round too, once their sum is above 2^53
      const near = rounded[c] || !(totals[c] <= Number.MAX_SAFE_INTEGER) ? 4 * count[c] * Number.EPSILON : 0
      for (; s < n_steps; s++) {
        const w = table[start + s]
        if (w === 0) continue
        last = s
        if (near > 0 && Math.abs((before + w) / totals[c] - q) <= near) uncertain[c] = count[c]
        if ((before + w) / totals[c] >= q) break
        before += w
      }
      if (s === n_steps) s = last
      const w = table[start + s]
      const part = Math.max(0, Math.min(1, (q * totals[c] - before) / w))
      out[k][c] = width === 0 ? first + s : first + width * (s + part)
      if (uncertain[c] > 0) any_uncertain = true
    }
  }
  if (any_uncertain) {
    const exact = exact_quantiles(rows, uncertain, weighted, levels, rule)
    for (let c = 0; c < n_cells; c++) if (uncertain[c] > 0) for (let k = 0; k < levels.length; k++) out[k][c] = exact[k][c]
  }
  return out
}

// The quantiles of all cells: {values: one array per level, step: the largest possible difference to the exact number, 0 when
// they are exact}. algorithm:
// - "automatic": always exact, with the smaller memory: whole numbers are counted when the table of the counts is smaller than
//   the temporary buffer, everything else goes through the buffer;
// - "exact": through the buffer;
// - "counted": in n_steps steps of the range of Y. Where the table of the counts would be larger than the buffer (few rows,
//   many cells), and for the weighted "linear" rule, which needs the neighbouring values, the quantiles are exact.
export function cell_quantiles(rows: CellRows, count: ArrayLike<number>, weighted: boolean, levels: number[], rule: string,
                               algorithm: string, n_steps: number): {values: Float64Array[], step: number} {
  let total = 0
  for (let c = 0; c < rows.n_cells; c++) total += count[c]
  const per_row = weighted ? 16 : 8
  const per_step = weighted ? 8 : 4
  const fits = (steps: Steps | null): boolean => steps !== null && steps.n * rows.n_cells * per_step <= total * per_row
  if (algorithm !== "exact" && !(weighted && (rule === "linear" || algorithm === "automatic"))) {
    // whole numbers first: they are exact
    let steps = steps_of(rows, 0)
    if (!fits(steps)) steps = algorithm === "counted" ? steps_of(rows, n_steps) : null
    if (fits(steps)) return {values: counted_quantiles(rows, count, steps!, weighted, levels, rule), step: steps!.width}
  }
  return {values: exact_quantiles(rows, count, weighted, levels, rule), step: 0}
}
