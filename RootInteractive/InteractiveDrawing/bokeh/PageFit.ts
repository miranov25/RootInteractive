// PHASE_5_6 group C, the page layout (Claude10.RI, 2026-12-24): the figures above, the controls below, on one screen.
// The Architect's decisions of 2026-12-24:
// - the space is optimised first: the figures get the height that the window leaves above the controls, and the plots
//   become lower, down to min_plot_height;
// - only as a last resort a tab of figures scrolls, each tab for itself; "scroll": "never" switches that off;
// - the controls never scroll: their area is as high as the highest tab of controls. If they leave too little of the
//   window, the page becomes longer than the window, and a message says so.
// All tabs of figures have the same height, so the controls do not move when another tab is opened. A tab without a plot
// (a text) does not count for that height; it scrolls inside itself when it is longer.
import {Column, ColumnView} from "models/layouts/column"
import * as p from "core/properties"

const END = 8                 // the free pixels below the page (the browser's margin of a page)
const LOWEST = 10             // the smallest plot when a tab must not scroll
const SMALLEST_SHARE = 0.5    // the part of the window that high controls leave to the figures at least

export type TabFit = {scroll: string, min_plot_height: number, max_plot_height: number}
export type Fit = {window: number, controls: number, room: number, area: number, tab: string, plot: number | null,
                   scrolls: boolean, warnings: string[]}

const isPlot = (v: any) => v.model.x_range != null && v.model.renderers != null
const isTabs = (v: any) => Array.isArray(v.model.tabs)
const isGrid = (v: any) => typeof v.set_plot_height == "function"

function margins(model: any): number {
  const {margin} = model
  return margin == null ? 0 : typeof margin == "number" ? 2 * margin : margin.length == 2 ? 2 * margin[0] : margin[0] + margin[2]
}

export class PageFitView extends ColumnView {
  model: PageFit
  last_fit: Fit | null = null
  private _normal: Map<any, number> = new Map()        // the ordinary figures' own heights
  private _around: Map<any, number> = new Map()        // their room around the plot
  private _leaves: Map<any, number> = new Map()        // measured heights of texts, tables, ...
  private _observer: ResizeObserver
  private _on_resize = () => this.fit()
  private _waiting = false
  private _controls_were = -1
  private _timer = 0
  private _told: string[] = []

  override connect_signals(): void {
    super.connect_signals()
    for (const tabs of this._all_tabs(this.child_views[0])) {
      this.connect(tabs.model.properties.active.change, () => this.fit())
    }
    // PHASE_5_7: another style can need other rooms; several changes at once are one layout
    for (const {model} of this._grids(this.child_views[0])) {
      for (const property of [model.properties.look, model.properties.inside, model.properties.max_plot_height]) {
        this.connect(property.change, () => this._soon())
      }
      const above = model.description                               // title and legend above the plots
      if (above != null) for (const property of [above.properties.texts, above.properties.legends]) this.connect(property.change, () => this._soon())
    }
  }

  override initialize(): void {
    super.initialize()
    window.addEventListener("resize", this._on_resize)
    this._observer = new ResizeObserver(() => {
      if (this._controls_height() != this._controls_were) this.fit()
    })
  }

  override remove(): void {
    window.removeEventListener("resize", this._on_resize)
    this._observer.disconnect()
    clearTimeout(this._timer)
    super.remove()
  }

  protected override _after_render(): void {
    super._after_render()
    if (this.child_views.length > 1) this._observer.observe(this.child_views[1].el)
    this.fit()
  }

  private _soon(): void {
    if (this._waiting) return
    this._waiting = true
    requestAnimationFrame(() => { this._waiting = false; this.fit() })
  }

  private _all_tabs(view: any): any[] {
    if (view == null) return []
    const inner = [...(view.child_views ?? [])].flatMap((v: any) => this._all_tabs(v))
    return isTabs(view) ? [view, ...inner] : inner
  }

  private _grids(view: any): any[] {
    return isGrid(view) ? [view] : [...(view.child_views ?? [])].flatMap((v: any) => this._grids(v))
  }

  private _header(tabs: any): number {
    return tabs.header_el?.offsetHeight || 30
  }

  // the height of the area of controls. Bokeh keeps the hidden tabs in the layout, only not visible, so this is the
  // height of the highest tab: the figures keep their size when another tab of controls is opened
  private _controls_height(): number {
    const controls: any = this.child_views[1]
    return controls == null ? 0 : controls.el.offsetHeight + margins(controls.model)
  }

  private _has_plot(view: any): boolean {
    return isPlot(view) || [...(view.child_views ?? [])].some((v: any) => this._has_plot(v))
  }

  // the width of each child: figures side by side share the width of their row. The fonts and the legends of a grid follow it
  private _widths(view: any, width: number): (child: any) => number {
    const {children, spacing} = view.model, own = (v: any) => typeof v.model.width == "number" && v.model.sizing_mode != "stretch_width" && v.model.sizing_mode != "stretch_both"
      && v.model.sizing_mode != "scale_width" ? v.model.width : null
    if (!Array.isArray(children) || isGrid(view)) return () => width
    const gap = typeof spacing == "number" ? spacing : spacing?.[1] ?? spacing?.[0] ?? 0
    if (Array.isArray(children[0])) {                             // a grid of figures: columns of one width
      const n = Math.max(...children.map(([, , column, , span]: any) => column + (span ?? 1))), column = (width - gap * (n - 1)) / n
      return (v) => { const span = children[view.child_views.indexOf(v)]?.[4] ?? 1; return span * column + (span - 1) * gap }
    }
    if (view._direction != "row") return () => width
    const views = [...view.child_views], fixed = views.map(own), free = fixed.filter((x) => x == null).length
    const left = width - gap * (views.length - 1) - fixed.reduce((a: number, b) => a + (b ?? 0), 0)
    return (v) => fixed[views.indexOf(v)] ?? Math.max(1, left / Math.max(1, free))
  }

  // the height of a view when the plots take the part t (0 .. 1) of the way from `least` to their largest height
  private _height(view: any, t: number, f: TabFit, least: number, width: number): number {
    const around = margins(view.model)
    if (isGrid(view)) return around + view.model.heights(this._grid_plot(view, t, f, least), width).total
    if (isPlot(view)) return around + this._figure_height(view, t, f, least)
    if (!this._has_plot(view)) {
      const px = view.el.offsetHeight
      if (px > 0) this._leaves.set(view.model, px)
      return around + (px || (this._leaves.get(view.model) ?? view.model.height ?? 0))
    }
    const wide = this._widths(view, width), inner = (v: any) => this._height(v, t, f, least, wide(v))
    if (isTabs(view)) return around + this._header(view) + Math.max(0, ...view.child_views.map(inner))
    const {children, spacing} = view.model
    const gap = typeof spacing == "number" ? spacing : spacing?.[0] ?? 0
    if (Array.isArray(children[0])) {                             // a grid of figures: the highest of each row
      const rows: Map<number, number> = new Map()
      view.child_views.forEach((v: any, i: number) => {
        const [, row, , span] = children[i]
        rows.set(row, Math.max(rows.get(row) ?? 0, (span ?? 1) > 1 ? 0 : inner(v)))
      })
      return around + [...rows.values()].reduce((a, b) => a + b, 0) + gap * Math.max(0, rows.size - 1)
    }
    const all: number[] = view.child_views.map(inner)
    return around + (view._direction == "row" ? Math.max(0, ...all)
                                              : all.reduce((a, b) => a + b, 0) + gap * Math.max(0, all.length - 1))
  }

  private _grid_plot(view: any, t: number, f: TabFit, least: number): number {
    return Math.floor(least + t * (Math.max(view.model.max_plot_height ?? f.max_plot_height, least) - least))
  }

  // an ordinary figure: between the room that `least` px of plot need and its own height
  private _figure_height(view: any, t: number, _f: TabFit, least: number): number {
    if (!this._normal.has(view.model)) this._normal.set(view.model, view.model.height ?? 400)
    const own = this._normal.get(view.model)!
    // the room around the plot (title, numbers, labels); before its first layout it is not known
    const around = view.layout == null || view.frame == null ? 0 : view.el.offsetHeight - view.frame.bbox.height
    if (around > 0) this._around.set(view.model, around)
    const low = Math.min(own, least + (this._around.get(view.model) ?? 67))
    return Math.floor(low + t * (own - low))
  }

  private _apply(view: any, t: number, f: TabFit, least: number, width: number): void {
    if (isGrid(view)) {
      view.set_plot_height(this._grid_plot(view, t, f, least), width)
      return
    }
    if (isPlot(view)) {
      const height = this._figure_height(view, t, f, least)
      if (view.model.height != height) view.model.setv({height}, {silent: true})        // the page is laid out once, below
      return
    }
    const wide = this._widths(view, width)
    for (const v of view.child_views ?? []) this._apply(v, t, f, least, wide(v))
  }

  fit(): void {
    const figures: any = this.child_views[0]
    if (figures == null || !(this.el.clientWidth > 0)) return
    const {model} = this, width = this.el.clientWidth, whole = window.innerHeight
    const top = this.el.getBoundingClientRect().top + window.scrollY
    const controls = this._controls_were = this._controls_height()
    // in a notebook the page may begin far below the top of the window; it is then as high as the window itself
    const room = whole - (top < whole / 4 ? top : 0) - END - controls
    const tabbed = isTabs(figures), header = tabbed ? this._header(figures) : 0
    const panels: any[] = tabbed ? [...figures.child_views] : [figures]
    const highest = Math.max(0, ...panels.map((v, i) => this._has_plot(v)
      ? this._height(v, 1, model.tabs[i], model.tabs[i].min_plot_height, width) : 0)) + header
    const warnings: string[] = []
    const active = tabbed ? figures.model.active : 0, panel = panels[active], f = model.tabs[active]
    let area = Math.min(highest, room)
    const smallest = Math.min(highest, Math.floor(SMALLEST_SHARE * whole))
    if (area < smallest) {
      area = smallest
      warnings.push(`the controls are ${Math.round(controls)} px high, so the page is longer than the window; `
                    + "several controls in one row need less height")
    }
    let plot: number | null = null, scrolls = false
    if (highest == header) {                                      // no plot on the page: as high as its text
      this._frame(figures, panels, active, null, 0, false)
      this.invalidate_layout()
      return
    }
    const inside = area - header
    if (this._has_plot(panel)) {
      const never = f.scroll == "never"
      let least = f.min_plot_height
      const fits = (t: number) => this._height(panel, t, f, least, width) <= inside
      if (!fits(0) && never) least = Math.min(least, LOWEST)
      let t = 0
      if (fits(1)) t = 1
      else if (fits(0)) {
        let high = 1
        for (let k = 0; k < 12; k++) {
          const middle = (t + high) / 2
          if (fits(middle)) t = middle
          else high = middle
        }
      } else if (never) {
        area = this._height(panel, 0, f, least, width) + header
        warnings.push(`the tab ${this._name(active)} must not scroll and does not fit, so the page is longer`)
      } else {
        scrolls = true
        warnings.push(`the plots of the tab ${this._name(active)} need ${f.min_plot_height} px each, so it scrolls`)
      }
      if (never && least < f.min_plot_height) {
        warnings.push(`the plots of the tab ${this._name(active)} are lower than ${f.min_plot_height} px; `
                      + `"scroll": "auto" in the description of the tab lets it scroll`)
      }
      const grids = this._grids(panel)
      plot = grids.length > 0 ? this._grid_plot(grids[0], t, f, least) : null
      this._apply(panel, t, f, least, width)
    } else {
      panel.el.style.height = ""                                  // a text: its own height
      scrolls = panel.el.scrollHeight > inside
    }
    this._frame(figures, panels, active, area, header, scrolls)
    this._warn(warnings)
    this.last_fit = {window: whole, controls, room, area, tab: this._name(active), plot, scrolls, warnings}
    // not compute_layout, also when nothing had to change: while the page is being built it has no layout yet, and the
    // page stayed without figures (v0.2, found by Claude3.RI)
    this.invalidate_layout()
  }

  // the messages, once each and only when the sizes have settled: the first sizes of a page are not yet the final ones
  private _warn(warnings: string[]): void {
    clearTimeout(this._timer)
    this._timer = window.setTimeout(() => {
      for (const text of warnings) {
        if (!this._told.includes(text)) console.warn(`RootInteractive page: ${text}`)
      }
      this._told = warnings
    }, 500)
  }

  private _name(i: number): string {
    return JSON.stringify((this.child_views[0] as any).model.tabs?.[i]?.title ?? "figures")
  }

  // the frame of the figures: its height, and whether the shown tab scrolls inside it. (The hidden tabs keep their size
  // in the layout; without a frame a long one would make the page longer.)
  private _frame(figures: any, panels: any[], active: number, area: number | null, header: number, scrolls: boolean): void {
    figures.el.style.height = area == null ? "" : `${area}px`
    figures.el.style.maxHeight = area == null ? "" : "none"
    panels.forEach((panel, i) => {
      const {style} = panel.el
      if (panel !== figures) style.height = area == null ? "" : `${area - header}px`
      style.overflowX = area == null || (i == active && !scrolls) ? "" : "hidden"
      style.overflowY = area == null || (i == active && !scrolls) ? "" : i == active ? "auto" : "hidden"
    })
  }
}

export namespace PageFit {
  export type Attrs = p.AttrsOf<Props>
  export type Props = Column.Props & {
    tabs: p.Property<TabFit[]>
  }
}

export interface PageFit extends PageFit.Attrs {}

export class PageFit extends Column {
  properties: PageFit.Props
  __view_type__: PageFitView

  constructor(attrs?: Partial<PageFit.Attrs>) {
    super(attrs)
  }

  static __name__ = "PageFit"

  static {
    this.prototype.default_view = PageFitView
    this.define<PageFit.Props>(({Any, Array}) => ({
      tabs: [Array(Any), []],
    }))
  }
}

