import {Tabs, TabsView} from "models/layouts/tabs"
import {Model} from "model"
import * as p from "core/properties"
import type {PagePerformance} from "./PagePerformance"

export namespace LazyTabs {
    export type Attrs = p.AttrsOf<Props>
  
    export type Props = Tabs.Props & {
      renderers: p.Property<any[][]>
      watched: p.Property<boolean>
      performance: p.Property<PagePerformance | null>
    }
  }

  export function time(ms: number): string {
    return ms < 999.5 ? `${Math.round(ms)} ms` : `${(ms / 1000).toFixed(1)} s`
  }
  export function size(bytes: number): string {
    return bytes < 9.95e6 ? `${(bytes / 1e6).toFixed(1)} MB` : bytes < 9.995e8 ? `${Math.round(bytes / 1e6)} MB` : `${(bytes / 1e9).toFixed(2)} GB`
  }

  // PHASE_5_6_1, part 2 (Claude10.RI, 2026-12-29): the time and the memory of the page at the right end of the bar with the tabs of the
  // controls: the same place in every tab, without a line of its own. It only shows what PagePerformance has measured.
  export class LazyTabsView extends TabsView {
    model: LazyTabs
    private _note?: HTMLElement

    override connect_signals(): void {
      super.connect_signals()
      const {performance} = this.model
      if (performance != null) this.connect(performance.updated, () => this._write_note())
    }

    override _update_headers(): void {
      super._update_headers()
      if (this.model.performance == null) return
      this._note = document.createElement("div")
      this._note.className = "ri-performance"
      this._note.style.cssText = "margin-left:auto;align-self:center;min-width:0;padding:0 6px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;" +
        "font-size:12px;color:#555;font-variant-numeric:tabular-nums"
      this.header_el.append(this._note)
      this._write_note()
    }

    private _write_note(): void {
      const m = this.model.performance
      if (this._note == null || m == null) return
      const {last, opened_ms, memory_bytes} = m, parts: string[] = [], why: string[] = []
      if (last != null) {
        parts.push(`calculated ${time(last.calculated_ms)}`, `shown ${time(last.shown_ms)}`)
        why.push(`Last change: ${time(last.calculated_ms)} of calculation (CPU), on the screen after ${time(last.shown_ms)}.`)
      } else if (opened_ms != null) parts.push(`opened ${time(opened_ms)}`)
      if (opened_ms != null) why.push(`The page was opened in ${time(opened_ms)}.`)
      if (memory_bytes != null) {
        parts.push(`data ${size(memory_bytes)}`)
        why.push(`The data and histograms of this page take ${size(memory_bytes)}${m.rows > 0 ? `, ${(memory_bytes / m.rows).toFixed(0)} bytes per row` : ""}. The browser itself needs more.`)
      }
      this._note.textContent = parts.join(" \u00b7 ")
      this._note.title = why.join("\n")
    }
  }
  
  export interface LazyTabs extends LazyTabs.Attrs {}
  
  export class LazyTabs extends Tabs {
    properties: LazyTabs.Props
  
    _last_index: number

    constructor(attrs?: Partial<LazyTabs.Attrs>) {
      super(attrs)
    }
  
    static __name__ = "LazyTabs"
  
    static {
      this.prototype.default_view = LazyTabsView
      this.define<LazyTabs.Props>(({Ref, AnyRef, Array, Boolean, Nullable})=>({
        renderers:  [Array(Array(Ref(Model)))],
        watched: [Boolean, true],
        performance: [Nullable(AnyRef<PagePerformance>()), null],
      }))
      }

    initialize(): void {
        super.initialize()
        const {active, watched, tabs} = this
        this._last_index = active
        if(this.renderers == null){
          this.renderers = tabs.map(_=>[])
        }
        for(let i=0; i < this.renderers.length; i++){
          for(let j=0; j <this.renderers[i].length; j++){
            this.renderers[i][j].watched = false
            this.renderers[i][j].on_visible_change()
          }
        }
        for(let j=0; j < this.renderers[active].length; j++){
          this.renderers[active][j].watched = watched
          this.renderers[active][j].on_visible_change()
        } 
      }

    connect_signals(): void {
        super.connect_signals()

        this.connect(this.properties.active.change, () => this.on_active_change())
        this.connect(this.properties.watched.change, () => this.on_visible_change())
    }

    on_active_change() {
        const {active, _last_index} = this
        const old_renderers = this.renderers[_last_index]
        for(let i=0; i<old_renderers.length; i++){
          old_renderers[i].properties.watched._value = false
          old_renderers[i].on_visible_change()
        }
        const active_renderers = this.renderers[active]
        for(let i=0; i<active_renderers.length; i++){
          active_renderers[i].properties.watched._value = true
          active_renderers[i].on_visible_change()
        }
        this._last_index = active
    }

    on_visible_change(){
      const {_last_index, watched} = this
      const active_renderers = this.renderers[_last_index]
      for(let i=0; i<active_renderers.length; i++){
        active_renderers[i].properties.watched._value = watched
        active_renderers[i].on_visible_change()
      }
   //   tabs[_last_index].child.visible = visible
    }
  }
