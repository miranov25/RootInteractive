// PHASE_5_4 stage 1 (reference, Claude10.RI 2026-12-13): the popup button of a range control - Bokeh's Dropdown, made
// usable by keyboard: ArrowDown opens the menu and moves down, ArrowUp moves up, Enter chooses, Escape closes.
import {Dropdown, DropdownView} from "models/widgets/dropdown"
import type * as p from "core/properties"

export class PopupButtonView extends DropdownView {
  model: PopupButton
  private _focus: number = -1
  private _keys_bound: boolean = false
  private _refocus: boolean = false

  private _drawn_key?: string

  // what a full drawing depends on, apart from the label
  private _key_of_model(): string {
    const m = this.model
    return JSON.stringify([m.menu, m.disabled, m.button_type, m.split, m.css_classes,
                           m.stylesheets.map((x: any) => typeof x === "string" ? x : x.id)])
  }

  override render(): void {
    // Bokeh draws the button anew on every change of the model (the label after a choice): a button that had the
    // focus, or that has just been used to choose, gets it back, so that the keyboard can go on (6.2)
    const had_focus = this.button_el != null && this.shadow_el.activeElement === this.button_el
    // stage 1b v0.2 (review H07): when only the label changed on a button already on the page, the label is written
    // in place - no style sheets and no menu drawn again (a new drawing whenever the button is not on the page)
    const key = this._key_of_model()
    const text = this.button_el?.firstChild
    if (key === this._drawn_key && this.button_el.isConnected && text != null && text.nodeType === 3) {
      text.textContent = this.model.label
      if (this._open) this._hide_menu()
      if (had_focus || this._refocus) {
        this._refocus = false
        this.button_el.focus()
      }
      return
    }
    this._drawn_key = key
    super.render()
    this._open = false                  // the new menu starts hidden
    if (!this._keys_bound) {          // render() runs again on every label change: bind the keys once
      this.el.addEventListener("keydown", (e: KeyboardEvent) => this._key(e))
      this._keys_bound = true
    }
    if (had_focus || this._refocus) {
      this._refocus = false
      this.button_el.focus()
    }
  }

  protected override _item_click(i: number): void {
    this._refocus = true                // the choice redraws the button: give it the focus back (by mouse or key)
    super._item_click(i)
    if (this._refocus) {                // no redraw (the same state chosen again): the focus is still to be given
      this._refocus = false
      this.button_el.focus()
    }
  }

  protected override _show_menu(): void {
    super._show_menu()
    this.el.style.zIndex = "1000"       // the open menu lies over every other control (stage 1b v0.2, review H07)
    this._mark(-1)
  }

  protected override _hide_menu(): void {
    super._hide_menu()
    this.el.style.zIndex = ""
  }

  private _items(): HTMLElement[] {
    return Array.from(this.menu.children) as HTMLElement[]
  }

  private _mark(i: number): void {
    const items = this._items()
    this._focus = items.length == 0 ? -1 : Math.max(-1, Math.min(i, items.length - 1))
    items.forEach((el, k) => {
      el.classList.toggle("bk-active", k == this._focus)
      el.setAttribute("aria-selected", k == this._focus ? "true" : "false")
    })
  }

  private _key(e: KeyboardEvent): void {
    if (!this._open) {
      if (e.key == "ArrowDown") {
        this._show_menu()
        this._mark(0)
        e.preventDefault()
      }
      return
    }
    if (e.key == "Escape") {
      this._hide_menu()
      this.button_el.focus()
      e.preventDefault()
    } else if (e.key == "ArrowDown" || e.key == "ArrowUp") {
      this._mark(this._focus + (e.key == "ArrowDown" ? 1 : -1))
      e.preventDefault()
    } else if (e.key == "Enter" && this._focus >= 0) {
      const i = this._focus
      e.preventDefault()
      this._item_click(i)
      this._hide_menu()
    }
  }
}

export namespace PopupButton {
  export type Attrs = p.AttrsOf<Props>
  export type Props = Dropdown.Props
}

export interface PopupButton extends PopupButton.Attrs {}

export class PopupButton extends Dropdown {
  properties: PopupButton.Props
  __view_type__: PopupButtonView

  constructor(attrs?: Partial<PopupButton.Attrs>) {
    super(attrs)
  }

  static __name__ = "PopupButton"

  static {
    this.prototype.default_view = PopupButtonView
  }
}
