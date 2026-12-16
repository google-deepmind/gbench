// Copyright 2026 Google LLC
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

// A keyboard-driven list/table with a highlight that glides between rows
// (spring), right-aligned numeric columns, a filter and scrolling. Rows draw
// their own cells, so screens can put gradients, pills and bars in them.

import { matchesShortcut, truncate, widthOf, type Frame, type Key, type Rect } from "tui"
import type { UiState } from "../state.ts"
import { fillRect, put } from "../theme/fx.ts"
import { mix, type Rgb } from "../theme/theme.ts"

export interface Column {
  label: string
  width: number | "flex"
  align?: "left" | "right"
}

export interface Row {
  id: string
  cells: string[]
  /** Text searched by the filter (defaults to the cells). */
  search?: string
  /** Per-cell colours (undefined → theme text). */
  colors?: (Rgb | undefined)[]
  /** Custom drawing for a cell; return true when it drew the cell. */
  draw?: (frame: Frame, col: number, rect: Rect, bg: Rgb, selected: boolean) => boolean
  dim?: boolean
}

export class DataList {
  readonly id: string
  index = 0
  offset = 0
  filter = ""
  filtering = false
  /** Rows marked with space (multi-select). */
  marked = new Set<string>()
  private lastRows: Row[] = []

  constructor(id: string) {
    this.id = id
  }

  visible(rows: Row[]): Row[] {
    if (!this.filter) return rows
    const q = this.filter.toLowerCase()
    return rows.filter((r) => (r.search ?? r.cells.join(" ")).toLowerCase().includes(q))
  }

  get selected(): Row | undefined {
    return this.lastRows[this.index]
  }

  select(id: string): void {
    const i = this.lastRows.findIndex((r) => r.id === id)
    if (i >= 0) this.index = i
  }

  /** Handles navigation and filter keys. Returns true when consumed. */
  keys(key: Key, opts: { multi?: boolean } = {}): boolean {
    const n = this.lastRows.length
    if (this.filtering) {
      if (key.name === "escape") {
        this.filtering = false
        this.filter = ""
        return true
      }
      if (key.name === "enter") {
        this.filtering = false
        return true
      }
      if (key.name === "backspace") {
        this.filter = this.filter.slice(0, -1)
        this.index = 0
        return true
      }
      if (key.name === "char" && !key.ctrl && key.text) {
        this.filter += key.text
        this.index = 0
        return true
      }
      if (key.name === "paste") {
        this.filter += key.text.replace(/\s+/g, " ")
        return true
      }
    }
    if (key.name === "up" || matchesShortcut(key, "k")) this.index = Math.max(0, this.index - 1)
    else if (key.name === "down" || matchesShortcut(key, "j")) this.index = Math.min(Math.max(0, n - 1), this.index + 1)
    else if (key.name === "pageup") this.index = Math.max(0, this.index - 10)
    else if (key.name === "pagedown") this.index = Math.min(Math.max(0, n - 1), this.index + 10)
    else if (key.name === "home" || matchesShortcut(key, "g")) this.index = 0
    else if (key.name === "end" || matchesShortcut(key, "shift+g")) this.index = Math.max(0, n - 1)
    else if (matchesShortcut(key, "/")) {
      this.filtering = true
      return true
    } else if (opts.multi && key.name === "char" && key.text === " ") {
      const id = this.selected?.id
      if (id) {
        if (this.marked.has(id)) this.marked.delete(id)
        else this.marked.add(id)
      }
    } else return false
    return true
  }

  draw(frame: Frame, r: Rect, ui: UiState, columns: Column[], rows: Row[], opts: { bg?: Rgb; header?: boolean; empty?: string; focused?: boolean; checkboxes?: boolean } = {}): void {
    const t = ui.theme
    const bg = opts.bg ?? t.raised
    const showHeader = opts.header !== false
    const shown = this.visible(rows)
    this.lastRows = shown
    if (this.index >= shown.length) this.index = Math.max(0, shown.length - 1)
    const headerRows = showHeader ? 1 : 0
    const filterRows = this.filtering || this.filter ? 1 : 0
    const bodyRows = Math.max(0, r.rows - headerRows - filterRows)

    // Column widths: flex columns get what fixed ones leave (at least 12);
    // when that does not fit, the widest fixed columns shrink first.
    const gap = 2
    // Multi-select lists get their own checkbox column (2 cells) left of the first column.
    const lead = opts.checkboxes ? 2 : 0
    const avail = r.columns - 3 - lead - gap * (columns.length - 1)
    const flexN = columns.filter((c) => c.width === "flex").length
    const widths = columns.map((c) => (c.width === "flex" ? 0 : c.width))
    const minFlex = flexN ? 12 * flexN : 0
    let over = widths.reduce((a, b) => a + b, 0) + minFlex - avail
    while (over > 0) {
      let wi = -1
      widths.forEach((w, i) => {
        if (columns[i]?.width !== "flex" && w > 4 && (wi < 0 || w > (widths[wi] ?? 0))) wi = i
      })
      if (wi < 0) break
      widths[wi] = (widths[wi] ?? 0) - 1
      over--
    }
    const flexW = flexN ? Math.max(4, Math.floor((avail - widths.reduce((a, b) => a + b, 0)) / flexN)) : 0
    columns.forEach((c, i) => {
      if (c.width === "flex") widths[i] = flexW
    })
    const xs: number[] = []
    let cx = r.x + 1 + lead
    for (const w of widths) {
      xs.push(cx)
      cx += w + gap
    }

    if (showHeader) {
      columns.forEach((c, i) => {
        const w = widths[i] ?? 0
        const label = truncate(c.label.toUpperCase(), w)
        const x = c.align === "right" ? (xs[i] ?? 0) + w - widthOf(label) : (xs[i] ?? 0)
        put(frame, x, r.y, label, t.faint, bg, { bold: true })
      })
    }

    // Keep the highlighted row in view.
    if (this.index < this.offset) this.offset = this.index
    if (this.index >= this.offset + bodyRows) this.offset = this.index - bodyRows + 1
    this.offset = Math.max(0, Math.min(this.offset, Math.max(0, shown.length - bodyRows)))

    const top = r.y + headerRows
    const clip = { x: r.x, y: r.y, columns: r.columns - 1, rows: r.rows }
    if (shown.length === 0) {
      put(frame, r.x + 2, top + 1, opts.empty ?? (this.filter ? `nothing matches “${this.filter}”` : "nothing here yet"), t.faint, bg, { italic: true })
    }

    // The highlight glides: a spring follows the selected row's screen position.
    const targetY = this.index - this.offset
    const y = ui.anim(frame, `${this.id}:hl`, targetY, 420, 34)
    const hlRow = Math.round(y)
    if (shown.length && hlRow >= 0 && hlRow < bodyRows) {
      const sel = opts.focused === false ? mix(bg, t.sel, 0.5) : t.sel
      fillRect(frame, { x: r.x, y: top + hlRow, columns: r.columns, rows: 1 }, sel)
      put(frame, r.x, top + hlRow, "▍", opts.focused === false ? t.faint : t.accent, sel)
    }

    for (let i = 0; i < bodyRows; i++) {
      const row = shown[this.offset + i]
      if (!row) break
      const ry = top + i
      const isSel = this.offset + i === this.index
      const marked = this.marked.has(row.id)
      const hl = Math.round(y) === i && shown.length
      const baseBg = hl ? (opts.focused === false ? mix(bg, t.sel, 0.5) : t.sel) : bg
      // Marked rows are tinted, so a selection reads at a glance (also off the highlight).
      const rowBg = marked ? mix(baseBg, t.accent3, hl ? 0.22 : 0.16) : baseBg
      if (marked) {
        fillRect(frame, { x: r.x + 1, y: ry, columns: r.columns - 2, rows: 1 }, rowBg)
        if (hl) put(frame, r.x, ry, "▍", opts.focused === false ? t.faint : t.accent, rowBg)
      }
      if (opts.checkboxes) put(frame, r.x + 1, ry, marked ? "◉" : "○", marked ? t.accent3 : t.faint, rowBg, { bold: marked })
      row.cells.forEach((cell, ci) => {
        const w = widths[ci] ?? 0
        const rect = { x: xs[ci] ?? 0, y: ry, columns: Math.max(0, Math.min(w, r.x + r.columns - 1 - (xs[ci] ?? 0))), rows: 1 }
        if (row.draw?.(frame, ci, rect, rowBg, isSel)) return
        const s = truncate(cell, w)
        const x = columns[ci]?.align === "right" ? rect.x + w - widthOf(s) : rect.x
        const fg = marked && ci === 0 ? t.accent3 : (row.colors?.[ci] ?? (row.dim ? t.faint : isSel ? t.text : ci === 0 ? t.text : t.soft))
        put(frame, x, ry, s, fg, rowBg, { bold: (isSel || marked) && ci === 0 }, clip)
      })
    }

    // Scrollbar.
    if (shown.length > bodyRows && bodyRows > 2) {
      const thumb = Math.max(1, Math.round((bodyRows * bodyRows) / shown.length))
      const pos = Math.round((this.offset / Math.max(1, shown.length - bodyRows)) * (bodyRows - thumb))
      for (let i = 0; i < bodyRows; i++) put(frame, r.x + r.columns - 1, top + i, i >= pos && i < pos + thumb ? "┃" : "│", i >= pos && i < pos + thumb ? t.accent : t.ruleDim, bg)
    }

    if (filterRows) {
      const fy = r.y + r.rows - 1
      fillRect(frame, { x: r.x, y: fy, columns: r.columns, rows: 1 }, mix(bg, t.accent, 0.08))
      let fx = put(frame, r.x + 1, fy, "/", t.accent, mix(bg, t.accent, 0.08), { bold: true })
      fx = put(frame, fx + 1, fy, this.filter, t.text, mix(bg, t.accent, 0.08))
      if (this.filtering) put(frame, fx, fy, "▏", t.accent, mix(bg, t.accent, 0.08))
      put(frame, r.x + r.columns - 14, fy, `${shown.length}/${rows.length}`.padStart(12), t.faint, mix(bg, t.accent, 0.08))
    }
  }
}
