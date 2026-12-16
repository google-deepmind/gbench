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

// A modal text prompt (tui's Input in an overlay panel) and a field form
// (choice / number / text / toggle / action rows) with a gliding cursor.

import { center, Input, matchesShortcut, truncate, widthOf, type Frame, type Key, type Rect } from "tui"
import type { UiState } from "../state.ts"
import { fillRect, panel, put } from "../theme/fx.ts"
import { mix, toHex } from "../theme/theme.ts"

export interface PromptState {
  title: string
  label?: string
  value: string
  placeholder?: string
  secret?: boolean
  onSubmit: (value: string) => void
  onCancel?: () => void
}

export class Prompt {
  state?: PromptState

  open(s: PromptState): void {
    this.state = s
  }

  get active(): boolean {
    return this.state !== undefined
  }

  keys(key: Key): boolean {
    if (!this.state) return false
    if (key.name === "escape") {
      const s = this.state
      this.state = undefined
      s.onCancel?.()
      return true
    }
    return false
  }

  draw(frame: Frame, area: Rect, ui: UiState): void {
    const s = this.state
    if (!s) return
    const t = ui.theme
    const w = Math.min(72, area.columns - 6)
    const r = center(area, w, s.label ? 6 : 5)
    fillRect(frame, { x: r.x + 1, y: r.y + 1, columns: r.columns, rows: r.rows }, mix(t.bg, 0x000000, 0.5))
    const inner = panel(frame, r, t.overlay, t.accent, s.title, t.text, t.accent)
    if (s.label) put(frame, inner.x, inner.y, truncate(s.label, inner.columns), t.muted, t.overlay)
    const field = { x: inner.x, y: inner.y + (s.label ? 2 : 1), columns: inner.columns, rows: 1 }
    fillRect(frame, field, mix(t.overlay, t.bg, 0.5))
    Input.Root(
      frame,
      {
        id: `prompt:${s.title}`,
        label: s.title,
        agent: s.secret ? "secret" : undefined,
        autoFocus: true,
        value: s.value,
        placeholder: s.placeholder,
        theme: { surface: { bg: toHex(mix(t.overlay, t.bg, 0.5)), fg: toHex(t.text) }, muted: { fg: toHex(t.faint) } },
        onValueChange: (v) => {
          s.value = v
        },
        onSubmit: (v) => {
          this.state = undefined
          s.onSubmit(v.trim())
          frame.redraw()
        },
      },
      (root) => Input.Field(root, field),
    )
    put(frame, inner.x, inner.y + inner.rows - 1, "Enter accept · Esc cancel", t.faint, t.overlay)
  }
}

export type Field =
  | { kind: "choice"; label: string; value: () => string; options: () => string[]; set: (v: string) => void; hint?: string }
  | { kind: "number"; label: string; value: () => number | undefined; set: (v: number | undefined) => void; hint?: string; min?: number }
  | { kind: "text"; label: string; value: () => string; set: (v: string) => void; hint?: string; placeholder?: string }
  | { kind: "toggle"; label: string; value: () => boolean; set: (v: boolean) => void; hint?: string }
  | { kind: "action"; label: string; run: () => void; hint?: string; accent?: boolean }

export class Form {
  index = 0
  readonly id: string
  constructor(id: string) {
    this.id = id
  }

  keys(key: Key, fields: Field[], prompt: Prompt): boolean {
    const f = fields[this.index]
    if (key.name === "up" || matchesShortcut(key, "k")) this.index = (this.index + fields.length - 1) % fields.length
    else if (key.name === "down" || matchesShortcut(key, "j") || key.name === "tab") this.index = (this.index + 1) % fields.length
    else if (!f) return false
    else if (key.name === "left" || key.name === "right") {
      const step = key.name === "left" ? -1 : 1
      if (f.kind === "choice") {
        const opts = f.options()
        const i = opts.indexOf(f.value())
        f.set(opts[(i + step + opts.length) % opts.length] as string)
      } else if (f.kind === "toggle") f.set(!f.value())
      else if (f.kind === "number") f.set(Math.max(f.min ?? 0, (f.value() ?? 0) + step))
      else return false
    } else if (key.name === "enter" || (key.name === "char" && key.text === " ")) {
      if (f.kind === "toggle") f.set(!f.value())
      else if (f.kind === "action") f.run()
      else if (f.kind === "choice") {
        const opts = f.options()
        f.set(opts[(opts.indexOf(f.value()) + 1) % opts.length] as string)
      } else if (key.name === "enter") {
        prompt.open({
          title: f.label,
          label: f.hint,
          value: f.kind === "number" ? String(f.value() ?? "") : f.value(),
          placeholder: f.kind === "text" ? f.placeholder : undefined,
          onSubmit: (v) => {
            if (f.kind === "number") {
              const n = v === "" ? undefined : Number(v)
              if (n === undefined || Number.isFinite(n)) f.set(n)
            } else f.set(v)
          },
        })
      }
    } else return false
    return true
  }

  draw(frame: Frame, r: Rect, ui: UiState, fields: Field[], bg: number): void {
    const t = ui.theme
    // Action rows draw "› " before their label: count it.
    const labelW = Math.min(24, Math.max(...fields.map((f) => widthOf(f.label) + (f.kind === "action" ? 2 : 0))) + 2)
    const gy = Math.round(ui.anim(frame, `${this.id}:form`, this.index, 420, 34))
    fields.forEach((f, i) => {
      const y = r.y + i
      if (y >= r.y + r.rows) return
      const sel = i === this.index
      const rowBg = i === gy ? t.sel : bg
      fillRect(frame, { x: r.x, y, columns: r.columns, rows: 1 }, rowBg)
      if (i === gy) put(frame, r.x, y, "▍", t.accent, rowBg)
      if (f.kind === "action") {
        put(frame, r.x + 2, y, `${f.accent ? "▶" : "›"} ${f.label}`, f.accent ? t.accent : t.text, rowBg, { bold: true })
        if (f.hint) put(frame, r.x + labelW + 3, y, truncate(f.hint, r.columns - labelW - 4), t.faint, rowBg)
        return
      }
      put(frame, r.x + 2, y, f.label, sel ? t.text : t.muted, rowBg, { bold: sel })
      const vx = r.x + labelW + 2
      let value = ""
      if (f.kind === "choice") value = `‹ ${f.value()} ›`
      else if (f.kind === "toggle") value = f.value() ? "● on" : "○ off"
      else if (f.kind === "number") value = f.value() === undefined ? "-" : String(f.value())
      else value = f.value() || (f.placeholder ? f.placeholder : "-")
      const valueColor = f.kind === "toggle" ? (f.value() ? t.good : t.faint) : f.kind === "text" && !f.value() ? t.faint : t.text
      const end = put(frame, vx, y, truncate(value, r.columns - labelW - 4), valueColor, rowBg, { bold: sel && f.kind !== "text" })
      if (sel && f.hint) put(frame, end + 2, y, truncate(f.hint, Math.max(0, r.x + r.columns - end - 3)), t.faint, rowBg)
    })
  }
}
