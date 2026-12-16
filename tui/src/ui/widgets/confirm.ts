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

// One confirmation dialog for every destructive action (remove an endpoint,
// delete a run folder, cancel a run): centered, says what is lost, and the
// safe choice is focused. ←→/Tab move, Enter picks, y confirms, n/Esc cancel.

import { center, truncate, widthOf, wrap, type Frame, type Key, type Rect } from "tui"
import type { UiState } from "../state.ts"
import { fillRect, panel, put } from "../theme/fx.ts"
import { mix, readable } from "../theme/theme.ts"

export interface ConfirmState {
  /** A question: "Delete this run?" */
  title: string
  /** What it acts on and what is lost (one paragraph per entry). */
  body: string[]
  /** The confirming verb: "Delete", "Remove", "Cancel run". */
  confirm: string
  /** The safe choice (default "Keep"). */
  cancel?: string
  /** Red confirm button and border: the action cannot be undone. */
  danger?: boolean
  onConfirm: () => void
  onCancel?: () => void
}

export class Confirm {
  state?: ConfirmState
  /** 0 = cancel (the default, safe), 1 = confirm. */
  focus = 0

  open(s: ConfirmState): void {
    this.state = s
    this.focus = 0
  }

  get active(): boolean {
    return this.state !== undefined
  }

  private close(confirmed: boolean): void {
    const s = this.state
    this.state = undefined
    if (!s) return
    if (confirmed) s.onConfirm()
    else s.onCancel?.()
  }

  /** While open, every key belongs to the dialog. */
  keys(key: Key): boolean {
    if (!this.state) return false
    const ch = key.name === "char" ? key.text : undefined
    if (key.name === "escape" || ch === "n" || ch === "q") this.close(false)
    else if (ch === "y") this.close(true)
    else if (key.name === "enter" || ch === " ") this.close(this.focus === 1)
    else if (key.name === "left" || key.name === "right" || key.name === "tab" || ch === "h" || ch === "l") this.focus = this.focus ? 0 : 1
    return true
  }

  draw(frame: Frame, area: Rect, ui: UiState): void {
    const s = this.state
    if (!s) return
    const t = ui.theme
    const w = Math.min(64, Math.max(40, area.columns - 8))
    const textW = w - 4
    const lines = s.body.flatMap((p, i) => [...(i ? [""] : []), ...wrap(p, textW)])
    const h = Math.min(area.rows - 2, lines.length + 5)
    const r = center(area, w, h)
    const edge = s.danger ? t.bad : t.accent
    // Shadow, then the card.
    fillRect(frame, { x: r.x + 1, y: r.y + 1, columns: r.columns, rows: r.rows }, mix(t.bg, 0x000000, 0.5))
    const inner = panel(frame, r, t.overlay, edge, s.title, t.text, edge)
    let y = inner.y + 1
    for (const l of lines) {
      if (y >= inner.y + inner.rows - 2) break
      put(frame, inner.x + 1, y++, truncate(l, textW), t.soft, t.overlay)
    }
    // Buttons, right-aligned: [ Keep ]  [ Delete ]. The focused one is filled.
    const by = inner.y + inner.rows - 1
    // Each button says its key, so nobody has to guess which one Enter picks.
    const labels = [`${s.cancel ?? "Keep"} (n)`, `${s.confirm} (y)`]
    const widths = labels.map((l) => widthOf(l) + 4)
    const start = inner.x + inner.columns - widths[0]! - widths[1]! - 2
    let bx = start
    labels.forEach((label, i) => {
      const focused = this.focus === i
      const fill = i === 1 ? edge : t.accent
      const bg = focused ? fill : mix(t.overlay, t.rule, 0.6)
      const fg = focused ? readable(t.bg, bg, 4.5) : i === 1 ? edge : t.text
      put(frame, bx, by, `  ${label}  `, fg, bg, { bold: focused })
      bx += widths[i]! + 2
    })
    put(frame, inner.x + 1, by, truncate("←→ choose · Enter", Math.max(0, start - inner.x - 3)), t.faint, t.overlay)
  }
}
