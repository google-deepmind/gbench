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

// The frame around every screen: header (brand, breadcrumbs, live run pill),
// footer (key hints, telemetry) and toasts.

import { truncate, widthOf, type Frame, type Rect } from "tui"
import { fraction } from "../../gbench/progress.ts"
import type { HelpEntry, UiState } from "../state.ts"
import { breathe, fillRect, gradBar, gradText, pill, put, spinner } from "../theme/fx.ts"
import { memColor, mix, type Rgb } from "../theme/theme.ts"
import { LOGO_MARK, ORG, PRODUCT } from "../theme/brand.ts"

export function drawHeader(frame: Frame, r: Rect, ui: UiState): void {
  const t = ui.theme
  fillRect(frame, r, t.bg)
  // Brand: mark · gBench · Google DeepMind, then a thin divider and the breadcrumbs.
  let x = LOGO_MARK ? put(frame, r.x + 2, r.y, LOGO_MARK, t.accent, t.bg, { bold: true }) + 1 : r.x + 2
  x = put(frame, x, r.y, PRODUCT, t.text, t.bg, { bold: true })
  const brandEnd = r.columns >= 100 ? put(frame, put(frame, x + 1, r.y, "·", t.faint, t.bg) + 1, r.y, ORG, t.muted, t.bg) : x
  x = put(frame, brandEnd + 2, r.y, "│", t.ruleDim, t.bg)
  const crumbs = ui.stack.map((s) => s.title).filter(Boolean)
  crumbs.forEach((c, i) => {
    const last = i === crumbs.length - 1
    x = put(frame, x, r.y, i === 0 ? " " : " › ", t.faint, t.bg)
    x = put(frame, x, r.y, c, last ? t.text : t.muted, t.bg, { bold: last })
  })
  // Right side: a live run.
  const live = ui.liveRun
  let right = r.x + r.columns - 1
  if (live && !live.finished) {
    const f = fraction(live.progress)
    const label = ` ${spinner(frame.time)} ${live.endpoint} · ${live.progress.suite ?? live.kind} ${f === undefined ? "" : `${Math.floor(f * 100)}%`} `
    right -= widthOf(label) + 2
    pill(frame, right, r.y, label, mix(t.bg, t.info, 0.35 + 0.25 * (ui.reduced ? 1 : breathe(frame.time))), t.text, t.bg)
    ui.ambient()
  }
  // A hairline rule, lit in the accent under the brand only.
  put(frame, r.x, r.y + 1, "─".repeat(Math.max(0, r.columns)), t.ruleDim, t.bg)
  const lit = Math.max(0, brandEnd - r.x + 2)
  for (let i = 0; i < lit; i++) put(frame, r.x + i, r.y + 1, "─", mix(t.accent, t.ruleDim, (i / lit) ** 1.6), t.bg)
}

/** A key drawn as a small keycap: ` r ` on a raised cell. Returns the x after it. */
function keycap(frame: Frame, x: number, y: number, key: string, t: UiState["theme"]): number {
  return put(frame, x, y, ` ${key} `, t.text, mix(t.bg, t.rule, 0.85), { bold: true })
}

export function drawFooter(frame: Frame, r: Rect, ui: UiState, help: HelpEntry[]): void {
  const t = ui.theme
  fillRect(frame, r, t.bg)
  // Telemetry (right): gBench version · RAM.
  const mem = ui.memHistory[ui.memHistory.length - 1] ?? 0
  const memLabel = `RAM ${Math.round(mem * 100)}%`
  const barW = 8
  const g = ui.gbench ? `gbench ${ui.gbench.capabilities.version}` : ui.gbenchError ? "gbench missing" : "gbench …"
  const telemetryW = widthOf(g) + 3 + widthOf(memLabel) + 1 + barW + 1
  let x = r.x + 1
  for (const h of help) {
    const w = widthOf(h.keys) + 2 + 1 + widthOf(h.label) + 2
    if (x + w > r.x + r.columns - telemetryW - 2) break
    x = keycap(frame, x, r.y, h.keys, t)
    x = put(frame, x + 1, r.y, h.label, t.muted, t.bg)
    x += 2
  }
  let rx = r.x + r.columns - telemetryW
  rx = put(frame, rx, r.y, g, ui.gbenchError ? t.bad : t.faint, t.bg)
  rx = put(frame, rx + 1, r.y, "·", t.ruleDim, t.bg)
  rx = put(frame, rx + 1, r.y, memLabel, t.faint, t.bg)
  gradBar(frame, { x: rx + 1, y: r.y, columns: barW, rows: 1 }, mem, [t.good, memColor(t, mem)], t.ruleDim, t.bg)
}

const KIND_ICON = { info: "ℹ", good: "✓", warn: "!", bad: "✗" } as const

export function drawToasts(frame: Frame, area: Rect, ui: UiState): void {
  const t = ui.theme
  const now = Date.now()
  let y = area.y + 1
  for (const toast of ui.toasts) {
    const color: Rgb = toast.kind === "good" ? t.good : toast.kind === "warn" ? t.warn : toast.kind === "bad" ? t.bad : t.info
    const msg = truncate(toast.text, Math.min(60, area.columns - 10))
    const w = widthOf(msg) + 6
    const age = now - toast.at
    // Slide in from the right, slide out at the end of its life.
    const enter = ui.reduced ? 1 : Math.min(1, age / 220)
    const leave = ui.reduced ? 1 : Math.min(1, (toast.ttl - age) / 260)
    const k = Math.max(0, Math.min(enter, leave))
    const x = area.x + area.columns - Math.round(w * (1 - (1 - k) ** 3)) - 1
    const bg = t.overlay
    fillRect(frame, { x, y, columns: w, rows: 1 }, bg)
    put(frame, x, y, "▌", color, bg)
    put(frame, x + 2, y, KIND_ICON[toast.kind], color, bg, { bold: true })
    put(frame, x + 4, y, msg, t.text, bg)
    y += 2
    if (k < 1) frame.animate()
  }
}

/** Title line used at the top of a screen body: big label + gradient underline. */
export function sectionTitle(frame: Frame, x: number, y: number, title: string, ui: UiState, bg: Rgb, subtitle?: string): void {
  const t = ui.theme
  const end = gradText(frame, x, y, title, t.gradient, bg, { bold: true })
  if (subtitle) put(frame, end + 2, y, subtitle, t.faint, bg)
}
