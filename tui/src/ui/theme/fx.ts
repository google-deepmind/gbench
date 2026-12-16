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

// Drawing effects on top of tui's cells: gradient text, sub-cell gradient bars,
// shimmer, the indeterminate wave, the prism rule and spinners. Everything is a
// pure function of (state, time), so a frame is reproducible in tests.

import { setCell, text, widthOf, type Frame, type Rect } from "tui"
import { along, mix, toHex, type Rgb } from "./theme.ts"

export const SPIN = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"
export const PULSE = "●◉●○"
export const EIGHTHS = [" ", "▏", "▎", "▍", "▌", "▋", "▊", "▉", "█"]

/** A style with explicit fg/bg ints (bg is required so text never punches holes). */
export function rgbStyle(frame: Frame, fg: Rgb, bg: Rgb, extra: { bold?: boolean; italic?: boolean; underline?: boolean; dim?: boolean } = {}): number {
  return frame.styles.style({ fg: toHex(fg), bg: toHex(bg), ...extra })
}

/** Writes text in one colour on a known background. Returns the column after it. */
export function put(frame: Frame, x: number, y: number, s: string, fg: Rgb, bg: Rgb, extra: { bold?: boolean; italic?: boolean; underline?: boolean; dim?: boolean } = {}, clip?: Rect): number {
  return text(frame, x, y, s, rgbStyle(frame, fg, bg, extra), clip)
}

/** Fills a rect with a background colour. */
export function fillRect(frame: Frame, r: Rect, bg: Rgb): void {
  const style = rgbStyle(frame, bg, bg)
  for (let y = r.y; y < r.y + r.rows; y++) for (let x = r.x; x < r.x + r.columns; x++) setCell(frame.cells, x, y, 32, style)
}

/** Text with a horizontal gradient; `phase` shifts it (animate with time). */
export function gradText(frame: Frame, x: number, y: number, s: string, stops: readonly Rgb[], bg: Rgb, opts: { phase?: number; bold?: boolean; cyclic?: boolean; span?: number; clip?: Rect } = {}): number {
  const chars = Array.from(s)
  const span = opts.span ?? Math.max(1, chars.length - 1)
  let cx = x
  chars.forEach((ch, i) => {
    if (opts.clip && (cx < opts.clip.x || cx >= opts.clip.x + opts.clip.columns)) {
      cx += widthOf(ch)
      return
    }
    const c = along(stops, i / span + (opts.phase ?? 0), opts.cyclic ?? false)
    cx = text(frame, cx, y, ch, rgbStyle(frame, c, bg, { bold: opts.bold }))
  })
  return cx
}

/** A diagonal shimmer over 2D text art (the GBENCH wordmark). */
export function shimmerArt(frame: Frame, x: number, y: number, lines: readonly string[], stops: readonly Rgb[], bg: Rgb, time: number, reveal = 1): void {
  const width = Math.max(...lines.map((l) => Array.from(l).length))
  const sweep = ((time / 2600) % 1.6) - 0.3 // a highlight crossing every 2.6 s
  lines.forEach((line, row) => {
    Array.from(line).forEach((ch, col) => {
      if (ch === " ") return
      const u = (col + row * 1.5) / (width + lines.length * 1.5)
      if (u > reveal) return
      let c = along(stops, u * 0.85 + time / 9000, true)
      const d = Math.abs(u - sweep)
      if (d < 0.08) c = mix(c, 0xffffff, (1 - d / 0.08) * 0.55)
      const edge = reveal - u
      if (edge < 0.06) c = mix(bg, mix(c, 0xffffff, 0.6), edge / 0.06)
      setCell(frame.cells, x + col, y + row, ch.codePointAt(0) ?? 32, rgbStyle(frame, c, bg))
    })
  })
}

/** A horizontal bar 0..1 with eighth-of-a-cell precision and a gradient fill. */
export function gradBar(frame: Frame, r: Rect, frac: number, stops: readonly Rgb[], track: Rgb, bg: Rgb): void {
  const f = Math.max(0, Math.min(1, frac))
  const total = f * r.columns
  const full = Math.floor(total)
  const part = Math.round((total - full) * 8)
  for (let i = 0; i < r.columns; i++) {
    const c = along(stops, r.columns <= 1 ? 1 : i / (r.columns - 1))
    let glyph = "█"
    let fg = c
    let cellBg = bg
    if (i < full) {
      glyph = "█"
    } else if (i === full && part > 0) {
      glyph = EIGHTHS[part] as string
      cellBg = track
    } else {
      glyph = "━"
      fg = track
    }
    for (let y = r.y; y < r.y + r.rows; y++) setCell(frame.cells, r.x + i, y, glyph.codePointAt(0) ?? 32, rgbStyle(frame, fg, cellBg))
  }
}

/** Indeterminate progress: a soft wave travelling along the track. */
export function waveBar(frame: Frame, r: Rect, stops: readonly Rgb[], track: Rgb, bg: Rgb, time: number): void {
  const head = ((time / 1400) % 1) * (r.columns + 16) - 8
  for (let i = 0; i < r.columns; i++) {
    const d = Math.abs(i - head)
    const a = Math.max(0, 1 - d / 8)
    const c = mix(track, along(stops, i / Math.max(1, r.columns - 1)), a)
    const glyph = a > 0.75 ? "█" : a > 0.45 ? "▓" : a > 0.2 ? "▒" : a > 0.02 ? "░" : "━"
    for (let y = r.y; y < r.y + r.rows; y++) setCell(frame.cells, r.x + i, y, glyph.codePointAt(0) ?? 32, rgbStyle(frame, a > 0.02 ? c : track, bg))
  }
}

/** A thin gradient rule that drifts slowly. */
export function prismRule(frame: Frame, x: number, y: number, width: number, stops: readonly Rgb[], bg: Rgb, time: number, glyph = "─"): void {
  for (let i = 0; i < width; i++) {
    const c = along(stops, i / Math.max(1, width) + time / 12000, true)
    const fade = Math.min(1, Math.min(i, width - 1 - i) / 6)
    setCell(frame.cells, x + i, y, glyph.codePointAt(0) ?? 32, rgbStyle(frame, mix(bg, c, 0.35 + 0.65 * fade), bg))
  }
}

export function spinner(time: number, frames = SPIN, ms = 80): string {
  return frames[Math.floor(time / ms) % frames.length] as string
}

/** 0..1 breathing value (for pulses and glows). */
export function breathe(time: number, period = 1600): number {
  return 0.5 - 0.5 * Math.cos((time / period) * Math.PI * 2)
}

/** A pill: ` LABEL ` on a coloured background with readable text. */
export function pill(frame: Frame, x: number, y: number, label: string, bg: Rgb, fg: Rgb, surface: Rgb): number {
  let cx = put(frame, x, y, "▐", bg, surface)
  cx = put(frame, cx, y, label, fg, bg, { bold: true })
  return put(frame, cx, y, "▌", bg, surface)
}

/** A rounded panel: fills, draws a hairline border and an optional title. Returns the inner rect. */
export function panel(frame: Frame, r: Rect, bg: Rgb, border: Rgb, title?: string, titleColor?: Rgb, accent?: Rgb): Rect {
  if (r.columns < 4 || r.rows < 2) return { x: r.x, y: r.y, columns: 0, rows: 0 }
  fillRect(frame, r, bg)
  const st = rgbStyle(frame, border, bg)
  const right = r.x + r.columns - 1
  const bottom = r.y + r.rows - 1
  setCell(frame.cells, r.x, r.y, "╭".codePointAt(0) ?? 32, st)
  setCell(frame.cells, right, r.y, "╮".codePointAt(0) ?? 32, st)
  setCell(frame.cells, r.x, bottom, "╰".codePointAt(0) ?? 32, st)
  setCell(frame.cells, right, bottom, "╯".codePointAt(0) ?? 32, st)
  for (let x = r.x + 1; x < right; x++) {
    setCell(frame.cells, x, r.y, 0x2500, st)
    setCell(frame.cells, x, bottom, 0x2500, st)
  }
  for (let y = r.y + 1; y < bottom; y++) {
    setCell(frame.cells, r.x, y, 0x2502, st)
    setCell(frame.cells, right, y, 0x2502, st)
  }
  if (title) {
    let cx = r.x + 2
    if (accent !== undefined) cx = put(frame, cx, r.y, "● ", accent, bg)
    put(frame, cx, r.y, ` ${title} `.slice(accent !== undefined ? 1 : 0), titleColor ?? border, bg, { bold: true }, { x: r.x, y: r.y, columns: r.columns - 2, rows: 1 })
  }
  return { x: r.x + 2, y: r.y + 1, columns: Math.max(0, r.columns - 4), rows: Math.max(0, r.rows - 2) }
}

/** Sparkline drawn with ▁▂▃▄▅▆▇█ in a gradient by height. */
export function gradSpark(frame: Frame, x: number, y: number, values: readonly number[], width: number, stops: readonly Rgb[], bg: Rgb, min?: number, max?: number): void {
  const vs = values.slice(-width)
  if (!vs.length) return
  const lo = min ?? Math.min(...vs)
  const hi = max ?? Math.max(...vs)
  const blocks = "▁▂▃▄▅▆▇█"
  vs.forEach((v, i) => {
    const t = hi === lo ? 0.5 : (v - lo) / (hi - lo)
    const ch = blocks[Math.max(0, Math.min(7, Math.round(t * 7)))] as string
    put(frame, x + width - vs.length + i, y, ch, along(stops, t), bg)
  })
}

/** 262144 → "262,144" without Intl (native builds may lack ICU). */
export function thousands(n: number | undefined): string {
  if (n === undefined) return "?"
  const [i, d] = String(Math.round(n * 100) / 100).split(".")
  return `${(i ?? "").replace(/\B(?=(\d{3})+(?!\d))/g, ",")}${d ? `.${d}` : ""}`
}
