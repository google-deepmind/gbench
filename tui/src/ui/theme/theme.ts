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

// UI theme: gbench-tui's 17 palettes, evolved for truecolor. Surfaces and
// semantic colors come from each palette's refined web hex set; gradients are
// continuous (interpolated between the palette's stops) instead of 10 xterm steps.

import { defaultTheme, type StyleInput, type Theme } from "tui"
import { PALETTES, THEME_ORDER, type ThemeName } from "./palettes.ts"

export type Rgb = number

export function hex(c: string): Rgb {
  return Number.parseInt(c.replace("#", ""), 16) & 0xffffff
}

export function toHex(c: Rgb): `#${string}` {
  return `#${(c & 0xffffff).toString(16).padStart(6, "0")}`
}

export function mix(a: Rgb, b: Rgb, t: number): Rgb {
  const s = t <= 0 ? 0 : t >= 1 ? 1 : t
  const r = (a >> 16) & 255
  const g = (a >> 8) & 255
  const bl = a & 255
  return (Math.round(r + (((b >> 16) & 255) - r) * s) << 16) | (Math.round(g + (((b >> 8) & 255) - g) * s) << 8) | Math.round(bl + ((b & 255) - bl) * s)
}

/** Continuous colour along stops, t in 0..1 (wraps when `cyclic`). */
export function along(stops: readonly Rgb[], t: number, cyclic = false): Rgb {
  if (stops.length === 0) return 0xffffff
  if (stops.length === 1) return stops[0] as Rgb
  let u = cyclic ? ((t % 1) + 1) % 1 : Math.max(0, Math.min(1, t))
  const segs = cyclic ? stops.length : stops.length - 1
  u *= segs
  const i = Math.min(segs - 1, Math.floor(u))
  const a = stops[i % stops.length] as Rgb
  const b = stops[(i + 1) % stops.length] as Rgb
  return mix(a, b, u - i)
}

export function luminance(c: Rgb): number {
  const ch = (v: number) => {
    const s = v / 255
    return s <= 0.03928 ? s / 12.92 : ((s + 0.055) / 1.055) ** 2.4
  }
  return 0.2126 * ch((c >> 16) & 255) + 0.7152 * ch((c >> 8) & 255) + 0.0722 * ch(c & 255)
}

export function contrast(a: Rgb, b: Rgb): number {
  const [hi, lo] = [luminance(a), luminance(b)].sort((x, y) => y - x) as [number, number]
  return (hi + 0.05) / (lo + 0.05)
}

/** Lifts or darkens `fg` until it reads on `bg` (WCAG ratio ≥ min). */
export function readable(fg: Rgb, bg: Rgb, min = 4.5): Rgb {
  if (contrast(fg, bg) >= min) return fg
  const towards = luminance(bg) < 0.4 ? 0xffffff : 0x000000
  for (let t = 0.1; t <= 1; t += 0.1) {
    const c = mix(fg, towards, t)
    if (contrast(c, bg) >= min) return c
  }
  return towards
}

export interface UiTheme {
  name: ThemeName
  label: string
  desc: string
  // surfaces
  bg: Rgb
  raised: Rgb
  overlay: Rgb
  rule: Rgb
  ruleDim: Rgb
  // text
  text: Rgb
  soft: Rgb
  muted: Rgb
  faint: Rgb
  // accents and status
  accent: Rgb
  accent2: Rgb
  accent3: Rgb
  good: Rgb
  info: Rgb
  warn: Rgb
  bad: Rgb
  sel: Rgb
  // gradients
  gradient: Rgb[]
  brand: Rgb[]
  wave: Rgb[]
  pillars: Rgb[]
  menu: Rgb[]
  /** Theme for tui's built-in components. */
  tui: Theme
}

export function buildTheme(name: ThemeName): UiTheme {
  const p = PALETTES[name]
  const w = p.web
  const bg = hex(w.bg ?? "#0b0e17")
  const raised = hex(w.card ?? "#121726")
  const overlay = mix(hex(w.card2 ?? "#171d30"), 0xffffff, 0.04)
  const text = hex(w.ink ?? "#eef2ff")
  const muted = readable(hex(w.muted ?? "#94a3c8"), raised, 4.5)
  const accent = readable(hex(w.accent1 ?? "#4f7cff"), bg, 3.2)
  const sel = mix(raised, accent, 0.22)
  const t: UiTheme = {
    name,
    label: p.label,
    desc: p.desc,
    bg,
    raised,
    overlay,
    rule: hex(w.rule ?? "#27314f"),
    ruleDim: mix(bg, hex(w.rule ?? "#27314f"), 0.6),
    text,
    soft: mix(text, muted, 0.35),
    muted,
    faint: mix(muted, raised, 0.45),
    accent,
    accent2: readable(hex(w.accent2 ?? "#a855f7"), bg, 3.2),
    accent3: readable(hex(w.accent3 ?? "#f472b6"), bg, 3.2),
    good: readable(hex(w.good ?? "#34d399"), raised, 3.2),
    info: readable(hex(w.mid ?? "#38bdf8"), raised, 3.2),
    warn: readable(hex(w.warn ?? "#fbbf24"), raised, 3.2),
    bad: readable(hex(w.bad ?? "#f87171"), raised, 3.2),
    sel,
    gradient: p.gradient.map(hex),
    brand: p.brand_grad.map(hex),
    wave: p.wave_grad.map(hex),
    pillars: p.pillar_colors.map(hex),
    menu: p.menu_colors.map(hex),
    tui: defaultTheme,
  }
  const st = (fg: Rgb, extra: StyleInput = {}): StyleInput => ({ fg: toHex(fg), ...extra })
  t.tui = {
    ...defaultTheme,
    primary: st(t.accent, { bold: true }),
    success: st(t.good, { bold: true }),
    destructive: st(t.bad, { bold: true }),
    warning: st(t.warn, { bold: true }),
    info: st(t.info),
    muted: st(t.muted),
    heading: st(t.text, { bold: true }),
    border: st(t.rule),
    focusBorder: st(t.accent),
    highlight: { bg: toHex(t.sel), fg: toHex(readable(t.text, t.sel, 7)) },
    selected: st(t.accent, { bold: true }),
    selection: { bg: toHex(mix(t.sel, t.accent, 0.3)), fg: toHex(t.text) },
    hover: { bg: toHex(mix(t.raised, t.accent, 0.1)) },
    active: st(t.accent2, { bold: true }),
    code: st(t.accent3),
    link: st(t.info, { underline: true }),
    match: st(t.warn, { bold: true }),
    disabled: st(t.faint),
    surface: { bg: toHex(t.raised), fg: toHex(t.text) },
  }
  return t
}

export function themeNames(): readonly ThemeName[] {
  return THEME_ORDER
}

export function isThemeName(n: string): n is ThemeName {
  return (THEME_ORDER as readonly string[]).includes(n)
}

/** Score → colour, same bands as gbench-tui (≥88 good … <35 bad). */
export function scoreColor(t: UiTheme, v: number | null | undefined): Rgb {
  if (v === null || v === undefined) return t.faint
  if (v >= 88) return t.good
  if (v >= 72) return t.info
  if (v >= 55) return t.accent2
  if (v >= 35) return t.warn
  return t.bad
}

export function statusColor(t: UiTheme, status: string): Rgb {
  if (/^(ok|done|success|pass|passed)$/i.test(status)) return t.good
  if (/running|queued|starting|collecting|server/i.test(status)) return t.info
  if (/pending|approval|warn|verdict/i.test(status)) return t.warn
  if (/cancel|denied|archived/i.test(status)) return t.muted
  return t.bad
}

/** Memory pressure 0..1 → colour. */
export function memColor(t: UiTheme, frac: number): Rgb {
  return frac < 0.6 ? t.good : frac < 0.8 ? t.warn : t.bad
}

/** The theme as CSS colours (HTML report). */
export function webColors(name: string) {
  const t = buildTheme(isThemeName(name) ? name : "gdm")
  return { bg: toHex(t.bg), card: toHex(t.raised), ink: toHex(t.text), muted: toHex(t.muted), rule: toHex(t.rule), accent: toHex(t.accent), good: toHex(t.good), warn: toHex(t.warn), bad: toHex(t.bad), gradient: t.gradient.map(toHex) }
}
