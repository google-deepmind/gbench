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

// Leaderboard: each model's latest valid score per suite, in two views (v).
// Charts: a ranking in bars (←→ ranks by the mean or by one suite) and the
// selected model's pillars as columns and its runs over time. Table: a ranked
// table (mean bar, heat cells per suite, ←→ scrolls suites) and the selected
// model's card: every suite as a bar, its pillars and the run each comes from.

import { truncate, widthOf, type Frame, type Rect } from "tui"
import { buildLeaderboard, type Leaderboard, type LeaderRow } from "../../core/leaderboard.ts"
import type { RunSummary } from "../../core/runs.ts"
import type { Screen, UiState } from "../state.ts"
import { openReport } from "../report.ts"
import { fillRect, gradBar, panel, pill, put } from "../theme/fx.ts"
import { mix, scoreColor, type Rgb } from "../theme/theme.ts"
import { sectionTitle } from "../widgets/chrome.ts"

const CELL = 9

function fmt(v: number | undefined): string {
  return v === undefined ? "-" : v.toFixed(1)
}

function shortDate(iso: string): string {
  const d = new Date(iso)
  return Number.isNaN(d.getTime()) ? iso.slice(0, 10) : `${String(d.getMonth() + 1).padStart(2, "0")}-${String(d.getDate()).padStart(2, "0")} ${String(d.getHours()).padStart(2, "0")}:${String(d.getMinutes()).padStart(2, "0")}`
}

function rankColor(ui: UiState, i: number): number {
  const t = ui.theme
  return i === 0 ? mix(t.warn, 0xffd700, 0.5) : i === 1 ? mix(t.muted, 0xffffff, 0.35) : i === 2 ? mix(t.warn, t.bad, 0.45) : t.faint
}

function drawTable(frame: Frame, r: Rect, ui: UiState, lb: Leaderboard, index: number, colOffset: number): number {
  const t = ui.theme
  const inner = panel(frame, r, t.raised, t.rule, `${lb.rows.length} model${lb.rows.length === 1 ? "" : "s"} · ${lb.suites.length} suite${lb.suites.length === 1 ? "" : "s"}`, t.text)
  const nameW = Math.min(34, Math.max(16, ...lb.rows.map((x) => widthOf(x.model))))
  const meanX = inner.x + 4 + nameW + 2
  const barW = 10
  const cellsX = meanX + 6 + barW + 2
  const fit = Math.max(0, Math.floor((inner.x + inner.columns - cellsX) / CELL))
  const off = Math.max(0, Math.min(colOffset, Math.max(0, lb.suites.length - fit)))
  const suites = lb.suites.slice(off, off + fit)
  // Header: two rows, so suite names get a full cell each.
  put(frame, inner.x, inner.y, "#", t.faint, t.raised, { bold: true })
  put(frame, inner.x + 4, inner.y, "MODEL", t.faint, t.raised, { bold: true })
  put(frame, meanX, inner.y, "MEAN", t.faint, t.raised, { bold: true })
  suites.forEach((s, i) => {
    const color = t.pillars[(off + i) % Math.max(1, t.pillars.length)] ?? t.accent
    const label = truncate(s, CELL - 1)
    put(frame, cellsX + i * CELL + Math.max(0, CELL - 1 - widthOf(label)), inner.y, label, color, t.raised, { bold: true })
  })
  if (off > 0) put(frame, cellsX - 2, inner.y, "‹", t.accent, t.raised, { bold: true })
  if (off + fit < lb.suites.length) put(frame, inner.x + inner.columns - 1, inner.y, "›", t.accent, t.raised, { bold: true })
  put(frame, inner.x, inner.y + 1, "─".repeat(inner.columns), t.ruleDim, t.raised)

  const rows = inner.rows - 2
  const first = Math.max(0, Math.min(index - rows + 1, lb.rows.length - rows))
  lb.rows.slice(Math.max(0, first), Math.max(0, first) + rows).forEach((row, k) => {
    const i = Math.max(0, first) + k
    const y = inner.y + 2 + k
    const on = i === index
    const bg = on ? t.sel : t.raised
    if (on) {
      fillRect(frame, { x: inner.x - 1, y, columns: inner.columns + 2, rows: 1 }, bg)
      put(frame, inner.x - 1, y, "▌", t.accent, bg)
    }
    put(frame, inner.x, y, String(i + 1).padStart(2), rankColor(ui, i), bg, { bold: i < 3 })
    const end = put(frame, inner.x + 4, y, truncate(row.model, nameW), on ? t.text : t.soft, bg, { bold: on })
    if (row.quant && end + 1 + widthOf(row.quant) <= inner.x + 4 + nameW) put(frame, end + 1, y, row.quant, t.accent2, bg)
    put(frame, meanX, y, fmt(row.mean).padStart(5), scoreColor(t, row.mean), bg, { bold: true })
    gradBar(frame, { x: meanX + 6, y, columns: barW, rows: 1 }, (row.mean ?? 0) / 100, [mix(scoreColor(t, row.mean), bg, 0.45), scoreColor(t, row.mean)], t.ruleDim, bg)
    suites.forEach((s, ci) => {
      const v = row.scores[s]
      const cx = cellsX + ci * CELL
      if (!v) {
        put(frame, cx + CELL - 3, y, "·", t.faint, bg)
        return
      }
      const c = scoreColor(t, v.value)
      // A partial run (gBench marks it not comparable with full ones) is drawn hollow.
      const partial = v.comparable === false
      const cellBg = partial ? bg : mix(bg, c, 0.2)
      fillRect(frame, { x: cx, y, columns: CELL - 1, rows: 1 }, cellBg)
      put(frame, cx + CELL - 1 - 6, y, v.value.toFixed(1).padStart(5), partial ? mix(c, bg, 0.25) : c, cellBg, { bold: !partial })
      if (partial) put(frame, cx, y, "◌", t.faint, cellBg)
    })
  })
  return off
}

function drawCard(frame: Frame, r: Rect, ui: UiState, row: LeaderRow, rank: number): void {
  const t = ui.theme
  const inner = panel(frame, r, t.raised, t.rule, row.model, t.text, rankColor(ui, rank))
  let y = inner.y
  let x = put(frame, inner.x, y, `#${rank + 1}`, rankColor(ui, rank), t.raised, { bold: true })
  if (row.quant) x = pill(frame, x + 2, y, row.quant, t.accent2, t.bg, t.raised)
  put(frame, x + 2, y, truncate(`${row.runs} run${row.runs === 1 ? "" : "s"} · last ${shortDate(row.lastRun)}`, inner.x + inner.columns - x - 2), t.muted, t.raised)
  y += 2
  // The mean, big enough to read at a glance.
  put(frame, inner.x, y, "MEAN", t.faint, t.raised, { bold: true })
  put(frame, inner.x + inner.columns - 6, y, fmt(row.mean).padStart(6), scoreColor(t, row.mean), t.raised, { bold: true })
  gradBar(frame, { x: inner.x + 6, y, columns: Math.max(4, inner.columns - 14), rows: 1 }, (row.mean ?? 0) / 100, t.gradient, t.ruleDim, t.raised)
  y += 2
  // Every suite, best first.
  const runs = new Map(ui.runs.list({ includeArchived: true }).map((x) => [x.id, x]))
  const entries = Object.entries(row.scores).sort((a, b) => b[1].value - a[1].value)
  const nameW = Math.min(22, Math.max(8, ...entries.map(([s]) => widthOf(s))))
  put(frame, inner.x, y++, "SUITES", t.faint, t.raised, { bold: true })
  for (const [suite, v] of entries) {
    if (y >= inner.y + inner.rows - (Object.keys(row.pillarMeans).length ? 3 : 0)) break
    const c = scoreColor(t, v.value)
    put(frame, inner.x, y, truncate(suite, nameW).padEnd(nameW), t.soft, t.raised)
    const barX = inner.x + nameW + 1
    const dateW = inner.columns >= 56 ? 12 : 0
    gradBar(frame, { x: barX, y, columns: Math.max(4, inner.columns - nameW - 8 - dateW), rows: 1 }, v.value / 100, [mix(c, t.raised, 0.4), c], t.ruleDim, t.raised)
    put(frame, inner.x + inner.columns - 6 - dateW, y, v.value.toFixed(1).padStart(6), c, t.raised, { bold: v.comparable !== false })
    if (dateW) {
      const started = runs.get(v.runId)?.started
      put(frame, inner.x + inner.columns - dateW + 1, y, started ? shortDate(started) : "", t.faint, t.raised)
    }
    y++
  }
  const pillars = Object.entries(row.pillarMeans).sort((a, b) => b[1] - a[1])
  if (pillars.length && y < inner.y + inner.rows - 1) {
    // By pillar, on the card's last row.
    let px = inner.x
    for (const [p, m] of pillars) {
      const label = `${p.toLowerCase()} ${m.toFixed(0)}`
      if (px + widthOf(label) + 2 > inner.x + inner.columns) break
      px = pill(frame, px, inner.y + inner.rows - 1, label, mix(t.raised, scoreColor(t, m), 0.35), t.text, t.raised) + 1
    }
  }
}

const keyOf = (r: Pick<LeaderRow, "model" | "quant">) => `${r.model.toLowerCase()}|${r.quant ?? ""}`

/** The models ranked by one metric: the mean, or one suite's score. */
export function rankBy(lb: Leaderboard, suite?: string): { row: LeaderRow; value: number }[] {
  return lb.rows
    .map((row) => ({ row, value: suite ? row.scores[suite]?.value : row.mean }))
    .filter((x): x is { row: LeaderRow; value: number } => x.value !== undefined)
    .sort((a, b) => b.value - a.value || a.row.model.localeCompare(b.row.model))
}

const V_EIGHTHS = " ▁▂▃▄▅▆▇█"

/** A vertical column 0..100 with eighth-of-a-cell precision, bottom at r.y + r.rows - 1. */
function column(frame: Frame, r: Rect, v: number, color: Rgb, track: Rgb, bg: Rgb): void {
  const total = Math.round((Math.max(0, Math.min(100, v)) / 100) * r.rows * 8)
  for (let k = 0; k < r.rows; k++) {
    const fill = Math.max(0, Math.min(8, total - k * 8))
    const y = r.y + r.rows - 1 - k
    // The empty part is drawn faintly, so the column shows its 0..100 scale.
    for (let x = r.x; x < r.x + r.columns; x++) put(frame, x, y, fill ? (V_EIGHTHS[fill] as string) : "░", fill ? color : track, fill && fill < 8 ? track : bg)
  }
}

/** Ranking: one bar per model, best first, an axis under them. */
function drawRanking(frame: Frame, r: Rect, ui: UiState, lb: Leaderboard, suite: string | undefined, selected: string): void {
  const t = ui.theme
  const ranked = rankBy(lb, suite)
  const inner = panel(frame, r, t.raised, t.rule, `Ranking · ${suite ?? "mean"}${lb.suites.length ? "  ←→" : ""}`, t.text, t.accent)
  if (!ranked.length) {
    put(frame, inner.x + 1, inner.y + 1, `No model has a ${suite ?? "mean"} score yet.`, t.muted, t.raised)
    return
  }
  const nameW = Math.min(32, Math.max(12, Math.floor(inner.columns * 0.42)), Math.max(12, ...ranked.map((x) => widthOf(x.row.model) + (x.row.quant ? widthOf(x.row.quant) + 1 : 0))))
  const barX = inner.x + 4 + nameW + 2
  const barW = Math.max(8, inner.x + inner.columns - barX - 7)
  const avail = inner.rows - 1
  // Thicker bars when there is room (up to 3 rows), one blank row between them.
  const barRows = 1
  const step = avail >= ranked.length * 2 ? barRows + 1 : 1
  const fit = Math.max(1, Math.floor(avail / step))
  const at = Math.max(0, ranked.findIndex((x) => keyOf(x.row) === selected))
  const first = Math.max(0, Math.min(at - fit + 1, ranked.length - fit))
  ranked.slice(first, first + fit).forEach(({ row, value }, k) => {
    const i = first + k
    const top = inner.y + k * step
    const h = step === 1 ? 1 : barRows
    const y = top + Math.floor((h - 1) / 2)
    const on = keyOf(row) === selected
    const bg = on ? t.sel : t.raised
    if (on) {
      fillRect(frame, { x: inner.x - 1, y: top, columns: inner.columns + 2, rows: h }, bg)
      for (let yy = top; yy < top + h; yy++) put(frame, inner.x - 1, yy, "▌", t.accent, bg)
    }
    put(frame, inner.x, y, String(i + 1).padStart(2), rankColor(ui, i), bg, { bold: i < 3 })
    const end = put(frame, inner.x + 4, y, truncate(row.model, nameW), on ? t.text : t.soft, bg, { bold: on })
    if (row.quant && end + 1 + widthOf(row.quant) <= inner.x + 4 + nameW) put(frame, end + 1, y, row.quant, t.accent2, bg)
    // One series, one hue: brighter toward the bar's end.
    gradBar(frame, { x: barX, y: top, columns: barW, rows: h }, value / 100, [mix(t.accent, bg, 0.55), t.accent], mix(t.ruleDim, bg, 0.4), bg)
    put(frame, barX + barW + 1, y, value.toFixed(1).padStart(5), t.text, bg, { bold: true })
  })
  // Axis: 0 · 25 · 50 · 75 · 100 right under the bars.
  const ay = Math.min(inner.y + inner.rows - 1, inner.y + Math.min(fit, ranked.length) * step + (step === 1 ? 0 : -1) + 1)
  // Only the ticks that fit without touching.
  for (const v of barW >= 30 ? [0, 25, 50, 75, 100] : barW >= 14 ? [0, 50, 100] : [0, 100]) {
    const x = barX + Math.round(((barW - 1) * v) / 100)
    const label = String(v)
    put(frame, Math.min(x - (v ? Math.floor(widthOf(label) / 2) : 0), barX + barW - widthOf(label)), ay, label, t.faint, t.raised)
  }
  if (first > 0) put(frame, inner.x + inner.columns - 1, inner.y, "↑", t.faint, t.raised)
  if (first + fit < ranked.length) put(frame, inner.x + inner.columns - 1, inner.y + inner.rows - 2, "↓", t.faint, t.raised)
}

/** For each suite, the best score and whose it is. */
function drawBest(frame: Frame, r: Rect, ui: UiState, lb: Leaderboard, selected: string): void {
  const t = ui.theme
  const inner = panel(frame, r, t.raised, t.rule, "Best per suite", t.text, t.accent2)
  const best = lb.suites
    .map((s) => ({ s, top: rankBy(lb, s)[0] }))
    .filter((x): x is { s: string; top: { row: LeaderRow; value: number } } => !!x.top)
    .sort((a, b) => b.top.value - a.top.value)
  const nameW = Math.min(22, Math.max(8, ...best.map((x) => widthOf(x.s))))
  const valX = inner.x + inner.columns - 6
  const modelW = Math.min(30, Math.max(10, Math.floor(inner.columns * 0.35)))
  const barX = inner.x + nameW + 1
  const barW = Math.max(4, valX - modelW - 2 - barX)
  best.slice(0, inner.rows).forEach(({ s, top }, i) => {
    const y = inner.y + i
    const mine = keyOf(top.row) === selected
    put(frame, inner.x, y, truncate(s, nameW), t.soft, t.raised)
    gradBar(frame, { x: barX, y, columns: barW, rows: 1 }, top.value / 100, [mix(t.accent2, t.raised, 0.55), t.accent2], mix(t.ruleDim, t.raised, 0.4), t.raised)
    put(frame, barX + barW + 1, y, truncate(top.row.model, modelW), mine ? t.text : t.muted, t.raised, { bold: mine })
    put(frame, valX, y, top.value.toFixed(1).padStart(6), t.text, t.raised, { bold: true })
  })
  if (best.length > inner.rows) put(frame, inner.x + inner.columns - 1, inner.y + inner.rows - 1, "↓", t.faint, t.raised)
}

/** The selected model: its pillars as columns, its runs over time. */
function drawProfile(frame: Frame, r: Rect, ui: UiState, row: LeaderRow, rank: number, runs: RunSummary[]): void {
  const t = ui.theme
  const inner = panel(frame, r, t.raised, t.rule, row.model, t.text, rankColor(ui, rank))
  let y = inner.y
  let x = put(frame, inner.x, y, `#${rank + 1}`, rankColor(ui, rank), t.raised, { bold: true })
  if (row.quant) x = pill(frame, x + 2, y, row.quant, t.accent2, t.bg, t.raised)
  put(frame, x + 2, y, truncate(`mean ${fmt(row.mean)} · ${Object.keys(row.scores).length} suite${Object.keys(row.scores).length === 1 ? "" : "s"} · ${row.runs} run${row.runs === 1 ? "" : "s"}`, inner.x + inner.columns - x - 2), t.muted, t.raised)
  y += 2
  const track = mix(t.ruleDim, t.raised, 0.55)
  // Pillars: one column each, value on top, short name under it.
  const pillars = Object.entries(row.pillarMeans).sort((a, b) => a[0].localeCompare(b[0]))
  const histRows = 6
  const colH = Math.max(3, Math.min(6, inner.rows - (y - inner.y) - 4 - histRows))
  if (pillars.length) {
    put(frame, inner.x, y++, "PILLARS", t.faint, t.raised, { bold: true })
    const slot = Math.max(6, Math.min(12, Math.floor(inner.columns / Math.max(1, pillars.length))))
    pillars.slice(0, Math.floor(inner.columns / slot)).forEach(([p, m], i) => {
      const cx = inner.x + i * slot
      const cw = Math.min(4, Math.max(2, slot - 4))
      // The value above its column, which spans the whole 0..100 scale.
      const label = m.toFixed(0)
      column(frame, { x: cx, y: y + 1, columns: cw, rows: colH }, m, t.accent, track, t.raised)
      put(frame, cx + Math.max(0, Math.floor((cw - widthOf(label)) / 2)), y, label, t.text, t.raised, { bold: true })
      const word = (p.split(/[\s&]+/).find(Boolean) ?? p).toLowerCase()
      put(frame, cx, y + colH + 1, truncate(word, slot - 1), t.muted, t.raised)
    })
    y += colH + 3
  } else {
    put(frame, inner.x, y, "no pillar for these suites", t.faint, t.raised)
    y += 2
  }
  // History: each scored run of this model, oldest left.
  const mine = runs
    .filter((x) => keyOf(x) === keyOf(row) && x.meanPct !== undefined && x.kind !== "preflight")
    .sort((a, b) => a.started.localeCompare(b.started))
  const hRows = Math.max(2, Math.min(4, inner.y + inner.rows - y - 3))
  if (y + hRows + 2 > inner.y + inner.rows) return
  const fit = Math.max(1, Math.floor((inner.columns - 4) / 2))
  const shown = mine.slice(-fit)
  // Wider columns when there are few runs.
  const cw = Math.max(1, Math.min(2, Math.floor((inner.columns - 4) / Math.max(1, shown.length)) - 1))
  put(frame, inner.x, y++, `RUNS OVER TIME${mine.length > shown.length ? ` · last ${shown.length}` : ""}`, t.faint, t.raised, { bold: true })
  if (!shown.length) {
    put(frame, inner.x, y, "no scored run", t.faint, t.raised)
    return
  }
  put(frame, inner.x, y, "100", t.faint, t.raised)
  put(frame, inner.x + 2, y + hRows - 1, "0", t.faint, t.raised)
  shown.forEach((run, i) => {
    const v = run.meanPct as number
    const partial = run.scores.some((s) => s.comparable === false)
    column(frame, { x: inner.x + 4 + i * (cw + 1), y, columns: cw, rows: hRows }, v, partial ? mix(t.accent, t.raised, 0.45) : t.accent, track, t.raised)
  })
  y += hRows
  const last = shown[shown.length - 1] as RunSummary
  const best = Math.max(...mine.map((m) => m.meanPct as number))
  put(frame, inner.x, y, truncate(`${shortDate(shown[0]?.started ?? "")} → ${shortDate(last.started)} · last ${fmt(last.meanPct)} · best ${best.toFixed(1)}`, inner.columns), t.muted, t.raised)
}

export default function leaderboardScreen(): Screen {
  let index = 0
  let colOffset = 0
  let fullOnly = false
  let pillarIdx = -1
  let view: "charts" | "table" = "charts"
  /** -1: rank by the mean; else by lb.suites[metric]. */
  let metric = -1
  let selected = ""
  const board = (ui: UiState) => {
    const pillars = ui.catalog?.pillars.map((p) => p.name) ?? []
    const pillar = pillarIdx >= 0 ? pillars[pillarIdx] : undefined
    return { lb: buildLeaderboard(ui.runs.list(), { comparableOnly: fullOnly, pillar }), pillar }
  }
  return {
    id: "leaderboard",
    title: "Leaderboard",
    view(frame, area, ui) {
      const t = ui.theme
      const { lb, pillar } = board(ui)
      const page = { x: area.x + 2, y: area.y + 1, columns: area.columns - 4, rows: area.rows - 1 }
      sectionTitle(frame, page.x, page.y, "Leaderboard", ui, t.bg, "each model's latest score per suite, from gBench's results")
      let px = pill(frame, page.x, page.y + 1, fullOnly ? "full runs only" : "all runs", fullOnly ? t.good : mix(t.bg, t.muted, 0.6), t.bg, t.bg) + 1
      px = pill(frame, px, page.y + 1, pillar ? pillar.toLowerCase() : "every pillar", pillar ? t.accent2 : mix(t.bg, t.muted, 0.6), t.bg, t.bg) + 2
      put(frame, px, page.y + 1, truncate("◌ partial run (--eval-limit): not comparable with full runs", page.x + page.columns - px), t.faint, t.bg)
      const body = { x: page.x, y: page.y + 3, columns: page.columns, rows: page.rows - 4 }
      put(frame, page.x, page.y + page.rows - 1, truncate("MEAN is gbench tui's average of gBench's per-suite scores, not a gBench metric", page.columns), t.faint, t.bg, { italic: true })
      if (!lb.rows.length) {
        const inner = panel(frame, body, t.raised, t.rule)
        put(frame, inner.x + 1, inner.y + 1, "No scored runs yet.", t.text, t.raised, { bold: true })
        put(frame, inner.x + 1, inner.y + 2, "Runs that finish with a score land here: press 1 on Home for a new run.", t.muted, t.raised)
        return
      }
      if (view === "charts") {
        if (metric >= lb.suites.length) metric = -1
        const suite = metric >= 0 ? lb.suites[metric] : undefined
        const ranked = rankBy(lb, suite)
        if (!ranked.some((x) => keyOf(x.row) === selected)) selected = ranked[0] ? keyOf(ranked[0].row) : ""
        const withProfile = body.columns >= 90
        const profW = withProfile ? Math.min(60, Math.floor(body.columns * 0.42)) : 0
        const left = { ...body, columns: body.columns - (withProfile ? profW + 2 : 0) }
        // The ranking takes what it needs; the rest shows each suite's best.
        const per = 2
        const need = Math.min(left.rows, ranked.length * per + 3)
        // (2 borders + the axis row; per = bar rows + one blank row)
        const bestRows = left.rows - need - 1
        if (lb.suites.length > 1 && bestRows >= 5) {
          drawRanking(frame, { ...left, rows: need }, ui, lb, suite, selected)
          drawBest(frame, { ...left, y: left.y + need + 1, rows: Math.min(bestRows, lb.suites.length + 2) }, ui, lb, selected)
        } else drawRanking(frame, left, ui, lb, suite, selected)
        const at = lb.rows.findIndex((x) => keyOf(x) === selected)
        const row = lb.rows[at]
        // As tall as what it holds: header, pillars (6-row columns), runs over time (4 rows).
        if (withProfile && row) drawProfile(frame, { x: body.x + body.columns - profW, y: body.y, columns: profW, rows: Math.min(body.rows, 20) }, ui, row, at, ui.runs.list())
        return
      }
      index = Math.max(0, Math.min(index, lb.rows.length - 1))
      const withCard = body.columns >= 120
      const cardW = withCard ? Math.min(64, Math.floor(body.columns * 0.4)) : 0
      const tableR = { ...body, columns: body.columns - (withCard ? cardW + 2 : 0) }
      colOffset = drawTable(frame, tableR, ui, lb, index, colOffset)
      const row = lb.rows[index]
      if (withCard && row) drawCard(frame, { x: body.x + body.columns - cardW, y: body.y, columns: cardW, rows: body.rows }, ui, row, index)
    },
    keys(key, ui) {
      if (key.name === "char" && key.text === "v") {
        view = view === "charts" ? "table" : "charts"
        // Keep the same model selected across views.
        const { lb } = board(ui)
        if (view === "table") index = Math.max(0, lb.rows.findIndex((x) => keyOf(x) === selected))
        else {
          const row = lb.rows[index]
          if (row) selected = keyOf(row)
        }
        return true
      }
      if (view === "charts") {
        const { lb } = board(ui)
        const ranked = rankBy(lb, metric >= 0 ? lb.suites[metric] : undefined)
        const at = ranked.findIndex((x) => keyOf(x.row) === selected)
        if (key.name === "up" || key.text === "k") selected = ranked[Math.max(0, at - 1)] ? keyOf((ranked[Math.max(0, at - 1)] as { row: LeaderRow }).row) : selected
        else if (key.name === "down" || key.text === "j") selected = ranked[Math.min(ranked.length - 1, at + 1)] ? keyOf((ranked[Math.min(ranked.length - 1, at + 1)] as { row: LeaderRow }).row) : selected
        else if (key.name === "left") metric = metric <= -1 ? lb.suites.length - 1 : metric - 1
        else if (key.name === "right") metric = metric + 1 >= lb.suites.length ? -1 : metric + 1
        if (["up", "down", "left", "right"].includes(key.name) || key.text === "k" || key.text === "j") {
          index = Math.max(0, lb.rows.findIndex((x) => keyOf(x) === selected))
          return true
        }
      }
      if (key.name === "up" || key.text === "k") index = Math.max(0, index - 1)
      else if (key.name === "down" || key.text === "j") index++
      else if (key.name === "left") colOffset = Math.max(0, colOffset - 1)
      else if (key.name === "right") colOffset++
      else if (key.name === "char" && key.text === "f") fullOnly = !fullOnly
      else if (key.name === "char" && key.text === "p") {
        const n = ui.catalog?.pillars.length ?? 0
        pillarIdx = pillarIdx + 1 >= n ? -1 : pillarIdx + 1
      } else if (key.name === "char" && key.text === "o") {
        void openReport(ui, ui.runs.list(), { comparableOnly: fullOnly })
      } else if (key.name === "enter") {
        const { lb } = board(ui)
        const row = view === "charts" ? lb.rows.find((x) => keyOf(x) === selected) : lb.rows[index]
        // The newest run behind this model's scores.
        const runId = row ? Object.values(row.scores).map((v) => v.runId).sort().pop() : undefined
        if (runId) void import("./results.ts").then((m) => ui.push(m.runDetailScreen(runId)))
      } else return false
      return true
    },
    help: () => [
      { keys: "v", label: view === "charts" ? "table" : "charts" },
      { keys: "↑↓", label: "model" },
      { keys: "←→", label: view === "charts" ? "rank by" : "suites" },
      { keys: "f", label: "full runs only" },
      { keys: "p", label: "pillar" },
      { keys: "Enter", label: "latest run" },
      { keys: "o", label: "HTML report" },
    ],
  }
}
