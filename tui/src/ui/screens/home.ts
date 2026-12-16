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

// Home: wordmark, KPI tiles, the section menu, the live-run spotlight, host
// telemetry and recent runs (or a quickstart checklist on a fresh install).

import { matchesShortcut, split, truncate, widthOf, wrap, type Frame, type Rect } from "tui"
import { existsSync, readFileSync } from "node:fs"
import { join } from "node:path"
import { fraction } from "../../gbench/progress.ts"
import { errorTail } from "../../core/jobs.ts"
import type { RunSummary } from "../../core/runs.ts"
import { buildLeaderboard } from "../../core/leaderboard.ts"
import type { Screen, UiState } from "../state.ts"
import { logColor } from "./live.ts"
import { actorColor, actorOf } from "../widgets/notebook.ts"
import { breathe, fillRect, gradBar, gradSpark, gradText, panel, pill, prismRule, put, shimmerArt, spinner, waveBar } from "../theme/fx.ts"
import { WORDMARK } from "../theme/palettes.ts"
import { ORG, PRODUCT } from "../theme/brand.ts"
import { memColor, mix, scoreColor, statusColor } from "../theme/theme.ts"

interface MenuItem {
  key: string
  label: string
  desc: string
  group: "BENCHMARK" | "ANALYZE" | "SYSTEM"
  open: (ui: UiState) => Promise<void>
}

/** Opens a screen by name through the static registry (screens/index.ts). */
const push = (name: string) => async (ui: UiState) => {
  const { screens } = await import("./index.ts")
  const make = screens[name]
  if (make) ui.push(await make())
}

export const MENU: MenuItem[] = [
  { key: "1", label: "New run", desc: "Pick an endpoint and suites; see what this machine lacks first", group: "BENCHMARK", open: push("run") },
  { key: "2", label: "Live Run", desc: "Every run as it happens, yours and your agents', with the lab notebook", group: "BENCHMARK", open: push("live") },
  { key: "3", label: "Endpoints", desc: "URL + model id; tokenizer, quant and provider are detected", group: "BENCHMARK", open: push("endpoints") },
  { key: "4", label: "Memory fit", desc: "Weights + KV cache vs this machine's memory (hf-mem)", group: "BENCHMARK", open: push("hfmem") },
  { key: "5", label: "Results", desc: "Runs, scores, sample traces; export, compare, delete", group: "ANALYZE", open: push("results") },
  { key: "6", label: "Leaderboard", desc: "Each model's latest score per suite, side by side", group: "ANALYZE", open: push("leaderboard") },
  { key: "7", label: "Suites", desc: "gBench's catalog by pillar, what each needs; m: metrics", group: "ANALYZE", open: push("suites") },
  { key: "8", label: "Data", desc: "Query and export gbench_results.db", group: "ANALYZE", open: push("data") },
  { key: "9", label: "Settings", desc: "Appearance, run defaults, agents, gBench environment", group: "SYSTEM", open: push("settings") },
  { key: "0", label: "Docs", desc: "The guide and every benchmark, in your browser", group: "SYSTEM", open: openDocs },
]

/** Writes the documentation page and opens it in the browser. */
export async function openDocs(ui: UiState): Promise<void> {
  const { writeDocs, openInBrowser } = await import("../../core/docs.ts")
  const { allCommands } = await import("../../cli/registry.ts")
  try {
    const file = await writeDocs(ui.svc, allCommands().map((c) => ({ name: c.name, summary: c.summary })))
    const ok = await openInBrowser(file, ui.svc.env)
    ui.toast(ok ? "docs opened in your browser" : `docs: ${file}`, ok ? "good" : "info", 8000)
  } catch (e) {
    ui.toast((e as Error).message, "bad")
  }
}

let menuIndex = 0

function kpi(frame: Frame, r: Rect, ui: UiState, label: string, value: string, sub: string, color: number): void {
  const t = ui.theme
  const inner = panel(frame, r, t.raised, t.rule)
  put(frame, inner.x, inner.y, label, t.faint, t.raised, { bold: true })
  gradText(frame, inner.x, inner.y + 1, truncate(value, inner.columns), [color, mix(color, t.accent3, 0.6)], t.raised, { bold: true })
  if (inner.rows > 2) put(frame, inner.x, inner.y + 2, truncate(sub, inner.columns), t.muted, t.raised)
}

/** Live figure shown at the right of a menu row (empty when there is nothing to say). */
function menuBadge(ui: UiState, label: string): { text: string; color?: number } {
  const t = ui.theme
  switch (label) {
    case "Live Run": {
      const live = ui.heartbeats.filter((h) => !h.finished).length
      return live ? { text: `● ${live}`, color: t.info } : { text: "" }
    }
    case "Endpoints": {
      const n = ui.svc.config.settings.endpoints.length
      return n ? { text: `${n} saved` } : { text: "add one", color: t.warn }
    }
    case "Results": {
      const n = ui.runs.list().length
      return { text: n ? `${n} run${n === 1 ? "" : "s"}` : "" }
    }
    case "Suites":
      return { text: ui.catalog ? `${ui.catalog.suites.length} suites` : "" }
    default:
      return { text: "" }
  }
}

function groupColor(ui: UiState, group: MenuItem["group"]): number {
  const t = ui.theme
  return group === "BENCHMARK" ? t.accent : group === "ANALYZE" ? t.accent2 : t.accent3
}

const GROUP_HINT: Record<MenuItem["group"], string> = { BENCHMARK: "run & watch", ANALYZE: "read the numbers", SYSTEM: "set up" }

/**
 * The main menu: one row per section under its group, keys 1-9 then 0 in the
 * order they appear. The selected row is tinted (one row, nothing moves) and
 * its description sits in a fixed line at the bottom of the panel.
 */
function drawMenu(frame: Frame, r: Rect, ui: UiState): void {
  const t = ui.theme
  const inner = panel(frame, r, t.raised, t.rule)
  const groups = [...new Set(MENU.map((m) => m.group))]
  // Rows: a header per group (when there is room), a blank between groups (more room), the items.
  const descRows = inner.rows >= MENU.length + groups.length * 2 + 4 ? 3 : 0
  const listRows = inner.rows - descRows
  const headers = listRows >= MENU.length + groups.length
  const gaps = listRows >= MENU.length + groups.length * 2 - 1
  const rowY: number[] = []
  const headerY: [number, MenuItem["group"]][] = []
  let y = 0
  let group = ""
  MENU.forEach((m) => {
    if (m.group !== group) {
      if (group && gaps) y++
      group = m.group
      if (headers) headerY.push([y++, m.group])
    }
    rowY.push(y++)
  })
  const sel = rowY[menuIndex] ?? 0
  const scroll = Math.max(0, Math.min(y - listRows, sel - listRows + 2))
  const visible = (vy: number) => vy - scroll >= 0 && vy - scroll < listRows
  for (const [hy, g] of headerY) {
    if (!visible(hy)) continue
    const gc = groupColor(ui, g)
    const end = put(frame, inner.x + 1, inner.y + hy - scroll, g, gc, t.raised, { bold: true })
    const hint = GROUP_HINT[g]
    if (end + 2 + hint.length <= inner.x + inner.columns) put(frame, end + 2, inner.y + hy - scroll, hint, t.faint, t.raised, { italic: true })
  }
  MENU.forEach((m, i) => {
    if (!visible(rowY[i] ?? 0)) return
    const ry = inner.y + (rowY[i] ?? 0) - scroll
    const on = i === menuIndex
    const gc = groupColor(ui, m.group)
    const bg = on ? mix(t.raised, gc, 0.16) : t.raised
    if (on) {
      fillRect(frame, { x: inner.x, y: ry, columns: inner.columns, rows: 1 }, bg)
      put(frame, inner.x, ry, "▌", gc, bg)
    }
    put(frame, inner.x + 2, ry, m.key, on ? gc : mix(t.raised, gc, 0.75), bg, { bold: true })
    put(frame, inner.x + 5, ry, m.label, on ? t.text : t.soft, bg, { bold: on })
    const badge = menuBadge(ui, m.label)
    if (badge.text) put(frame, inner.x + inner.columns - 1 - widthOf(badge.text), ry, badge.text, badge.color ?? t.faint, bg, { bold: !!badge.color })
  })
  if (descRows) {
    const dy = inner.y + inner.rows - descRows
    put(frame, inner.x, dy, "─".repeat(inner.columns), t.ruleDim, t.raised)
    const item = MENU[menuIndex]
    if (item) wrap(item.desc, inner.columns - 2).slice(0, 2).forEach((l, k) => put(frame, inner.x + 1, dy + 1 + k, l, t.muted, t.raised, { italic: true }))
  }
}

/** Why a run has no score, from its log (cached per run: Home draws every frame). */
const whyCache = new Map<string, string[]>()
function whyNoScore(run: RunSummary): string[] {
  const hit = whyCache.get(run.id)
  if (hit) return hit
  const log = join(run.dir, "gbtui.log")
  // gBench's own lines, without its timestamp and logger prefix.
  const lines = existsSync(log) ? errorTail(readFileSync(log, "utf8"), 4).map((l) => l.replace(/^\S+ \S+ - [\w.]+ - (ERROR|CRITICAL) - /, "")) : []
  whyCache.set(run.id, lines)
  return lines
}

function drawSpotlight(frame: Frame, r: Rect, ui: UiState): void {
  const t = ui.theme
  const live = ui.liveRun
  const title = live && !live.finished ? "Live run" : "Last run"
  const inner = panel(frame, r, t.raised, t.rule, title, t.text, live && !live.finished ? mix(t.raised, t.info, 0.5 + 0.5 * (ui.reduced ? 1 : breathe(frame.time))) : t.faint)
  if (!live) {
    const recent = ui.runs.list()[0]
    if (!recent) {
      put(frame, inner.x, inner.y, "No runs yet.", t.muted, t.raised)
      put(frame, inner.x, inner.y + 1, "Press 1 to start one, or ask your coding agent to run `gbench tui run`.", t.faint, t.raised)
      return
    }
    put(frame, inner.x, inner.y, truncate(recent.model, inner.columns - 14), t.text, t.raised, { bold: true })
    pill(frame, inner.x + inner.columns - widthOf(recent.status) - 2, inner.y, recent.status.replace(/_/g, " "), statusColor(t, recent.status), t.bg, t.raised)
    let y = inner.y + 1
    const scored = recent.scores.filter((x) => x.unit === "%" && x.value !== null)
    if (!scored.length) {
      // No score: say what each suite ended as, and gBench's reason.
      const states = recent.scores.filter((x) => x.unit === "%").map((x) => `${x.name} ${x.status.replace(/_/g, " ")}`).join(" · ")
      if (states) put(frame, inner.x, y++, truncate(states, inner.columns), t.soft, t.raised)
      for (const l of whyNoScore(recent)) {
        if (y >= inner.y + inner.rows - 1) break
        for (const w of wrap(l, inner.columns - 2).slice(0, 2)) {
          if (y >= inner.y + inner.rows - 1) break
          put(frame, inner.x, y, `${y === inner.y + 1 + (states ? 1 : 0) ? "›" : " "} ${w}`, /INFRA REQUIRED/.test(l) ? t.warn : t.bad, t.raised)
          y++
        }
      }
      put(frame, inner.x, inner.y + inner.rows - 1, truncate("5 Results → Enter for the run's log and traces", inner.columns), t.faint, t.raised, { italic: true })
      return
    }
    for (const s of scored.slice(0, inner.rows - 2)) {
      put(frame, inner.x, y, truncate(s.name, 18).padEnd(18), t.soft, t.raised)
      const v = s.value
      gradBar(frame, { x: inner.x + 19, y, columns: Math.max(4, inner.columns - 27), rows: 1 }, (v ?? 0) / 100, [mix(scoreColor(t, v), t.raised, 0.4), scoreColor(t, v)], t.ruleDim, t.raised)
      put(frame, inner.x + inner.columns - 7, y, v === null ? "  -" : v.toFixed(1).padStart(6), scoreColor(t, v), t.raised, { bold: true })
      y++
    }
    return
  }
  const running = !live.finished
  put(frame, inner.x, inner.y, `${running ? spinner(frame.time) : live.outcome === "ok" ? "✓" : "✗"} ${truncate(live.endpoint, inner.columns - 30)}`, running ? t.info : statusColor(t, live.outcome ?? ""), t.raised, { bold: true })
  const actor = actorOf(live)
  put(frame, inner.x + inner.columns - actor.length, inner.y, actor, actorColor(t, actor), t.raised, { bold: true })
  const p = live.progress
  const f = fraction(p)
  const barR = { x: inner.x, y: inner.y + 2, columns: inner.columns, rows: 1 }
  if (f === undefined && running) waveBar(frame, barR, t.wave, t.ruleDim, t.raised, ui.reduced ? 0 : frame.time)
  else gradBar(frame, barR, ui.anim(frame, `spot:${live.run_id}`, f ?? 1, 120, 20), t.gradient, t.ruleDim, t.raised)
  const what = [p.suite, p.suiteTotal ? `${p.suiteDone ?? 0}/${p.suiteTotal}` : "", p.step].filter(Boolean).join(" · ")
  put(frame, inner.x, inner.y + 1, truncate(`${p.phase}${what ? ` · ${what}` : ""}`, inner.columns - 10), t.soft, t.raised)
  put(frame, inner.x + inner.columns - 9, inner.y + 1, `${p.done}/${p.total ?? "?"}`.padStart(9), t.muted, t.raised)
  const room = Math.max(0, inner.rows - 4)
  const lines = room ? live.recent_lines.slice(-room) : []
  lines.forEach((l, i) => {
    const c = logColor(t, l)
    put(frame, inner.x, inner.y + 4 + i, truncate(c.body, inner.columns), mix(t.raised, c.color, 0.45 + 0.55 * ((i + 1) / lines.length)), t.raised)
  })
  if (running) ui.ambient()
}

function drawTelemetry(frame: Frame, r: Rect, ui: UiState): void {
  const t = ui.theme
  const inner = panel(frame, r, t.raised, t.rule, "This machine", t.text)
  const mem = ui.memHistory[ui.memHistory.length - 1] ?? 0
  put(frame, inner.x, inner.y, "RAM", t.faint, t.raised, { bold: true })
  gradBar(frame, { x: inner.x + 5, y: inner.y, columns: Math.max(4, inner.columns - 12), rows: 1 }, mem, [t.good, memColor(t, mem)], t.ruleDim, t.raised)
  put(frame, inner.x + inner.columns - 5, inner.y, `${Math.round(mem * 100)}%`.padStart(5), memColor(t, mem), t.raised, { bold: true })
  gradSpark(frame, inner.x + 5, inner.y + 1, ui.memHistory, Math.max(4, inner.columns - 12), [t.good, t.warn, t.bad], t.raised, 0, 1)
  // What gbench can use here: one line per prerequisite, with why when it is missing.
  const m = ui.machine
  const rows: [string, boolean | undefined, string][] = [
    ["bwrap", m?.bwrap.ok, m ? (m.bwrap.ok ? "code-executing suites" : m.bwrap.reason) : "probing…"],
    ["docker", m?.docker.ok, m ? (m.docker.ok ? `grader suites · ${m.docker.reason}` : m.docker.reason) : "probing…"],
  ]
  let y = inner.y + 2
  for (const [name, ok, text] of rows) {
    if (y >= inner.y + inner.rows) break
    put(frame, inner.x, y, ok === undefined ? "·" : ok ? "●" : "○", ok ? t.good : t.faint, t.raised, { bold: true })
    put(frame, inner.x + 2, y, name.padEnd(7), ok ? t.text : t.faint, t.raised, { bold: !!ok })
    put(frame, inner.x + 10, y, truncate(text, inner.columns - 10), ok ? t.soft : t.faint, t.raised)
    y++
  }
}

function drawRecent(frame: Frame, r: Rect, ui: UiState): void {
  const t = ui.theme
  const runs = ui.runs.list().slice(0, Math.max(0, r.rows - 2))
  const inner = panel(frame, r, t.raised, t.rule, runs.length ? "Recent runs" : "Quickstart", t.text)
  if (!runs.length) {
    const steps: [boolean, string][] = [
      [!!ui.gbench, ui.gbench ? `gbench ${ui.gbench.capabilities.version} found` : "gbench not found: start the TUI as gbench tui"],
      [ui.svc.config.settings.endpoints.length > 0, "add an endpoint (3): just its URL and model id"],
      [false, "run a suite or the Golden Set (1)"],
      [false, "compare runs and read the leaderboard (5, 6)"],
    ]
    steps.forEach(([done, s], i) => {
      if (i >= inner.rows) return
      put(frame, inner.x, inner.y + i, done ? "✓" : "○", done ? t.good : t.faint, t.raised, { bold: true })
      put(frame, inner.x + 2, inner.y + i, truncate(s, inner.columns - 2), done ? t.muted : t.text, t.raised)
    })
    return
  }
  runs.forEach((run, i) => {
    const y = inner.y + i
    if (y >= inner.y + inner.rows) return
    put(frame, inner.x, y, "●", statusColor(t, run.status), t.raised)
    put(frame, inner.x + 2, y, truncate(run.model, Math.max(8, inner.columns - 30)), t.text, t.raised)
    const best = run.scores.filter((s) => s.unit === "%" && s.value !== null).slice(0, 2).map((s) => `${s.name} ${(s.value as number).toFixed(1)}`).join("  ")
    put(frame, inner.x + inner.columns - 26, y, truncate(best || run.status, 26).padStart(26), best ? t.soft : statusColor(t, run.status), t.raised)
  })
}

const TAGLINE = ["a lab for watching", "agents benchmark models"] as const

/** "A L A B …": letter-spaced, bold, in the theme's gradient. */
function spaced(s: string): string {
  return s.toUpperCase().split(" ").map((w) => [...w].join(" ")).join("   ")
}

/**
 * The tagline beside the wordmark: two bold letter-spaced lines with a
 * drifting gradient, underlined by a prism rule. Falls back to one plain bold
 * line when the room is short.
 */
function drawTagline(frame: Parameters<Screen["view"]>[0], x: number, y: number, room: number, t: UiState["theme"], time: number, reduced: boolean): void {
  const lines = TAGLINE.map(spaced)
  const width = Math.max(...lines.map((l) => l.length))
  const phase = reduced ? 0.3 : 0.3 + ((time / 9000) % 1)
  if (room >= width + 2) {
    gradText(frame, x, y, lines[0] ?? "", t.gradient, t.bg, { bold: true, phase, span: width, cyclic: true })
    gradText(frame, x, y + 1, lines[1] ?? "", t.gradient, t.bg, { bold: true, phase: phase + 0.25, span: width, cyclic: true })
    prismRule(frame, x, y + 2, width, t.gradient, t.bg, reduced ? 0 : time, "━")
  } else {
    gradText(frame, x, y + 1, truncate(TAGLINE.join(" "), Math.max(0, room)), t.gradient, t.bg, { bold: true, phase })
  }
}

export function homeScreen(): Screen {
  return {
    id: "home",
    title: "Home",
    view(frame, area, ui) {
      const t = ui.theme
      const page = { x: area.x + 2, y: area.y + 1, columns: area.columns - 4, rows: area.rows - 1 }
      const tall = page.rows >= 30 && page.columns >= 96
      let top = page.y
      if (tall) {
        shimmerArt(frame, page.x, top, WORDMARK, t.gradient, t.bg, 0)
        const vx = page.x + Array.from(WORDMARK[0] ?? "").length + 3
        drawTagline(frame, vx, top, page.x + page.columns - vx, t, frame.time, ui.reduced)
        put(frame, put(frame, vx, top + 4, ORG, t.text, t.bg, { bold: true }) + 1, top + 4, "· benchmarks for open models", t.faint, t.bg)
        put(frame, vx, top + 5, ui.gbench ? `gbench ${ui.gbench.capabilities.version} · ${ui.catalog?.suites.length ?? 0} suites · ${ui.catalog?.pillars.length ?? 0} pillars` : ui.gbenchError ? `⚠ ${ui.gbenchError}: ${ui.gbenchHint ?? "gbench tui setup"}` : "looking for gbench…", ui.gbenchError ? t.warn : t.muted, t.bg)
        top += WORDMARK.length + 1
      } else {
        const end = gradText(frame, page.x, top, PRODUCT, t.gradient, t.bg, { bold: true })
        const tag = "a lab for watching agents benchmark models"
        const after = gradText(frame, end + 2, top, truncate(tag, Math.max(0, page.x + page.columns - end - 22)), t.gradient, t.bg, { phase: 0.3 })
        put(frame, after + 2, top, ui.gbench ? `gbench ${ui.gbench.capabilities.version}` : ui.gbenchError ? `⚠ ${ui.gbenchError}` : "", ui.gbenchError ? t.warn : t.faint, t.bg)
        top += 2
      }
      const rest = { x: page.x, y: top, columns: page.columns, rows: page.y + page.rows - top }

      // KPI tiles with counting numbers.
      const runs = ui.runs.list()
      const lb = buildLeaderboard(runs)
      const leader = lb.rows[0]
      const ep = ui.svc.config.endpoint()
      const tilesH = rest.rows >= 18 ? 5 : 4
      const [tilesR, mainR] = split(rest, "rows", [tilesH, -1], 1)
      if (!tilesR || !mainR) return
      const [k1, k2, k3] = split(tilesR, "columns", [-1, -1, -1], 2)
      const shownRuns = Math.round(ui.anim(frame, "kpi:runs", runs.length, 90, 18))
      if (k1) kpi(frame, k1, ui, "RUNS", `${shownRuns}`, `${runs.filter((r) => r.status === "ok").length} ok · ${ui.heartbeats.filter((h) => !h.finished).length} live`, t.accent)
      if (k2) kpi(frame, k2, ui, "LEADER", leader ? `${leader.mean?.toFixed(1) ?? "-"}  ${leader.model}` : "-", leader ? `mean of ${Object.keys(leader.scores).length} suites (gbtui)` : "no scored runs yet", scoreColor(t, leader?.mean))
      if (k3) kpi(frame, k3, ui, "ENDPOINT", ep ? ep.model : "none", ep ? `${ep.provider ?? "?"}${ep.quant ? ` · ${ep.quant}` : ""} · ${ep.tokenizer ?? "no tokenizer"}` : "press 3 to add one", ep ? t.accent2 : t.faint)

      const [menuR, sideR] = split(mainR, "columns", [Math.min(38, Math.floor(mainR.columns * 0.38)), -1], 2)
      if (!menuR || !sideR) return
      drawMenu(frame, menuR, ui)
      const spotH = Math.min(12, Math.max(6, Math.floor(sideR.rows * 0.45)))
      const [spotR, lower] = split(sideR, "rows", [spotH, -1], 1)
      if (spotR) drawSpotlight(frame, spotR, ui)
      if (!lower) return
      if (lower.columns >= 70) {
        const [tele, recent] = split(lower, "columns", [-2, -3], 2)
        if (tele) drawTelemetry(frame, tele, ui)
        if (recent) drawRecent(frame, recent, ui)
      } else {
        drawRecent(frame, lower, ui)
      }
    },
    keys(key, ui) {
      if (key.name === "up" || matchesShortcut(key, "k")) menuIndex = (menuIndex + MENU.length - 1) % MENU.length
      else if (key.name === "down" || matchesShortcut(key, "j")) menuIndex = (menuIndex + 1) % MENU.length
      else if (key.name === "enter") void MENU[menuIndex]?.open(ui)
      else if (key.name === "char" && key.alone !== false) {
        const m = MENU.find((x) => x.key === key.text)
        if (m) {
          menuIndex = MENU.indexOf(m)
          void m.open(ui)
        } else if (key.text === "r") void MENU[0]?.open(ui)
        else if (key.text === "l" || key.text === "o") void MENU[1]?.open(ui)
        else if (key.text === "m") void push("metrics")(ui)
        else if (key.text === "w") void openDocs(ui)
        else return false
      } else return false
      return true
    },
    help: () => [
      { keys: "↑↓", label: "move" },
      { keys: "Enter", label: "open" },
      { keys: "1-9 0", label: "sections" },
      { keys: "r", label: "new run" },
      { keys: "l", label: "live run" },
    ],
  }
}
