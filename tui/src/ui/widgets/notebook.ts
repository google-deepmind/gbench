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

// The lab notebook: what happened, who did it, when, written as a scientist
// would note it while watching agents work.

import { truncate, widthOf, type Frame, type Rect } from "tui"
import type { GbtEvent } from "../../core/events.ts"
import type { UiState } from "../state.ts"
import { put, spinner } from "../theme/fx.ts"
import { mix, statusColor, type Rgb, type UiTheme } from "../theme/theme.ts"

export function actorOf(e: { agent?: unknown; origin?: unknown }): string {
  if (typeof e.agent === "string" && e.agent) return e.agent
  return e.origin === "tui" ? "you" : typeof e.origin === "string" ? e.origin : "?"
}

export function actorColor(t: UiTheme, actor: string): Rgb {
  if (actor === "you") return t.accent
  if (actor === "cli") return t.muted
  // Agents get a stable colour from the pillar palette.
  let h = 0
  for (const c of actor) h = (h * 31 + c.charCodeAt(0)) >>> 0
  return t.pillars[h % t.pillars.length] ?? t.accent3
}

/** One human line per event; undefined for events too noisy to note. */
export function describeEvent(e: GbtEvent): { text: string; tone: "info" | "good" | "warn" | "bad" | "muted" } | undefined {
  const s = (k: string) => (typeof e[k] === "string" ? (e[k] as string) : "")
  // As a string: events.jsonl may hold events this version no longer writes.
  switch (e.event as string) {
    case "run_started":
      return { text: `starts ${s("kind")} on ${s("endpoint")}`, tone: "info" }
    case "suite_started":
      return { text: `→ ${s("suite")}`, tone: "muted" }
    case "run_finished": {
      const st = s("status")
      return { text: `run ${st.replace("_", " ")}${e.exit_code !== undefined && e.exit_code !== null ? ` (exit ${String(e.exit_code)})` : ""}`, tone: st === "ok" ? "good" : st === "cancelled" ? "muted" : st === "verdict_failed" ? "warn" : "bad" }
    }
    case "job_started":
      return { text: `queues ${s("kind")} on ${s("endpoint")}`, tone: "info" }
    // Written before approvals were removed.
    case "approval_requested":
      return { text: `asks for approval${Array.isArray(e.reasons) ? `: ${(e.reasons as string[]).join("; ")}` : ""}`, tone: "warn" }
    case "approval_granted":
      return { text: `approved ${s("job_id")}`, tone: "good" }
    case "approval_denied":
      return { text: `denied ${s("job_id")}${s("note") ? `: ${s("note")}` : ""}`, tone: "bad" }
    case "job_cancelled":
      return { text: `cancels ${s("job_id")}`, tone: "muted" }
    case "gate_failed":
      return { text: "regression gate failed", tone: "bad" }
    case "endpoint_added":
      return { text: `adds endpoint ${s("endpoint")} (${s("tokenizer")})`, tone: "info" }
    case "error":
      return { text: `error: ${s("message") || s("stage")}`, tone: "bad" }
    default:
      return undefined
  }
}

export function drawNotebook(frame: Frame, r: Rect, ui: UiState, bg: Rgb, filterRun?: string): void {
  const t = ui.theme
  const lines = ui.events
    .filter((e) => !filterRun || e.run_id === filterRun || e.job_id === filterRun)
    .map((e) => ({ e, d: describeEvent(e) }))
    .filter((x): x is { e: GbtEvent; d: NonNullable<ReturnType<typeof describeEvent>> } => !!x.d)
    .slice(-r.rows)
  if (!lines.length) {
    put(frame, r.x, r.y, "nothing noted yet: runs, approvals and endpoints show up here", t.faint, bg, { italic: true })
    return
  }
  lines.forEach(({ e, d }, i) => {
    const y = r.y + i
    const age = (lines.length - 1 - i) / Math.max(1, lines.length - 1)
    const time = new Date(e.ts)
    const hh = `${String(time.getHours()).padStart(2, "0")}:${String(time.getMinutes()).padStart(2, "0")}:${String(time.getSeconds()).padStart(2, "0")}`
    let x = put(frame, r.x, y, hh, mix(t.faint, bg, age * 0.4), bg)
    const actor = actorOf(e)
    x = put(frame, x + 1, y, truncate(actor, 12).padEnd(12), actorColor(t, actor), bg, { bold: true })
    const tone = d.tone === "good" ? t.good : d.tone === "warn" ? t.warn : d.tone === "bad" ? t.bad : d.tone === "info" ? t.soft : t.muted
    put(frame, x + 1, y, truncate(d.text, r.x + r.columns - x - 1), mix(tone, bg, age * 0.35), bg)
  })
}

/** One run as the notebook tells it: started → suites → outcome, folded into one entry. */
export interface RunEntry {
  kind: "run"
  at: number
  end?: number
  actor: string
  runId: string
  endpoint: string
  what: string
  suites: string[]
  status?: string
  exit?: number | null
}
export interface NoteEntry {
  kind: "note"
  at: number
  actor: string
  text: string
  tone: "info" | "good" | "warn" | "bad" | "muted"
}
export type FeedEntry = RunEntry | NoteEntry

/** Folds the event log into runs and standalone notes, oldest first. */
export function buildFeed(events: readonly GbtEvent[]): FeedEntry[] {
  const out: FeedEntry[] = []
  const runs = new Map<string, RunEntry>()
  const s = (e: GbtEvent, k: string) => (typeof e[k] === "string" ? (e[k] as string) : "")
  for (const e of events) {
    const at = Date.parse(e.ts)
    const id = e.run_id
    if (id && (e.event === "run_started" || e.event === "suite_started" || e.event === "run_finished" || e.event === "progress")) {
      let r = runs.get(id)
      if (!r) {
        r = { kind: "run", at, actor: actorOf(e), runId: id, endpoint: s(e, "endpoint"), what: s(e, "kind"), suites: [] }
        runs.set(id, r)
        out.push(r)
      }
      if (e.event === "run_started") Object.assign(r, { endpoint: s(e, "endpoint") || r.endpoint, what: s(e, "kind") || r.what, actor: actorOf(e) })
      if (e.event === "suite_started" && s(e, "suite") && !r.suites.includes(s(e, "suite"))) r.suites.push(s(e, "suite"))
      if (e.event === "run_finished") Object.assign(r, { end: at, status: s(e, "status"), exit: e.exit_code as number | null | undefined })
      continue
    }
    const d = describeEvent(e)
    if (d) out.push({ kind: "note", at, actor: actorOf(e), text: d.text, tone: d.tone })
  }
  return out
}

function hhmm(ms: number): string {
  const d = new Date(ms)
  return `${String(d.getHours()).padStart(2, "0")}:${String(d.getMinutes()).padStart(2, "0")}`
}

function dur(s: number): string {
  return s < 60 ? `${s}s` : s < 3600 ? `${Math.floor(s / 60)}m${String(s % 60).padStart(2, "0")}s` : `${Math.floor(s / 3600)}h${String(Math.floor((s % 3600) / 60)).padStart(2, "0")}m`
}

/** The notebook as a feed, newest first: one line per run, with day headers. */
export function drawFeed(frame: Frame, r: Rect, ui: UiState, bg: Rgb, selected?: string): void {
  const t = ui.theme
  const feed = buildFeed(ui.events).reverse()
  // Keep the selected run in view: start the feed early enough to show it.
  const selIdx = selected ? feed.findIndex((f) => f.kind === "run" && f.runId === selected) : -1
  const skip = selIdx >= r.rows - 3 ? selIdx - (r.rows - 4) : 0
  if (!feed.length) {
    put(frame, r.x, r.y, "nothing noted yet: runs, approvals and endpoints show up here", t.faint, bg, { italic: true })
    return
  }
  const baseBg = bg
  let y = r.y
  let day = ""
  const today = new Date().toDateString()
  for (const f of feed.slice(skip)) {
    if (y >= r.y + r.rows) break
    const d = new Date(f.at).toDateString()
    if (d !== day) {
      day = d
      if (y > r.y) y++
      if (y >= r.y + r.rows - 1) break
      const label = d === today ? "TODAY" : new Date(f.at).toLocaleDateString(undefined, { weekday: "short", day: "numeric", month: "short" }).toUpperCase()
      const end = put(frame, r.x, y, label, t.faint, bg, { bold: true })
      put(frame, end + 1, y, "─".repeat(Math.max(0, r.x + r.columns - end - 1)), t.ruleDim, bg)
      y++
    }
    const isSel = f.kind === "run" && f.runId === selected
    const rowBg = isSel ? mix(bg, t.accent, 0.18) : bg
    if (isSel) {
      put(frame, r.x - 1, y, " ".repeat(r.columns + 1), t.text, rowBg)
      put(frame, r.x - 1, y, "▍", t.accent, rowBg)
    }
    bg = rowBg
    let x = put(frame, r.x, y, hhmm(f.at), t.faint, bg)
    const ac = actorColor(t, f.actor)
    x = put(frame, x + 1, y, "▌", ac, bg)
    x = put(frame, x, y, truncate(f.actor, 11).padEnd(11), ac, bg, { bold: true })
    if (f.kind === "note") {
      const tone = f.tone === "good" ? t.good : f.tone === "warn" ? t.warn : f.tone === "bad" ? t.bad : f.tone === "info" ? t.soft : t.muted
      put(frame, x + 1, y++, truncate(f.text, r.x + r.columns - x - 1), tone, bg, { italic: true })
      bg = baseBg
      continue
    }
    const live = !f.status
    const st = f.status ?? "running"
    const col = live ? t.info : statusColor(t, st)
    const icon = live ? spinner(frame.time) : st === "ok" ? "✓" : st === "cancelled" ? "-" : "✗"
    const gone = !live && !ui.runs.get(f.runId)
    const right = `${gone ? "deleted · " : ""}${st.replace(/_/g, " ")}${f.end ? ` · ${dur(Math.round((f.end - f.at) / 1000))}` : ""}`
    const rightX = r.x + r.columns - widthOf(right)
    x = put(frame, x + 1, y, icon, col, bg, { bold: true })
    // Fixed columns so suites line up down the feed.
    const epW = Math.max(12, Math.min(28, Math.floor(r.columns * 0.28)))
    put(frame, x + 1, y, truncate(f.endpoint, epW), gone ? t.faint : t.text, bg, { bold: !gone, italic: gone })
    x += 1 + epW + 1
    const suites = f.suites.length ? f.suites.join(" · ") : f.what
    put(frame, x + 1, y, truncate(suites, Math.max(0, rightX - x - 3)), t.muted, bg)
    put(frame, rightX, y, right, col, bg, { bold: !live && st !== "ok" })
    y++
    bg = baseBg
  }
}
