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

// Live Run: the human's window on what agents are doing. Every active
// run (agents' background jobs, other terminals, this TUI) with who started it,
// its progress, a progress-over-time chart, the log, and the lab notebook.

import { createChart, split, truncate, widthOf, wrap, type Frame, type Rect } from "tui"
import { fraction } from "../../gbench/progress.ts"
import type { Heartbeat } from "../../core/active.ts"
import type { Screen, UiState } from "../state.ts"
import { breathe, fillRect, gradBar, panel, pill, put, spinner, waveBar } from "../theme/fx.ts"
import { mix, statusColor, toHex, type Rgb, type UiTheme } from "../theme/theme.ts"
import { DataList } from "../widgets/datalist.ts"
import { actorColor, actorOf, buildFeed, drawFeed, type RunEntry } from "../widgets/notebook.ts"
import { sectionTitle } from "../widgets/chrome.ts"
import { Confirm } from "../widgets/confirm.ts"

const history = new Map<string, { at: number; v: number }[]>()
const chart = createChart()

function sample(h: Heartbeat): void {
  const f = fraction(h.progress)
  if (f === undefined) return
  const list = history.get(h.run_id) ?? []
  const now = Date.now()
  const last = list[list.length - 1]
  if (!last || now - last.at > 1000) {
    list.push({ at: now, v: f })
    if (list.length > 600) list.shift()
    history.set(h.run_id, list)
  }
}

const LOG_PREFIX = /^(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}),?\d* - ([\w.]+) - (DEBUG|INFO|WARNING|ERROR|CRITICAL) - /

export function logColor(t: UiTheme, line: string): { body: string; color: Rgb; tag: string } {
  const m = line.match(LOG_PREFIX)
  const body = m ? line.slice(m[0].length) : line
  const level = m?.[3] ?? (/\berror\b|Traceback|\[INFRA REQUIRED\]/i.test(line) ? "ERROR" : /warn/i.test(line) ? "WARNING" : "")
  const noise = /^(httpx2?|httpcore|huggingface_hub|urllib3|filelock)\b/.test(m?.[2] ?? "") || /^\[transformers\]/.test(body)
  const color = noise && level !== "ERROR" ? mix(t.faint, t.raised, 0.35) : level === "ERROR" || level === "CRITICAL" ? t.bad : level === "WARNING" ? t.warn : /^(Running eval|Eval \[|\[pool\]|Running Golden|Results directory)/.test(body) ? t.info : t.soft
  return { body, color, tag: m?.[1]?.slice(11) ?? "" }
}

/** A tile: label, a big value, a line under it. */
function tile(frame: Frame, r: Rect, ui: UiState, label: string, value: string, sub: string, color: Rgb): void {
  const t = ui.theme
  const inner = panel(frame, r, t.raised, t.rule)
  put(frame, inner.x, inner.y, label, t.faint, t.raised, { bold: true })
  put(frame, inner.x, inner.y + 1, truncate(value, inner.columns), color, t.raised, { bold: true })
  if (inner.rows > 2) put(frame, inner.x, inner.y + 2, truncate(sub, inner.columns), t.muted, t.raised)
}

function ago(ms: number): string {
  const s = Math.max(0, Math.round((Date.now() - ms) / 1000))
  return s < 60 ? `${s}s ago` : s < 3600 ? `${Math.floor(s / 60)} min ago` : s < 86400 ? `${Math.floor(s / 3600)} h ago` : `${Math.floor(s / 86400)} d ago`
}

const BLOCKS = " ▁▂▃▄▅▆▇█"

/**
 * No run is live: the lab at rest. Today's numbers, the notebook as a feed
 * (one line per run), activity over the last 24 hours and who ran what.
 */
/** The notebook's runs, newest first (what ↑↓ walks through when the lab is quiet). */
function feedRuns(ui: UiState): RunEntry[] {
  return buildFeed(ui.events).filter((f): f is RunEntry => f.kind === "run").reverse()
}

function quietLab(frame: Frame, page: Rect, ui: UiState, selected?: string): void {
  const t = ui.theme
  const feed = buildFeed(ui.events)
  const runs = feed.filter((f): f is RunEntry => f.kind === "run")
  const dayStart = new Date().setHours(0, 0, 0, 0)
  const today = runs.filter((r) => r.at >= dayStart)
  const ok = today.filter((r) => r.status === "ok").length
  const bad = today.filter((r) => r.status && r.status !== "ok" && r.status !== "cancelled").length
  const actors = [...new Set(today.map((r) => r.actor))]
  const last = feed.at(-1)

  sectionTitle(frame, page.x, page.y, "Live Run", ui, t.bg, "every gbench run as it happens, yours and your agents'")
  const glow = mix(t.bg, t.accent3, ui.reduced ? 0.8 : 0.45 + 0.4 * breathe(frame.time, 3200))
  pill(frame, page.x + page.columns - 23, page.y, "◉ quiet · no run live", glow, t.bg, t.bg)
  if (!ui.reduced) ui.ambient()

  const body = { x: page.x, y: page.y + 2, columns: page.columns, rows: page.rows - 2 }
  const [tilesR, mainR] = split(body, "rows", [5, -1], 1)
  if (!tilesR || !mainR) return
  const [a, b, c, d] = split(tilesR, "columns", [-1, -1, -1, -1], 2)
  const rate = today.length ? Math.round((ok / today.length) * 100) : undefined
  if (a) tile(frame, a, ui, "RUNS TODAY", String(today.length), `${runs.length} in total`, t.accent)
  if (b) tile(frame, b, ui, "SUCCESS", rate === undefined ? "-" : `${rate}%`, `${ok} ok · ${bad} failed`, rate === undefined ? t.faint : rate >= 80 ? t.good : rate >= 50 ? t.warn : t.bad)
  if (c) {
    tile(frame, c, ui, "WHO", actors.length ? String(actors.length) : "-", "", t.accent2)
    const inner = { x: c.x + 2, y: c.y + 3, columns: c.columns - 4 }
    let x = inner.x
    for (const ac of actors) {
      if (x + widthOf(ac) > inner.x + inner.columns) break
      x = put(frame, x, inner.y, ac, actorColor(t, ac), t.raised, { bold: true }) + 2
    }
    if (!actors.length) put(frame, inner.x, inner.y, "nobody ran anything today", t.muted, t.raised)
  }
  if (d) tile(frame, d, ui, "LAST ACTIVITY", last ? ago(last.at) : "-", last ? `${last.actor}${last.kind === "run" ? ` · ${last.endpoint}` : ""}` : "the notebook is empty", t.soft)

  const [feedR, side] = split(mainR, "columns", [-3, -2], 2)
  if (!feedR || !side) return
  const nb = panel(frame, feedR, t.raised, t.rule, "Lab notebook · ↑↓ run · r results", t.text, t.accent3)
  drawFeed(frame, nb, ui, t.raised, selected)

  const [actR, whoR] = split(side, "rows", [Math.min(10, Math.max(7, Math.floor(side.rows * 0.45))), -1], 1)
  if (actR) {
    // Runs per hour over the last 24 h, as a gradient bar chart.
    const ai = panel(frame, actR, t.raised, t.rule, "Activity · 24 h", t.text, t.info)
    const now = Date.now()
    const hours = Array.from({ length: 24 }, (_, i) => runs.filter((r) => r.at > now - (24 - i) * 3600e3 && r.at <= now - (23 - i) * 3600e3).length)
    const max = Math.max(1, ...hours)
    const barW = Math.max(1, Math.floor(ai.columns / 24))
    const h = Math.max(1, ai.rows - 2)
    hours.forEach((n, i) => {
      const level = (n / max) * h * 8
      const color = mix(t.gradient[0] ?? t.accent, t.gradient[t.gradient.length - 1] ?? t.accent3, i / 23)
      for (let row = 0; row < h; row++) {
        const fill = Math.max(0, Math.min(8, Math.round(level - row * 8)))
        const ch = n && fill === 0 && row === 0 ? "▁" : BLOCKS[fill] ?? " "
        put(frame, ai.x + i * barW, ai.y + h - 1 - row, ch.repeat(barW), n ? color : t.ruleDim, t.raised)
      }
    })
    put(frame, ai.x, ai.y + h, "-24h", t.faint, t.raised)
    put(frame, ai.x + ai.columns - 3, ai.y + h, "now", t.faint, t.raised)
    const peak = `peak ${max} run${max === 1 ? "" : "s"}/h`
    put(frame, ai.x + Math.floor((ai.columns - widthOf(peak)) / 2), ai.y + h, peak, t.muted, t.raised)
  }
  if (whoR) {
    // Who ran what: runs per actor, ok vs not ok.
    const wi = panel(frame, whoR, t.raised, t.rule, "Who ran what", t.text, t.accent2)
    const by = new Map<string, { ok: number; bad: number }>()
    for (const r of runs) {
      const e = by.get(r.actor) ?? { ok: 0, bad: 0 }
      if (r.status === "ok") e.ok++
      else if (r.status && r.status !== "cancelled") e.bad++
      by.set(r.actor, e)
    }
    const rowsBy = [...by.entries()].sort((x, y) => y[1].ok + y[1].bad - (x[1].ok + x[1].bad))
    const top = Math.max(1, ...rowsBy.map(([, v]) => v.ok + v.bad))
    const barX = wi.x + 13
    const barW = Math.max(4, wi.columns - 13 - 10)
    rowsBy.slice(0, Math.floor(wi.rows / 2)).forEach(([actor, v], i) => {
      const y = wi.y + i * 2
      put(frame, wi.x, y, truncate(actor, 12), actorColor(t, actor), t.raised, { bold: true })
      const okW = Math.round((v.ok / top) * barW)
      const badW = Math.round((v.bad / top) * barW)
      put(frame, barX, y, "━".repeat(barW), t.ruleDim, t.raised)
      put(frame, barX, y, "━".repeat(okW), t.good, t.raised)
      put(frame, barX + okW, y, "━".repeat(badW), t.bad, t.raised)
      put(frame, barX + barW + 1, y, `${v.ok}✓ ${v.bad ? `${v.bad}✗` : ""}`, t.soft, t.raised)
    })
    if (!rowsBy.length) put(frame, wi.x, wi.y, "no runs yet", t.faint, t.raised, { italic: true })
    put(frame, wi.x, wi.y + wi.rows - 1, truncate("agents are detected from their environment (Claude Code, Codex, Gemini CLI…)", wi.columns), t.faint, t.raised, { italic: true })
  }
}

export default function liveScreen(focusRun?: string): Screen {
  const list = new DataList("live:runs")
  let follow = true
  let scroll = 0
  let wrapLines = false
  const confirm = new Confirm()
  let first = true
  /** Selected notebook run while no run is live. */
  let quietSel: string | undefined

  const current = (ui: UiState): Heartbeat | undefined => {
    const id = list.selected?.id
    return ui.heartbeats.find((h) => h.run_id === id) ?? ui.heartbeats[0]
  }

  const linesOf = (ui: UiState, h: Heartbeat): string[] => (ui.local?.runId === h.run_id ? ui.local.lines : h.recent_lines)

  return {
    id: "live",
    title: "Live Run",
    overlay: (frame, area, ui) => confirm.draw(frame, area, ui),
    capturing: () => confirm.active,
    view(frame, area, ui) {
      const t = ui.theme
      for (const h of ui.heartbeats) sample(h)
      const page = { x: area.x + 2, y: area.y + 1, columns: area.columns - 4, rows: area.rows - 1 }
      if (!ui.heartbeats.length) {
        const runs = feedRuns(ui)
        if (!runs.some((r) => r.runId === quietSel)) quietSel = runs[0]?.runId
        return quietLab(frame, page, ui, quietSel)
      }
      // Notebook: a full-width strip at the bottom; runs left, the selected run right.
      const notesH = page.rows >= 30 ? 8 : page.rows >= 22 ? 6 : 0
      const [upper, notesR] = notesH ? split(page, "rows", [-1, notesH], 1) : [page, undefined]
      if (!upper) return
      const listW = Math.min(52, Math.max(30, Math.floor(upper.columns * 0.36)))
      const [left, right] = split(upper, "columns", [listW, -1], 2)
      if (!left || !right) return
      if (notesR) {
        const nb = panel(frame, notesR, t.raised, t.rule, "Lab notebook", t.text, t.accent3)
        drawFeed(frame, nb, ui, t.raised)
      }

      const rows = ui.heartbeats.map((h) => {
        const f = fraction(h.progress)
        const running = !h.finished
        return {
          id: h.run_id,
          cells: [h.endpoint, actorOf(h), running ? (f === undefined ? "…" : `${Math.floor(f * 100)}%`) : (h.outcome === "ok" ? "✓" : h.outcome === "cancelled" ? "-" : "✗")],
          search: `${h.endpoint} ${h.run_id} ${h.origin} ${h.agent ?? ""}`,
          colors: [undefined, actorColor(t, actorOf(h)), running ? t.info : statusColor(t, h.outcome ?? "")],
          draw: (fr: Frame, col: number, rect: Rect, bg: Rgb) => {
            if (col !== 0) return false
            put(fr, rect.x, rect.y, running ? spinner(fr.time) : "●", running ? t.info : statusColor(t, h.outcome ?? ""), bg)
            put(fr, rect.x + 2, rect.y, truncate(h.endpoint, rect.columns - 2), t.text, bg)
            return true
          },
        }
      })
      if (first && focusRun) list.select(focusRun)
      first = false
      const li = panel(frame, left, t.raised, t.rule, `Runs · ${ui.heartbeats.filter((h) => !h.finished).length} live`, t.text, t.info)
      list.draw(frame, { x: li.x - 1, y: li.y, columns: li.columns + 2, rows: li.rows }, ui, [{ label: "endpoint", width: "flex" }, { label: "by", width: 12 }, { label: "", width: 5, align: "right" }], rows, { header: false })

      const h = current(ui)
      if (!h) return
      const running = !h.finished
      const accent = running ? mix(t.raised, t.info, 0.55 + 0.45 * (ui.reduced ? 1 : breathe(frame.time))) : statusColor(t, h.outcome ?? "")
      const [top, logR] = split(right, "rows", [Math.min(13, Math.max(9, Math.floor(right.rows * 0.42))), -1], 1)
      if (!top || !logR) return
      const inner = panel(frame, top, t.raised, t.rule, h.run_id, t.text, accent)

      // Line 1: model · origin · status pill.
      let x = put(frame, inner.x, inner.y, h.model, t.text, t.raised, { bold: true })
      x = put(frame, x + 2, inner.y, `by `, t.faint, t.raised)
      x = put(frame, x, inner.y, actorOf(h), actorColor(t, actorOf(h)), t.raised, { bold: true })
      x = put(frame, x + 2, inner.y, `${h.kind}${h.job_id ? ` · ${h.job_id}` : ""}`, t.faint, t.raised, {}, { x: inner.x, y: inner.y, columns: Math.max(0, inner.columns - 20), rows: 1 })
      const status = (running ? h.progress.phase : (h.outcome ?? "finished")).replace(/_/g, " ")
      const pillX = inner.x + inner.columns - widthOf(status) - 2
      fillRect(frame, { x: pillX - 1, y: inner.y, columns: inner.x + inner.columns - pillX + 1, rows: 1 }, t.raised)
      pill(frame, pillX, inner.y, status, running ? t.info : statusColor(t, h.outcome ?? status), t.bg, t.raised)

      // Overall progress.
      const p = h.progress
      const f = fraction(p)
      put(frame, inner.x, inner.y + 2, "overall", t.faint, t.raised, { bold: true })
      const barR = { x: inner.x + 9, y: inner.y + 2, columns: Math.max(6, inner.columns - 18), rows: 1 }
      if (f === undefined && running) waveBar(frame, barR, t.wave, t.ruleDim, t.raised, ui.reduced ? 0 : frame.time)
      else gradBar(frame, barR, ui.anim(frame, `live:${h.run_id}:all`, f ?? (running ? 0 : 1), 110, 20), t.gradient, t.ruleDim, t.raised)
      put(frame, inner.x + inner.columns - 8, inner.y + 2, `${p.done}/${p.total ?? "?"}`.padStart(8), t.soft, t.raised, { bold: true })

      // Current suite progress.
      put(frame, inner.x, inner.y + 3, truncate(p.suite ?? p.pillar, 8).padEnd(8), t.faint, t.raised, { bold: true })
      const suiteR = { x: inner.x + 9, y: inner.y + 3, columns: barR.columns, rows: 1 }
      if (p.suiteTotal) gradBar(frame, suiteR, ui.anim(frame, `live:${h.run_id}:suite:${p.suite}`, (p.suiteDone ?? 0) / p.suiteTotal, 160, 22), [t.accent2, t.accent3], t.ruleDim, t.raised)
      else put(frame, suiteR.x, suiteR.y, p.step ?? (running ? "waiting for gbench's first progress line…" : ""), t.muted, t.raised, { italic: true })
      if (p.suiteTotal) put(frame, inner.x + inner.columns - 8, inner.y + 3, `${p.suiteDone ?? 0}/${p.suiteTotal}`.padStart(8), t.soft, t.raised)

      // Progress over time (braille), elapsed and last error.
      const hist = history.get(h.run_id) ?? []
      const chartR = { x: inner.x, y: inner.y + 5, columns: inner.columns, rows: Math.max(0, inner.rows - 7) }
      if (chartR.rows >= 2 && hist.length >= 2) {
        fillRect(frame, chartR, t.raised)
        chart.draw(frame, chartR, { series: [{ values: hist.map((s) => s.v * 100), style: { fg: toHex(t.accent), bg: toHex(t.raised) } }], min: 0, max: 100, format: (v) => `${Math.round(v)}%` })
      } else if (chartR.rows >= 1) {
        put(frame, chartR.x, chartR.y, running ? "progress chart appears after a few seconds of data" : "", t.faint, t.raised, { italic: true })
      }
      const elapsed = Math.round(((h.finished ? Date.parse(h.finished) : Date.now()) - Date.parse(h.started)) / 1000)
      const foot = inner.y + inner.rows - 1
      put(frame, inner.x, foot, `elapsed ${Math.floor(elapsed / 60)}m${String(elapsed % 60).padStart(2, "0")}s`, t.faint, t.raised)
      if (p.lastError) put(frame, inner.x + 18, foot, truncate(`✗ ${p.lastError}`, inner.columns - 18), t.bad, t.raised)

      // Log.
      const lr = panel(frame, logR, t.raised, t.rule, follow ? "Log · following" : "Log · paused", t.text, follow ? t.good : t.warn)
      const all = linesOf(ui, h)
      let rendered: { body: string; color: Rgb; tag: string }[] = all.map((l) => logColor(t, l))
      if (wrapLines) rendered = rendered.flatMap((r) => wrap(r.body, lr.columns - 10).map((w, i) => ({ ...r, body: w, tag: i ? "" : r.tag })))
      if (follow) scroll = 0
      const end = Math.max(0, rendered.length - scroll)
      const startI = Math.max(0, end - lr.rows)
      rendered.slice(startI, end).forEach((r, i) => {
        put(frame, lr.x, lr.y + i, r.tag.padEnd(8), t.faint, t.raised)
        put(frame, lr.x + 9, lr.y + i, truncate(r.body, lr.columns - 9), r.color, t.raised)
      })

      if (running) ui.ambient()
    },
    keys(key, ui) {
      // The dialog first: the run may finish (and the list empty) while it is open.
      if (confirm.active) return confirm.keys(key)
      if (!ui.heartbeats.length) {
        // Quiet lab: walk the notebook's runs, open one's results.
        const runs = feedRuns(ui)
        const i = Math.max(0, runs.findIndex((r) => r.runId === quietSel))
        if (key.name === "up" || key.name === "down") {
          quietSel = runs[Math.min(runs.length - 1, Math.max(0, i + (key.name === "up" ? -1 : 1)))]?.runId
        } else if (key.name === "home") quietSel = runs[0]?.runId
        else if ((key.name === "enter" || (key.name === "char" && key.text === "r")) && quietSel) {
          const id = quietSel
          // The notebook remembers runs whose folder has since been deleted.
          if (!ui.runs.get(id)) ui.toast(`${id}: its results folder no longer exists (deleted)`, "warn", 5000)
          else void import("./results.ts").then((m) => ui.push(m.runDetailScreen(id)))
        } else return false
        return true
      }
      const h = current(ui)
      if (list.keys(key)) return true
      if (key.name === "char" && key.text === "c" && h && !h.finished) {
        const run = h
        confirm.open({
          title: "Cancel this run?",
          body: [`${run.run_id} · ${run.model} · started by ${actorOf(run)}`, "gbench is stopped; suites already finished keep their results, the one in progress is lost."],
          confirm: "Cancel run",
          cancel: "Keep running",
          danger: true,
          onConfirm: () => {
            if (ui.local?.runId === run.run_id) void ui.local.cancel()
            else if (run.job_id) ui.jobs.cancel(run.job_id)
            else {
              try {
                process.kill(run.pid, "SIGTERM")
              } catch {
                ui.toast("could not signal that run", "bad")
                return
              }
            }
            ui.toast(`cancelling ${run.run_id}`, "warn")
          },
        })
      }
      else if (key.name === "char" && key.text === "f") follow = !follow
      else if (key.name === "char" && key.text === "w") wrapLines = !wrapLines
      else if (key.name === "pageup") {
        follow = false
        scroll += 10
      } else if (key.name === "pagedown") {
        scroll = Math.max(0, scroll - 10)
        if (scroll === 0) follow = true
      } else if (key.name === "char" && key.text === "r" && h) {
        void import("./results.ts").then((m) => ui.push(m.runDetailScreen(h.run_id)))
      } else return false
      return true
    },
    help: (ui) => !ui.heartbeats.length ? [
      { keys: "↑↓", label: "notebook run" },
      { keys: "r/Enter", label: "results" },
    ] : [
      { keys: "↑↓", label: "run" },
      { keys: "c", label: "cancel" },
      { keys: "f", label: "follow" },
      { keys: "PgUp/Dn", label: "scroll" },
      { keys: "w", label: "wrap" },
      { keys: "r", label: "results" },
    ],
  }
}
