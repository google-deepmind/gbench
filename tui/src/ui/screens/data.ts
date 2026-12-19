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

// Data: gbench_results.db, the SQLite mirror of the results folder. Figures
// across the top; on the left the saved queries (each says what it answers)
// and the tables to query; on the right the SQL and its result, with scores
// coloured and headers readable. Read-only: the database is rebuilt from the
// run folders (S re-syncs).

import { split, truncate, widthOf, type Frame, type Rect } from "tui"
import { mkdirSync, statSync, writeFileSync } from "node:fs"
import { join } from "node:path"
import { createRedactor } from "../../gbench/redact.ts"
import { dbPath, openDb, queryDb, syncDb } from "../../core/db.ts"
import { exportRuns } from "../../core/export.ts"
import type { Screen, UiState } from "../state.ts"
import { fillRect, gradText, panel, put } from "../theme/fx.ts"
import { mix, scoreColor } from "../theme/theme.ts"
import { sectionTitle } from "../widgets/chrome.ts"
import { DataList } from "../widgets/datalist.ts"
import { Prompt } from "../widgets/forms.ts"

interface Saved {
  name: string
  about: string
  sql: string
}

const SAVED: Saved[] = [
  { name: "Model summary", about: "one row per model: suites scored, mean", sql: "select model, quant, suites, round(mean_pct_gbtui, 1) as mean_pct, comparable_suites from v_model_summary order by mean_pct desc" },
  { name: "Leaderboard", about: "latest score per model and suite", sql: "select model, quant, suite, round(value, 1) as value, comparable, started from v_leaderboard order by suite, value desc" },
  { name: "Runs", about: "every run, newest first", sql: "select run_id, started, model, kind, status, gbench_version from runs order by started desc" },
  { name: "Failed runs", about: "runs that ended without a verdict", sql: "select run_id, started, model, status from runs where status not in ('ok', 'verdict_failed') order by started desc" },
  { name: "Withheld scores", about: "suites gBench gave no number", sql: "select run_id, suite, status from scores where value is null order by run_id desc" },
  { name: "Partial runs", about: "scores from --eval-limit runs", sql: "select run_id, suite, round(value, 1) as value, comparable_reason from scores where comparable = 0 order by run_id desc" },
  { name: "Suites", about: "the catalog: pillar, tools", sql: "select suite, pillar, in_evals_all, tools from benchmarks order by pillar, suite" },
]

const TABLES: [string, string][] = [
  ["runs", "run_id started model quant kind status valid gbench_version"],
  ["scores", "run_id suite value unit status comparable model quant pillar"],
  ["benchmarks", "suite pillar in_evals_all tools"],
  ["v_leaderboard", "model quant suite value comparable started"],
  ["v_model_summary", "model quant suites mean_pct_gbtui"],
]

const KEYWORDS = /\b(select|from|where|order|by|group|having|limit|as|and|or|not|in|is|null|join|using|on|desc|asc|count|avg|sum|max|min|round|distinct|case|when|then|else|end|like)\b/gi

/** "mean_pct_gbtui" → "mean pct gbtui". */
function heading(col: string): string {
  return col.replace(/_/g, " ")
}

/** Columns that hold a 0-100 score. */
function isScore(col: string): boolean {
  return /^(value|mean|mean_pct|mean_pct_gbtui|accuracy|score)$/i.test(col)
}

function cell(v: unknown): string {
  if (v === null || v === undefined) return "-"
  if (typeof v === "number") return Number.isInteger(v) ? String(v) : v.toFixed(2)
  return String(v)
}

/** The SQL on one line, keywords in the accent colour. */
function drawSql(frame: Frame, x: number, y: number, width: number, sql: string, ui: UiState, bg: number): void {
  const t = ui.theme
  const s = truncate(sql.replace(/\s+/g, " ").trim(), width)
  let last = 0
  let cx = x
  for (const m of s.matchAll(KEYWORDS)) {
    cx = put(frame, cx, y, s.slice(last, m.index), t.text, bg)
    cx = put(frame, cx, y, m[0], t.accent, bg, { bold: true })
    last = (m.index ?? 0) + m[0].length
  }
  put(frame, cx, y, s.slice(last), t.text, bg)
}

export default function dataScreen(): Screen {
  const out = new DataList("data:rows")
  const prompt = new Prompt()
  let rows: Record<string, unknown>[] = []
  let savedIndex = 0
  let sql = SAVED[0]!.sql
  let custom = false
  let error: string | undefined
  let tookMs = 0
  let stats = { runs: 0, scores: 0, models: 0, suites: 0, withheld: 0, bytes: 0 }
  let focus: "saved" | "rows" = "saved"

  const exec = (ui: UiState, q: string) => {
    sql = q
    const db = openDb(dbPath(ui.svc.config.resultsDir))
    const t0 = Date.now()
    try {
      rows = queryDb(db, q, 2000)
      error = undefined
    } catch (e) {
      rows = []
      error = (e as Error).message
    } finally {
      tookMs = Date.now() - t0
      db.close()
    }
    out.index = 0
  }
  const sync = (ui: UiState) => {
    const path = dbPath(ui.svc.config.resultsDir)
    const db = openDb(path)
    try {
      syncDb(db, ui.runs.list({ includeArchived: true, force: true }), ui.catalog)
      const one = (q: string) => Number(Object.values(queryDb(db, q, 1)[0] ?? {})[0] ?? 0)
      stats = {
        runs: one("select count(*) from runs"),
        scores: one("select count(*) from scores where value is not null"),
        models: one("select count(distinct model) from scores"),
        suites: one("select count(distinct suite) from scores"),
        withheld: one("select count(*) from scores where value is null"),
        bytes: 0,
      }
    } finally {
      db.close()
    }
    try {
      stats.bytes = statSync(path).size
    } catch {
      stats.bytes = 0
    }
  }
  /** The result as CSV next to the database. */
  const saveCsv = (ui: UiState): string => {
    const cols = rows[0] ? Object.keys(rows[0]) : []
    const esc = (v: unknown) => {
      const s = v === null || v === undefined ? "" : String(v)
      return /[",\n]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s
    }
    const dir = join(ui.svc.config.resultsDir, "exports")
    mkdirSync(dir, { recursive: true })
    const file = join(dir, `query-${new Date().toISOString().replace(/[:.]/g, "-").slice(0, 19)}.csv`)
    writeFileSync(file, [cols.join(","), ...rows.map((r) => cols.map((c) => esc(r[c])).join(","))].join("\n") + "\n")
    return file
  }

  function drawTiles(frame: Frame, r: Rect, ui: UiState): void {
    const t = ui.theme
    const tiles: [string, string, number][] = [
      ["RUNS", String(stats.runs), t.accent],
      ["SCORES", String(stats.scores), t.good],
      ["MODELS", String(stats.models), t.accent2],
      ["SUITES", String(stats.suites), t.accent3],
      ["WITHHELD", String(stats.withheld), stats.withheld ? t.warn : t.faint],
      ["DATABASE", stats.bytes ? `${(stats.bytes / 1024).toFixed(0)} KB` : "-", t.muted],
    ]
    const w = Math.floor((r.columns - (tiles.length - 1) * 2) / tiles.length)
    tiles.forEach(([label, value, color], i) => {
      const tr = { x: r.x + i * (w + 2), y: r.y, columns: w, rows: r.rows }
      const inner = panel(frame, tr, t.raised, t.rule)
      put(frame, inner.x, inner.y, label, t.faint, t.raised, { bold: true })
      gradText(frame, inner.x, inner.y + 1, truncate(value, inner.columns), [color, mix(color, t.text, 0.3)], t.raised, { bold: true })
    })
  }

  function drawLeft(frame: Frame, r: Rect, ui: UiState): void {
    const t = ui.theme
    // The table list only when the saved queries still fit with their descriptions.
    const showTables = r.rows >= SAVED.length * 2 + 2 + TABLES.length + 3
    const [qr, tr] = showTables ? split(r, "rows", [-1, TABLES.length + 3], 1) : [r, undefined]
    if (!qr) return
    const qi = panel(frame, qr, t.raised, focus === "saved" ? t.accent : t.rule, "Saved queries", t.text, focus === "saved" ? t.accent : undefined)
    const step = qi.rows >= SAVED.length * 2 ? 2 : 1
    SAVED.forEach((q, i) => {
      const y = qi.y + i * step
      if (y + step > qi.y + qi.rows) return
      const on = !custom && i === savedIndex
      const bg = on ? mix(t.raised, t.accent, focus === "saved" ? 0.16 : 0.08) : t.raised
      fillRect(frame, { x: qi.x - 1, y, columns: qi.columns + 2, rows: step }, bg)
      if (on) for (let k = 0; k < step; k++) put(frame, qi.x - 1, y + k, "▌", t.accent, bg)
      put(frame, qi.x + 1, y, truncate(q.name, qi.columns - 2), on ? t.text : t.soft, bg, { bold: on })
      if (step > 1) put(frame, qi.x + 1, y + 1, truncate(q.about, qi.columns - 2), on ? t.muted : t.faint, bg)
    })
    if (!tr) return
    const ti = panel(frame, tr, t.raised, t.rule, "Tables", t.text)
    TABLES.forEach(([name, cols], i) => {
      if (i >= ti.rows) return
      const end = put(frame, ti.x, ti.y + i, name, t.accent2, t.raised, { bold: true })
      put(frame, end + 1, ti.y + i, truncate(cols, ti.x + ti.columns - end - 1), t.faint, t.raised)
    })
  }

  function drawResult(frame: Frame, r: Rect, ui: UiState): void {
    const t = ui.theme
    const title = custom ? "Your query" : SAVED[savedIndex]?.name ?? "Query"
    const ri = panel(frame, r, t.raised, focus === "rows" ? t.accent : t.rule, title, t.text, focus === "rows" ? t.accent2 : undefined)
    // The SQL, in a box of its own.
    const codeBg = mix(t.raised, t.bg, 0.55)
    fillRect(frame, { x: ri.x - 1, y: ri.y, columns: ri.columns + 2, rows: 1 }, codeBg)
    drawSql(frame, ri.x, ri.y, ri.columns, sql, ui, codeBg)
    const tableR = { x: ri.x - 1, y: ri.y + 2, columns: ri.columns + 2, rows: ri.rows - 3 }
    const foot = ri.y + ri.rows - 1
    if (error) {
      put(frame, ri.x, ri.y + 2, "The query failed:", t.bad, t.raised, { bold: true })
      put(frame, ri.x, ri.y + 3, truncate(error, ri.columns), t.bad, t.raised)
      put(frame, ri.x, foot, truncate("e edit the SQL · the database is read-only: select only", ri.columns), t.faint, t.raised)
      return
    }
    const cols = rows[0] ? Object.keys(rows[0]) : []
    const width = (c: string) => Math.min(30, Math.max(widthOf(heading(c)), ...rows.slice(0, 80).map((x) => widthOf(cell(x[c])))))
    const flex = cols.findIndex((c) => /model|run_id|reason|suite/.test(c))
    out.draw(
      frame,
      tableR,
      ui,
      cols.map((c, i) => ({ label: heading(c), width: i === flex ? ("flex" as const) : width(c), align: typeof rows.find((x) => x[c] !== null)?.[c] === "number" ? ("right" as const) : ("left" as const) })),
      rows.map((x, i) => ({
        id: String(i),
        cells: cols.map((c) => cell(x[c])),
        colors: cols.map((c) => (isScore(c) && typeof x[c] === "number" ? scoreColor(t, x[c] as number) : x[c] === null ? t.faint : /status/.test(c) ? (x[c] === "ok" ? t.good : t.warn) : undefined)),
      })),
      { empty: "no rows", focused: focus === "rows" },
    )
    put(frame, ri.x, foot, truncate(`${rows.length}${rows.length === 2000 ? "+" : ""} row${rows.length === 1 ? "" : "s"} · ${tookMs} ms   e edit SQL · w save as CSV · S re-sync`, ri.columns), t.faint, t.raised)
  }

  return {
    id: "data",
    title: "Data",
    overlay: (frame, area, ui) => prompt.draw(frame, area, ui),
    capturing: () => prompt.active,
    enter(ui) {
      sync(ui)
      exec(ui, sql)
    },
    view(frame, area, ui) {
      const t = ui.theme
      const page = { x: area.x + 2, y: area.y + 1, columns: area.columns - 4, rows: area.rows - 1 }
      sectionTitle(frame, page.x, page.y, "Data", ui, t.bg, truncate(dbPath(ui.svc.config.resultsDir), page.columns - 10))
      const body = { x: page.x, y: page.y + 2, columns: page.columns, rows: page.rows - 2 }
      // The figures only when the queries still have room under them.
      const [tiles, rest] = body.rows >= 26 ? split(body, "rows", [4, -1], 1) : [undefined, body]
      if (!rest) return
      if (tiles) drawTiles(frame, tiles, ui)
      const [left, right] = split(rest, "columns", [Math.min(46, Math.max(30, Math.floor(rest.columns * 0.28))), -1], 2)
      if (!left || !right) return
      drawLeft(frame, left, ui)
      drawResult(frame, right, ui)
    },
    keys(key, ui) {
      if (prompt.active) return prompt.keys(key)
      if (key.name === "tab") {
        focus = focus === "saved" ? "rows" : "saved"
        return true
      }
      if (key.name === "char" && key.text === "e") {
        prompt.open({
          title: "SQL (read-only)",
          label: "tables: runs, scores, benchmarks · views: v_leaderboard, v_model_summary",
          value: sql,
          onSubmit: (q) => {
            if (!q) return
            custom = true
            focus = "rows"
            exec(ui, q)
          },
        })
        return true
      }
      if (key.name === "char" && key.text === "S") {
        sync(ui)
        exec(ui, sql)
        ui.toast(`synced: ${stats.runs} runs · ${stats.scores} scores`, "good", 2500)
        return true
      }
      if (key.name === "char" && key.text === "w") {
        if (!rows.length) ui.toast("nothing to save: the query returned no rows", "warn")
        else ui.toast(`saved ${rows.length} rows → ${saveCsv(ui)}`, "good", 8000)
        return true
      }
      if (key.name === "char" && key.text === "x") {
        void import("./results.ts").then((m) => ui.push(m.default()))
        ui.toast("mark runs with Space, then x exports them as JSONL or Parquet", "info", 5000)
        return true
      }
      if (focus === "saved") {
        if (key.name === "up" || key.text === "k") savedIndex = custom ? savedIndex : Math.max(0, savedIndex - 1)
        else if (key.name === "down" || key.text === "j") savedIndex = custom ? savedIndex : Math.min(SAVED.length - 1, savedIndex + 1)
        else if (key.name === "enter") focus = "rows"
        else return false
        custom = false
        const q = SAVED[savedIndex]!.sql
        if (q !== sql) exec(ui, q)
        return true
      }
      return out.keys(key)
    },
    help: () => [
      { keys: "Tab", label: "queries ⇄ rows" },
      { keys: "e", label: "SQL" },
      { keys: "w", label: "CSV" },
      { keys: "S", label: "re-sync" },
      { keys: "x", label: "export runs" },
    ],
  }
}

/** Export marked runs (used by Results). */
export function exportMarked(ui: UiState, ids: string[], outDir: string, format: "jsonl" | "parquet"): string {
  const r = exportRuns(ui.runs, createRedactor(ui.svc.env), { runs: ids, out: outDir, format, schema: "gbench", reasoning: "separate" })
  return `${r.samples} samples · ${r.scores} scores → ${outDir}`
}
