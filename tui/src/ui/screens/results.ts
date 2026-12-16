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

// Results: run list → run detail → sample traces; mark two runs to compare.

import { split, truncate, wrap, type Frame, type Rect } from "tui"
import { readSamples, type RunArtifacts, type Sample } from "../../gbench/artifacts.ts"
import { compareRuns } from "../../core/compare.ts"
import type { RunSummary } from "../../core/runs.ts"
import type { Screen } from "../state.ts"
import { gradBar, gradSpark, panel, pill, put } from "../theme/fx.ts"
import { mix, scoreColor, statusColor, type Rgb } from "../theme/theme.ts"
import { sectionTitle } from "../widgets/chrome.ts"
import { openReport } from "../report.ts"
import { DataList } from "../widgets/datalist.ts"
import { Prompt } from "../widgets/forms.ts"
import { Confirm } from "../widgets/confirm.ts"

const fmt = (v: number | null | undefined, d = 1) => (v === null || v === undefined ? "-" : v.toFixed(d))
/** Local "MM-DD HH:MM" (run ids are local time too). */
const when = (iso: string) => {
  const d = new Date(iso)
  if (!iso || Number.isNaN(d.getTime())) return ""
  const p = (n: number) => String(n).padStart(2, "0")
  return `${p(d.getMonth() + 1)}-${p(d.getDate())} ${p(d.getHours())}:${p(d.getMinutes())}`
}

export default function resultsScreen(): Screen {
  const list = new DataList("results")
  const prompt = new Prompt()
  let showArchived = false
  const confirm = new Confirm()

  return {
    id: "results",
    title: "Results",
    overlay: (frame, area, ui) => {
      prompt.draw(frame, area, ui)
      confirm.draw(frame, area, ui)
    },
    capturing: () => prompt.active || confirm.active || list.filtering,
    view(frame, area, ui) {
      const t = ui.theme
      const runs = ui.runs.list({ includeArchived: showArchived })
      const page = { x: area.x + 2, y: area.y + 1, columns: area.columns - 4, rows: area.rows - 1 }
      const valid = runs.filter((r) => r.valid)
      sectionTitle(frame, page.x, page.y, "Results", ui, t.bg, `${runs.length} runs · ${valid.length} valid · ${ui.runs.root}`)
      const body = { x: page.x, y: page.y + 2, columns: page.columns, rows: page.rows - 2 }
      const inner = panel(frame, body, t.raised, t.rule)
      const rows = runs.map((r) => ({
        id: r.id,
        cells: [when(r.started), r.model, r.kind, r.status, fmt(r.meanPct), r.scores.filter((s) => s.unit === "%").map((s) => s.name).join(" ")],
        search: `${r.id} ${r.model} ${r.kind} ${r.status} ${r.scores.map((s) => s.name).join(" ")} ${r.notes ?? ""}`,
        dim: !r.valid || r.archived,
        colors: [t.faint, undefined, t.muted, statusColor(t, r.status), scoreColor(t, r.meanPct), t.faint],
        draw: (fr: Frame, col: number, rect: Rect, bg: Rgb) => {
          if (col === 3) {
            put(fr, rect.x, rect.y, "●", statusColor(t, r.status), bg)
            put(fr, rect.x + 2, rect.y, truncate(r.status.replace("_", " "), rect.columns - 2), r.valid ? t.soft : t.faint, bg)
            return true
          }
          if (col === 5) {
            const vals = r.scores.filter((s) => s.unit === "%" && s.value !== null).map((s) => s.value as number)
            if (!vals.length) return false
            gradSpark(fr, rect.x, rect.y, vals, Math.min(rect.columns, vals.length), [t.bad, t.warn, t.info, t.good], bg, 0, 100)
            put(fr, rect.x + Math.min(rect.columns, vals.length) + 1, rect.y, truncate(r.scores.filter((s) => s.unit === "%").map((s) => s.name).join(" "), Math.max(0, rect.columns - vals.length - 1)), t.faint, bg)
            return true
          }
          return false
        },
      }))
      list.draw(frame, { x: inner.x - 1, y: inner.y, columns: inner.columns + 2, rows: inner.rows }, ui, [
        { label: "started", width: 11 },
        { label: "model", width: "flex" },
        { label: "kind", width: 11 },
        { label: "status", width: 15 },
        { label: "mean*", width: 6, align: "right" },
        { label: "suites", width: Math.max(10, Math.floor(inner.columns * 0.28)) },
      ], rows, { empty: "no runs yet: press q and start one" })
    },
    keys(key, ui) {
      if (prompt.active) return prompt.keys(key)
      const sel = list.selected
      if (confirm.active) return confirm.keys(key)
      if (list.keys(key, { multi: true })) return true
      if (key.name === "enter" && sel) ui.push(runDetailScreen(sel.id))
      else if (key.name === "char" && key.text === "d") {
        const marked = [...list.marked]
        if (marked.length !== 2) ui.toast("mark exactly two runs with Space (baseline first)", "warn")
        else ui.push(compareScreen(marked[0] as string, marked[1] as string))
      } else if (key.name === "char" && key.text === "n" && sel) {
        const run = ui.runs.get(sel.id)
        prompt.open({ title: "Note", label: sel.id, value: run?.notes ?? "", onSubmit: (v) => void ui.runs.annotate(sel.id, { notes: v }) })
      } else if (key.name === "char" && key.text === "v" && sel) {
        const run = ui.runs.get(sel.id)
        ui.runs.annotate(sel.id, run?.valid === false ? { valid: true, invalid_reason: undefined } : { valid: false, invalid_reason: "marked in the TUI" })
        ui.toast(run?.valid === false ? "marked valid" : "marked invalid, excluded from the leaderboard", "info")
      } else if (key.name === "char" && key.text === "a" && sel) {
        const run = ui.runs.get(sel.id)
        ui.runs.annotate(sel.id, { archived: !run?.archived })
      } else if (key.name === "char" && key.text === "x") {
        const ids = list.marked.size ? [...list.marked] : sel ? [sel.id] : []
        if (!ids.length) return true
        prompt.open({ title: `Export ${ids.length} run(s)`, label: "folder (…/data/samples.jsonl + scores + dataset card); end with .parquet for Parquet", value: `${ui.svc.config.resultsDir}/export`, onSubmit: (dir) => {
          if (!dir) return
          const parquet = dir.endsWith(".parquet")
          void import("./data.ts").then((m) => ui.toast(m.exportMarked(ui, ids, parquet ? dir.replace(/\.parquet$/, "") : dir, parquet ? "parquet" : "jsonl"), "good", 7000), (e: Error) => ui.toast(e.message, "bad"))
        } })
      } else if (key.name === "char" && key.text === "o") {
        // The marked runs, else every run listed.
        const all = ui.runs.list({ includeArchived: showArchived })
        void openReport(ui, list.marked.size ? all.filter((r) => list.marked.has(r.id)) : all)
      } else if (key.name === "char" && key.text === "A") showArchived = !showArchived
      else if (key.name === "char" && key.text === "D" && (sel || list.marked.size)) {
        // The marked runs (Space), else the selected one.
        const ids = list.marked.size ? [...list.marked] : [sel!.id]
        const runs = ids.map((id) => ui.runs.get(id))
        const one = ids.length === 1 ? runs[0] : undefined
        confirm.open({
          title: ids.length === 1 ? "Delete this run?" : `Delete ${ids.length} runs?`,
          body: one
            ? [`${ids[0]}${one.model ? ` · ${one.model}` : ""}`, `Removes its folder from disk: ${one.dir}. Scores, samples and logs are gone for good.`]
            : [`${ids.length} marked runs (${runs.filter((r) => r && r.status !== "ok").length} not ok).`, "Removes their folders from disk. Scores, samples and logs are gone for good."],
          confirm: "Delete",
          danger: true,
          onConfirm: () => {
            const failed = ids.map((id) => [id, ui.runs.remove(id)] as const).filter(([, why]) => why !== undefined)
            for (const id of ids) list.marked.delete(id)
            if (!failed.length) ui.toast(ids.length === 1 ? `deleted ${ids[0]}` : `deleted ${ids.length} runs`, "good")
            else ui.toast(`could not delete ${failed[0]![0]}${failed.length > 1 ? ` (+${failed.length - 1})` : ""}: ${failed[0]![1]}`, "bad", 10000)
          },
          onCancel: () => ui.toast("nothing deleted (y or ← then Enter deletes)", "info"),
        })
      }
      else return false
      return true
    },
    help: () => [
      { keys: "Enter", label: "open" },
      { keys: "Space", label: "mark" },
      { keys: "d", label: "compare" },
      { keys: "x", label: "export" },
      { keys: "o", label: "HTML report" },
      { keys: "/", label: "filter" },
      { keys: "n", label: "note" },
      { keys: "v", label: "valid" },
      { keys: "a/A", label: "archive" },
      { keys: "D", label: "delete" },
    ],
  }
}

export function runDetailScreen(id: string): Screen {
  const list = new DataList(`detail:${id}`)
  let run: RunSummary | undefined
  let art: RunArtifacts | undefined
  return {
    id: "run-detail",
    title: id.length > 28 ? `${id.slice(0, 27)}…` : id,
    enter(ui) {
      run = ui.runs.get(id)
      art = ui.runs.artifacts(id)
    },
    view(frame, area, ui) {
      const t = ui.theme
      if (!run) run = ui.runs.get(id)
      if (!run) {
        put(frame, area.x + 2, area.y + 1, `run ${id} not found (it may still be starting)`, t.muted, t.bg)
        return
      }
      const page = { x: area.x + 2, y: area.y + 1, columns: area.columns - 4, rows: area.rows - 1 }
      const end = put(frame, page.x, page.y, run.model, t.text, t.bg, { bold: true })
      pill(frame, end + 2, page.y, run.status.replace("_", " "), statusColor(t, run.status), t.bg, t.bg)
      put(frame, page.x, page.y + 1, truncate(`${run.kind} · ${when(run.started)} · ${run.meta?.outcome_label ?? ""}`, page.columns), t.muted, t.bg)
      const body = { x: page.x, y: page.y + 3, columns: page.columns, rows: page.rows - 3 }
      const [left, right] = split(body, "columns", [-3, -2], 2)
      if (!left || !right) return

      // Scores.
      const li = panel(frame, left, t.raised, t.rule, "Scores", t.text, t.accent)
      const rows = run.scores.map((s) => ({
        id: `${s.kind}:${s.name}`,
        cells: [s.name, "", fmt(s.value, 2), s.n !== undefined ? `${s.correct ?? "?"}/${s.n}` : "", s.status],
        colors: [undefined, undefined, scoreColor(t, s.unit === "%" ? s.value : 80), t.muted, statusColor(t, s.status)],
        draw: (fr: Frame, col: number, rect: Rect, bg: Rgb) => {
          if (col !== 1 || s.unit !== "%") return false
          gradBar(fr, rect, (s.value ?? 0) / 100, [mix(scoreColor(t, s.value), bg, 0.5), scoreColor(t, s.value)], t.ruleDim, bg)
          return true
        },
      }))
      list.draw(frame, { x: li.x - 1, y: li.y, columns: li.columns + 2, rows: Math.max(3, li.rows - 2) }, ui, [
        { label: "suite", width: 18 },
        { label: "", width: "flex" },
        { label: "score", width: 7, align: "right" },
        { label: "n", width: 8, align: "right" },
        { label: "status", width: 10 },
      ], rows, { empty: "no scores (see the log: the run may have failed before scoring)" })
      const sel = run.scores.find((s) => `${s.kind}:${s.name}` === list.selected?.id)
      if (sel) {
        const why = sel.comparable === false ? `not leaderboard-comparable: ${sel.comparableReasons.join("; ") || "see gbench result"}` : sel.comparable ? "leaderboard-comparable" : ""
        put(frame, li.x, li.y + li.rows - 1, truncate(`${sel.scaffoldId ? `scaffold ${sel.scaffoldId} · ` : ""}${why}`, li.columns), sel.comparable === false ? t.warn : t.faint, t.raised)
      }

      // Provenance + golden + command.
      const ri = panel(frame, right, t.raised, t.rule, "Provenance", t.text, t.accent2)
      let y = ri.y
      const line = (label: string, value: string, color = t.soft) => {
        if (y >= ri.y + ri.rows) return
        put(frame, ri.x, y, label.padEnd(10), t.faint, t.raised, { bold: true })
        put(frame, ri.x + 10, y, truncate(value, ri.columns - 10), color, t.raised)
        y++
      }
      line("scaffold", run.scaffoldIds.join(", ") || "-", t.accent2)
      line("subject", run.subjectIds.join(", ") || "-")
      line("gbench", `${run.meta?.gbench_version ?? "?"}${art?.metadata?.gbenchCommit ? ` @ ${art.metadata.gbenchCommit.slice(0, 10)}` : ""}`)
      line("endpoint", run.meta?.endpoint?.base_url ?? "-")
      line("tokenizer", run.meta?.endpoint?.tokenizer ?? "-")
      if (run.notes) line("note", run.notes, t.text)
      if (!run.valid) line("invalid", run.meta?.invalid_reason ?? "", t.warn)
      for (const g of art?.golden ?? []) {
        y++
        line("golden", `${g.status} · ${g.passed ?? 0} passed · ${g.failed ?? 0} failed · ${g.errors ?? 0} errors`, statusColor(t, g.status))
        for (const task of g.tasks) {
          if (y >= ri.y + ri.rows - 3) break
          put(frame, ri.x + 2, y, task.status === "passed" ? "✓" : task.status === "not_applicable" ? "·" : "✗", task.status === "passed" ? t.good : task.status === "not_applicable" ? t.faint : t.bad, t.raised)
          put(frame, ri.x + 4, y, truncate(task.taskId, ri.columns - 4), t.soft, t.raised)
          y++
        }
      }
      if (run.meta?.command && y < ri.y + ri.rows - 1) {
        y++
        for (const l of wrap(`$ ${run.meta.command}`, ri.columns).slice(0, ri.y + ri.rows - y)) {
          put(frame, ri.x, y, l, t.faint, t.raised)
          y++
        }
      }
    },
    keys(key, ui) {
      if (list.keys(key)) return true
      if (key.name === "enter" || (key.name === "char" && key.text === "f")) {
        const suite = list.selected?.id.startsWith("eval:") ? list.selected.id.slice(5) : art?.evals[0]?.suite
        if (suite) ui.push(tracesScreen(id, suite, key.name === "char"))
        else ui.toast("no sample traces for this row", "info")
        return true
      }
      if (key.name === "char" && key.text === "o") {
        // This run's report, in its own folder.
        const r = ui.runs.get(id)
        if (r) void openReport(ui, [r], { dir: r.dir })
        return true
      }
      return false
    },
    help: () => [
      { keys: "Enter", label: "traces" },
      { keys: "f", label: "failures" },
      { keys: "o", label: "HTML report" },
    ],
  }
}

export function tracesScreen(runId: string, suite: string, failuresOnly = false): Screen {
  const list = new DataList(`traces:${runId}:${suite}`)
  let samples: Sample[] = []
  let failures = failuresOnly
  let scroll = 0
  return {
    id: "traces",
    title: `${suite} traces`,
    capturing: () => list.filtering,
    enter(ui) {
      const e = ui.runs.artifacts(runId)?.evals.find((x) => x.suite === suite)
      samples = e?.file ? readSamples(e.file) : []
    },
    view(frame, area, ui) {
      const t = ui.theme
      const shown = failures ? samples.filter((s) => s.correct === false || !!s.error) : samples
      const page = { x: area.x + 2, y: area.y + 1, columns: area.columns - 4, rows: area.rows - 1 }
      const correct = samples.filter((s) => s.correct).length
      sectionTitle(frame, page.x, page.y, `${suite}`, ui, t.bg, `${samples.length} samples · ${correct} correct${failures ? " · showing failures" : ""}`)
      const body = { x: page.x, y: page.y + 2, columns: page.columns, rows: page.rows - 2 }
      const [left, right] = split(body, "columns", [Math.min(40, Math.floor(body.columns * 0.3)), -1], 2)
      if (!left || !right) return
      const li = panel(frame, left, t.raised, t.rule)
      list.draw(frame, { x: li.x - 1, y: li.y, columns: li.columns + 2, rows: li.rows }, ui, [{ label: "#", width: 5, align: "right" }, { label: "", width: 2 }, { label: "prompt", width: "flex" }], shown.map((s) => ({
        id: String(s.index),
        cells: [String(s.index), s.correct === true ? "✓" : s.correct === false ? "✗" : "·", s.prompt.replace(/\s+/g, " ")],
        search: `${s.prompt} ${s.response} ${s.category ?? ""}`,
        colors: [t.faint, s.correct === true ? t.good : s.correct === false ? t.bad : t.faint, undefined],
      })), { header: false, empty: failures ? "no failing samples" : "this suite stored no sample traces" })
      const s = shown.find((x) => String(x.index) === list.selected?.id)
      const ri = panel(frame, right, t.raised, t.rule, s ? `sample ${s.index}${s.category ? ` · ${s.category}` : ""}` : "sample", t.text, s?.correct ? t.good : s?.correct === false ? t.bad : t.faint)
      if (!s) return
      const blocks: [string, string, Rgb][] = [
        ["PROMPT", s.prompt, t.text],
        ...(s.reasoning ? [["REASONING", s.reasoning, t.muted] as [string, string, Rgb]] : []),
        ["RESPONSE", s.response || "(empty)", s.correct === false ? mix(t.text, t.bad, 0.25) : t.text],
        ["GOLD", s.gold ?? "-", t.good],
        ...(s.error ? [["ERROR", s.error, t.bad] as [string, string, Rgb]] : []),
      ]
      const lines: { text: string; color: Rgb; head?: boolean }[] = []
      for (const [h, body2, c] of blocks) {
        lines.push({ text: h, color: t.faint, head: true })
        for (const l of body2.split("\n").flatMap((x) => wrap(x, ri.columns) as string[])) lines.push({ text: l, color: c })
        lines.push({ text: "", color: c })
      }
      lines.push({ text: `finish ${s.finishReason ?? "?"} · ${s.completionTokens ?? "?"} tokens${s.decodeTokS ? ` · ${s.decodeTokS.toFixed(1)} tok/s` : ""}`, color: t.faint })
      scroll = Math.max(0, Math.min(scroll, lines.length - ri.rows))
      lines.slice(scroll, scroll + ri.rows).forEach((l, i) => put(frame, ri.x, ri.y + i, l.text, l.color, t.raised, { bold: l.head }))
    },
    keys(key) {
      if (list.keys(key)) {
        scroll = 0
        return true
      }
      if (key.name === "char" && key.text === "f") failures = !failures
      else if (key.name === "pagedown" || key.name === "right") scroll += 8
      else if (key.name === "pageup" || key.name === "left") scroll = Math.max(0, scroll - 8)
      else return false
      return true
    },
    help: () => [
      { keys: "↑↓", label: "sample" },
      { keys: "←→", label: "scroll" },
      { keys: "f", label: "failures" },
      { keys: "/", label: "search" },
    ],
  }
}

export function compareScreen(a: string, b: string): Screen {
  const list = new DataList(`compare:${a}:${b}`)
  return {
    id: "compare",
    title: "Compare",
    view(frame, area, ui) {
      const t = ui.theme
      const ra = ui.runs.get(a)
      const rb = ui.runs.get(b)
      if (!ra || !rb) return
      const c = compareRuns(ra, rb)
      const page = { x: area.x + 2, y: area.y + 1, columns: area.columns - 4, rows: area.rows - 1 }
      sectionTitle(frame, page.x, page.y, "A → B", ui, t.bg, `${ra.model} → ${rb.model}`)
      const verdictColor = c.comparability === "not_comparable" ? t.bad : c.comparability === "unknown" ? t.warn : t.good
      const end = pill(frame, page.x, page.y + 1, c.comparability.replace("_", " "), verdictColor, t.bg, t.bg)
      put(frame, end + 1, page.y + 1, truncate(c.explanation, page.columns - end), t.muted, t.bg)
      const inner = panel(frame, { x: page.x, y: page.y + 3, columns: page.columns, rows: page.rows - 3 }, t.raised, t.rule, `${c.improvements} better · ${c.regressions} worse`, t.text, t.accent)
      list.draw(frame, { x: inner.x - 1, y: inner.y, columns: inner.columns + 2, rows: inner.rows }, ui, [
        { label: "suite", width: "flex" },
        { label: "A", width: 8, align: "right" },
        { label: "B", width: 8, align: "right" },
        { label: "Δ", width: 8, align: "right" },
        { label: "note", width: 30 },
      ], c.deltas.map((d) => ({
        id: `${d.kind}:${d.name}`,
        cells: [d.name, fmt(d.a, 2), fmt(d.b, 2), d.delta === undefined ? "" : `${d.delta >= 0 ? "+" : ""}${d.delta.toFixed(2)}`, d.reason ?? (d.scaffoldA ? d.scaffoldA : "")],
        colors: [undefined, t.soft, t.soft, d.better === undefined ? t.faint : d.better > 0 ? t.good : d.better < 0 ? t.bad : t.muted, d.reason ? t.warn : t.faint],
      })))
    },
    keys(key) {
      return list.keys(key)
    },
  }
}
