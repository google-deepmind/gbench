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

// gbench tui runs | show | traces | compare | gate | leaderboard | annotate | rm

import { readSamples } from "../../gbench/artifacts.ts"
import { compareRuns, gate, type GateRule } from "../../core/compare.ts"
import { buildLeaderboard, leaderboardMarkdown } from "../../core/leaderboard.ts"
import { RunIndex, type RunSummary } from "../../core/runs.ts"
import type { Services } from "../../core/services.ts"
import { CliError } from "../envelope.ts"
import { register } from "../registry.ts"
import { runView } from "../views.ts"

async function index(svc: Services): Promise<RunIndex> {
  const idx = new RunIndex(svc.config.resultsDir)
  try {
    idx.setCatalog((await svc.gbench.load()).catalog)
  } catch {
    // results stay readable without gbench installed
  }
  return idx
}

/** Accepts a run id, a unique prefix, or "latest". */
function resolveRun(idx: RunIndex, id: string): RunSummary {
  const runs = idx.list({ includeArchived: true })
  if (id === "latest") {
    const r = runs[0]
    if (!r) throw new CliError("not_found", "there are no runs yet")
    return r
  }
  const exact = runs.find((r) => r.id === id)
  if (exact) return exact
  const pref = runs.filter((r) => r.id.startsWith(id))
  if (pref.length === 1 && pref[0]) return pref[0]
  throw new CliError("not_found", pref.length ? `ambiguous run id ${id} (${pref.length} matches)` : `no run ${id}`, { hint: "gbench tui runs" })
}

const fmt = (v: number | null | undefined, unit = "") => (v === null || v === undefined ? "-" : `${v.toFixed(2)}${unit}`)

register(
  {
    name: "runs",
    summary: "List runs (newest first) with their gbench scores",
    opts: [
      { name: "model", type: "string", description: "Filter by model (substring)" },
      { name: "archived", type: "boolean", description: "Include archived runs" },
      { name: "no-scores", type: "boolean", description: "Omit per-suite scores" },
    ],
    async run(ctx) {
      const idx = await index(ctx.svc)
      const m = (ctx.args.model as string | undefined)?.toLowerCase()
      const runs = idx.list({ includeArchived: ctx.args.archived === true }).filter((r) => !m || r.model.toLowerCase().includes(m))
      const items = runs.map((r) => runView(r, !ctx.args.noScores))
      const text = runs.map((r) => `${r.id.padEnd(48)} ${r.status.padEnd(15)} ${r.model.padEnd(24)} ${r.scores.filter((s) => s.unit === "%").map((s) => `${s.name}=${fmt(s.value)}`).join(" ")}`).join("\n") || "no runs"
      return { data: items, list: items, text }
    },
  },
  {
    name: "show",
    summary: "One run: metadata, scores, provenance (scaffold/subject ids)",
    opts: [{ name: "run", type: "string", positional: true, required: true, description: "run_id, prefix or latest" }],
    async run(ctx) {
      const idx = await index(ctx.svc)
      const r = resolveRun(idx, ctx.args.run as string)
      const a = idx.artifacts(r.id)
      const data = {
        ...runView(r),
        command: r.meta?.command,
        outcome: r.meta?.outcome_label,
        gbench_version: r.meta?.gbench_version,
        gbench_commit: a?.metadata?.gbenchCommit,
        conditions: a?.metadata?.conditions,
        golden: a?.golden.map((g) => ({ status: g.status, passed: g.passed, failed: g.failed, errors: g.errors, harness_errors: g.harnessErrors, tasks: g.tasks.map((t) => ({ task_id: t.taskId, status: t.status })) })),
        problems: r.problems,
      }
      const text = [
        `${r.id}  ${r.status}  ${r.model}${r.quant ? ` (${r.quant})` : ""}`,
        r.meta?.command ? `$ ${r.meta.command}` : "",
        `scaffold ${r.scaffoldIds.join(", ") || "-"} · subject ${r.subjectIds.join(", ") || "-"}`,
        ...r.scores.map((s) => `  ${s.name.padEnd(26)} ${fmt(s.value, s.unit).padStart(10)}  ${s.status}${s.comparable === false ? `  not comparable: ${s.comparableReasons.join("; ")}` : ""}`),
      ].filter(Boolean).join("\n")
      return { data, text }
    },
  },
  {
    name: "traces",
    summary: "Sample traces of a suite in a run (prompt, response, gold, correctness)",
    opts: [
      { name: "run", type: "string", positional: true, required: true, description: "run_id, prefix or latest" },
      { name: "suite", type: "string", positional: true, description: "Suite (default: the first eval)" },
      { name: "failures", type: "boolean", description: "Only incorrect or errored samples" },
      { name: "grep", type: "string", description: "Only samples whose prompt/response contain this text" },
    ],
    async run(ctx) {
      const idx = await index(ctx.svc)
      const r = resolveRun(idx, ctx.args.run as string)
      const a = idx.artifacts(r.id)
      const suite = (ctx.args.suite as string | undefined) ?? a?.evals[0]?.suite
      const e = a?.evals.find((x) => x.suite === suite)
      if (!e) throw new CliError("not_found", `no eval ${suite ?? ""} in ${r.id}`, { data: { suites: a?.evals.map((x) => x.suite) ?? [] } })
      let samples = e.file ? readSamples(e.file) : []
      if (ctx.args.failures) samples = samples.filter((s) => s.correct === false || !!s.error)
      const g = (ctx.args.grep as string | undefined)?.toLowerCase()
      if (g) samples = samples.filter((s) => `${s.prompt}\n${s.response}`.toLowerCase().includes(g))
      const items = samples.map((s) => ({ index: s.index, key: s.key, category: s.category, correct: s.correct, status: s.status, error: s.error, finish_reason: s.finishReason, prompt: s.prompt, response: s.response, reasoning: s.reasoning, gold: s.gold, completion_tokens: s.completionTokens }))
      const text = items.map((s) => `#${s.index} ${s.correct === true ? "✓" : s.correct === false ? "✗" : "·"} ${s.error ?? ""}\n  Q: ${s.prompt.slice(0, 200).replace(/\n/g, " ")}\n  A: ${s.response.slice(0, 200).replace(/\n/g, " ")}\n  gold: ${s.gold ?? "-"}`).join("\n") || "no samples"
      return { data: items, list: items, text }
    },
  },
  {
    name: "compare",
    summary: "Compare two runs under the Scaffold Contract (A = baseline, B = candidate)",
    opts: [
      { name: "a", type: "string", positional: true, required: true, description: "Baseline run" },
      { name: "b", type: "string", positional: true, required: true, description: "Candidate run" },
    ],
    async run(ctx) {
      const idx = await index(ctx.svc)
      const c = compareRuns(resolveRun(idx, ctx.args.a as string), resolveRun(idx, ctx.args.b as string))
      const text = [`${c.a} → ${c.b}`, `${c.comparability}: ${c.explanation}`, ...c.deltas.map((d) => `  ${d.name.padEnd(26)} ${fmt(d.a).padStart(8)} → ${fmt(d.b).padStart(8)}  ${d.delta === undefined ? d.reason ?? "" : `${d.delta >= 0 ? "+" : ""}${d.delta.toFixed(2)}`}`), `${c.improvements} better · ${c.regressions} worse`].join("\n")
      return { data: c, text, exitCode: c.comparability === "not_comparable" ? 2 : 0 }
    },
  },
  {
    name: "gate",
    summary: "Regression gate: exit 0 pass, 1 fail, 2 not comparable / no overlap",
    opts: [
      { name: "baseline", type: "string", positional: true, required: true, description: "Baseline run" },
      { name: "candidate", type: "string", positional: true, required: true, description: "Candidate run" },
      { name: "max-drop", type: "number", default: 0, description: "Largest allowed drop for every suite (metric units)" },
      { name: "rule", type: "list", description: "Per-suite rule suite:maxDrop (e.g. gsm8k:1.5)" },
    ],
    async run(ctx) {
      const idx = await index(ctx.svc)
      const rules: GateRule[] = ((ctx.args.rule as string[] | undefined) ?? []).map((r) => {
        const [suite, drop] = r.split(":")
        if (!suite || drop === undefined || !Number.isFinite(Number(drop))) throw new CliError("invalid_args", `bad --rule ${r} (expected suite:maxDrop)`)
        return { suite, maxDrop: Number(drop) }
      })
      rules.push({ suite: "*", maxDrop: ctx.args.maxDrop as number })
      const g = gate(resolveRun(idx, ctx.args.baseline as string), resolveRun(idx, ctx.args.candidate as string), rules)
      const data = { verdict: g.verdict, failures: g.failures, checked: g.checked, comparability: g.comparison.comparability, explanation: g.comparison.explanation, deltas: g.comparison.deltas }
      const text = `${g.verdict.toUpperCase()} (${g.comparison.comparability}): checked ${g.checked.length}${g.failures.map((f) => `\n  ✗ ${f.suite} dropped ${f.drop.toFixed(2)} > ${f.maxDrop}`).join("")}`
      return { data, text, exitCode: g.exitCode }
    },
  },
  {
    name: "leaderboard",
    summary: "Latest valid score per model and suite (gbench's numbers; mean is gbench tui's)",
    opts: [
      { name: "comparable", type: "boolean", description: "Only leaderboard_comparable results" },
      { name: "pillar", type: "string", description: "Only one pillar" },
      { name: "markdown", type: "boolean", description: "Markdown table output" },
    ],
    async run(ctx) {
      const idx = await index(ctx.svc)
      const lb = buildLeaderboard(idx.list(), { comparableOnly: ctx.args.comparable === true, pillar: ctx.args.pillar as string | undefined })
      const items = lb.rows.map((r, i) => ({ rank: i + 1, model: r.model, quant: r.quant, mean_pct_gbtui: r.mean, scores: Object.fromEntries(Object.entries(r.scores).map(([k, v]) => [k, { value: v.value, run_id: v.runId, leaderboard_comparable: v.comparable, scaffold_id: v.scaffoldId }])), pillar_means: r.pillarMeans, runs: r.runs }))
      return { data: { suites: lb.suites, comparable_only: lb.comparableOnly, rows: items }, text: leaderboardMarkdown(lb) }
    },
  },
  {
    name: "annotate",
    summary: "Notes, tags and validity of a run (stored in gbtui.json, never in gbench's files)",
    opts: [
      { name: "run", type: "string", positional: true, required: true, description: "run_id, prefix or latest" },
      { name: "note", type: "string", description: "Free-text note" },
      { name: "tag", type: "list", description: "Tags (replace the current ones)" },
      { name: "invalid", type: "string", description: "Mark invalid, with a reason (excluded from the leaderboard)" },
      { name: "valid", type: "boolean", description: "Mark valid again" },
      { name: "archive", type: "boolean", description: "Archive (hide) or --no-archive to restore" },
    ],
    async run(ctx) {
      const idx = await index(ctx.svc)
      const r = resolveRun(idx, ctx.args.run as string)
      const a = ctx.args
      const patch = {
        ...(a.note !== undefined ? { notes: a.note as string } : {}),
        ...(a.tag !== undefined ? { tags: a.tag as string[] } : {}),
        ...(a.invalid !== undefined ? { valid: false, invalid_reason: a.invalid as string } : {}),
        ...(a.valid ? { valid: true, invalid_reason: undefined } : {}),
        ...(a.archive !== undefined ? { archived: a.archive as boolean } : {}),
      }
      const updated = idx.annotate(r.id, patch)
      return { data: updated ? runView(updated, false) : undefined, text: `annotated ${r.id}` }
    },
  },
  {
    name: "rm",
    summary: "Delete a run folder (inside the results directory only)",
    opts: [
      { name: "run", type: "string", positional: true, required: true, description: "run_id" },
      { name: "yes", alias: "y", type: "boolean", description: "Confirm deletion" },
    ],
    async run(ctx) {
      const idx = await index(ctx.svc)
      const r = resolveRun(idx, ctx.args.run as string)
      if (!ctx.args.yes) throw new CliError("invalid_args", `this deletes ${r.dir}`, { hint: `gbench tui rm ${r.id} --yes` })
      if (!idx.remove(r.id)) throw new CliError("not_found", `could not delete ${r.id}`)
      return { data: { removed: r.id }, text: `removed ${r.id}` }
    },
  },
)

