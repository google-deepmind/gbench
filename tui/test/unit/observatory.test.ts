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

import { test } from "node:test"
import assert from "node:assert/strict"
import { detectCaller } from "../../src/core/origin.ts"
import { describeEvent, actorOf } from "../../src/ui/widgets/notebook.ts"
import { radarAxes, renderReport } from "../../src/core/report.ts"
import { webColors } from "../../src/ui/theme/theme.ts"

test("coding agents are recognised from their environment", () => {
  assert.deepEqual(detectCaller({ CLAUDECODE: "1" }), { origin: "agent", agent: "claude-code" })
  assert.deepEqual(detectCaller({ GEMINI_CLI: "1" }), { origin: "agent", agent: "gemini-cli" })
  assert.deepEqual(detectCaller({ GBTUI_AGENT: "my-bot" }), { origin: "agent", agent: "my-bot" })
  assert.deepEqual(detectCaller({}), { origin: "cli" })
  assert.deepEqual(detectCaller({}, "agent"), { origin: "agent", agent: "agent" })
  assert.deepEqual(detectCaller({ CLAUDECODE: "1" }, "cli"), { origin: "cli" }, "an explicit --origin cli wins")
})

test("the lab notebook narrates events and skips noise", () => {
  const base = { ts: "2026-12-10T18:00:00Z", origin: "agent", agent: "claude-code" }
  assert.equal(describeEvent({ ...base, event: "run_started", kind: "evals", endpoint: "lfm3", runtime: "host" })?.text, "starts evals on lfm3", "an old event that still names a runtime reads fine")
  assert.equal(describeEvent({ ...base, event: "run_finished", status: "verdict_failed", exit_code: 1 })?.tone, "warn")
  assert.equal(describeEvent({ ...base, event: "progress" }), undefined)
  assert.equal(actorOf({ origin: "tui" }), "you")
  assert.equal(actorOf(base), "claude-code")
})

test("the HTML report escapes and marks non-comparable scores", () => {
  const html = renderReport({ rows: [{ model: "<m>", scores: { gsm8k: { value: 33.3, runId: "r1", comparable: false } }, pillarMeans: {}, runs: 1, lastRun: "" , mean: 33.3 }], suites: ["gsm8k"], comparableOnly: false }, [], webColors("nord"))
  assert.ok(html.includes("&lt;m&gt;"))
  assert.ok(html.includes("33.3°"))
  assert.ok(!html.includes("<m>"))
})

test("the HTML report draws the ranking, pillars and runs over time as inline SVG", () => {
  const lb = {
    rows: [
      { model: "a<b", quant: "q4", scores: { gsm8k: { value: 80, runId: "r2" } }, pillarMeans: { "MATHEMATICS & PROOFS": 80 }, runs: 1, lastRun: "", mean: 80 },
      { model: "c", scores: { gsm8k: { value: 20, runId: "r1", comparable: false } }, pillarMeans: { "MATHEMATICS & PROOFS": 20 }, runs: 1, lastRun: "", mean: 20 },
    ],
    suites: ["gsm8k"],
    comparableOnly: false,
  }
  const run = (id: string, model: string, started: string, v: number) => ({ id, dir: "/x", started, status: "ok" as const, model, kind: "evals", valid: true, archived: false, tags: [], problems: [], scaffoldIds: [], subjectIds: [], meanPct: v, scores: [{ kind: "eval" as const, name: "gsm8k", value: v, unit: "%" as const, status: "ok", comparableReasons: [] }] })
  const html = renderReport(lb, [run("r1", "c", "2026-12-10T10:00:00Z", 20), run("r2", "a<b", "2026-12-11T10:00:00Z", 80)], webColors("gdm"))
  assert.match(html, /<h2>Ranking<\/h2>/)
  assert.match(html, /<h2>By pillar<\/h2>/)
  assert.match(html, /<h2>Runs over time<\/h2>/)
  assert.equal((html.match(/<circle /g) ?? []).length, 2, "one dot per scored run")
  assert.ok(!html.includes("a<b"), "names are escaped inside the SVG too")
  assert.match(html, /class="num cell partial"/, "a partial score is hatched")
  assert.ok(!/<script src|<link /.test(html), "one standalone file")
})

test("radar charts: pillars as axes when there are 3+, else suites; none under 3 axes", () => {
  const row = (model: string, pillarMeans: Record<string, number>, scores: Record<string, number>) => ({
    model, pillarMeans, runs: 1, lastRun: "", mean: 50,
    scores: Object.fromEntries(Object.entries(scores).map(([k, v]) => [k, { value: v, runId: "r" }])),
  })
  const three = { rows: [row("a", { A: 10, B: 20, C: 30 }, { x: 1 }), row("b", { A: 50 }, { y: 2 })], suites: ["x", "y"], comparableOnly: false }
  assert.deepEqual(radarAxes(three), { kind: "pillar", axes: ["A", "B", "C"] })
  const bySuite = { rows: [row("a", { A: 1 }, { x: 1, y: 2, z: 3 })], suites: ["x", "y", "z"], comparableOnly: false }
  assert.deepEqual(radarAxes(bySuite)?.kind, "suite")
  assert.equal(radarAxes({ rows: [row("a", { A: 1 }, { x: 1 })], suites: ["x"], comparableOnly: false }), undefined)
  const html = renderReport(three, [], webColors("gdm"))
  assert.match(html, /<h2>Profiles<\/h2>/)
  assert.equal((html.match(/class="chart radar"/g) ?? []).length, 3, "the top 3 together, then one per model")
  assert.match(html, /\nb: not run \(drawn at 0\)/, "a missing pillar is said, not hidden")
  assert.ok(!renderReport(bySuite, [], webColors("gdm")).includes(`class="radar-grid"`), "one model: no per-model grid")
})
