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
import { cpSync, existsSync, mkdtempSync } from "node:fs"
import { tmpdir } from "node:os"
import { join } from "node:path"
import { fileURLToPath } from "node:url"
import { compareRuns, gate } from "../../src/core/compare.ts"
import { buildLeaderboard, leaderboardMarkdown } from "../../src/core/leaderboard.ts"
import { RunIndex, type RunSummary, type Score } from "../../src/core/runs.ts"

const sc = (name: string, value: number | null, extra: Partial<Score> = {}): Score =>
  ({ kind: "eval", name, value, unit: "%", status: "success", comparableReasons: [], scaffoldId: "sc_1", ...extra })

const run = (id: string, model: string, scores: Score[], extra: Partial<RunSummary> = {}): RunSummary => ({
  id, dir: `/r/${id}`, started: id, status: "ok", model, kind: "evals", scores,
  scaffoldIds: [...new Set(scores.map((s) => s.scaffoldId).filter((x): x is string => !!x))],
  subjectIds: [`su_${model}`], tags: [], valid: true, archived: false, problems: [], ...extra,
})

test("model comparison under a held scaffold", () => {
  const a = run("1", "A", [sc("gsm8k", 70), sc("gpqa", 40)])
  const b = run("2", "B", [sc("gsm8k", 75), sc("gpqa", 38)])
  const c = compareRuns(a, b)
  assert.equal(c.comparability, "model")
  assert.equal(c.improvements, 1)
  assert.equal(c.regressions, 1)
  assert.equal(c.deltas.find((d) => d.name === "gsm8k")?.delta, 5)
})

test("both ids moved → not comparable; gate exits 2", () => {
  const a = run("1", "A", [sc("gsm8k", 70)])
  const b = run("2", "B", [sc("gsm8k", 75, { scaffoldId: "sc_2" })])
  assert.equal(compareRuns(a, b).comparability, "not_comparable")
  assert.equal(compareRuns(a, b).deltas[0]?.comparable, false)
  const g = gate(a, b)
  assert.equal(g.verdict, "not_comparable")
  assert.equal(g.exitCode, 2)
})

test("gate: drops beyond the threshold fail; latency is lower-is-better", () => {
  const a = run("1", "A", [sc("gsm8k", 70), { ...sc("serve ttft", 100), kind: "perf", unit: "ms" }])
  const b = run("2", "B", [sc("gsm8k", 69), { ...sc("serve ttft", 90), kind: "perf", unit: "ms" }])
  assert.equal(gate(a, b, [{ suite: "*", maxDrop: 2 }]).verdict, "pass")
  const strict = gate(a, b, [{ suite: "gsm8k", maxDrop: 0.5 }])
  assert.equal(strict.verdict, "fail")
  assert.equal(strict.exitCode, 1)
  assert.deepEqual(strict.failures.map((f) => f.suite), ["gsm8k"])
})

test("leaderboard: latest valid score wins; withheld, errored and invalid excluded", () => {
  const runs = [
    run("2026-01", "A", [sc("gsm8k", 60, { pillar: "MATH" })]),
    run("2026-02", "A", [sc("gsm8k", 70, { pillar: "MATH" }), sc("gpqa", null), sc("aime", 10, { status: "error" })]),
    run("2026-03", "A", [sc("gsm8k", 99)], { valid: false }),
    run("2026-02", "B", [sc("gsm8k", 80, { pillar: "MATH", comparable: false })]),
  ]
  const lb = buildLeaderboard(runs)
  assert.deepEqual(lb.rows.map((r) => [r.model, r.scores.gsm8k?.value]), [["B", 80], ["A", 70]])
  assert.deepEqual(lb.suites, ["gsm8k"])
  assert.equal(lb.rows[1]?.pillarMeans.MATH, 70)
  const comparable = buildLeaderboard(runs, { comparableOnly: true })
  assert.deepEqual(comparable.rows.map((r) => r.model), ["A"])
  assert.match(leaderboardMarkdown(lb), /not a gbench metric/)
})

test("run index reads bare gbench dirs, annotates and refuses to delete outside", () => {
  const root = mkdtempSync(join(tmpdir(), "gbtui-runs-"))
  const fx = fileURLToPath(new URL("../fixtures/gbench-0.7.1/runs/gsm8k-error", import.meta.url))
  cpSync(fx, join(root, "imported"), { recursive: true })
  const idx = new RunIndex(root)
  const runs = idx.list()
  assert.equal(runs.length, 1)
  assert.equal(runs[0]?.status, "harness_error")
  assert.equal(runs[0]?.model, "lfm3:1.7b-nvfp4")
  assert.deepEqual(runs[0]?.scaffoldIds, ["sc_0e10884a"])
  assert.equal(runs[0]?.scores[0]?.value, null)
  idx.annotate("imported", { notes: "CDN blocked", valid: false })
  assert.equal(idx.get("imported")?.notes, "CDN blocked")
  assert.equal(idx.get("imported")?.valid, false)
  assert.equal(idx.remove("../etc"), "no such run")
  // A run that ended in a harness error deletes like any other.
  assert.equal(idx.remove("imported"), undefined)
  assert.equal(existsSync(join(root, "imported")), false)
})
