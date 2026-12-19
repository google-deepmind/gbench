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
import { fileURLToPath } from "node:url"
import { isRunDir, parseEval, parseSample, readRun } from "../../src/gbench/artifacts.ts"

const fxPath = (f: string) => fileURLToPath(new URL(`../fixtures/gbench-0.7.1/${f}`, import.meta.url))

test("an errored eval run is read faithfully", () => {
  const run = readRun(fxPath("runs/gsm8k-error"))
  assert.deepEqual(run.problems, [])
  assert.equal(run.metadata?.models[0], "lfm3:1.7b-nvfp4")
  const cond = run.metadata?.conditions[0]
  assert.equal(cond?.scaffoldId, "sc_0e10884a")
  assert.equal(cond?.contractVersion, "2")
  assert.ok(cond?.covers.includes("decode"))
  assert.equal(run.evals.length, 1, "the failure in summary.json is not duplicated")
  const e = run.evals[0]
  assert.equal(e?.suite, "gsm8k")
  assert.equal(e?.status, "error")
  assert.equal(e?.accuracy, null, "a withheld score stays null, never 0")
  assert.match(e?.withheldReason ?? "", /raised before producing a score/)
  assert.equal(run.summary?.failed, 1)
})

test("the Golden Set is read from summary.json with its tasks", () => {
  const run = readRun(fxPath("runs/golden-error"))
  assert.equal(run.golden.length, 1)
  const g = run.golden[0]
  assert.equal(g?.status, "error")
  assert.equal(g?.total, 16)
  assert.equal(g?.passed, 9)
  assert.equal(g?.accuracyPercent, null)
  assert.equal(g?.tasks.length, 16)
  assert.equal(g?.tasks.find((t) => t.taskId === "code_canonical")?.passed, true)
  assert.ok(g?.harnessErrors[0]?.includes("tokenizer"))
})

test("unknown and missing fields never throw", () => {
  const e = parseEval({ eval_name: "x", accuracy: "71.5", leaderboard_comparable: false, leaderboard_comparable_reason: ["subset", "self-judged"], new_field: { a: 1 } })
  assert.equal(e.accuracy, 71.5)
  assert.equal(e.comparable, false)
  assert.deepEqual(e.comparableReasons, ["subset", "self-judged"])
  assert.deepEqual(e.raw.new_field, { a: 1 })
  assert.equal(parseEval({}).accuracy, null)
})

test("samples are normalised from sample_traces", () => {
  const s = parseSample({
    global_idx: 7,
    messages: [{ role: "system", content: "sys" }, { role: "user", content: [{ type: "text", text: "2+2?" }] }],
    response_text: "4",
    gold_answer: 4,
    is_correct: true,
    finish_reason: "stop",
  }, 0)
  assert.equal(s.index, 7)
  assert.equal(s.prompt, "2+2?")
  assert.equal(s.gold, "4")
  assert.equal(s.correct, true)
})

test("run directories are recognised", () => {
  assert.equal(isRunDir(fxPath("runs/gsm8k-error")), true)
  assert.equal(isRunDir(fxPath("runs")), false)
})
