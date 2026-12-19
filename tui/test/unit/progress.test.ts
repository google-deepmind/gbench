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
import { readFileSync } from "node:fs"
import { fileURLToPath } from "node:url"
import {
  applyDirCounts,
  feedLine,
  fraction,
  initialProgress,
  scanRunDir,
  suiteOfEvalFile,
  type ProgressState,
} from "../../src/gbench/progress.ts"

const fxPath = (f: string) => fileURLToPath(new URL(`../fixtures/gbench-0.7.1/${f}`, import.meta.url))
const replay = (log: string, start: ProgressState = initialProgress()) =>
  readFileSync(fxPath(log), "utf8").split("\n").reduce(feedLine, start)

test("a real eval log yields the run directory, the suite and the last error", () => {
  const s = replay("runs/gsm8k-error.log", initialProgress(1, "evals"))
  assert.match(s.resultDir ?? "", /12-10-174225$/)
  assert.equal(s.suite, "gsm8k")
  assert.equal(s.pillar, "evals")
  assert.equal(s.phase, "collecting")
  assert.match(s.lastError ?? "", /produced no score/)
  assert.ok(s.understood)
})

test("a real golden log yields the task count and the verdict", () => {
  const s = replay("runs/golden-error.log")
  assert.equal(s.pillar, "golden")
  assert.equal(s.step, "16 tasks")
  assert.equal(fraction(s), undefined, "no per-task lines: indeterminate")
  assert.equal(s.goldenVerdict, "ERRORED")
})

test("the tqdm bar and pool lines are parsed", () => {
  let s = initialProgress(3, "evals")
  s = feedLine(s, "Eval [GPQA]:  40%|████      | 8/20 [00:04<00:06,  2.0it/s]")
  assert.equal(s.suite, "gpqa")
  assert.equal(s.suiteDone, 8)
  assert.equal(s.suiteTotal, 20)
  s = feedLine(s, "[pool] lcb started (2/4 slots)")
  s = feedLine(s, "[pool] mrcr started")
  s = feedLine(s, "[pool] lcb finished: accuracy 41.0")
  assert.deepEqual(s.running, ["mrcr"])
  assert.equal(fraction(s), 0.4 / 3)
})

test("performance lines set a readable step", () => {
  let s = initialProgress()
  s = feedLine(s, "Running serving benchmarks (text) - campaign: chat-like")
  assert.equal(s.pillar, "performance")
  assert.equal(s.step, "serving text · chat-like")
  s = feedLine(s, "Benchmark [b32] 3/5 starting")
  assert.equal(s.step, "serving [b32] 3/5")
  s = feedLine(s, "Sweep rep 2/3")
  assert.equal(s.step, "stress sweep 2/3")
})

test("unknown lines leave the state untouched (same object)", () => {
  const s = initialProgress()
  assert.equal(feedLine(s, "some line gbench may print one day"), s)
  assert.equal(fraction(s), undefined)
})

test("suite names with underscores are resolved from known suites or the file", () => {
  const dir = fxPath("runs/gsm8k-error")
  const file = "eval_gsm8k_lfm3:1.7b-nvfp4_remote-endpoint.json"
  assert.equal(suiteOfEvalFile(dir, "eval_gpqa_diamond_m_hf.json", ["gpqa", "gpqa_diamond"]), "gpqa_diamond")
  assert.equal(suiteOfEvalFile(dir, file), "gsm8k")
})

test("the run directory is the authoritative count", () => {
  const counts = scanRunDir(fxPath("runs/gsm8k-error"))
  assert.deepEqual(counts.evals, ["gsm8k"])
  assert.equal(counts.summary, true)
  const s = applyDirCounts(initialProgress(2, "evals"), counts)
  assert.equal(s.done, 1)
  assert.equal(s.phase, "done")
  assert.equal(fraction(s), 1)
})
