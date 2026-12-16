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

// What the person lets agents do: defaults, caps, allowed suites, and a config
// file that holds anything at all.

import { test } from "node:test"
import assert from "node:assert/strict"
import { agentSettings, defaultAgentSettings, guardAgentMode, AgentNotAllowedError } from "../../src/core/agent.ts"
import type { RunMode } from "../../src/gbench/argv.ts"

const evals = (limit?: number, suites = ["gsm8k"]): RunMode => ({ kind: "evals", suites, maxOutputTokens: 256, ...(limit !== undefined ? { limit } : {}) })

test("an agent's eval run without --eval-limit gets the configured default", () => {
  const a = defaultAgentSettings()
  assert.equal((guardAgentMode(evals(), a) as { limit?: number }).limit, 20)
  assert.equal((guardAgentMode(evals(5), a) as { limit?: number }).limit, 5, "an explicit limit is kept")
  assert.equal((guardAgentMode(evals(), { ...a, evalLimit: 0 }) as { limit?: number }).limit, undefined, "0 = the whole suite")
})

test("the cap refuses more samples and turns 'the whole suite' into the cap", () => {
  const a = { ...defaultAgentSettings(), evalLimit: 0, maxEvalLimit: 50 }
  assert.throws(() => guardAgentMode(evals(500), a), (e: Error) => e instanceof AgentNotAllowedError && /at most 50/.test(e.message))
  assert.equal((guardAgentMode(evals(), a) as { limit?: number }).limit, 50)
  assert.equal((guardAgentMode(evals(0), a) as { limit?: number }).limit, 50, "--eval-limit 0 is not a way around the cap")
  assert.equal((guardAgentMode(evals(10), a) as { limit?: number }).limit, 10)
  const low = { ...defaultAgentSettings(), maxEvalLimit: 5 }
  assert.equal((guardAgentMode(evals(), low) as { limit?: number }).limit, 5, "the default (20) never goes past the cap (5)")
})

test("only the allowed suites, for evals and preflight; golden and perf are not suite runs", () => {
  const a = { ...defaultAgentSettings(), suites: ["gsm8k", "mmlu_pro"] }
  assert.throws(() => guardAgentMode(evals(2, ["gsm8k", "aime25"]), a), /not aime25/)
  assert.throws(() => guardAgentMode({ kind: "preflight", suites: ["swe_bench_pro"], maxOutputTokens: 1 }, a), /not swe_bench_pro/)
  assert.doesNotThrow(() => guardAgentMode(evals(2, ["mmlu_pro"]), a))
  assert.deepEqual(guardAgentMode({ kind: "golden" }, a), { kind: "golden" })
})

test("a config file with anything in it still gives valid settings", () => {
  assert.deepEqual(agentSettings({ agent: undefined as never }), defaultAgentSettings())
  const odd = agentSettings({ agent: { evalLimit: -3, maxEvalLimit: "9", suites: ["gsm8k", 4, " "], buildImages: "yes", exportFormat: "csv", readOnly: true, tools: "runs" } as never })
  assert.deepEqual(odd, { ...defaultAgentSettings(), suites: ["gsm8k"] })
  assert.equal(agentSettings({ agent: { evalLimit: 7.9 } as never }).evalLimit, 7)
})

test("trust-remote-code is the person's unless they allow it", () => {
  assert.equal(agentSettings({ agent: undefined as never }).trustRemoteCode, false)
  assert.equal(agentSettings({ agent: { trustRemoteCode: true } as never }).trustRemoteCode, true)
})

test("a failed job's error tail is gBench's own error lines", async () => {
  const { errorTail } = await import("../../src/core/jobs.ts")
  const log = [
    "2026-12-15 18:55:42 - gbench.cli - INFO - Selected 1 model(s)",
    "Traceback (most recent call last):",
    '  File "x.py", line 1, in <module>',
    "ModuleNotFoundError: No module named 'langdetect'",
    "2026-12-15 18:55:42 - gbench.runners.evals - ERROR - Eval 'ifeval' failed: [INFRA REQUIRED] ifeval cannot run: install langdetect",
    "2026-12-15 18:55:42 - gbench.cli - ERROR - 1 eval suite(s) produced no score: ifeval (INFRA REQUIRED). Exiting 2 (harness error).",
    "",
  ].join("\n")
  const tail = errorTail(log)
  assert.deepEqual(tail.map((l) => l.slice(0, 26)), ["ModuleNotFoundError: No mo", "2026-12-15 18:55:42 - gben", "2026-12-15 18:55:42 - gben"])
  assert.deepEqual(errorTail("all good\nscore 100%\n"), [])
  assert.equal(errorTail(Array.from({ length: 50 }, (_, i) => `ValueError: ${i}`).join("\n")).length, 6, "at most six")
})
