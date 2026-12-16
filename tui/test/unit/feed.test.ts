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
import { buildFeed } from "../../src/ui/widgets/notebook.ts"
import type { GbtEvent } from "../../src/core/events.ts"

test("the notebook folds a run's events into one entry", () => {
  const ev = (ts: string, e: Partial<GbtEvent>) => ({ ts: `2026-12-11T09:${ts}Z`, origin: "agent", ...e }) as GbtEvent
  const feed = buildFeed([
    ev("00:00", { event: "endpoint_added", agent: "claude-code", endpoint: "lfm3", tokenizer: "LiquidAI/LFM3-1.7B" } as Partial<GbtEvent>),
    ev("01:00", { event: "run_started", agent: "claude-code", run_id: "r1", endpoint: "lfm3", runtime: "sbx", kind: "evals" } as Partial<GbtEvent>),
    ev("01:02", { event: "suite_started", agent: "claude-code", run_id: "r1", suite: "gsm8k" } as Partial<GbtEvent>),
    ev("01:30", { event: "suite_started", agent: "claude-code", run_id: "r1", suite: "aime" } as Partial<GbtEvent>),
    ev("01:45", { event: "run_finished", agent: "claude-code", run_id: "r1", status: "harness_error", exit_code: 2 } as Partial<GbtEvent>),
  ])
  assert.equal(feed.length, 2)
  assert.equal(feed[0]?.kind, "note")
  const run = feed[1]
  assert.ok(run?.kind === "run")
  assert.deepEqual(run.suites, ["gsm8k", "aime"])
  assert.equal(run.status, "harness_error")
  assert.equal(run.actor, "claude-code")
  assert.equal(run.endpoint, "lfm3")
  assert.equal(((run.end ?? 0) - run.at) / 1000, 45)
})
