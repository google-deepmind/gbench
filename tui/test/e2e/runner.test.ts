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

// The runner end to end against a scripted fake gbench (test/fake/gbench).

import { test } from "node:test"
import assert from "node:assert/strict"
import { existsSync, mkdtempSync, readFileSync } from "node:fs"
import { tmpdir } from "node:os"
import { join } from "node:path"
import { fileURLToPath } from "node:url"
import { listHeartbeats } from "../../src/core/active.ts"
import { readEvents, eventsFile } from "../../src/core/events.ts"
import { preflightChecks } from "../../src/core/provision.ts"
import { missingEndpointKey, RunActiveError, withEndpointKey } from "../../src/core/runner.ts"
import { createServices } from "../../src/core/services.ts"

const fake = fileURLToPath(new URL("../fake/gbench", import.meta.url))

function services(mode = "ok", extra: NodeJS.ProcessEnv = {}) {
  const root = mkdtempSync(join(tmpdir(), "gbtui-e2e-"))
  return createServices({
    ...process.env,
    GBTUI_HOME: join(root, "config"),
    GBTUI_CACHE: join(root, "cache"),
    GBTUI_DATA: join(root, "data"),
    GBTUI_GBENCH: fake,
    FAKE_GBENCH_MODE: mode,
    OPENAI_API_KEY: "sk-test-secret-123456",
    GBTUI_NO_NOTIFY: "1",
    ...extra,
  })
}

const endpoint = { name: "lfm3", baseUrl: "http://127.0.0.1:11434/v1", model: "lfm3:1.7b-nvfp4", tokenizer: "LiquidAI/LFM3-1.7B" }

test("a successful eval run: progress, artifacts, gbtui.json, events, heartbeat", async () => {
  const svc = services()
  const handle = await svc.runner.start({ endpoint, mode: { kind: "evals", suites: ["gsm8k", "gpqa_diamond"], maxOutputTokens: 64, limit: 4 }, origin: "tui" })
  let sawBar = false
  handle.on("progress", (p) => {
    if (p.suiteTotal === 4) sawBar = true
  })
  const r = await handle.done
  assert.equal(r.meta.status, "ok", handle.lines.join("\n"))
  assert.equal(r.exit.outcome, "ok")
  assert.ok(sawBar, "tqdm bars split on \\r were parsed")
  assert.equal(handle.progress.done, 2)
  assert.equal(handle.fraction, 1)
  assert.deepEqual(r.artifacts?.evals.map((e) => e.suite).sort(), ["gpqa_diamond", "gsm8k"])
  assert.equal(r.artifacts?.evals[0]?.accuracy, 75)
  const meta = JSON.parse(readFileSync(join(handle.runDir, "gbtui.json"), "utf8"))
  assert.equal(meta.status, "ok")
  assert.equal(meta.runtime, undefined, "gbench runs where gbench tui runs: no runtime recorded")
  assert.match(meta.command, /--evals gsm8k gpqa_diamond/)
  const log = readFileSync(join(handle.runDir, "gbtui.log"), "utf8")
  assert.ok(!log.includes("sk-test-secret-123456"))
  const { events } = readEvents(eventsFile(svc.config.paths.cache))
  assert.deepEqual(events.map((e) => e.event).filter((e) => e !== "progress"), ["run_started", "suite_started", "suite_started", "run_finished"])
  assert.equal(listHeartbeats(svc.config.paths.cache)[0]?.outcome, "ok")
})

test("a harness error (exit 2) is not a verdict", async () => {
  const svc = services("error")
  const handle = await svc.runner.start({ endpoint, mode: { kind: "evals", suites: ["gsm8k"], maxOutputTokens: 64 }, origin: "tui" })
  const r = await handle.done
  assert.equal(r.meta.status, "harness_error")
  assert.equal(r.exit.isVerdict, false)
  assert.match(handle.progress.lastError ?? "", /produced no score/)
})

test("one run at a time; cancel stops the process group", async () => {
  const svc = services("slow")
  const a = await svc.runner.start({ endpoint, mode: { kind: "evals", suites: ["gsm8k", "aime"], maxOutputTokens: 64 }, origin: "tui" })
  await assert.rejects(svc.runner.start({ endpoint, mode: { kind: "golden" }, origin: "tui" }), RunActiveError)
  await new Promise((r) => setTimeout(r, 1200))
  await a.cancel(500)
  const r = await a.done
  assert.equal(r.meta.status, "cancelled")
  assert.ok(!existsSync(join(svc.config.paths.config, "run.lock")), "lock released")
})

test("runs started in the same second get distinct folders", async () => {
  const svc = services()
  const a = await svc.runner.plan({ endpoint, mode: { kind: "golden" }, origin: "tui" })
  const { mkdirSync } = await import("node:fs")
  mkdirSync(a.runDir, { recursive: true })
  const b = await svc.runner.plan({ endpoint, mode: { kind: "golden" }, origin: "tui" })
  assert.notEqual(a.runDir, b.runDir)
})

test("a batch queues: each job waits for the run lock, then runs, oldest first", { timeout: 120_000 }, async () => {
  const { Jobs } = await import("../../src/core/jobs.ts")
  const svc = services("slow")
  await svc.config.upsertEndpoint({ ...endpoint, name: "a" }, true)
  await svc.config.upsertEndpoint({ ...endpoint, name: "b" })
  await svc.config.upsertEndpoint({ ...endpoint, name: "c" })
  const jobs = new Jobs(svc.config.paths.cache)
  const ids = ["a", "b", "c"].map((name) => jobs.create({ endpoint: name, mode: { kind: "evals", suites: ["gsm8k"], maxOutputTokens: 64 } }).job_id)
  // The workers start from this checkout's entry point, as the TUI starts them.
  for (const id of ids) assert.ok(jobs.launchWorker(id, svc.env), "a worker process")
  const deadline = Date.now() + 100_000
  while (ids.some((id) => !["done", "failed", "cancelled"].includes(jobs.get(id)?.status ?? "")) && Date.now() < deadline) {
    await new Promise((r) => setTimeout(r, 500))
  }
  const done = ids.map((id) => jobs.get(id)!)
  assert.deepEqual(done.map((j) => j.status), ["done", "done", "done"], JSON.stringify(done.map((j) => [j.status, j.error])))
  const runs = done.map((j) => j.run_id as string)
  // First in, first out: run folders are named by start time.
  assert.deepEqual([...runs].sort(), runs, `ran out of order: ${runs.join(", ")}`)
  assert.ok(readEvents(eventsFile(svc.config.paths.cache)).events.some((e) => e.event === "run_started" && e.origin === "job"), "batch runs are the queue's")
})

test("the endpoint key reaches gbench only for an endpoint that asked for one", async () => {
  const keys = join(mkdtempSync(join(tmpdir(), "gbtui-keys-")), "keys.log")
  const svc = services("ok", { FAKE_GBENCH_KEY_LOG: keys, OMLX_KEY: "sk-omlx-own-key-7890" })
  const mode = { kind: "evals" as const, suites: ["gsm8k"], maxOutputTokens: 64, limit: 1 }
  for (const ep of [
    endpoint, // asked for no key: OPENAI_API_KEY is withheld
    { ...endpoint, name: "omlx", apiKeyEnv: "OPENAI_API_KEY" }, // answered 401, opened by $OPENAI_API_KEY
    { ...endpoint, name: "own", apiKeyEnv: "OMLX_KEY" }, // its own variable, copied to OPENAI_API_KEY
  ]) {
    const h = await svc.runner.start({ endpoint: ep, mode, origin: "tui" })
    const r = await h.done
    assert.equal(r.meta.status, "ok", h.lines.join("\n"))
    assert.ok(!h.lines.join("\n").includes("sk-omlx-own-key-7890"), "the endpoint's own key is redacted")
  }
  assert.deepEqual(readFileSync(keys, "utf8").trim().split("\n"), ["<none>", "sk-test-secret-123456", "sk-omlx-own-key-7890"])
})

test("the preflight gets the same endpoint key as the run, so a check that calls the endpoint is not refused", async () => {
  const keys = join(mkdtempSync(join(tmpdir(), "gbtui-keys-")), "keys.log")
  const svc = services("ok", { FAKE_GBENCH_KEY_LOG: keys, OMLX_KEY: "sk-omlx-own-key-7890" })
  for (const apiKeyEnv of [undefined, "OPENAI_API_KEY", "OMLX_KEY"]) {
    const r = await preflightChecks(svc, ["bfcl"], endpoint.baseUrl, apiKeyEnv)
    assert.ok(!("error" in r), JSON.stringify(r))
  }
  assert.deepEqual(readFileSync(keys, "utf8").trim().split("\n"), ["<none>", "sk-test-secret-123456", "sk-omlx-own-key-7890"])
  // the rule itself, shared by run and preflight
  assert.equal(withEndpointKey({ OPENAI_API_KEY: "k" }, {}).OPENAI_API_KEY, undefined)
  assert.equal(withEndpointKey({ OPENAI_API_KEY: "k", X: "own" }, { apiKeyEnv: "X" }).OPENAI_API_KEY, "own")
  assert.equal(withEndpointKey({ OPENAI_API_KEY: "k" }, { apiKeyEnv: "UNSET" }).OPENAI_API_KEY, "k")
})

test("an endpoint whose key is not set is caught before the run, not by gbench's 401", async () => {
  assert.equal(missingEndpointKey({}, {}), undefined, "no key needed")
  assert.equal(missingEndpointKey({}, { apiKeyEnv: "OPENAI_API_KEY" }), "OPENAI_API_KEY")
  assert.equal(missingEndpointKey({ OPENAI_API_KEY: "  " }, { apiKeyEnv: "OPENAI_API_KEY" }), "OPENAI_API_KEY", "blank is not a key")
  assert.equal(missingEndpointKey({ VLLM_API_KEY: "k" }, { apiKeyEnv: "OPENAI_API_KEY" }), undefined, "VLLM_API_KEY stands in, as for gbench")
  assert.equal(missingEndpointKey({ OPENAI_API_KEY: "k" }, { apiKeyEnv: "STUDIO_KEY" }), "STUDIO_KEY")
  // plan warns, first thing; the key's value never appears
  const s = services("ok", { OPENAI_API_KEY: "" })
  await s.config.upsertEndpoint({ name: "studio", baseUrl: "http://127.0.0.1:9/v1", model: "m", tokenizer: "t", apiKeyEnv: "OPENAI_API_KEY" }, true)
  const ep = s.config.endpoint("studio")!
  const plan = await s.runner.plan({ endpoint: ep, mode: { kind: "evals", suites: ["gsm8k"], maxOutputTokens: 64 }, origin: "tui" })
  assert.match(plan.warnings[0] ?? "", /studio needs its key in OPENAI_API_KEY, which is not set/)
})
