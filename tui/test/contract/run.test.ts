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

// gbench tui keeps gBench's CLI contract. The TUI's runner drives the real
// `gbench` CLI, and gbench talks to a scripted OpenAI-compatible server (no
// model, no endpoint adapter). If gbench changes a flag, its log lines, its
// exit codes, its result files or its preflight messages, one of these fails.
// Runs against the gbench installed here; skipped without one.

import { test, before, after } from "node:test"
import assert from "node:assert/strict"
import { spawnSync } from "node:child_process"
import { createServer, type Server } from "node:http"
import { existsSync, mkdtempSync, readdirSync, readFileSync } from "node:fs"
import { tmpdir } from "node:os"
import { join } from "node:path"
import { eventsFile, readEvents } from "../../src/core/events.ts"
import { checkInfra, type ImageBuild } from "../../src/core/provision.ts"
import type { RunRequest, RunResult } from "../../src/core/runner.ts"
import { scoresOf } from "../../src/core/runs.ts"
import { createServices } from "../../src/core/services.ts"
import type { RunMode } from "../../src/gbench/argv.ts"
import { readRun } from "../../src/gbench/artifacts.ts"
import { locateGbench } from "../../src/gbench/locate.ts"

const installed = locateGbench() !== undefined
// The contract job (GBTUI_CONTRACT_REQUIRED=1) must run these, never skip them.
if (process.env.GBTUI_CONTRACT_REQUIRED === "1" && !installed) throw new Error("the contract can't be checked: gbench is not installed")
const root = mkdtempSync(join(tmpdir(), "gbtui-contract-run-"))

/** No keys or user config: only what gbench tui and gbench need. */
const svc = createServices({
  ...Object.fromEntries(Object.entries(process.env).filter(([k]) => /^(PATH|HOME|USER|LOGNAME|SHELL|TMPDIR|LANG|LC_[A-Z]+|TZ|HF_HOME|HF_TOKEN|HF_HUB_CACHE|UV_[A-Z_]+|GBTUI_GBENCH|GBTUI_PYTHON|DOCKER_HOST)$/.test(k))),
  GBTUI_HOME: join(root, "config"),
  GBTUI_CACHE: join(root, "cache"),
  GBTUI_DATA: join(root, "data"),
  GBTUI_RESULTS: join(root, "results"),
  GBTUI_NO_NOTIFY: "1",
  NO_COLOR: "1",
})

let server: Server
let url = ""
let requests = 0

before(async () => {
  if (!installed) return
  server = createServer((req, res) => {
    let body = ""
    req.on("data", (d) => (body += d))
    req.on("end", () => {
      if (req.method === "GET" && req.url?.endsWith("/models")) {
        res.writeHead(200, { "content-type": "application/json" })
        return res.end(JSON.stringify({ object: "list", data: [{ id: "mock", object: "model", owned_by: "test" }] }))
      }
      if (req.method === "POST" && req.url?.includes("/chat/completions")) {
        requests++
        const stream = (JSON.parse(body || "{}") as { stream?: boolean }).stream
        const text = "The answer is 42.\n#### 42"
        const base = { id: `c${requests}`, created: Math.floor(Date.now() / 1000), model: "mock" }
        const usage = { prompt_tokens: 50, completion_tokens: 12, total_tokens: 62 }
        if (stream) {
          res.writeHead(200, { "content-type": "text/event-stream" })
          const ch = (o: object) => res.write(`data: ${JSON.stringify({ ...base, object: "chat.completion.chunk", ...o })}\n\n`)
          ch({ choices: [{ index: 0, delta: { role: "assistant", content: text }, finish_reason: null }] })
          ch({ choices: [{ index: 0, delta: {}, finish_reason: "stop" }] })
          ch({ choices: [], usage })
          return res.end("data: [DONE]\n\n")
        }
        res.writeHead(200, { "content-type": "application/json" })
        return res.end(JSON.stringify({ ...base, object: "chat.completion", choices: [{ index: 0, message: { role: "assistant", content: text }, finish_reason: "stop" }], usage }))
      }
      res.writeHead(404)
      res.end()
    })
  })
  await new Promise<void>((r) => server.listen(0, "127.0.0.1", r))
  url = `http://127.0.0.1:${(server.address() as { port: number }).port}/v1`
})
after(() => server?.close())

const req = (mode: RunMode): RunRequest => ({ endpoint: { name: "mock", baseUrl: url, model: "mock", tokenizer: "gpt2" }, mode, origin: "tui" })
const run = async (mode: RunMode): Promise<RunResult> => (await svc.runner.start(req(mode))).done

test("plan: gbench accepts the command gbench tui builds (gbench --dry-run)", { skip: !installed }, async () => {
  const plan = await svc.runner.plan(req({ kind: "evals", suites: ["gsm8k"], limit: 2, maxOutputTokens: 64 }))
  assert.ok(Array.isArray(plan.warnings))
  assert.match(plan.command, /--evals[^\n]*gsm8k/)
  const dry = await svc.gbench.dryRun({ ...plan.spec, resultsDir: svc.config.paths.cache })
  assert.equal(dry.ok, true, dry.output)
})

let runDir = ""
let runId = ""

test("run: a real gbench run finishes, with gbench's scores and provenance", { skip: !installed, timeout: 600_000 }, async () => {
  const r = await run({ kind: "evals", suites: ["gsm8k"], limit: 2, maxOutputTokens: 64 })
  runDir = r.meta.result_dir ?? ""
  runId = r.meta.run_id
  assert.equal(r.meta.status, "ok", `exit code → status: ${r.meta.status} (${r.exit.label})`)
  assert.equal(r.meta.exit_code, 0)
  assert.ok(requests >= 1, "gbench sent no request to the endpoint")
  assert.ok(r.artifacts, "the run's result files")
  const gsm = scoresOf(r.artifacts).find((s) => s.name === "gsm8k")
  assert.ok(gsm, `gsm8k score missing from gbench's result files: ${JSON.stringify(scoresOf(r.artifacts))}`)
  assert.equal(typeof gsm.value, "number")
  assert.match(gsm.scaffoldId ?? "", /^sc_/, "scaffold_id")
})

test("results.md: gbench's result files carry the documented fields and read back whole", { skip: !installed }, async () => {
  assert.ok(runDir, "needs the run above")
  const files = (dir: string): string[] => readdirSync(dir, { withFileTypes: true }).flatMap((e) => e.isDirectory() ? files(join(dir, e.name)) : [join(dir, e.name)])
  const all = files(runDir)
  const evalFile = all.find((f) => /\/eval_gsm8k[^/]*\.json$/.test(f))
  assert.ok(evalFile, `no eval_gsm8k_*.json in the run folder: ${all.join(", ")}`)
  const ev = JSON.parse(readFileSync(evalFile, "utf8")) as Record<string, unknown>
  // docs/results.md: "Every eval result carries, besides its scores and sample_traces: …"
  for (const f of ["sample_traces", "served_model_id", "served_model_id_source", "run_shape", "scaffold_id", "subject_id", "gbench", "finished_at", "eval_limit", "leaderboard_comparable", "leaderboard_comparable_reason"]) {
    assert.ok(f in ev, `eval result lacks documented field ${f}`)
  }
  const meta = JSON.parse(readFileSync(all.find((f) => f.endsWith("/metadata.json"))!, "utf8")) as { conditions?: Record<string, unknown>[] }
  // "metadata.json records every planned condition with both ids and the gBench commit"
  assert.ok(meta.conditions?.length, "metadata.json has no conditions")
  for (const c of meta.conditions ?? []) {
    const sc = c.scaffold as { scaffold_id?: string; contract_version?: string } | undefined
    const sb = c.subject as { subject_id?: string } | undefined
    assert.match(sc?.scaffold_id ?? "", /^sc_/, `condition without scaffold.scaffold_id: ${JSON.stringify(c).slice(0, 200)}`)
    assert.match(sb?.subject_id ?? "", /^sb_/, `condition without subject.subject_id: ${JSON.stringify(c).slice(0, 200)}`)
    assert.equal(sc?.contract_version, "2", "scaffold contract_version recorded per condition")
  }
  assert.ok(all.some((f) => f.endsWith("/summary.json")), "summary.json")
  const a = readRun(runDir)
  assert.deepEqual(a.problems, [], `unreadable result files: ${JSON.stringify(a.problems)}`)
})

test("events: gbench's log lines became run and suite events", { skip: !installed }, async () => {
  assert.ok(runDir, "needs the run above")
  const items = readEvents(eventsFile(svc.config.paths.cache)).events.filter((e) => e.run_id === runId)
  const names = items.map((e) => e.event)
  for (const ev of ["run_started", "suite_started", "run_finished"] as const) assert.ok(names.includes(ev), `missing ${ev}: ${names.join(", ")}`)
  assert.equal(items.find((e) => e.event === "suite_started")?.suite, "gsm8k", "the progress parser recognised gbench's suite line")
})

test("exit code 1 (results.md): a failing Golden Set is a model verdict", { skip: !installed, timeout: 600_000 }, async () => {
  const r = await run({ kind: "golden", tasks: ["structured_json", "tool_call_minimal"] })
  assert.equal(r.meta.exit_code, 1, r.exit.label)
  assert.equal(r.meta.status, "verdict_failed")
})

test("exit code 2 (results.md): a suite without its infrastructure is a harness error, not a verdict", { skip: !installed, timeout: 600_000 }, async () => {
  // aime needs its grader image, which nothing here has built.
  const r = await run({ kind: "evals", suites: ["aime"], limit: 1, maxOutputTokens: 64 })
  assert.equal(r.meta.exit_code, 2, r.exit.label)
  assert.equal(r.meta.status, "harness_error")
  assert.match(r.exit.label, /infrastructure missing|harness error/i)
})

test("provision: gbench's preflight names the grader images and how to build them", { skip: !installed, timeout: 300_000 }, async () => {
  const d = await checkInfra(svc, req({ kind: "evals", suites: ["gsm8k", "aime", "cyberseceval"], maxOutputTokens: 64 }))
  assert.ok(d, "a plan")
  assert.equal(d.error, undefined, d.error)
  assert.deepEqual([...d.checked].sort(), ["aime", "cyberseceval", "gsm8k"])
  assert.ok(!d.buildable.includes("gsm8k"))
  // Installed from a local checkout (pip install -e .): images build from that checkout.
  if (d.source) assert.ok(existsSync(join(d.source, "docker")) && existsSync(join(d.source, "gbench")), d.source)
  const dockerUp = spawnSync("docker", ["info"], { stdio: "ignore" }).status === 0
  if (!dockerUp) return
  for (const [suite, prefix] of [["aime", "gbench-matharena:"], ["cyberseceval", "gbench-cyberseceval:"]] as const) {
    const b: ImageBuild | undefined = d.builds.find((x) => x.suites.includes(suite))
    if (!b) continue // already built on this machine
    assert.ok(b.tag.startsWith(prefix), `${suite}: image ${b.tag}`)
    assert.match(b.dockerfile, /\.Dockerfile$/, `${suite}: dockerfile`)
    assert.ok(!b.context.startsWith("/"), `${suite}: context in gbench's repo`)
    assert.ok(d.buildable.includes(suite), `${suite} buildable`)
  }
})
