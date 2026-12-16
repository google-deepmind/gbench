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

// The gbtui CLI keeps gbench's CLI contract. Only the two programs: `gbt …
// --json` is run as a process, it drives the real `gbench` CLI, and gbench
// talks to a scripted OpenAI-compatible server (no model, no coding agent, no
// endpoint adapter). If gbench changes a flag, its log lines, its exit codes,
// its result files or its preflight messages, one of these fails.
// Runs against the gbench installed here; skipped without one. CI: the pinned
// gbench (ci.yml) and gbench@main (gbench-canary.yml).

import { test, before, after } from "node:test"
import assert from "node:assert/strict"
import { spawn, spawnSync } from "node:child_process"
import { createServer, type Server } from "node:http"
import { existsSync, mkdtempSync, readdirSync, readFileSync } from "node:fs"
import { tmpdir } from "node:os"
import { join } from "node:path"
import { locateGbench } from "../../src/gbench/locate.ts"

const installed = locateGbench() !== undefined
const MAIN = new URL("../../src/main.ts", import.meta.url).pathname
const root = mkdtempSync(join(tmpdir(), "gbtui-contract-cli-"))

/** No coding-agent markers, keys or user config: only what gbtui and gbench need. */
const env: NodeJS.ProcessEnv = {
  ...Object.fromEntries(Object.entries(process.env).filter(([k]) => /^(PATH|HOME|USER|LOGNAME|SHELL|TMPDIR|LANG|LC_[A-Z]+|TZ|HF_HOME|HF_TOKEN|HF_HUB_CACHE|UV_[A-Z_]+|GBTUI_GBENCH|DOCKER_HOST)$/.test(k))),
  GBTUI_HOME: join(root, "config"),
  GBTUI_CACHE: join(root, "cache"),
  GBTUI_DATA: join(root, "data"),
  GBTUI_RESULTS: join(root, "results"),
  GBTUI_NO_NOTIFY: "1",
  NO_COLOR: "1",
}

interface Envelope { schema_version: string; ok: boolean; data?: any; error?: { code: string; message: string } }

/** `gbt … --json` as a child process (async: the scripted server lives in this process). */
function gbt(...args: string[]): Promise<{ code: number; out: Envelope; raw: string }> {
  return new Promise((resolve, reject) => {
    const child = spawn(process.execPath, [MAIN, ...args, "--json"], { env, stdio: ["ignore", "pipe", "pipe"] })
    let stdout = ""
    let stderr = ""
    child.stdout.on("data", (d) => (stdout += d))
    child.stderr.on("data", (d) => (stderr += d))
    child.on("error", reject)
    child.on("close", (code) => {
      try {
        resolve({ code: code ?? -1, out: JSON.parse(stdout) as Envelope, raw: `${stdout}\n${stderr}` })
      } catch {
        reject(new Error(`gbt ${args.join(" ")}: not JSON (exit ${code})\n${stdout}\n${stderr}`))
      }
    })
  })
}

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

const EP = () => ["--url", url, "--model", "mock", "--tokenizer", "gpt2"]

test("gbt plan: gbench accepts the command gbtui builds (gbench --dry-run)", { skip: !installed }, async () => {
  const r = await gbt("plan", ...EP(), "--evals", "gsm8k", "--eval-limit", "2", "--max-output-tokens", "64", "--skip-infra-check")
  assert.equal(r.out.ok, true, r.raw)
  assert.equal(r.out.schema_version, "2.0")
  assert.equal(r.out.data.runtime, undefined, "gbench runs where gbench tui runs")
  assert.ok(Array.isArray(r.out.data.warnings))
  assert.match(r.out.data.command, /--evals[^\n]*gsm8k/)
  assert.equal(r.out.data.gbench_dry_run?.ok, true, JSON.stringify(r.out.data.gbench_dry_run))
})

let runId = ""

test("gbt run: a real gbench run finishes, with gbench's scores and provenance", { skip: !installed, timeout: 600_000 }, async () => {
  const r = await gbt("run", ...EP(), "--evals", "gsm8k", "--eval-limit", "2", "--max-output-tokens", "64", "--origin", "cli", "--skip-infra-check")
  assert.equal(r.code, 0, r.raw)
  assert.equal(r.out.ok, true, r.raw)
  const d = r.out.data
  runId = d.run_id
  assert.equal(d.status, "ok", `exit code → status: ${d.status} (${d.outcome})`)
  assert.equal(d.exit_code, 0)
  assert.ok(requests >= 1, "gbench sent no request to the endpoint")
  const gsm = (d.scores as { name: string; value: number | null; scaffold_id?: string }[]).find((s) => s.name === "gsm8k")
  assert.ok(gsm, `gsm8k score missing from gbench's result files: ${JSON.stringify(d.scores)}`)
  assert.equal(typeof gsm.value, "number")
  assert.match(gsm.scaffold_id ?? "", /^sc_/, "scaffold_id")
})

test("results.md: gbench's result files carry the documented fields", { skip: !installed }, async () => {
  assert.ok(runId, "needs the run above")
  const show = await gbt("show", runId)
  const files = (dir: string): string[] => readdirSync(dir, { withFileTypes: true }).flatMap((e) => e.isDirectory() ? files(join(dir, e.name)) : [join(dir, e.name)])
  const all = files(join(root, "results", runId))
  const evalFile = all.find((f) => /\/eval_gsm8k[^/]*\.json$/.test(f))
  assert.ok(evalFile, `no eval_gsm8k_*.json in the run folder: ${all.map((f) => f.split(runId)[1]).join(", ")}`)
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
  assert.equal(show.out.data.gbench_commit ? typeof show.out.data.gbench_commit : "string", "string")
})

test("exit code 1 (results.md): a failing Golden Set is a model verdict", { skip: !installed, timeout: 600_000 }, async () => {
  const r = await gbt("run", ...EP(), "--golden", "--golden-tasks", "structured_json", "tool_call_minimal", "--origin", "cli")
  assert.equal(r.code, 1, r.raw)
  assert.equal(r.out.data?.status, "verdict_failed", r.raw)
})

test("exit code 2 (results.md): a suite without its infrastructure is a harness error, not a verdict", { skip: !installed, timeout: 600_000 }, async () => {
  // aime needs its grader image, which nothing here has built.
  const r = await gbt("run", ...EP(), "--evals", "aime", "--eval-limit", "1", "--max-output-tokens", "64", "--origin", "cli", "--skip-infra-check")
  assert.equal(r.code, 2, r.raw)
  assert.equal(r.out.data?.status, "harness_error", r.raw)
  assert.match(r.out.data?.outcome ?? "", /infrastructure missing|harness error/i)
})

test("gbt show: the run folder gbench wrote reads back whole", { skip: !installed }, async () => {
  assert.ok(runId, "needs the run above")
  const r = await gbt("show", runId)
  assert.equal(r.out.ok, true, r.raw)
  const d = r.out.data
  assert.deepEqual(d.problems ?? [], [], `unreadable result files: ${JSON.stringify(d.problems)}`)
  assert.match(d.scaffold_ids?.[0] ?? "", /^sc_/)
  assert.match(d.subject_ids?.[0] ?? "", /^sb_/)
  assert.ok(d.gbench_version, "gbench version recorded")
})

test("gbt events: gbench's log lines became run and suite events", { skip: !installed }, async () => {
  assert.ok(runId, "needs the run above")
  const r = await gbt("events", "--run", runId)
  assert.equal(r.out.ok, true, r.raw)
  const items = r.out.data.items as { event: string; suite?: string; agent?: string }[]
  const names = items.map((e) => e.event)
  for (const ev of ["run_started", "suite_started", "run_finished"]) assert.ok(names.includes(ev), `missing ${ev}: ${names.join(", ")}`)
  const suite = items.find((e) => e.event === "suite_started")
  assert.equal(suite?.suite, "gsm8k", "the progress parser recognised gbench's suite line")
  assert.ok(items.every((e) => !e.agent), "no agent involved")
})

test("gbt provision: gbench's preflight names the grader images and how to build them", { skip: !installed, timeout: 300_000 }, async () => {
  const r = await gbt("provision", ...EP(), "--evals", "gsm8k,aime,cyberseceval", "--max-output-tokens", "64", "--dry-run")
  assert.ok(r.out.data, r.raw)
  const d = r.out.data as { error?: string; builds: { tag: string; dockerfile: string; context: string; suites: string[] }[]; buildable: string[]; checked: string[] }
  assert.equal(d.error, undefined, d.error)
  assert.deepEqual([...d.checked].sort(), ["aime", "cyberseceval", "gsm8k"])
  assert.ok(!d.buildable.includes("gsm8k"))
  // Installed from a local checkout (pip install -e .): images build from that checkout.
  const source = (r.out.data as { source?: string }).source
  if (source) assert.ok(existsSync(join(source, "docker")) && existsSync(join(source, "gbench")), source)
  const dockerUp = spawnSync("docker", ["info"], { stdio: "ignore" }).status === 0
  if (!dockerUp) return
  for (const [suite, prefix] of [["aime", "gbench-matharena:"], ["cyberseceval", "gbench-cyberseceval:"]] as const) {
    const b = d.builds.find((x) => x.suites.includes(suite))
    if (!b) continue // already built on this machine
    assert.ok(b.tag.startsWith(prefix), `${suite}: image ${b.tag}`)
    assert.match(b.dockerfile, /\.Dockerfile$/, `${suite}: dockerfile`)
    assert.ok(!b.context.startsWith("/"), `${suite}: context in gbench's repo`)
    assert.ok(d.buildable.includes(suite), `${suite} buildable`)
  }
})
