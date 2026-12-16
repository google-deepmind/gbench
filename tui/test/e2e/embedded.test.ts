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

// `gbench tui` as gbench starts it (gbench/tui/__init__.py sets GBTUI_GBENCH
// and GBTUI_PYTHON). Runs both the sources and the committed bundle
// (gbench/tui/dist/gbtui.mjs) against the scripted fake gbench.

import { test } from "node:test"
import assert from "node:assert/strict"
import { spawn } from "node:child_process"
import { existsSync, mkdtempSync, readFileSync } from "node:fs"
import { tmpdir } from "node:os"
import { join } from "node:path"
import { fileURLToPath } from "node:url"
import { createServices } from "../../src/core/services.ts"

const MAIN = fileURLToPath(new URL("../../src/main.ts", import.meta.url))
const BUNDLE = fileURLToPath(new URL("../../../gbench/tui/dist/gbtui.mjs", import.meta.url))
const fake = fileURLToPath(new URL("../fake/gbench", import.meta.url))

function env(): NodeJS.ProcessEnv {
  const root = mkdtempSync(join(tmpdir(), "gbtui-embedded-"))
  return {
    ...Object.fromEntries(Object.entries(process.env).filter(([k]) => /^(PATH|HOME|USER|LOGNAME|SHELL|TMPDIR|LANG)$/.test(k))),
    GBTUI_HOME: join(root, "config"), GBTUI_CACHE: join(root, "cache"), GBTUI_DATA: join(root, "data"),
    GBTUI_GBENCH: fake, FAKE_GBENCH_MODE: "ok", GBTUI_NO_NOTIFY: "1", NO_COLOR: "1", HOME: root,
  }
}

function gbt(entry: string, e: NodeJS.ProcessEnv, ...args: string[]): Promise<{ code: number; stdout: string; stderr: string }> {
  return new Promise((resolve) => {
    const c = spawn(process.execPath, [entry, ...args], { env: e, stdio: ["ignore", "pipe", "pipe"] })
    let stdout = ""
    let stderr = ""
    c.stdout.on("data", (d) => (stdout += d))
    c.stderr.on("data", (d) => (stderr += d))
    c.on("close", (code) => resolve({ code: code ?? -1, stdout, stderr }))
  })
}

const json = (s: string) => JSON.parse(s) as { ok: boolean; data: any; error: any }

for (const [label, entry] of [["sources", MAIN], ["bundle", BUNDLE]] as const) {
  const skip = entry === BUNDLE && !existsSync(BUNDLE) ? "no bundle: npm run bundle" : false

  test(`${label}: usage and help name the command gbench tui`, { skip }, async () => {
    const e = env()
    const u = await gbt(entry, e, "--help")
    assert.equal(u.code, 0)
    assert.match(u.stdout, /^gbench tui: /)
    assert.match(u.stdout, /gbench tui schema \[command\] --json/)
    assert.doesNotMatch(u.stdout, /(^|\s)gbt\s/)
    assert.match((await gbt(entry, e, "plan", "--help")).stdout, /^gbench tui plan/)
    const bad = json((await gbt(entry, e, "nope", "--json")).stdout)
    assert.equal(bad.error.hint, "gbench tui --help")
  })

  test(`${label}: --runtime is gone: gbench runs where gbench tui runs`, { skip }, async () => {
    const r = await gbt(entry, env(), "plan", "--runtime", "host", "--evals", "gsm8k", "--json")
    assert.equal(r.code, 2)
    const out = json(r.stdout)
    assert.equal(out.error.code, "invalid_args")
    assert.match(out.error.message, /runtime/)
  })

  test(`${label}: doctor and context speak for this installation only`, { skip }, async () => {
    const e = env()
    const setup = json((await gbt(entry, e, "setup", "--json")).stdout)
    assert.equal(setup.error.code, "invalid_args", "gbench comes with pip install: no setup command")
    const d = json((await gbt(entry, e, "doctor", "--json")).stdout)
    const names = d.data.checks.map((c: { name: string }) => c.name)
    assert.ok(names.includes("gbench"))
    for (const gone of ["uv", "gbench version tested", "embedded in gbench"]) assert.ok(!names.includes(gone), gone)
    const c = json((await gbt(entry, e, "context", "--json")).stdout)
    assert.equal(c.data.gbench.bin, fake)
    assert.equal(c.data.gbench.tested, undefined)
    assert.ok(c.data.guidance.some((g: string) => g.includes("gbench tui plan")))
  })

  test(`${label}: output that is data is shown verbatim`, { skip }, async () => {
    // An endpoint named like a command: its name is data, shown as is.
    const e = env()
    await createServices(e).config.upsertEndpoint({ name: "gbt", baseUrl: "http://127.0.0.1:9/v1", model: "gbt run", tokenizer: "gpt2" }, true)
    const c = await gbt(entry, e, "context")
    assert.match(c.stdout, /● gbt {2}gbt run @ http:\/\/127\.0\.0\.1:9\/v1/)
    const none = await gbt(entry, env(), "context")
    assert.match(none.stdout, /none \(gbench tui endpoint add --url URL --model ID\)/)
  })

  test(`${label}: the agent CLI is the minimal one`, { skip }, async () => {
    const e = env()
    for (const gone of ["approve", "deny", "policy", "jobs", "wait", "view", "setup", "legacy"]) {
      const r = json((await gbt(entry, e, gone, "--json")).stdout)
      assert.equal(r.error.code, "invalid_args", gone)
    }
    const names = json((await gbt(entry, e, "schema", "--json")).stdout).data.commands.map((c: { command: string }) => c.command)
    for (const kept of ["context", "schema", "plan", "run", "status", "cancel", "events"]) assert.ok(names.includes(kept), kept)
  })

  test(`${label}: a background job's worker starts from this entry point`, { skip }, async () => {
    const e = env()
    await createServices(e).config.upsertEndpoint({ name: "lfm3", baseUrl: "http://127.0.0.1:11434/v1", model: "lfm3:1.7b-nvfp4", tokenizer: "LiquidAI/LFM3-1.7B" }, true)
    const r = json((await gbt(entry, e, "run", "--endpoint", "lfm3", "--evals", "gsm8k", "--eval-limit", "2", "--max-output-tokens", "64", "--skip-infra-check", "--background", "--json")).stdout)
    assert.equal(r.ok, true, JSON.stringify(r))
    // Following the job's events ends with the job itself, as the envelope.
    const f = await gbt(entry, e, "events", "--follow", "--run", r.data.job_id, "--timeout", "120", "--json")
    const lines: any[] = f.stdout.trim().split("\n").map((l) => JSON.parse(l))
    const w = lines.at(-1)
    assert.equal(f.code, 0, f.stdout)
    assert.equal(w.data.status, "done", JSON.stringify(w))
    assert.ok(w.data.run_id)
    assert.ok(lines.some((l) => l.event === "run_finished" && l.job_id === r.data.job_id), "the run's own events come first")
    const st = json((await gbt(entry, e, "status", "--json")).stdout)
    assert.equal(st.data.jobs[0].job_id, r.data.job_id)
  })

  test(`${label}: a background job keeps the run's own --tokenizer`, { skip }, async () => {
    const e = env()
    await createServices(e).config.upsertEndpoint({ name: "lfm3", baseUrl: "http://127.0.0.1:11434/v1", model: "lfm3:1.7b-nvfp4", tokenizer: "LiquidAI/LFM3-1.7B" }, true)
    const r = json((await gbt(entry, e, "run", "--endpoint", "lfm3", "--tokenizer", "/opt/tokenizers/lfm3-local", "--evals", "gsm8k", "--eval-limit", "1", "--max-output-tokens", "64", "--skip-infra-check", "--background", "--json")).stdout)
    assert.equal(r.ok, true, JSON.stringify(r))
    assert.equal(r.data.spec.tokenizer, "/opt/tokenizers/lfm3-local")
    const f = await gbt(entry, e, "events", "--follow", "--run", r.data.job_id, "--timeout", "120", "--json")
    const done = JSON.parse(f.stdout.trim().split("\n").at(-1) ?? "{}")
    assert.equal(done.data.status, "done", f.stdout)
    const shown = json((await gbt(entry, e, "show", done.data.run_id, "--json")).stdout)
    const log = readFileSync(join(shown.data.run_dir, "gbtui.log"), "utf8").split("\n")[0] ?? ""
    assert.match(log, /--tokenizer \/opt\/tokenizers\/lfm3-local /)
    assert.equal(createServices(e).config.endpoint("lfm3")?.tokenizer, "LiquidAI/LFM3-1.7B", "the saved endpoint is unchanged")
  })
}
