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
import { Jobs } from "../../src/core/jobs.ts"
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

const ep = { name: "lfm3", baseUrl: "http://127.0.0.1:11434/v1", model: "lfm3:1.7b-nvfp4", tokenizer: "LiquidAI/LFM3-1.7B" }

for (const [label, entry] of [["sources", MAIN], ["bundle", BUNDLE]] as const) {
  const skip = entry === BUNDLE && !existsSync(BUNDLE) ? "no bundle: npm run bundle" : false

  test(`${label}: --version and --help answer without opening the TUI`, { skip }, async () => {
    const v = await gbt(entry, env(), "--version")
    assert.equal(v.code, 0)
    assert.match(v.stdout, /^gbench tui \d+\.\d+\.\d+\n$/)
    const h = await gbt(entry, env(), "--help")
    assert.equal(h.code, 0)
    assert.match(h.stdout, /usage: gbench tui /)
  })

  test(`${label}: it is a TUI, not a CLI: any other argument is an error`, { skip }, async () => {
    for (const args of [["run", "--evals", "gsm8k"], ["context", "--json"], ["--runtime", "host"], ["mcp"], ["skill", "install"]]) {
      const r = await gbt(entry, env(), ...args)
      assert.equal(r.code, 2, args.join(" "))
      assert.match(r.stderr, new RegExp(`unexpected argument "${args[0]}"`))
      assert.equal(r.stdout, "")
    }
  })

  test(`${label}: a batch job's worker runs from this entry point, with the job's own --tokenizer`, { skip, timeout: 120_000 }, async () => {
    const e = env()
    const svc = createServices(e)
    await svc.config.upsertEndpoint(ep, true)
    const jobs = new Jobs(svc.config.paths.cache)
    const job = jobs.create({ endpoint: "lfm3", tokenizer: "/opt/tokenizers/lfm3-local", mode: { kind: "evals", suites: ["gsm8k"], limit: 1, maxOutputTokens: 64 } })
    const w = await gbt(entry, { ...e, GBTUI_JOB_WORKER: job.job_id })
    assert.equal(w.code, 0, w.stderr)
    const done = jobs.get(job.job_id)
    assert.equal(done?.status, "done", JSON.stringify(done))
    assert.ok(done?.run_dir)
    const log = readFileSync(join(done.run_dir, "gbtui.log"), "utf8").split("\n")[0] ?? ""
    assert.match(log, /--tokenizer \/opt\/tokenizers\/lfm3-local /)
    assert.equal(createServices(e).config.endpoint("lfm3")?.tokenizer, "LiquidAI/LFM3-1.7B", "the saved endpoint is unchanged")
    const unknown = await gbt(entry, { ...e, GBTUI_JOB_WORKER: "job_nope" })
    assert.equal(unknown.code, 2, "a job that does not exist")
  })
}
