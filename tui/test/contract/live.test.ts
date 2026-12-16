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

// Runs against the gbench installed on this machine (CI: this checkout).
// Skipped when gbench is not installed.

import { test } from "node:test"
import assert from "node:assert/strict"
import { readFileSync } from "node:fs"
import { mkdirSync, mkdtempSync, writeFileSync } from "node:fs"
import { tmpdir } from "node:os"
import { join } from "node:path"
import { GbenchClient } from "../../src/gbench/client.ts"
import { hasFlag } from "../../src/gbench/capabilities.ts"
import { locateGbench } from "../../src/gbench/locate.ts"

const installed = locateGbench() !== undefined
const client = new GbenchClient({ cacheDir: mkdtempSync(join(tmpdir(), "gbtui-contract-")) })

/** Every flag literal argv.ts can emit. */
function flagsUsedByArgv(): string[] {
  const src = readFileSync(new URL("../../src/gbench/argv.ts", import.meta.url), "utf8")
  return [...new Set([...src.matchAll(/"(--[a-z][a-z0-9-]+)"/g)].map((m) => m[1] ?? ""))].filter(Boolean)
}

test("every flag gbtui emits exists in the installed gbench", { skip: !installed }, async () => {
  const { capabilities } = await client.load(true)
  const missing = flagsUsedByArgv().filter((f) => !hasFlag(capabilities, f))
  assert.deepEqual(missing, [], `gbench ${capabilities.version} lacks: ${missing.join(", ")}`)
})

test("python -m gbench.tui.catalog gives the catalog this TUI reads", { skip: !installed }, async () => {
  const { catalog, capabilities } = await client.load()
  assert.ok(catalog.suites.length > 100, `only ${catalog.suites.length} suites`)
  assert.ok(catalog.pillars.length > 0)
  assert.ok(capabilities.flags.length > 60)
  assert.ok(catalog.suites.every((s) => s.pillar || !s.inEvalsAll), "every suite in --evals all has a pillar")
  assert.ok(catalog.golden.some((g) => g.needsLinux), "some golden task runs model code")
})

test("a folder named gbench in the working directory does not shadow the installed gbench", { skip: !installed }, async () => {
  // gbench tui started from the folder holding a checkout (or any gbench/ package): python -m
  // and -c put the working directory first on sys.path unless started with -P.
  const here = process.cwd()
  const dir = mkdtempSync(join(tmpdir(), "gbtui-shadow-"))
  mkdirSync(join(dir, "gbench"))
  writeFileSync(join(dir, "gbench", "__init__.py"), "raise ImportError('the shadowing gbench/ folder')\n")
  process.chdir(dir)
  try {
    const fresh = new GbenchClient({ cacheDir: mkdtempSync(join(tmpdir(), "gbtui-contract-")) })
    const { catalog } = await fresh.load(true)
    assert.ok(catalog.suites.length > 100)
  } finally {
    process.chdir(here)
  }
})

test("gbench accepts a generated eval argv (--dry-run)", { skip: !installed }, async () => {
  const r = await client.dryRun({
    endpoint: { baseUrl: "http://127.0.0.1:9/v1", model: "m", tokenizer: "gpt2" },
    resultsDir: mkdtempSync(join(tmpdir(), "gbtui-dry-")),
    mode: { kind: "evals", suites: ["gsm8k"], maxOutputTokens: 64, limit: 1 },
  })
  assert.ok(r.ok, r.output.split("\n").slice(-5).join("\n"))
})

test("gbench accepts every mode gbtui generates (--dry-run)", { skip: !installed }, async () => {
  const endpoint = { baseUrl: "http://127.0.0.1:9/v1", model: "m", tokenizer: "gpt2" }
  const modes = [
    { kind: "evals", suites: ["gsm8k", "gpqa_diamond"], maxOutputTokens: 64, limit: 2, thinking: true, temperature: 0.2, concurrency: 2, sandboxes: 2, suiteTimeout: 600, shard: "1/2" },
    { kind: "evals", suites: ["gsm8k", "gpqa_diamond"], maxOutputTokens: 64, limit: 2, parallelSuites: 2 },
    { kind: "golden", tasks: ["math_canonical", "structured_json"] },
    { kind: "golden" },
    { kind: "performance", profile: "personal" },
    { kind: "performance", profile: "serving", preset: "quick", campaigns: ["chat-like"], batchSizes: [1, 4], textOnly: true },
    { kind: "performance", profile: "stress" },
    { kind: "quality" },
  ] as const
  for (const mode of modes) {
    const r = await client.dryRun({ endpoint, resultsDir: mkdtempSync(join(tmpdir(), "gbtui-dry-")), mode: mode as never, tags: { quant: "q4" } })
    assert.ok(r.ok, `${JSON.stringify(mode)}\n${r.output.split("\n").slice(-6).join("\n")}`)
  }
})


test("gBench's sandbox guard answers for this machine, as the TUI reads it", { skip: !installed }, async () => {
  const { sandboxGuard } = await import("../../src/core/provision.ts")
  const { gbenchPython } = await import("../../src/gbench/locate.ts")
  const { install } = await client.load()
  const py = gbenchPython(install.bin, process.env)
  const fine = await sandboxGuard(py, process.env, 1, ["terminal_bench"])
  assert.ok(fine, "the guard ran")
  assert.equal(fine.ok, true, fine.message)
  const tooMany = await sandboxGuard(py, { ...process.env, GBENCH_SKIP_CALIBRATION_GUARD: "" }, 100_000, ["terminal_bench"])
  if (tooMany?.recommended !== undefined) {
    assert.equal(tooMany.ok, false, "100000 sandboxes is past any host")
    assert.match(tooMany.message, /--sandboxes 100000/)
  }
})
