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

// Every screen renders at a small and a large size without throwing, and no
// text spills over a panel's right border.

import { test } from "node:test"
import assert from "node:assert/strict"
import { cpSync, existsSync, mkdtempSync } from "node:fs"
import { tmpdir } from "node:os"
import { join } from "node:path"
import { fileURLToPath } from "node:url"
import { createServices } from "../../src/core/services.ts"
import { renderHeadless } from "../../src/ui/app.ts"
import type { Screen } from "../../src/ui/state.ts"

const fake = fileURLToPath(new URL("../fake/gbench", import.meta.url))
const SCREENS = ["run", "live", "endpoints", "results", "leaderboard", "suites", "metrics", "hfmem", "data", "settings"]

function svc() {
  const root = mkdtempSync(join(tmpdir(), "gbtui-screens-"))
  return createServices({ ...process.env, GBTUI_HOME: join(root, "c"), GBTUI_CACHE: join(root, "k"), GBTUI_DATA: join(root, "d"), GBTUI_GBENCH: fake, GBTUI_NO_NOTIFY: "1", GBTUI_NO_BROWSER: "1" })
}

for (const [cols, rows] of [[80, 24], [160, 44]] as const) {
  test(`home and every screen render at ${cols}x${rows}`, async () => {
    const s = svc()
    await s.config.upsertEndpoint({ name: "lfm3", baseUrl: "http://127.0.0.1:9/v1", model: "lfm3:1.7b-nvfp4", tokenizer: "LiquidAI/LFM3-1.7B", provider: "ollama", quant: "nvfp4" }, true)
    for (const name of ["home", ...SCREENS]) {
      const { app, ui } = await renderHeadless(s, { columns: cols, rows })
      if (name !== "home") {
        const mod = (await import(`../../src/ui/screens/${name}.ts`)) as { default: () => Screen }
        ui.push(mod.default())
      }
      app.advance(300)
      app.settle()
      const screen = app.screen()
      assert.equal(screen.length, rows, name)
      for (const line of screen) {
        // A panel row that starts with "│" must also end with "│" (nothing spilled over).
        const trimmed = line.replace(/\s+$/, "")
        const opens = (trimmed.match(/│/g) ?? []).length
        if (/^\s*│/.test(trimmed) && opens === 1) assert.fail(`${name} ${cols}x${rows}: unclosed panel row:\n${trimmed}`)
      }
      for (const s2 of ui.stack) s2.leave?.(ui)
    }
  })
}

test("dialogs show even when a screen returns early (no endpoints; SQL error)", async () => {
  const s = svc()
  const { app, ui } = await renderHeadless(s, { columns: 100, rows: 30 })
  const ep = (await import("../../src/ui/screens/endpoints.ts")).default()
  ui.push(ep)
  app.advance(50)
  app.settle()
  assert.ok(app.screen().join("\n").includes("no endpoints"))
  app.press("a")
  app.settle()
  assert.ok(app.screen().join("\n").includes("Endpoint URL"), app.screen().join("\n"))
  app.press("escape")
  app.settle()
  ep.leave?.(ui)
  const data = (await import("../../src/ui/screens/data.ts")).default()
  ui.pop()
  ui.push(data)
  app.press("e")
  app.settle()
  assert.ok(app.screen().join("\n").includes("SQL (read-only)"))
})

test("destructive actions ask in one dialog; the safe choice is the default", async () => {
  const s = svc()
  await s.config.upsertEndpoint({ name: "lfm3", baseUrl: "http://127.0.0.1:9/v1", model: "lfm3:1.7b-nvfp4", tokenizer: "LiquidAI/LFM3-1.7B" }, true)
  const { app, ui } = await renderHeadless(s, { columns: 120, rows: 32 })
  const ep = (await import("../../src/ui/screens/endpoints.ts")).default()
  ui.push(ep)
  app.advance(50)
  app.press("d")
  app.settle()
  const shown = app.screen().join("\n")
  assert.match(shown, /Remove endpoint lfm3\?/)
  // Each button names its key: Enter on the default keeps, y removes.
  assert.match(shown, /Keep \(n\)\s+Remove \(y\)/)
  app.press("escape")
  app.settle()
  assert.equal(s.config.settings.endpoints.length, 1, "Esc keeps it")
  app.press("d")
  app.press("enter") // focus starts on Keep
  app.settle()
  assert.equal(s.config.settings.endpoints.length, 1, "Enter on the default keeps it")
  app.press("d")
  app.press("y")
  await new Promise((r) => setTimeout(r, 50))
  assert.equal(s.config.settings.endpoints.length, 0, "y removes it")
  ep.leave?.(ui)
})

test("Results: D deletes the marked runs (errored ones too) once y confirms; Enter keeps them", async () => {
  const s = svc()
  const fx = fileURLToPath(new URL("../fixtures/gbench-0.7.1/runs/gsm8k-error", import.meta.url))
  for (const id of ["err-a", "err-b", "err-c"]) cpSync(fx, join(s.config.resultsDir, id), { recursive: true })
  const { app, ui } = await renderHeadless(s, { columns: 140, rows: 36 })
  ui.push((await import("../../src/ui/screens/results.ts")).default())
  app.advance(100)
  app.settle()
  assert.equal(ui.runs.list({ force: true }).length, 3)
  app.press(" ")
  app.press("down")
  app.press(" ")
  app.press("D")
  app.settle()
  assert.match(app.screen().join("\n"), /Delete 2 runs\?/)
  app.press("enter") // Keep is the default
  app.settle()
  assert.equal(ui.runs.list({ force: true }).length, 3, "Enter on Keep deletes nothing")
  assert.match(app.screen().join("\n"), /nothing deleted/)
  app.press("D")
  app.press("y")
  app.settle()
  assert.equal(ui.runs.list({ force: true }).length, 1, "y deletes both marked runs")
  app.press("D")
  app.press("y")
  app.settle()
  assert.equal(ui.runs.list({ force: true }).length, 0, "with nothing marked, D deletes the selected run")
})

test("o writes the HTML report from Results, a run and the Leaderboard", async () => {
  const s = svc()
  const fx = fileURLToPath(new URL("../fixtures/gbench-0.7.1/runs/gsm8k-error", import.meta.url))
  cpSync(fx, join(s.config.resultsDir, "err-a"), { recursive: true })
  const { app, ui } = await renderHeadless(s, { columns: 140, rows: 36 })
  ui.push((await import("../../src/ui/screens/results.ts")).default())
  app.advance(100)
  app.press("o")
  await new Promise((r) => setTimeout(r, 50))
  app.settle()
  assert.ok(existsSync(join(s.config.resultsDir, "report.html")), "Results: report.html in the results folder")
  assert.match(app.screen().join("\n"), /report written to/, "no browser: the toast says where it is")
  app.press("enter")
  app.press("o")
  await new Promise((r) => setTimeout(r, 50))
  assert.ok(existsSync(join(s.config.resultsDir, "err-a", "report.html")), "a run: report.html in its folder")
})

test("Leaderboard: charts by default, ←→ ranks by one suite, v shows the table", async () => {
  const s = svc()
  const { app, ui } = await renderHeadless(s, { columns: 150, rows: 40 })
  const run = (id: string, model: string, started: string, scores: [string, number, boolean?][]) => ({
    id, dir: "/x", started, status: "ok", model, kind: "evals", valid: true, archived: false, tags: [], problems: [], scaffoldIds: [], subjectIds: [],
    meanPct: scores.reduce((a, [, v]) => a + v, 0) / scores.length,
    scores: scores.map(([name, value, comparable]) => ({ kind: "eval", name, value, unit: "%", status: "ok", comparable, comparableReasons: [], pillar: name === "gsm8k" ? "MATHEMATICS & PROOFS" : "CODING & ALGORITHMIC DESIGN" })),
  })
  const runs = [
    run("r1", "alpha", "2026-12-10T10:00:00Z", [["gsm8k", 40], ["cruxeval", 90]]),
    run("r2", "beta", "2026-12-11T10:00:00Z", [["gsm8k", 80], ["cruxeval", 30, false]]),
    run("r3", "alpha", "2026-12-12T10:00:00Z", [["gsm8k", 60]]),
  ]
  ;(ui.runs as unknown as { list: () => unknown[] }).list = () => runs
  ui.push((await import("../../src/ui/screens/leaderboard.ts")).default())
  app.advance(100)
  app.settle()
  let shown = app.screen().join("\n")
  assert.match(shown, /Ranking · mean/)
  assert.match(shown, /Best per suite/)
  assert.match(shown, /PILLARS/)
  assert.match(shown, /RUNS OVER TIME/)
  assert.ok(shown.indexOf("alpha") < shown.indexOf("beta"), "alpha (mean 75) ranks above beta (55)")
  app.press("right")
  app.settle()
  shown = app.screen().join("\n")
  assert.match(shown, /Ranking · cruxeval/)
  app.press("right")
  app.settle()
  shown = app.screen().join("\n")
  assert.match(shown, /Ranking · gsm8k/)
  // The ranking panel only: the left part of each row, above "Best per suite".
  const ranking = app.screen().map((l) => l.slice(0, 80)).join("\n").split("Best per suite")[0] ?? ""
  assert.ok(ranking.indexOf("beta") < ranking.indexOf("alpha"), "by gsm8k beta (80) leads alpha (60)")
  app.press("v")
  app.settle()
  assert.match(app.screen().join("\n"), /MODEL\s+MEAN/, "v: the table")
})

test("New run sends the parallelism set in Settings → Runs to gbench", async () => {
  const s = svc()
  await s.config.upsertEndpoint({ name: "lfm3", baseUrl: "http://127.0.0.1:9/v1", model: "lfm3:1.7b-nvfp4", tokenizer: "LiquidAI/LFM3-1.7B" }, true)
  await s.config.update((x) => {
    x.run.concurrency = 3
    x.run.parallelSuites = 2
  })
  const { app, ui } = await renderHeadless(s, { columns: 200, rows: 50 })
  ui.push((await import("../../src/ui/screens/run.ts")).default())
  for (let i = 0; i < 20; i++) {
    app.advance(100)
    await new Promise((r) => setTimeout(r, 20))
  }
  app.settle()
  const shown = app.screen().join("\n")
  assert.match(shown, /Parallel requests\s+3/)
  assert.match(shown, /--eval-concurrency 3/)
  assert.match(shown, /--parallel-suites 2/)
})

test("Settings: gBench environment adds a documented variable and refuses keys", async () => {
  const s = svc()
  const { app, ui } = await renderHeadless(s, { columns: 140, rows: 40 })
  ui.push((await import("../../src/ui/screens/settings.ts")).default())
  app.advance(100)
  for (let i = 0; i < 3; i++) app.press("tab")
  app.settle()
  assert.match(app.screen().join("\n"), /No variables yet/)
  app.press("a")
  for (const ch of "relay idle") app.press(ch === " " ? " " : ch)
  app.settle()
  assert.match(app.screen().join("\n"), /GBENCH_RELAY_IDLE_TIMEOUT_S/)
  app.press("enter")
  for (const ch of "900") app.press(ch)
  app.press("enter")
  await new Promise((r) => setTimeout(r, 50))
  assert.equal(s.config.settings.gbenchEnv?.GBENCH_RELAY_IDLE_TIMEOUT_S, "900")
  app.press("a")
  for (const ch of "HF_TOKEN") app.press(ch)
  app.press("enter")
  app.settle()
  assert.equal(s.config.settings.gbenchEnv?.HF_TOKEN, undefined, "a key is never stored")
  assert.match(app.screen().join("\n"), /is a key/)
})

test("Images: when nothing can be built here, Enter never launches a run bound to fail", async () => {
  const s = svc()
  const { app, ui } = await renderHeadless(s, { columns: 120, rows: 32 })
  const { provisionScreen } = await import("../../src/ui/screens/provision.ts")
  const plan = {
    builds: [], buildable: [], checked: ["codeforces"],
    manual: [{ suites: ["codeforces"], text: "codeforces needs the generated_tests mirror (GBENCH_CODEFORCES_TESTS_DIR)" }],
  }
  let launched = 0
  ui.push(provisionScreen(plan, () => launched++))
  app.advance(50)
  app.settle()
  const shown = app.screen().join("\n")
  assert.match(shown, /Nothing gbtui can build here/)
  assert.match(shown, /in this machine's Docker/)
  assert.doesNotMatch(shown, /build, then start the run/, "nothing to build: no build option")
  app.press("enter")
  app.settle()
  assert.equal(launched, 0, "Enter does not start the run")
  app.press("s")
  app.settle()
  assert.equal(launched, 1, "s runs anyway")
})

test("Images: an x86_64-only image on arm64 is warned about before building", async () => {
  const s = svc()
  const { app, ui } = await renderHeadless(s, { columns: 140, rows: 32 })
  const { provisionScreen } = await import("../../src/ui/screens/provision.ts")
  const plan = {
    builds: [{ tag: "gbench-swe-bench-pro-v2:x", dockerfile: "gbench/docker/swe_bench_pro_v2.Dockerfile", context: "gbench/docker", suites: ["swe_bench_pro"] }],
    buildable: ["swe_bench_pro"], checked: ["swe_bench_pro"], manual: [],
    warnings: ["swe_bench_pro has x86_64-only images and this machine is arm64: if your Docker emulates amd64, set DOCKER_DEFAULT_PLATFORM=linux/amd64 in Settings → gBench environment"],
  }
  ui.push(provisionScreen(plan, () => {}))
  app.advance(50)
  app.settle()
  const shown = app.screen().join("\n")
  assert.match(shown, /⚠ swe_bench_pro has x86_64-only images and this machine is arm64/)
  assert.match(shown, /Build these images now\?/)
})
