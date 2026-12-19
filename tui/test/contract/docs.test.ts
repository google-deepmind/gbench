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

// gbtui against gbench's OFFICIAL contract, as gbench documents it in its
// repository at the commit installed here. If gbench changes a documented flag,
// its type, an exit code, the results layout, a provenance field, the scaffold
// contract version or an environment variable gbtui relies on, this fails
// and points at the line to update in gbtui.
//   docs/cli-reference.md         flags and their types
//   docs/results.md               output layout, result fields, provenance, exit codes
//   docs/scaffold-versioning.md   Scaffold Contract (+ CONTRACT_VERSION in gbench/core/scaffold.py)
//   docs/environment-variables.md variables gbtui sets or strips
// Skipped without gbench, or when its sources can't be fetched (offline).

import { test } from "node:test"
import assert from "node:assert/strict"
import { readFileSync } from "node:fs"
import { gbenchSource, read } from "./gbench-source.ts"
import { interpretExit } from "../../src/gbench/exit.ts"
import { SCAFFOLD_CONTRACT } from "../../src/core/compare.ts"

const src = gbenchSource()
const skip = !src ? "gbench's docs are not next to tui/ (set GBENCH_SRC)" : false
// The contract jobs (GBTUI_CONTRACT_REQUIRED=1) must check it, never skip it.
if (process.env.GBTUI_CONTRACT_REQUIRED === "1" && skip) throw new Error(`the contract can't be checked: ${skip}`)

const ARGV = readFileSync(new URL("../../src/gbench/argv.ts", import.meta.url), "utf8")
const ARTIFACTS = readFileSync(new URL("../../src/gbench/artifacts.ts", import.meta.url), "utf8")
const RUNNER = readFileSync(new URL("../../src/core/runner.ts", import.meta.url), "utf8")

/** Every flag gbtui emits, with how it emits it (bool: bare flag, one: one value, many: a list). */
function gbtuiFlags(): Map<string, "bool" | "one" | "many"> {
  const out = new Map<string, "bool" | "one" | "many">()
  for (const m of ARGV.matchAll(/\.(bool|one|many)\("(--[a-z0-9-]+)"/g)) out.set(m[2] ?? "", m[1] as "bool" | "one" | "many")
  return out
}

/** The reference's tables: every flag (aliases included) → its documented type. */
function documentedFlags(md: string): Map<string, string> {
  const out = new Map<string, string>()
  for (const line of md.split("\n")) {
    if (!line.startsWith("| `--") && !line.startsWith("| `-")) continue
    const cells = line.split(/(?<!\\)\|/).map((c) => c.trim())
    const [names, type] = [cells[1] ?? "", cells[2] ?? ""]
    for (const f of names.matchAll(/`(--[a-z0-9-]+)`/g)) out.set(f[1] ?? "", type)
  }
  return out
}

test("every flag gbtui passes is in gbench's CLI reference, with the documented type", { skip }, () => {
  const doc = documentedFlags(read(src!, "docs/cli-reference.md"))
  assert.ok(doc.size > 50, `parsed only ${doc.size} flags from docs/cli-reference.md: its table format changed`)
  const problems: string[] = []
  for (const [flag, how] of gbtuiFlags()) {
    const type = doc.get(flag)
    if (type === undefined) {
      problems.push(`${flag}: not in docs/cli-reference.md`)
      continue
    }
    const isFlag = /^flag\b/.test(type)
    const isList = /\.\.\./.test(type)
    if (how === "bool" && !isFlag) problems.push(`${flag}: gbtui passes it bare, the reference says ${type}`)
    if (how !== "bool" && isFlag) problems.push(`${flag}: gbtui passes a value, the reference says it is a flag`)
    if (how === "many" && !isList && !/^`?str`?$/.test(type)) problems.push(`${flag}: gbtui passes a list, the reference says ${type}`)
  }
  assert.deepEqual(problems, [])
})

test("exit codes are the ones in docs/results.md, and gbtui reads them as documented", { skip }, () => {
  const md = read(src!, "docs/results.md")
  const section = md.slice(md.indexOf("### Exit codes"))
  const rows = [...section.matchAll(/^\| `(\d+)` \| (.+) \|$/gm)].map((m) => ({ code: Number(m[1]), meaning: m[2] ?? "" }))
  assert.deepEqual(rows.map((r) => r.code), [0, 1, 2], "documented exit codes changed")
  const meaning = (c: number) => rows.find((r) => r.code === c)?.meaning ?? ""
  // 0: every pillar produced its result.
  assert.match(meaning(0), /every planned pillar produced its result/i)
  assert.equal(interpretExit(0).outcome, "ok")
  // 1: a model verdict (Golden Set failures).
  assert.match(meaning(1), /verdict failed/i)
  assert.match(meaning(1), /Golden Set/)
  assert.equal(interpretExit(1).outcome, "verdict_failed")
  assert.equal(interpretExit(1).isVerdict, true)
  // 2: a harness error, not a verdict; INFRA REQUIRED is one (gbtui parses that marker).
  assert.match(meaning(2), /harness error, not a verdict on the model/i)
  assert.match(meaning(2), /INFRA REQUIRED/)
  assert.equal(interpretExit(2).outcome, "harness_error")
  assert.equal(interpretExit(2).isVerdict, false)
  assert.match(RUNNER, /\\\[INFRA REQUIRED\\\]/, "gbtui still looks for [INFRA REQUIRED]")
})

test("the result files gbtui reads are in docs/results.md's layout", { skip }, () => {
  const md = read(src!, "docs/results.md")
  const layout = md.slice(md.indexOf("## Output directory structure"), md.indexOf("Each run claims"))
  for (const [what, re] of [
    ["metadata.json", /metadata\.json/],
    ["summary.json", /summary\.json/],
    ["eval_<suite>_<model>_<format>.json", /eval_[a-z0-9_]+-?[^ ]*\.json/i],
    ["performance/serve_*.json", /performance\/[\s\S]*serve_[^ ]+\.json/],
    ["performance/throughput_*.json", /throughput_[^ ]+\.json/],
    ["performance/stress_*.json", /stress_[^ ]+\.json/],
    ["quality/quality_*.json", /quality\/[\s\S]*quality_[^ ]+\.json/],
  ] as const) assert.match(layout, re, `${what} is no longer in the documented layout`)
  // gbtui finds them by those names and folders (every JSON in performance/ and quality/).
  for (const name of ['"metadata.json"', '"summary.json"', "eval_", '"performance"', '"quality"']) assert.ok(ARTIFACTS.includes(name), `artifacts.ts no longer reads ${name}`)
  // Timestamped run directories under --results-dir: gbtui looks for the new one.
  assert.match(md, /timestamped directories under `--results-dir`/)
})

test("the provenance fields gbtui shows are documented eval result fields", { skip }, () => {
  const md = read(src!, "docs/results.md")
  // Fields gbtui reads from each eval_*.json (artifacts.ts parseEval) that results.md promises.
  const promised = ["scaffold_id", "subject_id", "gbench", "finished_at", "eval_limit", "served_model_id", "run_shape", "leaderboard_comparable", "leaderboard_comparable_reason", "sample_traces"]
  for (const f of promised) assert.ok(md.includes(`\`${f}\``), `results.md no longer documents ${f}`)
  for (const f of ["scaffold_id", "subject_id", "finished_at", "leaderboard_comparable", "leaderboard_comparable_reason", "sample_traces"]) assert.ok(ARTIFACTS.includes(`raw.${f}`), `artifacts.ts no longer reads ${f}`)
  // metadata.json: every planned condition with both ids, and the gbench commit.
  assert.match(md, /metadata\.json records every planned condition with both ids and the gBench commit/)
  assert.ok(ARTIFACTS.includes("raw.conditions"), "artifacts.ts reads metadata conditions")
})

test("the Scaffold Contract is the version gbtui compares runs under", { skip }, () => {
  const py = read(src!, "gbench/core/scaffold.py")
  const v = py.match(/^CONTRACT_VERSION\s*=\s*"(\d+)"/m)?.[1]
  assert.ok(v, "CONTRACT_VERSION not found in gbench/core/scaffold.py")
  assert.equal(v, SCAFFOLD_CONTRACT, `gbench's Scaffold Contract is v${v}; gbench tui compares under v${SCAFFOLD_CONTRACT}. Ids from different versions never compare: review compare/gate, then update SCAFFOLD_CONTRACT in src/core/compare.ts.`)
  const md = read(src!, "docs/scaffold-versioning.md")
  assert.match(md, new RegExp(`SCAFFOLD CONTRACT \\(v${v}\\)`))
  // gbtui's comparison rule: hold scaffold_id, move subject_id.
  assert.match(read(src!, "docs/results.md"), /Holding `scaffold_id` while `subject_id` moves is a like-for-like model comparison/)
})

test("environment variables gbtui sets or strips are gbench's documented ones", { skip }, () => {
  const md = read(src!, "docs/environment-variables.md")
  // The web UI's auth token never reaches a gbench child (gbtui strips it, as gbench's web UI does).
  assert.ok(md.includes("`GBENCH_WEB_AUTH_TOKEN`"), "GBENCH_WEB_AUTH_TOKEN is no longer documented")
  assert.match(readFileSync(new URL("../../src/gbench/locate.ts", import.meta.url), "utf8"), /delete env\.GBENCH_WEB_AUTH_TOKEN/)
})
