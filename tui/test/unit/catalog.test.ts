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
import { readFileSync } from "node:fs"
import { fromJson, pillarOf, type CatalogJson } from "../../src/gbench/catalog.ts"
import { findFlag, hasFlag } from "../../src/gbench/capabilities.ts"
import { classOf, needsOf } from "../../src/core/requirements.ts"

// Recorded with: python -m gbench.tui.catalog (gbench/tui/catalog.py).
const json = JSON.parse(readFileSync(new URL("../fixtures/gbench-0.7.1/catalog.json", import.meta.url), "utf8")) as CatalogJson
const { capabilities: caps, catalog } = fromJson(json)

test("pillars, in gbench's order, with their named-only suites", () => {
  assert.equal(catalog.pillars.length, 9)
  const coding = catalog.pillars.find((p) => p.name.startsWith("CODING"))
  assert.equal(coding?.index, 3)
  assert.ok(coding?.suites.includes("cruxeval"))
  assert.ok(coding?.namedOnly.includes("swe_lancer"))
})

test("every registered suite, with provenance, tools, pillar and what it needs", () => {
  assert.ok(catalog.suites.length >= 140, `only ${catalog.suites.length} suites`)
  const bfcl = catalog.suites.find((s) => s.name === "bfcl")
  assert.equal(bfcl?.tools, true)
  assert.equal(bfcl?.provenance, "pinned")
  assert.equal(bfcl?.pillar, "TOOL USE & AGENTIC WORKFLOWS")
  assert.match(bfcl?.upstreamRef ?? "", /^6ea5797/)
  assert.equal(pillarOf(catalog, "gsm8k"), "MATHEMATICS & PROOFS")
  assert.deepEqual(catalog.suites.filter((s) => !s.pillar).map((s) => s.name), ["custom_jsonl"], "not in any pillar")
  assert.equal(catalog.suites.find((s) => s.name === "swe_lancer")?.inEvalsAll, false)
})

test("classes and needs come from the catalog", () => {
  assert.equal(classOf(catalog, "gsm8k"), "http")
  assert.equal(classOf(catalog, "cruxeval"), "linux")
  assert.equal(classOf(catalog, "swe_bench_live"), "docker")
  assert.equal(classOf(catalog, "swe_lancer"), "special")
  assert.equal(classOf(undefined, "cruxeval"), "http", "no catalog: nothing assumed")
  assert.deepEqual(needsOf(catalog, ["gsm8k", "cruxeval"]), { linux: true, docker: false, special: [], amd64: [], gemini: [], completions: [], audio: [] })
  assert.deepEqual(needsOf(catalog, ["gsm8k", "copilot_bench_swe", "bfcl"]).amd64, ["copilot_bench_swe"])
  assert.equal(needsOf(catalog, [], { golden: true }).linux, true, "code_canonical runs model code")
  assert.equal(needsOf(catalog, [], { golden: true, goldenTasks: ["code_debug_fix"] }).linux, true)
  assert.equal(needsOf(catalog, [], { golden: true, goldenTasks: ["math_canonical"] }).linux, false)
  assert.equal(needsOf(catalog, [], { quality: true }).docker, true)
})

test("golden tasks and presets", () => {
  assert.ok(catalog.golden.length >= 40)
  const code = catalog.golden.find((g) => g.id === "code_canonical")
  assert.equal(code?.category, "code_generation")
  assert.equal(code?.needsLinux, true)
  assert.deepEqual(catalog.presets.map((p) => p.name), ["quick", "default"])
})

test("flags: arity, groups, aliases and choices from gbench's parser", () => {
  assert.equal(caps.version, "0.7.1")
  assert.equal(findFlag(caps, "--models")?.nargs, "many")
  assert.equal(findFlag(caps, "--remote-endpoint")?.nargs, "one")
  assert.equal(findFlag(caps, "--golden-only")?.nargs, "none")
  assert.equal(findFlag(caps, "--list-plugins")?.nargs, "optional")
  assert.equal(findFlag(caps, "--remote-endpoint")?.group, "Configuration")
  assert.equal(findFlag(caps, "--golden-model-id")?.name, "--served-model-id")
  assert.equal(findFlag(caps, "--stress-tpot-threshold")?.name, "--itl-slo-ms")
  assert.deepEqual(findFlag(caps, "--preset")?.choices, ["quick", "default"])
  assert.ok(findFlag(caps, "--campaign")?.choices?.includes("chat-like"))
  assert.equal(hasFlag(caps, "--does-not-exist"), false)
})

test("a catalog schema this TUI does not know is refused", () => {
  assert.throws(() => fromJson({ ...json, schema: 2 }), /schema 2/)
})

test("gbench's own lists: Gemini-graded, base-model and audio suites warn before a run", async () => {
  const { machineWarnings } = await import("../../src/core/requirements.ts")
  const needs = needsOf(catalog, ["gsm8k", "healthbench", "mmlu", "hellaswag", "mmau"])
  assert.deepEqual(needs.gemini, ["healthbench"])
  assert.deepEqual(needs.completions, ["mmlu", "hellaswag"])
  assert.deepEqual(needs.audio, ["mmau"])
  const none = machineWarnings(needs, undefined, {})
  assert.ok(none.some((w) => /healthbench grades with gBench's Gemini cascade: GEMINI_API_KEY is unset/.test(w)))
  assert.ok(none.some((w) => /mmlu, hellaswag are base-model suites scored through \/v1\/completions/.test(w)))
  assert.ok(none.some((w) => /mmau sends audio/.test(w)))
  assert.ok(!machineWarnings(needs, undefined, { GEMINI_API_KEYS: "k1,k2" }).some((w) => /Gemini/.test(w)), "GEMINI_API_KEYS counts too")
})
