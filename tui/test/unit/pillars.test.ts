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
import { findPillar, pillarKey, suitesOfPillar, type Catalog } from "../../src/gbench/catalog.ts"

const cat: Catalog = {
  pillars: [
    { index: 2, name: "MATHEMATICS & PROOFS", suites: ["aime", "gsm8k"], namedOnly: [] },
    { index: 3, name: "CODING & ALGORITHMIC DESIGN", suites: ["cruxeval", "lcb", "copilot_bench_swe"], namedOnly: ["copilot_bench_swe"] },
    { index: 5, name: "TOOL USE & AGENTIC WORKFLOWS", suites: ["bfcl", "tau2_bench"], namedOnly: [] },
  ],
  suites: [], golden: [], presets: [],
}

test("pillars by number, short key or substring; named-only suites left out", () => {
  assert.equal(pillarKey("CODING & ALGORITHMIC DESIGN"), "coding")
  assert.equal(pillarKey("TOOL USE & AGENTIC WORKFLOWS"), "agentic")
  assert.equal(findPillar(cat, "coding")?.index, 3)
  assert.equal(findPillar(cat, "3")?.index, 3)
  assert.equal(findPillar(cat, "proofs")?.index, 2)
  assert.equal(findPillar(cat, "Mathematics")?.index, 2)
  assert.equal(findPillar(cat, "nope"), undefined)
  assert.equal(findPillar(cat, "agentic")?.index, 5, "the agentic pillar by its short key")
  assert.equal(findPillar(cat, "tool")?.index, 5, "and by its old one")
  assert.deepEqual(suitesOfPillar(cat.pillars[1]!), ["cruxeval", "lcb"])
})
