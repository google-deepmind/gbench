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
import { plain, SUITE_DOCS, suiteDoc } from "../../src/gbench/suite-docs.ts"
import type { CatalogJson } from "../../src/gbench/catalog.ts"

const catalog = JSON.parse(readFileSync(new URL("../fixtures/gbench-0.7.1/catalog.json", import.meta.url), "utf8")) as CatalogJson

test("every suite has its note from docs/evals, and every note is a suite", () => {
  const suites = catalog.suites.map((s) => s.name).sort()
  assert.deepEqual(Object.keys(SUITE_DOCS).sort(), suites, "regenerate with npm run assets (scripts/gen-assets.ts lists the notes that are not suites)")
  for (const [key, doc] of Object.entries(SUITE_DOCS)) {
    assert.equal(doc.name, key)
    assert.ok(doc.summary.trim().length > 30, `${key}: no opening paragraph`)
    assert.ok(doc.url.endsWith(`/docs/evals/${key}.md`))
  }
})

test("the opening paragraph and the scoring sentence are taken apart", () => {
  const d = suiteDoc("gsm8k")
  assert.match(d?.summary ?? "", /^GSM8K \(`openai\/gsm8k`\)/)
  assert.doesNotMatch(d?.summary ?? "", /Scoring/)
  assert.match(d?.scoring ?? "", /gsm8k_cot/)
  assert.equal(plain("**a** `b`"), "a b")
  assert.equal(suiteDoc("no_such_suite"), undefined)
})
