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

// gBench's result files are written by Python's json.dump, which emits NaN,
// Infinity and -Infinity; one such value used to make the whole file
// "unreadable" (t_eval on a one-sample run).

import { test } from "node:test"
import assert from "node:assert/strict"
import { mkdtempSync, writeFileSync } from "node:fs"
import { tmpdir } from "node:os"
import { join } from "node:path"
import { parsePyJson } from "../../src/gbench/pyjson.ts"
import { readJson } from "../../src/gbench/artifacts.ts"

test("Python's non-finite floats read as null, strings untouched", () => {
  assert.deepEqual(parsePyJson('{"a": NaN, "b": [Infinity, -Infinity, 1.5], "c": "NaN Infinity \\" NaN", "d": "-Infinity"}'), {
    a: null, b: [null, null, 1.5], c: 'NaN Infinity " NaN', d: "-Infinity",
  })
  assert.deepEqual(parsePyJson('{"x": 1}'), { x: 1 })
  assert.throws(() => parsePyJson("{not json"))
})

test("a gBench eval file with NaN metrics is readable", () => {
  const dir = mkdtempSync(join(tmpdir(), "gbtui-pyjson-"))
  const file = join(dir, "eval_t_eval_m_remote-endpoint.json")
  writeFileSync(file, '{\n  "eval_name": "t_eval",\n  "status": "success",\n  "accuracy": NaN,\n  "metrics": {"instruct_metric": NaN, "n": 1}\n}\n')
  const j = readJson(file)
  assert.ok(j, "read")
  assert.equal(j!.eval_name, "t_eval")
  assert.equal(j!.accuracy, null)
})
