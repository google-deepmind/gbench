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
import { cpSync, existsSync, mkdtempSync, readFileSync } from "node:fs"
import { tmpdir } from "node:os"
import { join } from "node:path"
import { fileURLToPath } from "node:url"
import { openDb, queryDb, syncDb } from "../../src/core/db.ts"
import { exportRuns } from "../../src/core/export.ts"
import { RunIndex } from "../../src/core/runs.ts"
import { createRedactor } from "../../src/gbench/redact.ts"

function fixtureIndex(): RunIndex {
  const root = mkdtempSync(join(tmpdir(), "gbtui-data-"))
  cpSync(fileURLToPath(new URL("../fixtures/gbench-0.7.1/runs/golden-error", import.meta.url)), join(root, "golden"), { recursive: true })
  cpSync(fileURLToPath(new URL("../fixtures/gbench-0.7.1/runs/gsm8k-error", import.meta.url)), join(root, "gsm8k"), { recursive: true })
  return new RunIndex(root)
}

test("sqlite: sync, views, read-only queries", () => {
  const idx = fixtureIndex()
  const db = openDb(join(idx.root, "gbench_results.db"))
  const r = syncDb(db, idx.list({ includeArchived: true }))
  assert.equal(r.runs, 2)
  const scores = queryDb(db, "select suite, value from scores order by suite")
  assert.deepEqual(scores.map((s) => s.suite), ["golden", "gsm8k"])
  assert.equal(scores[1]?.value, null, "a withheld score stays NULL")
  assert.deepEqual(queryDb(db, "select * from v_leaderboard"), [], "no valid scored rows in error runs")
  assert.throws(() => queryDb(db, "delete from runs"), /only a single SELECT/)
  assert.throws(() => queryDb(db, "select 1; drop table runs"), /only a single SELECT/)
  syncDb(db, idx.list({ includeArchived: true }))
  assert.equal(queryDb(db, "select count(*) as n from runs")[0]?.n, 2, "sync is idempotent")
  db.close()
})

test("export: jsonl and parquet with a dataset card, secrets redacted", () => {
  const idx = fixtureIndex()
  const out = mkdtempSync(join(tmpdir(), "gbtui-exp-"))
  const red = createRedactor({ SECRET_TOKEN: "lfm3:1.7b-nvfp4-secret" }, ["remote-endpoint"])
  const r = exportRuns(idx, red, { runs: ["gsm8k", "golden"], out, format: "jsonl", schema: "gbench", reasoning: "separate" })
  assert.equal(r.scores, 2)
  assert.ok(existsSync(join(out, "README.md")))
  const scores = readFileSync(join(out, "data", "scores.jsonl"), "utf8")
  assert.ok(!scores.includes("remote-endpoint"), "extra secrets are redacted")
  const pq = exportRuns(idx, red, { runs: ["gsm8k", "golden"], out: join(out, "pq"), format: "parquet", schema: "chatml", reasoning: "think_tags" })
  assert.ok(pq.files.some((f) => f.endsWith("scores.parquet")))
})

test("parquet: one fixed schema per column, whatever the values", async () => {
  const { parquetMetadata, parquetSchema, parquetReadObjects } = await import("hyparquet")
  const { parquetWriteFile } = await import("hyparquet-writer")
  const { parquetColumn } = await import("../../src/core/export.ts")
  const out = mkdtempSync(join(tmpdir(), "gbtui-pq-"))
  // Whole-number scores, an all-null text column, booleans: the cases the writer used to guess.
  const rows = [{ suite: "gsm8k", value: 100, quant: null, correct: true, sample: 3 }, { suite: "aime", value: 50, quant: null, correct: false, sample: 7 }]
  const f = join(out, "t.parquet")
  parquetWriteFile({ filename: f, columnData: Object.keys(rows[0]!).map((k) => parquetColumn(k, rows.map((r) => (r as Record<string, unknown>)[k]))) })
  const buf = readFileSync(f)
  const ab = buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength)
  const meta = parquetMetadata(ab)
  const types = Object.fromEntries(parquetSchema(meta).children.map((c) => [c.element.name, `${c.element.type}${c.element.converted_type ? `/${c.element.converted_type}` : ""}`]))
  assert.deepEqual(types, { suite: "BYTE_ARRAY/UTF8", value: "DOUBLE", quant: "BYTE_ARRAY/UTF8", correct: "BOOLEAN", sample: "INT32" })
  const back = await parquetReadObjects({ file: ab })
  assert.deepEqual(back.map((r) => [r.suite, r.value, r.quant, r.correct]), [["gsm8k", 100, null, true], ["aime", 50, null, false]])
})
