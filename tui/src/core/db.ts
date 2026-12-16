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

// SQLite mirror of the results (gbench_results.db) for ad-hoc SQL and for
// agents: runs, scores and benchmarks tables, leaderboard and summary views.
// Rebuilt from the run index on `sync`; gbench's files stay the source of truth.

import { DatabaseSync } from "node:sqlite"
import { join } from "node:path"
import type { Catalog } from "../gbench/catalog.ts"
import type { RunSummary } from "./runs.ts"

const SCHEMA = `
CREATE TABLE IF NOT EXISTS runs (
  run_id TEXT PRIMARY KEY, source TEXT NOT NULL DEFAULT 'local', started TEXT, duration_s REAL,
  model TEXT, quant TEXT, kind TEXT, status TEXT, runtime TEXT, gbench_version TEXT,
  scaffold_ids TEXT, subject_ids TEXT, valid INTEGER, invalid_reason TEXT, notes TEXT, tags_json TEXT
);
CREATE TABLE IF NOT EXISTS scores (
  run_id TEXT NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE, kind TEXT NOT NULL, suite TEXT NOT NULL,
  source TEXT NOT NULL DEFAULT 'local', model TEXT, quant TEXT, pillar TEXT, value REAL, unit TEXT,
  n INTEGER, correct INTEGER, status TEXT, comparable INTEGER, comparable_reason TEXT, scaffold_id TEXT, subject_id TEXT,
  PRIMARY KEY (run_id, kind, suite)
);
CREATE TABLE IF NOT EXISTS benchmarks (suite TEXT PRIMARY KEY, pillar TEXT, in_evals_all INTEGER, tools INTEGER, provenance TEXT, synced TEXT);
CREATE INDEX IF NOT EXISTS idx_scores_suite ON scores(suite);
CREATE INDEX IF NOT EXISTS idx_scores_model ON scores(model);
CREATE INDEX IF NOT EXISTS idx_runs_model ON runs(model);
CREATE VIEW IF NOT EXISTS v_leaderboard AS
  SELECT s.model, s.quant, s.suite, s.pillar, s.value, s.unit, s.comparable, s.scaffold_id, s.run_id, r.started
  FROM scores s JOIN runs r USING (run_id)
  WHERE r.valid = 1 AND s.value IS NOT NULL AND r.status NOT IN ('cancelled','failed_to_start','running')
    AND r.started = (SELECT MAX(r2.started) FROM scores s2 JOIN runs r2 USING (run_id)
                     WHERE s2.model = s.model AND IFNULL(s2.quant,'') = IFNULL(s.quant,'') AND s2.suite = s.suite
                       AND r2.valid = 1 AND s2.value IS NOT NULL);
CREATE VIEW IF NOT EXISTS v_model_summary AS
  SELECT model, quant, COUNT(*) AS suites, AVG(CASE WHEN unit = '%' THEN value END) AS mean_pct_gbtui,
         SUM(CASE WHEN comparable = 1 THEN 1 ELSE 0 END) AS comparable_suites
  FROM v_leaderboard GROUP BY model, quant;
`

export function dbPath(resultsDir: string): string {
  return join(resultsDir, "gbench_results.db")
}

export function openDb(path: string, readonly = false): DatabaseSync {
  const db = new DatabaseSync(path, { readOnly: readonly })
  if (!readonly) {
    db.exec("PRAGMA foreign_keys = ON")
    db.exec(SCHEMA)
  }
  return db
}

export function syncDb(db: DatabaseSync, runs: RunSummary[], catalog?: Catalog): { runs: number; scores: number } {
  let scores = 0
  db.exec("BEGIN")
  try {
    db.exec("DELETE FROM scores WHERE source = 'local'; DELETE FROM runs WHERE source = 'local'")
    const ins = db.prepare("INSERT INTO runs VALUES (?, 'local', ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)")
    const sc = db.prepare("INSERT OR REPLACE INTO scores VALUES (?, ?, ?, 'local', ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)")
    for (const r of runs) {
      ins.run(r.id, r.started, r.meta?.elapsed_s ?? null, r.model, r.quant ?? null, r.kind, r.status, r.runtime ?? null, r.meta?.gbench_version ?? null,
        JSON.stringify(r.scaffoldIds), JSON.stringify(r.subjectIds), r.valid ? 1 : 0, r.meta?.invalid_reason ?? null, r.notes ?? null, JSON.stringify(r.tags))
      for (const s of r.scores) {
        sc.run(r.id, s.kind, s.name, r.model, r.quant ?? null, s.pillar ?? null, s.value, s.unit, s.n ?? null, s.correct ?? null, s.status,
          s.comparable === undefined ? null : s.comparable ? 1 : 0, s.comparableReasons.join("; ") || null, s.scaffoldId ?? null, s.subjectId ?? null)
        scores++
      }
    }
    if (catalog) {
      db.exec("DELETE FROM benchmarks")
      const b = db.prepare("INSERT INTO benchmarks VALUES (?, ?, ?, ?, ?, ?)")
      for (const s of catalog.suites) b.run(s.name, s.pillar ?? null, s.inEvalsAll ? 1 : 0, s.tools ? 1 : 0, s.provenance ?? null, s.synced ?? null)
    }
    db.exec("COMMIT")
  } catch (e) {
    db.exec("ROLLBACK")
    throw e
  }
  return { runs: runs.length, scores }
}

/** Read-only SQL for agents: only a single SELECT/WITH statement is accepted. */
export function queryDb(db: DatabaseSync, sql: string, limit = 500): Record<string, unknown>[] {
  const s = sql.trim().replace(/;+\s*$/, "")
  if (!/^(select|with)\b/i.test(s) || s.includes(";")) throw new Error("only a single SELECT (or WITH … SELECT) statement is allowed")
  return (db.prepare(s).all() as Record<string, unknown>[]).slice(0, limit)
}
