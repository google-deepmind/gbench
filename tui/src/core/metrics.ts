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

// What each suite measures, as gbench recorded it: the headline metrics and
// per-category accuracies found in result files, plus the catalog's pillar.

import type { Catalog } from "../gbench/catalog.ts"
import type { RunIndex } from "./runs.ts"

export interface SuiteMetrics {
  suite: string
  pillar?: string
  /** Metric names gbench reported for this suite (headline_metrics keys). */
  headline: string[]
  categories: string[]
  runs: number
  latest?: { runId: string; model: string; accuracy: number | null; headline: Record<string, unknown> }
}

export function collectMetrics(index: RunIndex, catalog?: Catalog): SuiteMetrics[] {
  const by = new Map<string, SuiteMetrics>()
  for (const run of [...index.list({ includeArchived: true })].reverse()) {
    const art = run.gbenchDir ? index.artifacts(run.id) : undefined
    for (const e of art?.evals ?? []) {
      const m = by.get(e.suite) ?? { suite: e.suite, pillar: catalog?.suites.find((s) => s.name === e.suite)?.pillar, headline: [], categories: [], runs: 0 }
      m.runs++
      for (const k of Object.keys(e.headlineMetrics ?? {})) if (!m.headline.includes(k)) m.headline.push(k)
      for (const k of Object.keys(e.categoryAccuracy ?? {})) if (!m.categories.includes(k)) m.categories.push(k)
      m.latest = { runId: run.id, model: run.model, accuracy: e.accuracy, headline: e.headlineMetrics ?? {} }
      by.set(e.suite, m)
    }
  }
  return [...by.values()].sort((a, b) => (a.pillar ?? "").localeCompare(b.pillar ?? "") || a.suite.localeCompare(b.suite))
}
