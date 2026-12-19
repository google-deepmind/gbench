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

// A vs B comparison and regression gates, following gbench's Scaffold
// Contract: a result is the pair (subject, scaffold). Holding scaffold_id
// while subject_id moves is a like-for-like model comparison; if both move the
// comparison is uninterpretable and gbtui refuses to score it.

import type { RunSummary, Score } from "./runs.ts"

/** The Scaffold Contract version (gbench/core/scaffold.py CONTRACT_VERSION) these rules follow; the contract tests check it. */
export const SCAFFOLD_CONTRACT = "2"

export type Comparability = "model" | "scaffold" | "same" | "not_comparable" | "unknown"

export interface SuiteDelta {
  name: string
  kind: Score["kind"]
  unit: Score["unit"]
  a: number | null
  b: number | null
  delta?: number
  /** Positive = B is better (accounts for lower-is-better metrics). */
  better?: number
  scaffoldA?: string
  scaffoldB?: string
  comparable: boolean
  reason?: string
}

export interface Comparison {
  a: string
  b: string
  comparability: Comparability
  explanation: string
  deltas: SuiteDelta[]
  improvements: number
  regressions: number
}

export function lowerIsBetter(name: string, unit: string): boolean {
  return unit === "ms" || /ttft|latency|tpot|itl/i.test(name)
}

function classify(a: Score | undefined, b: Score | undefined): { comparable: boolean; reason?: string } {
  if (!a || !b) return { comparable: false, reason: "only in one run" }
  if (a.value === null || b.value === null) return { comparable: false, reason: "score withheld" }
  if (a.scaffoldId && b.scaffoldId && a.scaffoldId !== b.scaffoldId) return { comparable: false, reason: `scaffold ${a.scaffoldId} ≠ ${b.scaffoldId}` }
  return { comparable: true }
}

export function compareRuns(a: RunSummary, b: RunSummary): Comparison {
  const key = (s: Score) => `${s.kind}:${s.name}`
  const am = new Map(a.scores.map((s) => [key(s), s]))
  const bm = new Map(b.scores.map((s) => [key(s), s]))
  const deltas: SuiteDelta[] = []
  for (const k of new Set([...am.keys(), ...bm.keys()])) {
    const sa = am.get(k)
    const sb = bm.get(k)
    const s = (sa ?? sb) as Score
    const c = classify(sa, sb)
    const d: SuiteDelta = {
      name: s.name, kind: s.kind, unit: s.unit, a: sa?.value ?? null, b: sb?.value ?? null,
      scaffoldA: sa?.scaffoldId, scaffoldB: sb?.scaffoldId, comparable: c.comparable, reason: c.reason,
    }
    if (c.comparable && typeof d.a === "number" && typeof d.b === "number") {
      d.delta = d.b - d.a
      d.better = lowerIsBetter(s.name, s.unit) ? -d.delta : d.delta
    }
    deltas.push(d)
  }
  deltas.sort((x, y) => x.kind.localeCompare(y.kind) || x.name.localeCompare(y.name))

  const sharedScaffold = a.scaffoldIds.some((id) => b.scaffoldIds.includes(id))
  const sameSubject = a.subjectIds.length > 0 && a.subjectIds.some((id) => b.subjectIds.includes(id))
  let comparability: Comparability = "unknown"
  let explanation = "the runs carry no scaffold/subject ids; compare with care"
  if (a.scaffoldIds.length && b.scaffoldIds.length) {
    if (sharedScaffold && !sameSubject) {
      comparability = "model"
      explanation = "scaffold held, subject moved: a like-for-like model comparison"
    } else if (sharedScaffold && sameSubject) {
      comparability = "same"
      explanation = "same subject and scaffold: a repeat (measures run-to-run noise)"
    } else if (!sharedScaffold && sameSubject) {
      comparability = "scaffold"
      explanation = "subject held, scaffold moved: a new experimental condition"
    } else {
      comparability = "not_comparable"
      explanation = "both subject and scaffold moved: uninterpretable, no comparison should join them"
    }
  }
  const scored = deltas.filter((d) => d.better !== undefined)
  return {
    a: a.id,
    b: b.id,
    comparability,
    explanation,
    deltas,
    improvements: scored.filter((d) => (d.better ?? 0) > 0).length,
    regressions: scored.filter((d) => (d.better ?? 0) < 0).length,
  }
}

export interface GateRule {
  /** Suite name or "*" for every comparable suite. */
  suite: string
  /** Largest allowed drop, in the metric's unit (e.g. 2 = two accuracy points). */
  maxDrop: number
}

export type GateVerdict = "pass" | "fail" | "not_comparable" | "no_overlap"

export interface GateResult {
  verdict: GateVerdict
  /** Process exit code for `gbench tui gate`: pass 0, fail 1, otherwise 2. */
  exitCode: 0 | 1 | 2
  failures: { suite: string; drop: number; maxDrop: number }[]
  checked: string[]
  comparison: Comparison
}

/** Gates candidate B against baseline A. */
export function gate(baseline: RunSummary, candidate: RunSummary, rules: GateRule[] = [{ suite: "*", maxDrop: 0 }]): GateResult {
  const comparison = compareRuns(baseline, candidate)
  if (comparison.comparability === "not_comparable") {
    return { verdict: "not_comparable", exitCode: 2, failures: [], checked: [], comparison }
  }
  const failures: GateResult["failures"] = []
  const checked: string[] = []
  for (const d of comparison.deltas) {
    if (d.better === undefined) continue
    const rule = rules.find((r) => r.suite === d.name) ?? rules.find((r) => r.suite === "*")
    if (!rule) continue
    checked.push(d.name)
    const drop = -(d.better)
    if (drop > rule.maxDrop + 1e-9) failures.push({ suite: d.name, drop, maxDrop: rule.maxDrop })
  }
  if (checked.length === 0) return { verdict: "no_overlap", exitCode: 2, failures, checked, comparison }
  return { verdict: failures.length ? "fail" : "pass", exitCode: failures.length ? 1 : 0, failures, checked, comparison }
}
