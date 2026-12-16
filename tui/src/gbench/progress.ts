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

// Live progress for a gbench run, built from two sources:
//   1. the run directory (authoritative): finished eval_*.json and
//      performance/*.json files, then summary.json when the run ends;
//   2. log lines (best effort): current suite, tqdm bar, phase.
// If gbench changes its log wording, (2) stops matching and the UI shows an
// indeterminate bar with the raw log; (1) keeps counting completed suites.

import { parsePyJson } from "./pyjson.ts"
import { readdirSync, readFileSync, statSync } from "node:fs"
import { join } from "node:path"

export type Pillar = "evals" | "golden" | "quality" | "performance" | "unknown"

export type Phase =
  | "starting"
  | "server"
  | "running"
  | "collecting"
  | "done"

export interface ProgressState {
  phase: Phase
  pillar: Pillar
  /** Run directory announced by gbench ("Results directory: <path>"). */
  resultDir?: string
  /** Suite currently running, lowercased (e.g. "gsm8k"). */
  suite?: string
  /** Samples done / total inside the current suite (tqdm bar). */
  suiteDone?: number
  suiteTotal?: number
  /** Completed units (suites, golden tasks, perf configs) / planned units. */
  done: number
  total?: number
  /** Short human label for the current step, e.g. "serving b32 3/5". */
  step?: string
  /** Suites gbench started in pool mode and has not reported finished. */
  running: string[]
  goldenVerdict?: "PASS" | "FAIL" | "ERRORED"
  qualityPassed?: [number, number]
  /** Last error-level log line, if any. */
  lastError?: string
  /** True once at least one structured pattern matched. */
  understood: boolean
}

export function initialProgress(plannedTotal?: number, pillar: Pillar = "unknown"): ProgressState {
  return { phase: "starting", pillar, done: 0, total: plannedTotal, running: [], understood: false }
}

const RESULTS_DIR = /Results directory:\s*(\S.*?)\s*$/i
const EVAL_RUNNING = /Running eval:\s+([A-Za-z0-9_]+)/
const EVAL_BAR = /Eval \[([A-Za-z0-9_]+)\]:\s*\d+%\|[^|\r\n]*\|\s*(\d+)\/(\d+)/
const POOL_STARTED = /\[pool\] ([a-z0-9_]+) started/
const POOL_FINISHED = /\[pool\] ([a-z0-9_]+) finished:/
const GOLDEN_START = /Running Golden Set evaluation .+ \((\d+) tasks\)/
const GOLDEN_DONE = /Golden Set (PASS|FAIL|ERRORED)\b/
const QUALITY_DONE = /Quality benchmark complete: .* \((\d+)\/(\d+) scenarios passed\)/
const QUALITY_PHASES: [string, string][] = [
  ["Performing quality runner preflight", "preflight"],
  ["Setting up gemmaclaw", "setting up gemmaclaw"],
  ["Building the quality image", "building quality image"],
  ["Running gemmaclaw suite", "running gemmaclaw suite"],
  ["QA suite summary:", "summarizing QA suite"],
]
const PERF_PILLAR = /Running (serving|throughput) benchmarks \((text|multimodal)\)(?: - campaign: ([A-Za-z0-9_-]+))?/
const STRESS = /Running (?:(text|multimodal) )?stress test\b(?:.*?campaign:\s*([A-Za-z0-9_-]+))?/
const SERVING_ITER = /(MM )?Benchmark \[([^\]]*)\] (\d+)\/(\d+) starting/
const TP_ITER = /(?:MM )?[Ii]teration (\d+)\/(\d+)/
const STRESS_REP = /Sweep rep (\d+)\/(\d+)/
const CERTIFY = /Certifying the median/
const SERVER_START = /Starting (?:the local )?vLLM server|Waiting for server to be ready/
const SUMMARY_BANNER = /BENCHMARK RESULTS SUMMARY/
const ERROR_LINE = / - (?:ERROR|CRITICAL) - (.*)$/

/** Folds one log line into the state. Returns a new object only when something changed. */
export function feedLine(state: ProgressState, line: string): ProgressState {
  const s = { ...state }
  let m: RegExpMatchArray | null
  let changed = false
  const mark = () => {
    changed = true
    s.understood = true
  }

  if ((m = line.match(RESULTS_DIR)) && m[1]) {
    s.resultDir = m[1]
    mark()
  }
  if ((m = line.match(EVAL_RUNNING)) && m[1]) {
    s.pillar = "evals"
    s.phase = "running"
    s.suite = m[1].toLowerCase()
    s.suiteDone = undefined
    s.suiteTotal = undefined
    mark()
  }
  if ((m = line.match(EVAL_BAR)) && m[1]) {
    s.pillar = "evals"
    s.phase = "running"
    s.suite = m[1].toLowerCase()
    s.suiteDone = Number(m[2])
    s.suiteTotal = Number(m[3])
    mark()
  }
  if ((m = line.match(POOL_STARTED)) && m[1]) {
    if (!s.running.includes(m[1])) s.running = [...s.running, m[1]]
    s.pillar = "evals"
    s.phase = "running"
    mark()
  }
  if ((m = line.match(POOL_FINISHED)) && m[1]) {
    const name = m[1]
    s.running = s.running.filter((r) => r !== name)
    mark()
  }
  if ((m = line.match(GOLDEN_START))) {
    s.pillar = "golden"
    s.phase = "running"
    s.suite = "golden"
    // gbench logs no per-task progress for the Golden Set: say how many, show it as indeterminate.
    s.step = `${m[1]} tasks`
    s.suiteDone = undefined
    s.suiteTotal = undefined
    mark()
  }
  if ((m = line.match(GOLDEN_DONE)) && m[1]) {
    s.goldenVerdict = m[1] as ProgressState["goldenVerdict"]
    mark()
  }
  if ((m = line.match(QUALITY_DONE))) {
    s.qualityPassed = [Number(m[1]), Number(m[2])]
    mark()
  }
  for (const [needle, label] of QUALITY_PHASES) {
    if (line.includes(needle)) {
      s.pillar = "quality"
      s.phase = "running"
      s.step = label
      mark()
    }
  }
  if ((m = line.match(PERF_PILLAR))) {
    s.pillar = "performance"
    s.phase = "running"
    s.step = `${m[1]} ${m[2]}${m[3] ? ` · ${m[3]}` : ""}`
    mark()
  } else if ((m = line.match(STRESS))) {
    s.pillar = "performance"
    s.phase = "running"
    s.step = `stress ${m[1] ?? "text"}${m[2] ? ` · ${m[2]}` : ""}`
    mark()
  }
  if ((m = line.match(SERVING_ITER))) {
    s.step = `${m[1] ? "mm " : ""}serving [${m[2]}] ${m[3]}/${m[4]}`
    mark()
  } else if ((m = line.match(TP_ITER))) {
    s.step = `iteration ${m[1]}/${m[2]}`
    mark()
  }
  if ((m = line.match(STRESS_REP))) {
    s.step = `stress sweep ${m[1]}/${m[2]}`
    mark()
  }
  if (CERTIFY.test(line)) {
    s.step = "certifying the median"
    mark()
  }
  if (SERVER_START.test(line)) {
    s.phase = "server"
    mark()
  }
  if (SUMMARY_BANNER.test(line)) {
    s.phase = "collecting"
    mark()
  }
  if ((m = line.match(ERROR_LINE)) && m[1]) {
    s.lastError = m[1]
    changed = true
  }
  return changed ? s : state
}

export interface DirCounts {
  evals: string[]
  performance: number
  quality: number
  summary: boolean
}

function listSafe(dir: string): string[] {
  try {
    return readdirSync(dir)
  } catch {
    return []
  }
}

/**
 * Suite name of an `eval_<suite>_<model>_<fmt>.json` file. Suite names contain
 * underscores (gpqa_diamond), so the longest known suite prefix wins; an
 * unknown suite falls back to the file's own `eval_name` field.
 */
export function suiteOfEvalFile(dir: string, file: string, knownSuites: readonly string[] = []): string {
  const rest = file.slice("eval_".length)
  let best = ""
  for (const s of knownSuites) {
    if (rest.startsWith(`${s}_`) && s.length > best.length) best = s
  }
  if (best) return best
  try {
    const parsed: unknown = parsePyJson(readFileSync(join(dir, file), "utf8"))
    if (parsed && typeof parsed === "object" && "eval_name" in parsed && typeof parsed.eval_name === "string") {
      return parsed.eval_name
    }
  } catch {
    // unreadable or half-written: fall through
  }
  return rest.replace(/\.json$/, "")
}

/** Counts finished artifacts in a run directory (the authoritative progress source). */
export function scanRunDir(dir: string, knownSuites: readonly string[] = []): DirCounts {
  const top = listSafe(dir)
  const evals = top
    .filter((f) => f.startsWith("eval_") && f.endsWith(".json"))
    .map((f) => suiteOfEvalFile(dir, f, knownSuites))
  const perfDir = join(dir, "performance")
  let performance = 0
  for (const f of listSafe(perfDir)) {
    if (!f.endsWith(".json")) continue
    if (f.startsWith("serve_") || f.startsWith("stress_")) performance++
    else if (f.startsWith("throughput_")) {
      // A throughput file is written incrementally; it is final once it
      // carries its run_fingerprint (gbench's own completion marker).
      try {
        if (readFileSync(join(perfDir, f), "utf8").includes('"run_fingerprint"')) performance++
      } catch {
        // half-written file: not finished yet
      }
    }
  }
  const quality = listSafe(join(dir, "quality")).filter((f) => f.endsWith(".json")).length
  let summary = false
  try {
    summary = statSync(join(dir, "summary.json")).isFile()
  } catch {
    summary = false
  }
  return { evals, performance, quality, summary }
}

/** Folds directory counts into the state; the directory always wins over logs. */
export function applyDirCounts(state: ProgressState, counts: DirCounts): ProgressState {
  const s = { ...state }
  const done = s.pillar === "performance" ? counts.performance
    : s.pillar === "quality" ? counts.quality
    : counts.evals.length
  if (done > s.done) s.done = done
  if (counts.summary) {
    s.phase = "done"
    // Golden Set and quality write no per-unit files: a summary means they are done.
    if ((s.pillar === "golden" || s.pillar === "quality") && s.total) s.done = s.total
  }
  return s
}

/** 0..1, or undefined when progress cannot be measured (indeterminate). */
export function fraction(state: ProgressState): number | undefined {
  if (state.phase === "done") return 1
  if (state.pillar === "golden") return undefined
  if (state.total && state.total > 0) {
    const inner = state.suiteTotal ? (state.suiteDone ?? 0) / state.suiteTotal : 0
    return Math.min(1, (state.done + Math.min(inner, 0.999)) / state.total)
  }
  if (state.suiteTotal) return Math.min(1, (state.suiteDone ?? 0) / state.suiteTotal)
  return undefined
}
