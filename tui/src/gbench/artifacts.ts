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

// Tolerant readers for a gbench run directory (docs/results.md):
//   metadata.json, summary.json, eval_*.json, performance/*.json,
//   quality/*.json. Lenient on read: only what the UI needs is typed, every
//   record keeps its raw JSON, and unreadable files become `problems` instead
//   of exceptions. Scores are passed through exactly as gbench wrote them.

import { parsePyJson } from "./pyjson.ts"
import { readdirSync, readFileSync, statSync } from "node:fs"
import { basename, join } from "node:path"

export type Json = Record<string, unknown>

// ---- small coercion helpers (never throw) ---------------------------------

export function isObj(v: unknown): v is Json {
  return typeof v === "object" && v !== null && !Array.isArray(v)
}
export function str(v: unknown): string | undefined {
  return typeof v === "string" ? v : typeof v === "number" ? String(v) : undefined
}
export function num(v: unknown): number | undefined {
  if (typeof v === "number" && Number.isFinite(v)) return v
  if (typeof v === "string" && v.trim() !== "" && Number.isFinite(Number(v))) return Number(v)
  return undefined
}
export function bool(v: unknown): boolean | undefined {
  return typeof v === "boolean" ? v : undefined
}
export function arr(v: unknown): unknown[] {
  return Array.isArray(v) ? v : []
}
function strings(v: unknown): string[] {
  if (typeof v === "string") return v ? [v] : []
  return arr(v).map(str).filter((s): s is string => !!s)
}

export function readJson(path: string): Json | undefined {
  try {
    const parsed: unknown = parsePyJson(readFileSync(path, "utf8"))
    return isObj(parsed) ? parsed : undefined
  } catch {
    return undefined
  }
}

// ---- typed views ------------------------------------------------------------

export interface Condition {
  pillar: string
  model: string
  format?: string
  scaffoldId?: string
  subjectId?: string
  contractVersion?: string
  covers: string[]
  unpinned: string[]
}

export interface Metadata {
  timestamp?: string
  models: string[]
  tags: Json
  preset?: string
  benchmarkMode?: string
  host?: string
  evalLimit?: number
  servedModelId?: string
  gbenchCommit?: string
  conditions: Condition[]
  raw: Json
}

export interface EvalResult {
  suite: string
  model: string
  format?: string
  status: string
  failed: boolean
  error?: string
  /** 0..100, or null when gbench withheld it (see withheldReason). */
  accuracy: number | null
  withheldReason?: string
  total?: number
  correct?: number
  categoryAccuracy?: Json
  headlineMetrics?: Json
  thinking?: boolean
  scaffoldId?: string
  subjectId?: string
  /** gbench's leaderboard_comparable; undefined when the file does not say. */
  comparable?: boolean
  comparableReasons: string[]
  durationS?: number
  finishedAt?: string
  gbenchCommit?: string
  sampleCount?: number
  /** File holding sample traces (the eval file itself). */
  file?: string
  raw: Json
}

export interface GoldenTaskResult {
  taskId: string
  title?: string
  category?: string
  status: string
  passed: boolean
  details?: string
  responseText?: string
}

export interface GoldenResult {
  model: string
  status: string
  total?: number
  applicable?: number
  passed?: number
  failed?: number
  errors?: number
  notApplicable?: number
  accuracyPercent: number | null
  harnessErrors: string[]
  tasks: GoldenTaskResult[]
  raw: Json
}

export interface PerfResult {
  kind: string
  file: string
  model?: string
  /** Headline numbers when present; everything else stays in raw. */
  outputTokS?: number
  meanTtftMs?: number
  p99TtftMs?: number
  raw: Json
}

export interface Summary {
  timestamp?: string
  total?: number
  successful?: number
  failed?: number
  records: Json[]
  failures: Json[]
  raw: Json
}

export interface RunArtifacts {
  dir: string
  metadata?: Metadata
  summary?: Summary
  evals: EvalResult[]
  golden: GoldenResult[]
  performance: PerfResult[]
  quality: Json[]
  problems: string[]
}

// ---- parsers ----------------------------------------------------------------

export function parseMetadata(raw: Json): Metadata {
  const gb = raw.gbench
  return {
    timestamp: str(raw.timestamp),
    models: strings(raw.models),
    tags: isObj(raw.tags) ? raw.tags : {},
    preset: str(raw.preset),
    benchmarkMode: str(raw.benchmark_mode),
    host: str(raw.host),
    evalLimit: num(raw.eval_limit),
    servedModelId: str(raw.served_model_id),
    gbenchCommit: isObj(gb) ? str(gb.commit) : str(gb),
    conditions: arr(raw.conditions).filter(isObj).map((c) => {
      const sc = isObj(c.scaffold) ? c.scaffold : {}
      const sub = isObj(c.subject) ? c.subject : {}
      return {
        pillar: str(c.pillar) ?? "",
        model: str(c.model) ?? "",
        format: str(c.format),
        scaffoldId: str(sc.scaffold_id) ?? str(c.scaffold_id),
        subjectId: str(sub.subject_id) ?? str(c.subject_id),
        contractVersion: str(sc.contract_version),
        covers: strings(sc.covers),
        unpinned: strings(sc.unpinned),
      }
    }),
    raw,
  }
}

export function parseEval(raw: Json, file?: string): EvalResult {
  const accuracy = raw.accuracy === null ? null : num(raw.accuracy) ?? null
  const gb = raw.gbench
  return {
    suite: str(raw.eval_name) ?? (file ? basename(file).replace(/^eval_/, "").split("_")[0] ?? "?" : "?"),
    model: str(raw.model_name) ?? str(raw.model_short) ?? "",
    format: str(raw.format),
    status: str(raw.status) ?? (bool(raw.failed) ? "error" : "success"),
    failed: bool(raw.failed) ?? false,
    error: str(raw.error),
    accuracy,
    withheldReason: str(raw.accuracy_withheld_reason),
    total: num(raw.total_questions),
    correct: num(raw.correct_answers),
    categoryAccuracy: isObj(raw.category_accuracy) ? raw.category_accuracy : undefined,
    headlineMetrics: isObj(raw.headline_metrics) ? raw.headline_metrics : undefined,
    thinking: bool(raw.thinking),
    scaffoldId: str(raw.scaffold_id),
    subjectId: str(raw.subject_id),
    comparable: bool(raw.leaderboard_comparable),
    comparableReasons: strings(raw.leaderboard_comparable_reason),
    durationS: num(raw.duration_s),
    finishedAt: str(raw.finished_at),
    gbenchCommit: isObj(gb) ? str(gb.commit) : str(gb),
    sampleCount: Array.isArray(raw.sample_traces) ? raw.sample_traces.length
      : isObj(raw.sample_traces_omitted) ? num(raw.sample_traces_omitted.count) : undefined,
    file,
    raw,
  }
}

export function parseGolden(raw: Json): GoldenResult {
  return {
    model: str(raw.model) ?? str(raw.model_name) ?? "",
    status: str(raw.status) ?? "unknown",
    total: num(raw.total_tasks),
    applicable: num(raw.applicable_tasks),
    passed: num(raw.passed_cases),
    failed: num(raw.failed_cases),
    errors: num(raw.error_cases),
    notApplicable: num(raw.not_applicable_cases),
    accuracyPercent: raw.accuracy_percent === null ? null : num(raw.accuracy_percent) ?? null,
    harnessErrors: strings(raw.harness_errors),
    tasks: arr(raw.task_results).filter(isObj).map((t) => ({
      taskId: str(t.task_id) ?? "?",
      title: str(t.title),
      category: str(t.category),
      status: str(t.status) ?? "unknown",
      passed: bool(t.passed) ?? false,
      details: str(t.details),
      responseText: str(t.response_text),
    })),
    raw,
  }
}

const PERF_KEYS: Record<"outputTokS" | "meanTtftMs" | "p99TtftMs", string[]> = {
  outputTokS: ["output_throughput", "output_throughput_tok_s", "output_tokens_per_second", "decode_tok_s", "tokens_per_second"],
  meanTtftMs: ["mean_ttft_ms", "ttft_mean_ms"],
  p99TtftMs: ["p99_ttft_ms", "ttft_p99_ms"],
}

function firstNum(raw: Json, keys: string[]): number | undefined {
  for (const k of keys) {
    const v = num(raw[k])
    if (v !== undefined) return v
  }
  return undefined
}

export function parsePerf(raw: Json, file: string): PerfResult {
  return {
    kind: basename(file).split("_")[0] ?? "perf",
    file,
    model: str(raw.model) ?? str(raw.model_name),
    outputTokS: firstNum(raw, PERF_KEYS.outputTokS),
    meanTtftMs: firstNum(raw, PERF_KEYS.meanTtftMs),
    p99TtftMs: firstNum(raw, PERF_KEYS.p99TtftMs),
    raw,
  }
}

export function parseSummary(raw: Json): Summary {
  return {
    timestamp: str(raw.timestamp),
    total: num(raw.total_configurations),
    successful: num(raw.successful_configurations),
    failed: num(raw.failed_configurations),
    records: arr(raw.models).filter(isObj),
    failures: arr(raw.failures).filter(isObj),
    raw,
  }
}

function listJson(dir: string): string[] {
  try {
    return readdirSync(dir).filter((f) => f.endsWith(".json")).sort()
  } catch {
    return []
  }
}

/** True when a directory looks like a gbench run directory. */
export function isRunDir(dir: string): boolean {
  try {
    if (!statSync(dir).isDirectory()) return false
    return readdirSync(dir).some((f) => f === "metadata.json" || f === "summary.json" || (f.startsWith("eval_") && f.endsWith(".json")))
  } catch {
    return false
  }
}

export function readRun(dir: string): RunArtifacts {
  const out: RunArtifacts = { dir, evals: [], golden: [], performance: [], quality: [], problems: [] }
  const meta = readJson(join(dir, "metadata.json"))
  if (meta) out.metadata = parseMetadata(meta)
  const summary = readJson(join(dir, "summary.json"))
  if (summary) out.summary = parseSummary(summary)

  const seenSuites = new Set<string>()
  for (const f of listJson(dir)) {
    if (!f.startsWith("eval_")) continue
    const raw = readJson(join(dir, f))
    if (!raw) {
      out.problems.push(`unreadable ${f}`)
      continue
    }
    const e = parseEval(raw, join(dir, f))
    out.evals.push(e)
    seenSuites.add(`${e.suite}|${e.model}`)
  }
  // Records only in summary.json: Golden Set (no file of its own) and evals
  // whose file is missing (e.g. a failure recorded only in `failures`).
  for (const rec of [...(out.summary?.records ?? []), ...(out.summary?.failures ?? [])]) {
    const type = str(rec.benchmark_type)
    if (type === "golden") out.golden.push(parseGolden(rec))
    else if (type === "eval") {
      const e = parseEval(rec)
      if (!seenSuites.has(`${e.suite}|${e.model}`)) {
        out.evals.push(e)
        seenSuites.add(`${e.suite}|${e.model}`)
      }
    }
  }
  for (const f of listJson(join(dir, "performance"))) {
    const raw = readJson(join(dir, "performance", f))
    if (raw) out.performance.push(parsePerf(raw, join(dir, "performance", f)))
    else out.problems.push(`unreadable performance/${f}`)
  }
  for (const f of listJson(join(dir, "quality"))) {
    const raw = readJson(join(dir, "quality", f))
    if (raw) out.quality.push(raw)
    else out.problems.push(`unreadable quality/${f}`)
  }
  if (!out.metadata && !out.summary && out.evals.length === 0) out.problems.push("not a gbench run directory")
  return out
}

// ---- sample traces (loaded lazily; eval files can be large) ----------------

export interface Sample {
  index: number
  key?: string
  category?: string
  messages: unknown[]
  prompt: string
  response: string
  reasoning?: string
  gold?: string
  correct?: boolean
  status?: string
  error?: string
  finishReason?: string
  completionTokens?: number
  decodeTokS?: number
  toolCalls: unknown[]
  raw: Json
}

function messageText(m: unknown): string {
  if (!isObj(m)) return String(m ?? "")
  const c = m.content
  if (typeof c === "string") return c
  return arr(c).map((part) => (isObj(part) ? str(part.text) ?? `[${str(part.type) ?? "part"}]` : String(part))).join("")
}

export function parseSample(raw: Json, i: number): Sample {
  const messages = arr(raw.messages)
  const lastUser = [...messages].reverse().find((m) => isObj(m) && m.role === "user")
  return {
    index: num(raw.global_idx) ?? num(raw.sample_idx) ?? i,
    key: str(raw.sample_key),
    category: str(raw.category),
    messages,
    prompt: lastUser ? messageText(lastUser) : str(raw.prompt) ?? "",
    response: str(raw.response_text) ?? str(raw.response) ?? "",
    reasoning: str(raw.reasoning) ?? str(raw.reasoning_content),
    gold: str(raw.gold_answer) ?? str(raw.gold) ?? (raw.gold_answer !== undefined ? JSON.stringify(raw.gold_answer) : undefined),
    correct: bool(raw.is_correct),
    status: str(raw.status),
    error: str(raw.error),
    finishReason: str(raw.finish_reason),
    completionTokens: num(raw.completion_tokens),
    decodeTokS: num(raw.decode_tok_s),
    toolCalls: arr(raw.tool_calls),
    raw,
  }
}

export function readSamples(evalFile: string): Sample[] {
  const raw = readJson(evalFile)
  if (!raw) return []
  return arr(raw.sample_traces).filter(isObj).map(parseSample)
}
