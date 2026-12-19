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

// Index of runs under the results directory. A run is either a gbtui run
// folder (gbtui.json + gbench's timestamped dir inside) or a bare gbench run
// directory dropped there by hand. Scores are passed through as gbench wrote
// them; nothing is re-scored.

import { existsSync, readdirSync, rmSync, statSync } from "node:fs"
import { join, relative, resolve, sep } from "node:path"
import { isRunDir, readRun, type RunArtifacts } from "../gbench/artifacts.ts"
import type { Catalog } from "../gbench/catalog.ts"
import { readJsonFile, writeJsonAtomic } from "./fsx.ts"
import { findGbenchDir, type RunMeta } from "./runner.ts"

export type ScoreKind = "eval" | "golden" | "perf" | "quality"

export interface Score {
  kind: ScoreKind
  name: string
  /** As gbench reported it; null when withheld. */
  value: number | null
  unit: "%" | "tok/s" | "ms" | ""
  status: string
  comparable?: boolean
  comparableReasons: string[]
  scaffoldId?: string
  subjectId?: string
  n?: number
  correct?: number
  pillar?: string
}

export type RunStatus = RunMeta["status"] | "unknown"

export interface RunSummary {
  id: string
  /** gbtui run folder (or the gbench dir itself for bare runs). */
  dir: string
  gbenchDir?: string
  meta?: RunMeta
  started: string
  status: RunStatus
  model: string
  endpoint?: string
  quant?: string
  kind: string
  runtime?: string
  scores: Score[]
  /** Mean of the % scores that have a value (display only, never a gbench number). */
  meanPct?: number
  scaffoldIds: string[]
  subjectIds: string[]
  notes?: string
  tags: string[]
  valid: boolean
  archived: boolean
  problems: string[]
}

export function scoresOf(a: RunArtifacts, catalog?: Catalog): Score[] {
  const pillar = (s: string) => catalog?.suites.find((x) => x.name === s)?.pillar
  const out: Score[] = []
  for (const e of a.evals) {
    out.push({
      kind: "eval", name: e.suite, value: e.accuracy, unit: "%", status: e.status,
      comparable: e.comparable, comparableReasons: e.comparableReasons, scaffoldId: e.scaffoldId, subjectId: e.subjectId,
      n: e.total, correct: e.correct, pillar: pillar(e.suite),
    })
  }
  for (const g of a.golden) {
    out.push({ kind: "golden", name: "golden", value: g.accuracyPercent, unit: "%", status: g.status, comparableReasons: [], n: g.applicable, correct: g.passed })
  }
  for (const p of a.performance) {
    if (p.outputTokS !== undefined) out.push({ kind: "perf", name: `${p.kind} tok/s`, value: p.outputTokS, unit: "tok/s", status: "success", comparableReasons: [] })
    if (p.meanTtftMs !== undefined) out.push({ kind: "perf", name: `${p.kind} ttft`, value: p.meanTtftMs, unit: "ms", status: "success", comparableReasons: [] })
  }
  return out
}

function summarize(id: string, dir: string, meta: RunMeta | undefined, gdir: string | undefined, catalog?: Catalog): RunSummary {
  const a = gdir ? readRun(gdir) : undefined
  const scores = a ? scoresOf(a, catalog) : []
  const pct = scores.filter((s) => s.unit === "%" && typeof s.value === "number").map((s) => s.value as number)
  const cond = a?.metadata?.conditions ?? []
  let started = meta?.started ?? a?.metadata?.timestamp
  if (!started) {
    try {
      started = statSync(dir).mtime.toISOString()
    } catch {
      started = ""
    }
  }
  const status: RunStatus = meta?.status ?? (a?.summary ? ((a.summary.failed ?? 0) > 0 ? "harness_error" : "ok") : "unknown")
  return {
    id,
    dir,
    gbenchDir: gdir,
    meta,
    started,
    status,
    model: meta?.endpoint?.model ?? a?.metadata?.models[0] ?? a?.evals[0]?.model ?? "?",
    endpoint: meta?.endpoint?.name,
    quant: meta?.endpoint?.quant ?? (typeof a?.metadata?.tags.quant === "string" ? a.metadata.tags.quant : undefined),
    kind: meta?.mode?.kind ?? (a?.evals.length ? "evals" : a?.golden.length ? "golden" : a?.performance.length ? "performance" : "?"),
    runtime: meta?.runtime,
    scores,
    meanPct: pct.length ? pct.reduce((x, y) => x + y, 0) / pct.length : undefined,
    scaffoldIds: [...new Set([...cond.map((c) => c.scaffoldId), ...scores.map((s) => s.scaffoldId)].filter((x): x is string => !!x))],
    subjectIds: [...new Set([...cond.map((c) => c.subjectId), ...scores.map((s) => s.subjectId)].filter((x): x is string => !!x))],
    notes: meta?.notes,
    tags: meta?.tags ?? [],
    valid: meta?.valid !== false,
    archived: meta?.archived === true,
    problems: a?.problems ?? [],
  }
}

/** Cheap signature of the results dir: changes when a run is added, removed or updated. */
export function resultsSignature(root: string): string {
  try {
    return readdirSync(root)
      .filter((f) => !f.startsWith("."))
      .map((f) => {
        try {
          const st = statSync(join(root, f))
          return `${f}:${st.mtimeMs}`
        } catch {
          return f
        }
      })
      .join("|")
  } catch {
    return ""
  }
}

export class RunIndex {
  readonly root: string
  private catalog?: Catalog
  private sig = ""
  private cached: RunSummary[] = []
  private checkedAt = 0

  constructor(root: string, catalog?: Catalog) {
    this.root = root
    this.catalog = catalog
  }

  setCatalog(c: Catalog): void {
    this.catalog = c
    this.sig = ""
    this.checkedAt = 0
  }

  /** All runs, newest first. Re-reads only when the directory changed. */
  list(opts: { includeArchived?: boolean; force?: boolean } = {}): RunSummary[] {
    // Screens ask several times per frame: look at the disk at most once a second.
    if (!opts.force && this.sig && Date.now() - this.checkedAt < 1000) {
      return opts.includeArchived ? this.cached : this.cached.filter((r) => !r.archived)
    }
    this.checkedAt = Date.now()
    const sig = resultsSignature(this.root)
    if (opts.force || sig !== this.sig) {
      this.sig = sig
      this.cached = this.scan()
    }
    return opts.includeArchived ? this.cached : this.cached.filter((r) => !r.archived)
  }

  private scan(): RunSummary[] {
    const out: RunSummary[] = []
    let entries: string[] = []
    try {
      entries = readdirSync(this.root)
    } catch {
      return out
    }
    for (const f of entries) {
      if (f.startsWith(".")) continue
      const dir = join(this.root, f)
      try {
        if (!statSync(dir).isDirectory()) continue
      } catch {
        continue
      }
      const meta = readJsonFile<RunMeta>(join(dir, "gbtui.json"))
      if (meta) out.push(summarize(f, dir, meta, findGbenchDir(dir), this.catalog))
      else if (isRunDir(dir)) out.push(summarize(f, dir, undefined, dir, this.catalog))
      else {
        const inner = findGbenchDir(dir)
        if (inner) out.push(summarize(f, dir, undefined, inner, this.catalog))
      }
    }
    return out.sort((a, b) => b.started.localeCompare(a.started))
  }

  get(id: string): RunSummary | undefined {
    return this.list({ includeArchived: true }).find((r) => r.id === id) ?? this.list({ includeArchived: true, force: true }).find((r) => r.id === id)
  }

  artifacts(id: string): RunArtifacts | undefined {
    const r = this.get(id)
    return r?.gbenchDir ? readRun(r.gbenchDir) : undefined
  }

  /** Notes, tags, validity, archive flag: stored in gbtui.json, never in gbench's files. */
  annotate(id: string, patch: Partial<Pick<RunMeta, "notes" | "tags" | "valid" | "invalid_reason" | "archived">>): RunSummary | undefined {
    const r = this.get(id)
    if (!r) return undefined
    const path = join(r.dir, "gbtui.json")
    const meta = readJsonFile<Record<string, unknown>>(path) ?? { run_id: id, status: r.status, origin: "gbench", started: r.started, external: true }
    writeJsonAtomic(path, { ...meta, ...patch })
    this.sig = ""
    this.checkedAt = 0
    return this.get(id)
  }

  /** Deletes a run folder; refuses anything outside the results directory. */
  /** Deletes a run's folder. Undefined when it is gone; else why it could not be deleted. */
  remove(id: string): string | undefined {
    const r = this.get(id)
    if (!r) return "no such run"
    const rel = relative(resolve(this.root), resolve(r.dir))
    if (!rel || rel.startsWith("..") || rel.includes(sep)) return `its folder is not directly in the results folder (${r.dir})`
    try {
      if (existsSync(r.dir)) rmSync(r.dir, { recursive: true, force: true })
    } catch (e) {
      // Containers can leave files owned by root in a run folder (Linux Docker).
      const code = (e as NodeJS.ErrnoException).code
      return code === "EACCES" || code === "EPERM" ? `files in ${r.dir} belong to another user (a container's root): remove them with sudo rm -rf` : (e as Error).message
    } finally {
      this.sig = ""
      this.checkedAt = 0
    }
    return undefined
  }
}

/**
 * The lines that say why a run failed, from the end of its log: the
 * exception a traceback ends with, [INFRA REQUIRED] and ERROR lines. At most
 * `max`, oldest first; empty when the log says nothing of the kind.
 */
export function errorTail(text: string, max = 6): string[] {
  const lines = text.split("\n").slice(-400).map((l) => l.trimEnd()).filter(Boolean)
  const hits: string[] = []
  for (let i = 0; i < lines.length; i++) {
    const l = lines[i]!
    const exception = /^[A-Za-z_][\w.]*(Error|Exception|Exit|Interrupt)\b(:|$)/.test(l.trim())
    if (exception || /\[INFRA REQUIRED\]| - (ERROR|CRITICAL) - |^ERROR\b|\bharness error\b/.test(l)) hits.push(l.trim().slice(0, 400))
  }
  return [...new Set(hits)].slice(-max)
}
