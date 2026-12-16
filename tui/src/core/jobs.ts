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

// Background jobs and idempotency.
//
// `gbench tui run --background` writes a job record and re-executes gbench tui
// as a detached worker (`gbench tui job-worker <id>`), so an agent's shell can
// exit while gbench runs. Agents follow it with `gbench tui status <job_id>` or
// `gbench tui events --follow --run <job_id>`.

import { fileURLToPath } from "node:url"
import { spawn } from "node:child_process"
import { existsSync, mkdirSync, openSync, readdirSync } from "node:fs"
import { join } from "node:path"
import type { RunMode } from "../gbench/argv.ts"
import { emitEvent } from "./events.ts"
import { readJsonFile, writeJsonAtomic } from "./fsx.ts"
import { pidAlive, withLock } from "./lock.ts"
import type { Origin, ReasoningOptions } from "./runner.ts"

export type JobStatus = "queued" | "running" | "done" | "failed" | "cancelled"

/** A job is over: nothing more will happen to it. */
export const JOB_FINISHED: readonly JobStatus[] = ["done", "failed", "cancelled"]

export interface JobSpec {
  endpoint: string
  mode: RunMode
  tags?: Record<string, string>
  skipExisting?: boolean
  /** Reasoning budget / end message for this run (else the endpoint's). */
  reasoning?: ReasoningOptions
  /** --tokenizer for this run only (else the endpoint's). */
  tokenizer?: string
}

export interface Job {
  job_id: string
  kind: "run"
  origin: Origin
  agent?: string
  status: JobStatus
  spec: JobSpec
  created_at: string
  updated_at: string
  pid?: number
  run_id?: string
  run_dir?: string
  exit_code?: number | null
  outcome?: string
  error?: string
  /** A failed run: the error lines at the end of its gbtui.log (gBench's own output, redacted). */
  error_tail?: string[]
  idempotency_key?: string
  log: string
}

/**
 * Jobs written before approvals were removed may still say pending_approval
 * (never started; nothing will approve them now) or denied: both read as
 * cancelled.
 */
function normalize(j: Job): Job {
  const old = j.status as string
  if (old === "pending_approval") return { ...j, status: "cancelled", error: j.error ?? "was waiting for an approval; approvals no longer exist: start it again" }
  if (old === "denied") return { ...j, status: "cancelled", error: j.error ?? "denied" }
  return j
}

let lastCreated = 0

/** Queue order: older first; equal times break by id so every worker agrees. */
export function runsBefore(a: Job, b: Job): boolean {
  return a.created_at < b.created_at || (a.created_at === b.created_at && a.job_id < b.job_id)
}

/**
 * How to start gbench tui again (job workers): its own entry point, found from
 * this module so it does not depend on which script loaded it (a test,
 * another tool): the bundle gbench ships (gbench/tui/dist/gbtui.mjs) is the
 * entry point itself; from the sources, src/core → src/main.ts.
 */
export function selfArgs(): string[] {
  const here = import.meta.url
  if (here.endsWith(".mjs")) {
    const bundle = fileURLToPath(here)
    if (existsSync(bundle)) return [bundle]
  }
  const main = fileURLToPath(new URL("../main.ts", here))
  if (existsSync(main)) return [main]
  const script = process.argv[1]
  return script && /\.(ts|mjs)$/.test(script) ? [script] : []
}

export class Jobs {
  readonly dir: string
  private readonly cacheDir: string
  constructor(cacheDir: string) {
    this.cacheDir = cacheDir
    this.dir = join(cacheDir, "jobs")
    mkdirSync(this.dir, { recursive: true })
  }

  private path(id: string): string {
    return join(this.dir, `${id}.json`)
  }

  get(id: string): Job | undefined {
    const j = readJsonFile<Job>(this.path(id))
    return j ? normalize(j) : undefined
  }

  save(job: Job): Job {
    job.updated_at = new Date().toISOString()
    writeJsonAtomic(this.path(job.job_id), job)
    return job
  }

  update(id: string, patch: Partial<Job>): Job | undefined {
    const j = this.get(id)
    return j ? this.save({ ...j, ...patch }) : undefined
  }

  /** All jobs, newest first; a "running" job whose worker died is marked failed. */
  list(): Job[] {
    const jobs: Job[] = []
    for (const f of readdirSync(this.dir)) {
      if (!f.endsWith(".json")) continue
      const raw = readJsonFile<Job>(join(this.dir, f))
      if (!raw) continue
      const j = normalize(raw)
      if ((j.status === "running" || j.status === "queued") && j.pid && !pidAlive(j.pid)) {
        j.status = "failed"
        j.error = j.error ?? "worker exited unexpectedly"
        this.save(j)
      }
      jobs.push(j)
    }
    return jobs.sort((a, b) => b.created_at.localeCompare(a.created_at))
  }

  /** Same key → same job (an agent retrying never starts a second run). */
  async byIdempotencyKey(key: string): Promise<Job | undefined> {
    const idx = readJsonFile<Record<string, string>>(join(this.cacheDir, "idempotency.json")) ?? {}
    const id = idx[key]
    return id ? this.get(id) : undefined
  }

  async rememberKey(key: string, jobId: string): Promise<void> {
    const p = join(this.cacheDir, "idempotency.json")
    await withLock(`${p}.lock`, () => {
      const idx = readJsonFile<Record<string, string>>(p) ?? {}
      idx[key] = jobId
      const keys = Object.keys(idx)
      for (const k of keys.slice(0, Math.max(0, keys.length - 500))) delete idx[k]
      writeJsonAtomic(p, idx)
    })
  }

  create(spec: JobSpec, origin: Origin, idempotencyKey?: string, agent?: string): Job {
    const id = `job_${new Date().toISOString().replace(/[-:TZ.]/g, "").slice(0, 14)}_${Math.random().toString(36).slice(2, 7)}`
    // Strictly increasing creation times, so a batch made in one loop keeps its order.
    let at = Date.now()
    if (at <= lastCreated) at = lastCreated + 1
    lastCreated = at
    const now = new Date(at).toISOString()
    const job: Job = {
      job_id: id,
      kind: "run",
      origin,
      agent,
      status: "queued",
      spec,
      created_at: now,
      updated_at: now,
      idempotency_key: idempotencyKey,
      log: join(this.dir, `${id}.log`),
    }
    this.save(job)
    emitEvent(this.cacheDir, { event: "job_started", origin, agent, job_id: id, endpoint: spec.endpoint, kind: spec.mode.kind })
    return job
  }

  /** Starts the detached worker process for a queued job. */
  launchWorker(id: string, env: NodeJS.ProcessEnv = process.env): number | undefined {
    const j = this.get(id)
    if (!j || j.status !== "queued") return undefined
    const out = openSync(j.log, "a")
    const child = spawn(process.execPath, [...selfArgs(), "job-worker", id], { detached: true, stdio: ["ignore", out, out], env: { ...env, GBTUI_JOB_ID: id } })
    child.unref()
    this.update(id, { pid: child.pid })
    return child.pid
  }

  cancel(id: string): Job | undefined {
    const j = this.get(id)
    if (!j) return undefined
    if (j.status === "queued") {
      emitEvent(this.cacheDir, { event: "job_cancelled", origin: "cli", job_id: id })
      return this.update(id, { status: "cancelled" })
    }
    if (j.status === "running" && j.pid && pidAlive(j.pid)) {
      // The worker traps SIGTERM and cancels its gbench process group.
      process.kill(j.pid, "SIGTERM")
      emitEvent(this.cacheDir, { event: "job_cancelled", origin: "cli", job_id: id })
    }
    return this.get(id)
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
