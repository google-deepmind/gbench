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

// The batch queue: New run → Batch runs one endpoint after another. Each is a
// job record run by a detached worker (gbench tui started again with
// GBTUI_JOB_WORKER=<job id>), so the queue keeps going if the TUI is closed.

import { fileURLToPath } from "node:url"
import { spawn } from "node:child_process"
import { existsSync, mkdirSync, openSync, readdirSync, readFileSync } from "node:fs"
import { join } from "node:path"
import type { RunMode } from "../gbench/argv.ts"
import { emitEvent } from "./events.ts"
import { readJsonFile, writeJsonAtomic } from "./fsx.ts"
import { pidAlive } from "./lock.ts"
import type { ReasoningOptions } from "./runner.ts"
import { errorTail } from "./runs.ts"
import type { Services } from "./services.ts"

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
 * How to start gbench tui again (batch workers): its own entry point, found from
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

  create(spec: JobSpec): Job {
    const id = `job_${new Date().toISOString().replace(/[-:TZ.]/g, "").slice(0, 14)}_${Math.random().toString(36).slice(2, 7)}`
    // Strictly increasing creation times, so a batch made in one loop keeps its order.
    let at = Date.now()
    if (at <= lastCreated) at = lastCreated + 1
    lastCreated = at
    const now = new Date(at).toISOString()
    const job: Job = {
      job_id: id,
      kind: "run",
      status: "queued",
      spec,
      created_at: now,
      updated_at: now,
      log: join(this.dir, `${id}.log`),
    }
    this.save(job)
    emitEvent(this.cacheDir, { event: "job_started", origin: "tui", job_id: id, endpoint: spec.endpoint, kind: spec.mode.kind })
    return job
  }

  /** Starts the detached worker process for a queued job. */
  launchWorker(id: string, env: NodeJS.ProcessEnv = process.env): number | undefined {
    const j = this.get(id)
    if (!j || j.status !== "queued") return undefined
    const out = openSync(j.log, "a")
    const child = spawn(process.execPath, selfArgs(), { detached: true, stdio: ["ignore", out, out], env: { ...env, GBTUI_JOB_WORKER: id } })
    child.unref()
    this.update(id, { pid: child.pid })
    return child.pid
  }

  cancel(id: string): Job | undefined {
    const j = this.get(id)
    if (!j) return undefined
    if (j.status === "queued") {
      emitEvent(this.cacheDir, { event: "job_cancelled", origin: "tui", job_id: id })
      return this.update(id, { status: "cancelled" })
    }
    if (j.status === "running" && j.pid && pidAlive(j.pid)) {
      // The worker traps SIGTERM and cancels its gbench process group.
      process.kill(j.pid, "SIGTERM")
      emitEvent(this.cacheDir, { event: "job_cancelled", origin: "tui", job_id: id })
    }
    return this.get(id)
  }
}

/**
 * The worker of one queued job (gbench tui started with GBTUI_JOB_WORKER):
 * waits its turn (older jobs first, then the run lock), runs it and records
 * the outcome. Returns the process exit code.
 */
export async function runJob(svc: Services, id: string): Promise<number> {
  const jobs = new Jobs(svc.config.paths.cache)
  const job = jobs.get(id)
  if (!job) return 2
  const saved = svc.config.endpoint(job.spec.endpoint)
  // The job runs with the run's own --tokenizer, as a foreground run does.
  const ep = saved && job.spec.tokenizer ? { ...saved, tokenizer: job.spec.tokenizer } : saved
  if (!ep) {
    jobs.update(id, { status: "failed", error: `endpoint ${job.spec.endpoint} no longer exists` })
    return 2
  }
  jobs.update(id, { pid: process.pid })
  try {
    let handle
    for (;;) {
      if (jobs.get(id)?.status === "cancelled") return 0
      // First in, first out: wait while an older job is still waiting its turn.
      const ahead = jobs.list().filter((o) => o.job_id !== id && o.status === "queued" && runsBefore(o, job))
      if (ahead.length) {
        jobs.update(id, { status: "queued", outcome: `waiting for ${ahead.length} earlier job(s)` })
        await new Promise((r) => setTimeout(r, 2000))
        continue
      }
      try {
        handle = await svc.runner.start({ endpoint: ep, mode: job.spec.mode, origin: "job", jobId: id, tags: job.spec.tags, skipExisting: job.spec.skipExisting, reasoning: job.spec.reasoning })
        break
      } catch (e) {
        if ((e as Error).name !== "RunActiveError") throw e
        jobs.update(id, { status: "queued", outcome: `waiting for ${(e as { holder?: { label?: string } }).holder?.label ?? "the active run"}` })
        await new Promise((r) => setTimeout(r, 3000))
      }
    }
    jobs.update(id, { status: "running", outcome: undefined, run_id: handle.runId, run_dir: handle.runDir })
    process.once("SIGTERM", () => void handle.cancel())
    const r = await handle.done
    const failed = r.meta.status !== "cancelled" && r.meta.status !== "ok" && r.meta.status !== "verdict_failed"
    let tail: string[] | undefined
    if (failed) {
      try {
        tail = errorTail(readFileSync(join(handle.runDir, "gbtui.log"), "utf8"))
      } catch {
        tail = undefined
      }
    }
    jobs.update(id, { status: r.meta.status === "cancelled" ? "cancelled" : failed ? "failed" : "done", exit_code: r.meta.exit_code, outcome: r.exit.label, error_tail: tail?.length ? tail : undefined })
    return 0
  } catch (e) {
    jobs.update(id, { status: "failed", error: (e as Error).message })
    return 2
  }
}
