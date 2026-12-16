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

// Runs gbench for one spec on this machine and reports what happens.
// The TUI uses it in-process; `gbench tui run` uses it in the foreground or from a
// detached background job. Every instance writes the same heartbeat and events,
// so all of them can watch every run.

import { spawn, type ChildProcess } from "node:child_process"
import { EventEmitter } from "node:events"
import { createWriteStream, existsSync, mkdirSync, readdirSync, statSync, type WriteStream } from "node:fs"
import { join } from "node:path"
import { buildArgv, formatCommand, type RunMode, type RunSpec } from "../gbench/argv.ts"
import { readRun, type RunArtifacts } from "../gbench/artifacts.ts"
import type { Catalog } from "../gbench/catalog.ts"
import type { GbenchClient } from "../gbench/client.ts"
import { interpretExit, type ExitInfo } from "../gbench/exit.ts"
import { gbenchEnv } from "../gbench/locate.ts"
import { applyDirCounts, feedLine, fraction, initialProgress, scanRunDir, type Pillar, type ProgressState } from "../gbench/progress.ts"
import { createRedactor, type Redactor } from "../gbench/redact.ts"
import { machineWarnings, needsOf, type Needs } from "./requirements.ts"
import type { MachineStatus } from "./machine.ts"
import { removeHeartbeat, writeHeartbeat, type Heartbeat } from "./active.ts"
import type { Config, Endpoint } from "./config.ts"
import { emitEvent } from "./events.ts"
import { writeJsonAtomic } from "./fsx.ts"
import { tryLock, type LockInfo } from "./lock.ts"
import { notifyFinished, runHook } from "./notify.ts"
import { startLlamaServer } from "./endpoints/local.ts"
import { DEFAULT_END_MESSAGE, startAdapter, type Adapter, type AdapterStats } from "./adapter.ts"

export type Origin = "tui" | "cli" | "agent" | "job"

export interface RunRequest {
  endpoint: Endpoint
  mode: RunMode
  origin: Origin
  /** Coding agent that asked for the run (claude-code, codex, …). */
  agent?: string
  jobId?: string
  tags?: Record<string, string>
  skipExisting?: boolean
  /** Overrides the endpoint's reasoning budget / end message for this run. */
  reasoning?: ReasoningOptions
}

export interface ReasoningOptions {
  /** Reasoning tokens per reply (only with thinking on); 0 = no limit. */
  budget?: number
  endMessage?: string
}

/** What gbench tui's endpoint adapter does in a run (undefined: gbench talks to the endpoint directly). */
export interface AdapterPlan {
  port: number
  upstream: string
  budget?: number
  endMessage?: string
  ollamaThinkingFix: boolean
}

/** Metadata gbtui keeps next to gbench's own files (`<run_dir>/gbtui.json`). */
export interface RunMeta {
  run_id: string
  status: "running" | "ok" | "verdict_failed" | "harness_error" | "cancelled" | "failed_to_start"
  outcome_label?: string
  exit_code?: number | null
  origin: Origin
  agent?: string
  job_id?: string
  /** What this machine lacked for the run's suites when it started. */
  warnings?: string[]
  /** Runs from before gbench tui ran gbench only on this machine: host, docker or sbx. */
  runtime?: string
  gbench_version: string
  command: string
  endpoint: { name: string; base_url: string; model: string; tokenizer?: string; quant?: string; provider?: string }
  mode: RunMode
  started: string
  finished?: string
  elapsed_s?: number
  result_dir?: string
  notes?: string
  tags?: string[]
  valid?: boolean
  invalid_reason?: string
  archived?: boolean
  /** gbench tui's endpoint adapter, when the run went through it. */
  adapter?: { budget?: number; end_message?: string; ollama_thinking_fix: boolean; stats?: AdapterStats }
}

/** First clause of gbench's INFRA REQUIRED reason, plus the image to build when it names one. */
export function shortReason(reason: string): string {
  const image = reason.match(/docker build -t (\S+)/)?.[1]
  const first = reason.split(/(?<=[.:])\s/)[0]?.replace(/[:.]$/, "") ?? reason
  const short = first.length > 110 ? `${first.slice(0, 107)}…` : first
  return image ? `image ${image} is not built (gbench never pulls it; build it from the gbench repo)` : short
}

/** Decides whether a run needs the endpoint adapter, and what it does. */
export function adapterPlanFor(req: RunRequest, settings: Config["settings"]): AdapterPlan | undefined {
  const mode = req.mode
  // Performance numbers must be the server's own: never proxy them.
  if (mode.kind === "performance") return undefined
  const thinking = mode.kind === "evals" && mode.thinking === true
  const rawBudget = req.reasoning?.budget ?? req.endpoint.reasoningBudget
  const budget = thinking && rawBudget && rawBudget > 0 ? Math.floor(rawBudget) : undefined
  // Only reasoning models need it (and every adapter run gets its own scaffold_id: gbench pins the endpoint URL).
  const reasons = !req.endpoint.capabilities || req.endpoint.capabilities.includes("thinking")
  const ollamaThinkingFix = (settings.adapter?.ollamaThinkingFix ?? true) && req.endpoint.provider === "ollama" && !thinking && reasons
  if (!budget && !ollamaThinkingFix) return undefined
  const endMessage = budget ? (req.reasoning?.endMessage ?? req.endpoint.reasoningEndMessage ?? DEFAULT_END_MESSAGE) : undefined
  return { port: settings.adapter?.port ?? 11439, upstream: req.endpoint.baseUrl, budget, endMessage, ollamaThinkingFix }
}

export class RunActiveError extends Error {
  readonly holder: LockInfo
  constructor(holder: LockInfo) {
    super(`another run is active (${holder.label ?? "unknown"}, pid ${holder.pid})`)
    this.name = "RunActiveError"
    this.holder = holder
  }
}

export interface RunnerDeps {
  config: Config
  gbench: GbenchClient
  /** Cached probe of this machine (docker info takes a moment). */
  machine: () => Promise<MachineStatus>
  env?: NodeJS.ProcessEnv
}

const MAX_LINES = 4000

function stamp(d = new Date()): string {
  const p = (n: number) => String(n).padStart(2, "0")
  return `${d.getFullYear()}${p(d.getMonth() + 1)}${p(d.getDate())}-${p(d.getHours())}${p(d.getMinutes())}${p(d.getSeconds())}`
}

export function makeRunId(endpoint: Endpoint, mode: RunMode, d = new Date()): string {
  const ep = endpoint.name.replace(/[^A-Za-z0-9._-]+/g, "-").slice(0, 40)
  return `${stamp(d)}-${ep}-${mode.kind}`
}

/**
 * gbench sends OPENAI_API_KEY as Bearer to the endpoint. Only an endpoint that asked for a
 * key (apiKeyEnv, set when it answered 401 at add time) gets one: a key meant for one server
 * is never handed to another. Changes `env` in place (the run's and the preflight's alike).
 */
export function withEndpointKey(env: NodeJS.ProcessEnv, ep: Pick<Endpoint, "apiKeyEnv">): NodeJS.ProcessEnv {
  const ownKey = ep.apiKeyEnv ? env[ep.apiKeyEnv] : undefined
  if (ownKey) env.OPENAI_API_KEY = ownKey
  else if (!ep.apiKeyEnv) delete env.OPENAI_API_KEY
  return env
}

/**
 * The variable an endpoint's key comes from, when it is not set in `env` (gbench would get a
 * 401 and cancel the run before its first sample). VLLM_API_KEY stands in for OPENAI_API_KEY,
 * as it does for gbench.
 */
export function missingEndpointKey(env: NodeJS.ProcessEnv, ep: Pick<Endpoint, "apiKeyEnv">): string | undefined {
  const name = ep.apiKeyEnv
  if (!name || env[name]?.trim()) return undefined
  if (name === "OPENAI_API_KEY" && env.VLLM_API_KEY?.trim()) return undefined
  return name
}

/** What to tell the person when an endpoint's key is missing. */
export function missingKeyMessage(epName: string, name: string): string {
  return `${epName} needs its key in ${name}, which is not set where gbench tui was started: quit, export ${name}=<key> (or add it to ~/.zshrc) and open gbench tui again`
}

export function suitesOf(mode: RunMode, catalog?: Catalog): string[] {
  if (mode.kind !== "evals" && mode.kind !== "preflight") return []
  const out: string[] = []
  for (const s of mode.suites) {
    if (s === "all") for (const c of catalog?.suites ?? []) if (c.inEvalsAll && !out.includes(c.name)) out.push(c.name)
    if (s !== "all" && !out.includes(s)) out.push(s)
  }
  return out
}

export function needsOfMode(mode: RunMode, catalog?: Catalog): Needs {
  if (mode.kind === "golden") return needsOf(catalog, [], { golden: true, goldenTasks: mode.tasks })
  if (mode.kind === "quality") return needsOf(catalog, [], { quality: true })
  return needsOf(catalog, suitesOf(mode, catalog))
}

function pillarOf(mode: RunMode): Pillar {
  return mode.kind === "evals" || mode.kind === "preflight" ? "evals" : mode.kind === "golden" ? "golden" : mode.kind === "quality" ? "quality" : "performance"
}

function plannedTotal(mode: RunMode, catalog?: Catalog): number | undefined {
  if (mode.kind === "evals") return suitesOf(mode, catalog).length || undefined
  if (mode.kind === "golden") return 1
  if (mode.kind === "quality") return 1
  return undefined
}

/** The gbench run directory inside gbench tui's run folder (gbench adds a timestamp dir). */
export function findGbenchDir(runDir: string): string | undefined {
  if (existsSync(join(runDir, "metadata.json")) || existsSync(join(runDir, "summary.json"))) return runDir
  let best: { dir: string; mtime: number } | undefined
  try {
    for (const f of readdirSync(runDir)) {
      const d = join(runDir, f)
      try {
        if (!statSync(d).isDirectory()) continue
        const files = readdirSync(d)
        if (!files.some((x) => x === "metadata.json" || x === "summary.json" || x.startsWith("eval_"))) continue
        const mtime = statSync(d).mtimeMs
        if (!best || mtime > best.mtime) best = { dir: d, mtime }
      } catch {
        // skip unreadable entries
      }
    }
  } catch {
    return undefined
  }
  return best?.dir
}

export interface RunResult {
  meta: RunMeta
  exit: ExitInfo
  artifacts?: RunArtifacts
}

export class RunHandle extends EventEmitter {
  readonly runId: string
  readonly runDir: string
  readonly meta: RunMeta
  progress: ProgressState
  readonly lines: string[] = []
  readonly done: Promise<RunResult>
  private child?: ChildProcess
  private cancelled = false
  private resolveDone!: (r: RunResult) => void

  constructor(runId: string, runDir: string, meta: RunMeta, progress: ProgressState) {
    super()
    this.runId = runId
    this.runDir = runDir
    this.meta = meta
    this.progress = progress
    this.done = new Promise((res) => {
      this.resolveDone = res
    })
  }

  get fraction(): number | undefined {
    return fraction(this.progress)
  }

  /** TERM the whole process group, KILL after a grace period. */
  async cancel(graceMs = 3000): Promise<void> {
    if (this.cancelled || !this.child?.pid) return
    this.cancelled = true
    const pid = this.child.pid
    const kill = (sig: NodeJS.Signals) => {
      try {
        process.kill(-pid, sig)
      } catch {
        // already gone
      }
    }
    kill("SIGTERM")
    const timer = setTimeout(() => kill("SIGKILL"), graceMs)
    timer.unref()
  }

  /** @internal */
  attach(child: ChildProcess): void {
    this.child = child
  }

  /** @internal */
  get wasCancelled(): boolean {
    return this.cancelled
  }

  /** @internal */
  finish(r: RunResult): void {
    this.resolveDone(r)
    this.emit("exit", r)
  }
}

export class Runner {
  private readonly deps: RunnerDeps
  constructor(deps: RunnerDeps) {
    this.deps = deps
  }

  /** Works out argv, the command preview and what this machine lacks, without starting anything. */
  async plan(req: RunRequest): Promise<{ spec: RunSpec; argv: string[]; command: string; warnings: string[]; runId: string; runDir: string; version: string; adapter?: AdapterPlan }> {
    const { config, gbench } = this.deps
    const info = await gbench.load()
    const needs = needsOfMode(req.mode, info.catalog)
    const warnings = machineWarnings(needs, needs.linux || needs.docker || needs.amd64.length ? await this.deps.machine() : undefined, { ...this.deps.env, ...config.settings.gbenchEnv })
    const noKey = missingEndpointKey(this.deps.env ?? process.env, req.endpoint)
    if (noKey) warnings.unshift(missingKeyMessage(req.endpoint.name, noKey))
    // --sandboxes past what gBench's own guard allows here (CPU, RAM, free Docker networks):
    // gBench would refuse the run at its start; say it now, in gBench's words.
    if (req.mode.kind === "evals" && req.mode.sandboxes && needs.docker) {
      const { sandboxGuard } = await import("./provision.ts")
      const { gbenchEnv, gbenchPython } = await import("../gbench/locate.ts")
      const suites = req.mode.suites.includes("all") ? info.catalog.suites.filter((s) => s.inEvalsAll).map((s) => s.name) : req.mode.suites
      const env = gbenchEnv({ ...(this.deps.env ?? process.env), ...config.settings.gbenchEnv })
      const g = await sandboxGuard(gbenchPython(info.install.bin, this.deps.env ?? process.env), env, req.mode.sandboxes, suites)
      if (g && !g.ok) warnings.unshift(`gBench will refuse this run: ${g.message} (docs/evals/docker-sandboxes.md)`)
    }
    // Two runs started in the same second must not share a folder.
    const baseId = makeRunId(req.endpoint, req.mode)
    let runId = baseId
    for (let n = 2; existsSync(join(config.resultsDir, runId)); n++) runId = `${baseId}-${n}`
    const runDir = join(config.resultsDir, runId)
    const ep = req.endpoint
    const adapter = adapterPlanFor(req, config.settings)
    const spec: RunSpec = {
      endpoint: {
        baseUrl: adapter ? `http://127.0.0.1:${adapter.port}/v1` : ep.baseUrl,
        model: ep.model,
        servedModelId: ep.servedModelId,
        tokenizer: ep.tokenizer,
        tokenizerTrustRemoteCode: ep.tokenizerTrustRemoteCode,
      },
      mode: req.mode,
      resultsDir: runDir,
      tags: { ...(ep.quant ? { quant: ep.quant } : {}), ...(adapter?.budget ? { reasoning_budget: String(adapter.budget) } : {}), gbtui_run: runId, ...req.tags },
      skipExisting: req.skipExisting,
    }
    const argv = buildArgv(spec, info.capabilities)
    return { spec, argv, command: formatCommand(argv), warnings, runId, runDir, version: info.capabilities.version, adapter }
  }

  async start(req: RunRequest): Promise<RunHandle> {
    const { config, gbench } = this.deps
    const info = await gbench.load()
    const plan = await this.plan(req)

    const lockPath = join(config.paths.config, "run.lock")
    mkdirSync(config.paths.config, { recursive: true })
    const lock = tryLock(lockPath, plan.runId)
    if ("holder" in lock) throw new RunActiveError(lock.holder)

    mkdirSync(plan.runDir, { recursive: true })
    const ep = req.endpoint
    const meta: RunMeta = {
      run_id: plan.runId,
      status: "running",
      origin: req.origin,
      agent: req.agent,
      job_id: req.jobId,
      ...(plan.warnings.length ? { warnings: plan.warnings } : {}),
      gbench_version: plan.version,
      command: plan.command,
      endpoint: { name: ep.name, base_url: ep.baseUrl, model: ep.model, tokenizer: ep.tokenizer, quant: ep.quant, provider: ep.provider },
      mode: req.mode,
      started: new Date().toISOString(),
      ...(plan.adapter ? { adapter: { budget: plan.adapter.budget, end_message: plan.adapter.endMessage, ollama_thinking_fix: plan.adapter.ollamaThinkingFix } } : {}),
    }
    const metaPath = join(plan.runDir, "gbtui.json")
    writeJsonAtomic(metaPath, meta)

    const handle = new RunHandle(plan.runId, plan.runDir, meta, initialProgress(plannedTotal(req.mode, info.catalog), pillarOf(req.mode)))
    const baseEnv: NodeJS.ProcessEnv = { ...(this.deps.env ?? process.env) }
    // The redactor learns every key first, so none can reach a log even if it moves.
    const ownKey = ep.apiKeyEnv ? baseEnv[ep.apiKeyEnv] : undefined
    const redact: Redactor = createRedactor(baseEnv, ownKey ? [ownKey] : [])
    withEndpointKey(baseEnv, ep)
    const bin = info.install.bin

    const cache = config.paths.cache
    const log: WriteStream = createWriteStream(join(plan.runDir, "gbtui.log"), { flags: "a" })
    log.write(`$ ${redact.text(plan.command)}\n`)
    for (const w of plan.warnings) log.write(`# warning: ${w}\n`)

    const known = info.catalog.suites.map((s) => s.name)
    let lastBeat = 0
    let dirty = true
    const heartbeat = (force = false) => {
      const now = Date.now()
      if (!force && (!dirty || now - lastBeat < 350)) return
      lastBeat = now
      dirty = false
      const hb: Heartbeat = {
        run_id: plan.runId,
        job_id: req.jobId,
        origin: req.origin,
        agent: req.agent,
        pid: process.pid,
        child_pid: child.pid,
        endpoint: ep.name,
        model: ep.model,
        kind: req.mode.kind,
        suites: suitesOf(req.mode, info.catalog),
        run_dir: plan.runDir,
        result_dir: findGbenchDir(plan.runDir),
        started: meta.started,
        updated: new Date().toISOString(),
        finished: meta.finished,
        exit_code: meta.exit_code,
        outcome: meta.status === "running" ? undefined : meta.status,
        progress: handle.progress,
        recent_lines: handle.lines.slice(-120),
      }
      writeHeartbeat(cache, hb)
    }

    // A local GGUF endpoint: make sure its llama-server is up before gbench starts.
    if (ep.provider === "llamacpp" && ep.gguf) {
      log.write("# starting llama-server for the GGUF endpoint\n")
      try {
        const st = await startLlamaServer(config.paths.config, ep, (l) => log.write(`# ${l}\n`))
        log.write(`# llama-server pid ${st.pid} on :${st.port}\n`)
      } catch (e) {
        lock.release()
        meta.status = "failed_to_start"
        meta.outcome_label = (e as Error).message
        meta.finished = new Date().toISOString()
        writeJsonAtomic(metaPath, meta)
        log.end(`# ${(e as Error).message}\n`)
        throw e
      }
    }

    const failStart = (e: Error): never => {
      lock.release()
      meta.status = "failed_to_start"
      meta.outcome_label = e.message
      meta.finished = new Date().toISOString()
      writeJsonAtomic(metaPath, meta)
      log.end(`# ${e.message}\n`)
      throw e
    }

    // The endpoint adapter (reasoning budget, Ollama thinking switch) listens before gbench starts.
    let adapter: Adapter | undefined
    if (plan.adapter) {
      const a = plan.adapter
      try {
        adapter = await startAdapter({ upstream: a.upstream, provider: ep.provider, budget: a.budget, endMessage: a.endMessage, ollamaThinkingFix: a.ollamaThinkingFix, port: a.port, log: (l) => log.write(`# ${l}\n`) })
        log.write(`# endpoint adapter on :${adapter.port} → ${a.upstream}${a.budget ? ` · reasoning budget ${a.budget} tokens` : ""}${a.ollamaThinkingFix ? " · Ollama thinking switch" : ""}\n`)
      } catch (e) {
        const err = e as NodeJS.ErrnoException
        failStart(new Error(err.code === "EADDRINUSE" ? `endpoint adapter: port ${a.port} is in use (Settings → Adapter port, or another gbtui run is using it)` : `endpoint adapter: ${err.message}`))
      }
    }

    const env = gbenchEnv({ ...baseEnv, ...config.settings.gbenchEnv })
    const child = spawn(bin, plan.argv, { env, detached: true, stdio: ["ignore", "pipe", "pipe"] })
    handle.attach(child)
    emitEvent(cache, { event: "run_started", origin: req.origin, agent: req.agent, run_id: plan.runId, job_id: req.jobId, endpoint: ep.name, kind: req.mode.kind })

    let lastSuite: string | undefined
    let preflightSummary: RegExpMatchArray | null = null
    const infra: string[] = []
    const onLine = (raw: string) => {
      const line = redact.text(raw)
      preflightSummary = line.match(/PREFLIGHT:\s*(\d+) PASS,\s*(\d+) FAIL/) ?? preflightSummary
      const missing = line.match(/\[INFRA REQUIRED\]\s*(\S+) cannot run[^:]*:\s*(.*?)(?:\s+Provision|$)/)
      // gbench logs each one several times: keep one short reason per suite (the log has the rest).
      if (missing && !infra.some((x) => x.startsWith(`${missing[1]}:`))) infra.push(`${missing[1]}: ${shortReason(missing[2] ?? "")}`)
      log.write(`${line}\n`)
      handle.lines.push(line)
      if (handle.lines.length > MAX_LINES) handle.lines.splice(0, handle.lines.length - (MAX_LINES - 1000))
      const next = feedLine(handle.progress, line)
      if (next !== handle.progress) {
        handle.progress = next
        if (next.suite && next.suite !== lastSuite) {
          lastSuite = next.suite
          emitEvent(cache, { event: "suite_started", origin: req.origin, agent: req.agent, run_id: plan.runId, job_id: req.jobId, suite: next.suite })
        }
        handle.emit("progress", next)
      }
      handle.emit("line", line)
      dirty = true
      heartbeat()
    }
    const pipe = (stream: NodeJS.ReadableStream | null) => {
      if (!stream) return
      let buf = ""
      stream.setEncoding("utf8")
      stream.on("data", (chunk: string) => {
        buf += chunk
        // tqdm redraws with \r; treat it as a line break so bars are parsed live.
        const parts = buf.split(/\r\n|\n|\r/)
        buf = parts.pop() ?? ""
        for (const p of parts) if (p.trim()) onLine(p)
      })
      stream.on("end", () => {
        if (buf.trim()) onLine(buf)
        buf = ""
      })
    }
    pipe(child.stdout)
    pipe(child.stderr)

    const scan = setInterval(() => {
      const gdir = findGbenchDir(plan.runDir)
      if (!gdir) return
      const next = applyDirCounts(handle.progress, scanRunDir(gdir, known))
      if (next.done !== handle.progress.done || next.phase !== handle.progress.phase) {
        handle.progress = next
        emitEvent(cache, { event: "progress", origin: req.origin, agent: req.agent, run_id: plan.runId, job_id: req.jobId, completed: next.done, total: next.total })
        handle.emit("progress", next)
        dirty = true
      }
      heartbeat()
    }, 1000)

    let finished = false
    const finish = (code: number | null, signal: NodeJS.Signals | null, spawnError?: string) => {
      if (finished) return
      finished = true
      clearInterval(scan)
      const exit = interpretExit(code, signal, handle.wasCancelled)
      const gdir = findGbenchDir(plan.runDir)
      const artifacts = gdir ? readRun(gdir) : undefined
      if (gdir) handle.progress = applyDirCounts(handle.progress, scanRunDir(gdir, known))
      meta.status = spawnError ? "failed_to_start" : exit.outcome === "unknown" ? "harness_error" : exit.outcome
      meta.outcome_label = spawnError ? `could not start ${bin}: ${spawnError}` : exit.label
      // gbench --preflight exits 2 when any check fails: say which, not just "harness error".
      if (!spawnError && code === 2 && preflightSummary) meta.outcome_label = `preflight: ${preflightSummary[2]} check(s) failed, ${preflightSummary[1]} passed; see the table in the log`
      // A suite that needs a locally built image: name it and how to build it.
      else if (!spawnError && code === 2 && infra.length) meta.outcome_label = `infrastructure missing for ${infra.length} suite(s), not a verdict on the model (${infra.join(", ")}); the log has gbench's exact fix`
      meta.exit_code = code
      meta.finished = new Date().toISOString()
      meta.elapsed_s = Math.round((Date.parse(meta.finished) - Date.parse(meta.started)) / 100) / 10
      meta.result_dir = gdir
      if (adapter && meta.adapter) {
        meta.adapter.stats = { ...adapter.stats }
        if (adapter.stats.budget_hits) log.write(`# reasoning budget reached in ${adapter.stats.budget_hits} of ${adapter.stats.chat} replies\n`)
        void adapter.close()
      }
      writeJsonAtomic(metaPath, meta)
      log.end(`# exit ${code ?? signal}: ${meta.outcome_label}\n`)
      heartbeat(true)
      emitEvent(cache, { event: "run_finished", origin: req.origin, agent: req.agent, run_id: plan.runId, job_id: req.jobId, status: meta.status, exit_code: code, result_dir: gdir })
      lock.release()
      if (config.settings.notifyOnFinish && !this.deps.env?.GBTUI_NO_NOTIFY) notifyFinished(meta)
      if (config.settings.onCompleteHook) runHook(config.settings.onCompleteHook, meta)
      // Keep the finished heartbeat briefly so watchers see the final state.
      setTimeout(() => removeHeartbeat(cache, plan.runId), 15_000).unref()
      handle.finish({ meta, exit, artifacts })
    }
    child.on("error", (e) => finish(null, null, e.message))
    child.on("close", (code, signal) => finish(code, signal))
    heartbeat(true)
    return handle
  }
}
