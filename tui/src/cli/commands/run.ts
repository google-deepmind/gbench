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

// gbench tui plan | provision | run | job-worker | status | cancel | events

import type { RunMode } from "../../gbench/argv.ts"
import { listHeartbeats } from "../../core/active.ts"
import type { Endpoint } from "../../core/config.ts"
import { endpointNameFor } from "../../core/config.ts"
import { autodetectEndpoint } from "../../core/endpoints/autodetect.ts"
import { fetchTransport } from "../../core/endpoints/http.ts"
import { eventsFile, readEvents } from "../../core/events.ts"
import { JOB_FINISHED, Jobs, errorTail, runsBefore, type Job, type JobSpec } from "../../core/jobs.ts"
import { existsSync, readFileSync } from "node:fs"
import { join, resolve as resolvePath } from "node:path"
import { missingEndpointKey, missingKeyMessage, type Origin, type RunHandle } from "../../core/runner.ts"
import type { Services } from "../../core/services.ts"
import type { OptSpec } from "../args.ts"
import { CliError } from "../envelope.ts"
import { register, type Ctx } from "../registry.ts"
import { detectCaller } from "../../core/origin.ts"
import { AgentNotAllowedError, agentSettings, guardAgentMode } from "../../core/agent.ts"
import { buildScript, buildUntilReady, checkInfra, describePlan, sourceDir, type InfraPlan } from "../../core/provision.ts"

const RUN_OPTS: OptSpec[] = [
  { name: "endpoint", alias: "e", type: "list", description: "Saved endpoint name(s); several = a batch of queued jobs (default: the active one)" },
  { name: "url", type: "string", description: "Ad-hoc endpoint URL (with --model; tokenizer auto-detected)" },
  { name: "model", type: "string", description: "Ad-hoc model id served at --url" },
  { name: "tokenizer", type: "string", description: "Override the tokenizer for this run" },
  { name: "evals", type: "list", description: "Eval suites (comma-separated, or all)" },
  { name: "pillar", type: "list", description: "Every suite of these pillars (number or name: general, mathematics, coding, long, tool, multimodal); adds to --evals" },
  { name: "golden", type: "boolean", description: "Run the Golden Set" },
  { name: "golden-tasks", type: "list", description: "Golden Set task ids" },
  { name: "quality", type: "boolean", description: "Run the GemmaClaw agentic quality suite" },
  { name: "scenarios", type: "list", description: "With --quality: GemmaClaw scenario ids (gbench --scenarios; default: all)" },
  { name: "perf", type: "string", choices: ["personal", "serving", "stress", "full"], description: "Run a performance profile" },
  { name: "preflight", type: "boolean", description: "Only check which suites can run here (gbench --preflight)" },
  { name: "eval-limit", type: "number", description: "Samples per suite (gbench --eval-limit)" },
  { name: "custom-jsonl", type: "string", description: "Your own JSONL dataset for the custom_jsonl suite (gbench --eval-custom-jsonl; adds custom_jsonl to --evals)" },
  { name: "max-output-tokens", type: "number", description: "Max tokens per eval reply (required by gbench for evals)" },
  { name: "thinking", type: "boolean", description: "Let the model think (--eval-thinking)" },
  { name: "reasoning-budget", type: "number", description: "Reasoning tokens per reply with --thinking (gbench tui's adapter stops the thinking and makes the model answer; 0 = no limit; default: the endpoint's)" },
  { name: "reasoning-end-message", type: "string", description: "Text added when the reasoning budget runs out, before the answer (default: the endpoint's, else gbench tui's)" },
  { name: "temperature", type: "number", description: "Sampling temperature" },
  { name: "concurrency", type: "number", description: "Concurrent requests per suite (--eval-concurrency; default: Settings → Runs, else 1)" },
  { name: "sandboxes", type: "number", description: "Concurrent sandboxes for containerized suites (--sandboxes; default: Settings → Runs)" },
  { name: "parallel-suites", type: "number", description: "Suites run at the same time (--parallel-suites; default: Settings → Runs, else one after another)" },
  { name: "suite-timeout", type: "number", description: "Seconds per suite" },
  { name: "shard", type: "string", description: "Shard I/N" },
  { name: "tag", type: "list", description: "Extra tags key:value" },
  { name: "skip-existing", type: "boolean", description: "Reuse finished suites (gbench --skip-existing)" },
  { name: "origin", type: "string", choices: ["cli", "agent"], description: "Who starts the run (detected automatically for Claude Code, Codex, Gemini CLI, …)" },
]

function caller(ctx: Ctx) {
  return detectCaller(ctx.svc.env, ctx.args.origin as string | undefined)
}

function origin(ctx: Ctx): Origin {
  return caller(ctx).origin
}

/** --pillar coding,mathematics → the suites gbench runs for those pillars, added to --evals. */
export async function expandPillars(ctx: Ctx): Promise<void> {
  const wanted = (ctx.args.pillar as string[] | undefined) ?? []
  if (!wanted.length) return
  const { findPillar, pillarKey, suitesOfPillar } = await import("../../gbench/catalog.ts")
  const { catalog } = await ctx.svc.gbench.load()
  const evals = [...((ctx.args.evals as string[] | undefined) ?? [])]
  for (const w of wanted) {
    const p = findPillar(catalog, w)
    if (!p) throw new CliError("invalid_args", `no pillar matches "${w}"`, { hint: `pillars: ${catalog.pillars.map((x) => `${x.index} ${pillarKey(x.name)}`).join(", ")}` })
    for (const s of suitesOfPillar(p)) if (!evals.includes(s)) evals.push(s)
  }
  ctx.args.evals = evals
}

export function modeFromArgs(ctx: Ctx): RunMode {
  const a = ctx.args
  const d = ctx.svc.config.settings.run
  const evals = [...((a.evals as string[] | undefined) ?? [])]
  const maxOut = (a.maxOutputTokens as number | undefined) ?? d.maxOutputTokens
  const selected = [evals.length > 0, a.golden === true || !!(a.goldenTasks as string[] | undefined)?.length, a.quality === true, !!a.perf, a.preflight === true].filter(Boolean).length
  if (selected > 1 && !(a.preflight && evals.length)) throw new CliError("invalid_args", "choose one of --evals, --golden, --quality, --perf, --preflight")
  if (a.preflight) return { kind: "preflight", suites: evals, maxOutputTokens: maxOut }
  if (a.golden || (a.goldenTasks as string[] | undefined)?.length) return { kind: "golden", tasks: a.goldenTasks as string[] | undefined }
  if (a.quality) return { kind: "quality", scenarios: (a.scenarios as string[] | undefined)?.length ? (a.scenarios as string[]) : undefined }
  if (a.perf) return { kind: "performance", profile: a.perf as "personal" | "serving" | "stress" | "full", thinking: a.thinking as boolean | undefined }
  const custom = a.customJsonl as string | undefined
  if (custom !== undefined) {
    if (!existsSync(custom)) throw new CliError("invalid_args", `--custom-jsonl: no file ${custom}`)
    if (!evals.includes("custom_jsonl")) evals.push("custom_jsonl")
  } else if (evals.includes("custom_jsonl")) {
    throw new CliError("invalid_args", "custom_jsonl runs your own dataset: pass --custom-jsonl <file.jsonl>", { hint: "docs/evals/custom_jsonl.md describes the rows" })
  }
  if (!evals.length) throw new CliError("invalid_args", "nothing to run", { hint: "--evals gsm8k | --golden | --quality | --perf personal | --preflight" })
  return {
    kind: "evals",
    suites: evals,
    customJsonl: custom === undefined ? undefined : resolvePath(custom),
    maxOutputTokens: maxOut,
    limit: a.evalLimit as number | undefined,
    thinking: a.thinking as boolean | undefined,
    temperature: a.temperature as number | undefined,
    concurrency: (a.concurrency as number | undefined) ?? d.concurrency,
    sandboxes: (a.sandboxes as number | undefined) ?? d.sandboxes,
    parallelSuites: (a.parallelSuites as number | undefined) ?? d.parallelSuites,
    suiteTimeout: a.suiteTimeout as number | undefined,
    shard: a.shard as string | undefined,
  }
}

/** The run mode, within what the person lets agents do when an agent asks for it. */
export function guardedMode(ctx: Ctx): RunMode {
  const mode = modeFromArgs(ctx)
  return origin(ctx) === "agent" ? guardAgentMode(mode, agentSettings(ctx.svc.config.settings)) : mode
}

function guardBuild(ctx: Ctx): void {
  if (ctx.args.buildImages && origin(ctx) === "agent" && !agentSettings(ctx.svc.config.settings).buildImages) {
    throw new AgentNotAllowedError("agents may not build images on this machine: ask the person to build them (gbench tui provision …) or to allow it")
  }
}

function reasoningFromArgs(ctx: Ctx): JobSpec["reasoning"] {
  const budget = ctx.args.reasoningBudget as number | undefined
  const endMessage = ctx.args.reasoningEndMessage as string | undefined
  if (budget !== undefined && (!Number.isFinite(budget) || budget < 0)) throw new CliError("invalid_args", "--reasoning-budget must be a number of tokens ≥ 0")
  if (budget === undefined && endMessage === undefined) return undefined
  return { ...(budget !== undefined ? { budget } : {}), ...(endMessage !== undefined ? { endMessage } : {}) }
}

function tagsFromArgs(ctx: Ctx): Record<string, string> {
  const out: Record<string, string> = {}
  for (const t of (ctx.args.tag as string[] | undefined) ?? []) {
    const [k, ...v] = t.split(":")
    if (k && v.length) out[k] = v.join(":")
  }
  return out
}

/** A run's --tokenizer, kept in its job spec: the job worker looks the endpoint up again. */
function tokenizerFromArgs(ctx: Ctx): { tokenizer?: string } {
  return ctx.args.tokenizer ? { tokenizer: ctx.args.tokenizer as string } : {}
}

/** The endpoint for a run: --endpoint, ad-hoc --url/--model, or the active one. */
export async function endpointFromArgs(ctx: Ctx): Promise<Endpoint> {
  const { svc, args } = ctx
  let ep: Endpoint | undefined
  if (args.url || args.model) {
    if (!args.url || !args.model) throw new CliError("invalid_args", "--url and --model go together")
    const name = endpointNameFor(args.model as string)
    const saved = svc.config.settings.endpoints.find((e) => e.model === args.model && e.baseUrl.startsWith(String(args.url).replace(/\/+$/, "")))
    if (saved) ep = saved
    else {
      const r = await autodetectEndpoint({ baseUrl: args.url as string, model: args.model as string, name, tokenizer: args.tokenizer as string | undefined }, { http: fetchTransport, hfToken: svc.env.HF_TOKEN, env: svc.env })
      if (!r.served.ok) throw new CliError("endpoint_unreachable", r.problems[0] ?? "endpoint unreachable")
      if (!r.endpoint.tokenizer) throw new CliError("tokenizer_unresolved", "could not resolve the tokenizer", { hint: "pass --tokenizer", data: { alternatives: r.tokenizer.alternatives } })
      ep = r.endpoint
    }
  } else {
    const wanted = (args.endpoint as string[] | undefined)?.[0]
    ep = svc.config.endpoint(wanted)
    if (!ep) throw new CliError("not_found", wanted ? `no endpoint named ${wanted}` : "no endpoint configured", { hint: "gbench tui endpoint add --url URL --model ID" })
  }
  if (args.tokenizer) ep = { ...ep, tokenizer: args.tokenizer as string }
  if (!ep.tokenizer) throw new CliError("tokenizer_unresolved", `endpoint ${ep.name} has no tokenizer`, { hint: `gbench tui endpoint add --name ${ep.name} --url ${ep.baseUrl} --model ${ep.model} --tokenizer <hf-repo>` })
  return ep
}

const INFRA_OPTS: OptSpec[] = [
  { name: "build-images", type: "boolean", description: "Build the grader/harness images the suites need (in this machine's Docker) without asking" },
  { name: "skip-infra-check", type: "boolean", description: "Do not check the suites' images before starting" },
]

function askYesNo(question: string): Promise<string> {
  return new Promise((resolve) => {
    process.stderr.write(question)
    process.stdin.resume()
    process.stdin.once("data", (d: Buffer) => {
      process.stdin.pause()
      resolve(d.toString("utf8").trim().toLowerCase())
    })
  })
}

/**
 * Before a run: which images its suites need on this machine. The
 * person decides: --build-images (or "y" at the prompt) builds them; on a
 * non-interactive caller (an agent) without the flag, nothing is built and the
 * run is refused with infra_missing, so the person is asked first.
 */
export async function ensureInfra(ctx: Ctx, ep: Endpoint, mode: RunMode): Promise<(InfraPlan & { built?: string[] }) | undefined> {
  if (ctx.args.skipInfraCheck) return undefined
  guardBuild(ctx)
  const plan = await checkInfra(ctx.svc, { endpoint: ep, mode, origin: origin(ctx) })
  if (!plan) return undefined
  if (plan.error) {
    process.stderr.write(`⚠ ${plan.error}\n`)
    return plan
  }
  if (!plan.builds.length) {
    if (plan.manual.length && !ctx.json) process.stderr.write(`${describePlan(plan)}\n`)
    return plan
  }
  let build = Boolean(ctx.args.buildImages)
  if (!build) {
    const interactive = process.stdin.isTTY && process.stderr.isTTY && !ctx.json
    if (!interactive) {
      throw new CliError("infra_missing", `${plan.builds.length} image(s) are missing for ${plan.buildable.join(", ") || "the selected suites"}: ${plan.builds.map((b) => b.tag).join(", ")}`, {
        hint: "ask the person, then re-run with --build-images (or gbench tui provision …); --skip-infra-check runs anyway",
        data: plan,
      })
    }
    process.stderr.write(`${describePlan(plan)}\n`)
    const a = await askYesNo(`Build ${plan.builds.length === 1 ? "it" : `these ${plan.builds.length} images`} now? [y]es / [s]kip and run anyway / [N]o: `)
    if (a === "s" || a === "skip") return plan
    if (a !== "y" && a !== "yes") throw new CliError("infra_missing", "cancelled: the images were not built", { hint: "gbench tui provision … builds them; --skip-infra-check runs anyway" })
    build = true
  }
  const res = await buildUntilReady(ctx.svc, plan, { endpoint: ep, mode, origin: origin(ctx) }, (l) => process.stderr.write(`  ${l}\n`))
  if (!res.ok) throw new CliError("infra_missing", res.built.length ? `built ${res.built.join(", ")}, but images are still missing (see the output above)` : "building the images failed (see the output above)", { data: res.remaining ?? plan })
  process.stderr.write(`✓ ${res.built.length} image(s) built\n`)
  return { ...plan, built: res.built }
}

function jobView(j: Job) {
  return { job_id: j.job_id, status: j.status, origin: j.origin, agent: j.agent, run_id: j.run_id, run_dir: j.run_dir, exit_code: j.exit_code, outcome: j.outcome, error: j.error, error_tail: j.error_tail, idempotency_key: j.idempotency_key, created_at: j.created_at, updated_at: j.updated_at, spec: j.spec, log: j.log }
}

function progressLine(h: RunHandle): string {
  const p = h.progress
  const f = h.fraction
  const bar = f === undefined ? "…" : `${Math.floor(f * 100)}%`
  return `[${bar}] ${p.phase}${p.suite ? ` · ${p.suite}` : ""}${p.suiteTotal ? ` ${p.suiteDone ?? 0}/${p.suiteTotal}` : ""}${p.step ? ` · ${p.step}` : ""} · done ${p.done}${p.total ? `/${p.total}` : ""}`
}

async function runForeground(ctx: Ctx, svc: Services, ep: Endpoint, spec: JobSpec, org: Origin, jobId?: string) {
  const handle = await svc.runner.start({ endpoint: ep, mode: spec.mode, origin: org, agent: detectCaller(svc.env, org).agent, jobId, tags: spec.tags, skipExisting: spec.skipExisting, reasoning: spec.reasoning })
  const stopping = () => void handle.cancel()
  process.once("SIGINT", stopping)
  process.once("SIGTERM", stopping)
  const live = !ctx.json && process.stderr.isTTY
  if (ctx.args.eventsJsonl) {
    const file = eventsFile(svc.config.paths.cache)
    let offset = readEvents(file).nextByte
    const timer = setInterval(() => {
      const r = readEvents(file, offset)
      offset = r.nextByte
      for (const e of r.events) if (e.run_id === handle.runId) process.stdout.write(`${JSON.stringify(e)}\n`)
    }, 300)
    void handle.done.then(() => clearInterval(timer))
  } else if (!ctx.json) {
    process.stderr.write(`run ${handle.runId}\n$ ${handle.meta.command}\n`)
    for (const w of handle.meta.warnings ?? []) process.stderr.write(`⚠ ${w}\n`)
    let last = ""
    handle.on("progress", () => {
      const line = progressLine(handle)
      if (line === last) return
      last = line
      process.stderr.write(live ? `\r\x1b[2K${line}` : `${line}\n`)
    })
  }
  const r = await handle.done
  process.off("SIGINT", stopping)
  process.off("SIGTERM", stopping)
  if (live) process.stderr.write("\n")
  return r
}

register(
  {
    name: "plan",
    summary: "Validate a run without starting it: argv, what this machine lacks, gbench --dry-run",
    opts: [...RUN_OPTS, { name: "no-dry-run", type: "boolean", description: "Skip gbench --dry-run" }, { name: "skip-infra-check", type: "boolean", description: "Do not check the suites' images" }],
    async run(ctx) {
      const { svc } = ctx
      const ep = await endpointFromArgs(ctx)
      await expandPillars(ctx)
      const mode = guardedMode(ctx)
      const spec: JobSpec = { endpoint: ep.name, mode, tags: tagsFromArgs(ctx), reasoning: reasoningFromArgs(ctx) }
      const plan = await svc.runner.plan({ endpoint: ep, mode, origin: origin(ctx), tags: spec.tags, reasoning: spec.reasoning })
      const dry = ctx.args.noDryRun ? undefined : await svc.gbench.dryRun({ ...plan.spec, resultsDir: svc.config.paths.cache })
      const infra = ctx.args.skipInfraCheck ? undefined : await checkInfra(svc, { endpoint: ep, mode, origin: origin(ctx) })
      const data = {
        endpoint: ep.name,
        model: ep.model,
        tokenizer: ep.tokenizer,
        mode,
        command: plan.command,
        warnings: plan.warnings,
        gbench_dry_run: dry ? { ok: dry.ok, tail: dry.output.trim().split("\n").slice(-6) } : undefined,
        infra,
      }
      const text = [
        `$ ${plan.command}`,
        ...plan.warnings.map((w) => `⚠ ${w}`),
        dry ? `gbench --dry-run ${dry.ok ? "✓ accepted" : `✗ refused\n${dry.output.trim().split("\n").slice(-6).join("\n")}`}` : "",
        infra?.error ? `⚠ ${infra.error}` : infra && (infra.builds.length || infra.manual.length) ? `${describePlan(infra)}${infra.builds.length ? "\n→ gbench tui run … --build-images (or gbench tui provision …) builds them" : ""}` : infra ? "images   nothing missing" : "",
      ].filter(Boolean).join("\n")
      return { data, text, exitCode: dry && !dry.ok ? 2 : 0 }
    },
  },
  {
    name: "provision",
    summary: "Build the grader/harness images the selected suites need, in this machine's Docker",
    opts: [
      ...RUN_OPTS,
      { name: "yes", alias: "y", type: "boolean", description: "Build without asking" },
      { name: "dry-run", type: "boolean", description: "Only list what is missing and the exact build steps" },
    ],
    async run(ctx) {
      const { svc } = ctx
      const ep = await endpointFromArgs(ctx)
      await expandPillars(ctx)
      const mode = guardedMode(ctx)
      const plan = await checkInfra(svc, { endpoint: ep, mode, origin: origin(ctx) })
      if (!plan) return { data: { builds: [], manual: [] }, text: "none of these suites needs an image" }
      if (plan.error) throw new CliError("gbench_missing", plan.error)
      const summary = describePlan(plan) || "nothing missing"
      if (!plan.builds.length || ctx.args.dryRun) {
        const steps = plan.builds.length ? `\n\n${buildScript(plan, sourceDir(svc, plan))}` : ""
        return { data: plan, text: `${summary}${steps}`, exitCode: plan.builds.length || plan.manual.length ? 2 : 0 }
      }
      if (!ctx.args.yes) {
        ctx.args.buildImages = false
        if (!(process.stdin.isTTY && process.stderr.isTTY && !ctx.json)) {
          // What --yes would build, and what this machine lacks for it, before the person says yes.
          if (!ctx.json) process.stderr.write(`${summary}\n`)
          throw new CliError("infra_missing", `${plan.builds.length} image(s) to build`, { hint: "ask the person, then re-run with --yes", data: plan })
        }
      } else {
        ctx.args.buildImages = true
        guardBuild(ctx)
      }
      const done = await ensureInfra(ctx, ep, mode)
      const after = await checkInfra(svc, { endpoint: ep, mode, origin: origin(ctx) })
      return { data: { built: done?.built ?? plan.builds.map((b) => b.tag), remaining: after }, text: after && (after.builds.length || after.manual.length) ? `still missing:\n${describePlan(after)}` : `✓ ready: ${plan.buildable.join(", ")}`, exitCode: after?.builds.length ? 2 : 0 }
    },
  },
  {
    name: "run",
    summary: "Run gbench (foreground, or --background as a job agents can wait on)",
    opts: [
      ...RUN_OPTS,
      { name: "background", alias: "b", type: "boolean", description: "Start a detached job and return its job_id" },
      { name: "idempotency-key", type: "string", description: "Same key → same job (safe retries)" },
      { name: "events-jsonl", type: "boolean", description: "Stream this run's events as NDJSON on stdout" },
      ...INFRA_OPTS,
    ],
    async run(ctx) {
      const { svc } = ctx
      const org = origin(ctx)
      const key = ctx.args.idempotencyKey as string | undefined
      const jobs = new Jobs(svc.config.paths.cache)
      if (key) {
        const existing = await jobs.byIdempotencyKey(key)
        if (existing) return { data: { ...jobView(existing), reused: true }, text: `job ${existing.job_id} (${existing.status}), reused for key ${key}` }
      }
      const batch = (ctx.args.endpoint as string[] | undefined) ?? []
      if (batch.length > 1) {
        await expandPillars(ctx)
        const mode = guardedMode(ctx)
        const first = svc.config.endpoint(batch[0])
        if (first) await ensureInfra(ctx, first, mode)
        const created = []
        for (const name of batch) {
          if (!svc.config.endpoint(name)) throw new CliError("not_found", `no endpoint named ${name}`)
          const spec: JobSpec = { endpoint: name, mode, tags: tagsFromArgs(ctx), skipExisting: ctx.args.skipExisting as boolean | undefined, reasoning: reasoningFromArgs(ctx), ...tokenizerFromArgs(ctx) }
          const job = jobs.create(spec, org, key ? `${key}:${name}` : undefined, caller(ctx).agent)
          if (key) await jobs.rememberKey(`${key}:${name}`, job.job_id)
          jobs.launchWorker(job.job_id, svc.env)
          created.push(jobView(jobs.get(job.job_id) ?? job))
        }
        return { data: { batch: created }, text: created.map((j) => `job ${j.job_id} · ${j.spec.endpoint} · ${j.status}`).join("\n") }
      }
      const ep = await endpointFromArgs(ctx)
      await expandPillars(ctx)
      const mode = guardedMode(ctx)
      if (!svc.config.endpoint(ep.name)) await svc.config.upsertEndpoint(ep, false)
      // Without its key the endpoint answers 401 and gbench cancels the run: say so now.
      const noKey = missingEndpointKey(svc.env, ep)
      if (noKey) throw new CliError("endpoint_unreachable", missingKeyMessage(ep.name, noKey), { hint: `export ${noKey}=<key> in the shell that runs gbench tui (in a sandbox: sbx exec --env-file)`, data: { endpoint: ep.name, api_key_env: noKey } })
      const spec: JobSpec = { endpoint: ep.name, mode, tags: tagsFromArgs(ctx), skipExisting: ctx.args.skipExisting as boolean | undefined, reasoning: reasoningFromArgs(ctx), ...tokenizerFromArgs(ctx) }
      await ensureInfra(ctx, ep, mode)

      if (ctx.args.background) {
        const job = jobs.create(spec, org, key, caller(ctx).agent)
        if (key) await jobs.rememberKey(key, job.job_id)
        jobs.launchWorker(job.job_id, svc.env)
        const fresh = jobs.get(job.job_id) ?? job
        return { data: jobView(fresh), text: `job ${fresh.job_id} started (pid ${fresh.pid}); follow it: gbench tui events --follow --run ${fresh.job_id}` }
      }
      const r = await runForeground(ctx, svc, ep, spec, org)
      const scores = r.artifacts ? (await import("../../core/runs.ts")).scoresOf(r.artifacts) : []
      const data = {
        run_id: r.meta.run_id, status: r.meta.status, exit_code: r.meta.exit_code, outcome: r.exit.label,
        run_dir: r.meta.result_dir ? r.meta.result_dir : undefined, elapsed_s: r.meta.elapsed_s,
        scores: scores.map((s) => ({ name: s.name, value: s.value, unit: s.unit, status: s.status, scaffold_id: s.scaffoldId, leaderboard_comparable: s.comparable })),
      }
      const text = [`${r.meta.status === "ok" ? "✓" : "✗"} ${r.meta.run_id}: ${r.exit.label} (${r.meta.elapsed_s}s)`, ...scores.map((s) => `  ${s.name.padEnd(24)} ${s.value === null ? "withheld" : `${s.value.toFixed(2)}${s.unit}`}  ${s.status}${s.scaffoldId ? `  ${s.scaffoldId}` : ""}`)].join("\n")
      return { data, text, exitCode: r.meta.status === "ok" ? 0 : r.meta.status === "verdict_failed" ? 1 : 2 }
    },
  },
  {
    name: "job-worker",
    summary: "(internal) Runs a queued background job",
    opts: [{ name: "job", type: "string", positional: true, required: true, description: "Job id" }],
    async run(ctx) {
      const { svc } = ctx
      const jobs = new Jobs(svc.config.paths.cache)
      const id = ctx.args.job as string
      const job = jobs.get(id)
      if (!job) throw new CliError("job_not_found", `no job ${id}`)
      const saved = svc.config.endpoint(job.spec.endpoint)
      // The job runs with the run's own --tokenizer, as a foreground run does.
      const ep = saved && job.spec.tokenizer ? { ...saved, tokenizer: job.spec.tokenizer } : saved
      if (!ep) {
        jobs.update(id, { status: "failed", error: `endpoint ${job.spec.endpoint} no longer exists` })
        throw new CliError("not_found", `endpoint ${job.spec.endpoint} not found`)
      }
      jobs.update(id, { pid: process.pid })
      try {
        // A batch queues behind the active run: wait for the run lock instead of failing.
        let handle
        for (;;) {
          if (jobs.get(id)?.status === "cancelled") return { data: { job_id: id, status: "cancelled" } }
          // First in, first out: wait while an older job is still waiting its turn.
          const ahead = jobs.list().filter((o) => o.job_id !== id && o.status === "queued" && runsBefore(o, job))
          if (ahead.length) {
            jobs.update(id, { status: "queued", outcome: `waiting for ${ahead.length} earlier job(s)` })
            await new Promise((r) => setTimeout(r, 2000))
            continue
          }
          try {
            handle = await svc.runner.start({ endpoint: ep, mode: job.spec.mode, origin: job.origin, agent: job.agent, jobId: id, tags: job.spec.tags, skipExisting: job.spec.skipExisting, reasoning: job.spec.reasoning })
            break
          } catch (e) {
            if ((e as Error).name !== "RunActiveError") throw e
            jobs.update(id, { status: "queued", outcome: `waiting for ${(e as { holder?: { label?: string } }).holder?.label ?? "the active run"}` })
            await new Promise((r) => setTimeout(r, 3000))
          }
        }
        jobs.update(id, { status: "running", outcome: undefined })
        jobs.update(id, { run_id: handle.runId, run_dir: handle.runDir })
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
        return { data: { job_id: id, status: r.meta.status } }
      } catch (e) {
        jobs.update(id, { status: "failed", error: (e as Error).message })
        throw e
      }
    },
  },
  {
    name: "status",
    summary: "Live status of a job or run; without an id, the active runs and the background jobs",
    opts: [
      { name: "id", type: "string", positional: true, description: "job_id or run_id (omit for everything)" },
      { name: "jobs", type: "number", description: "How many background jobs to list, newest first (default 20)" },
    ],
    output: { type: "object", properties: { runs: { type: "array" }, jobs: { type: "array" }, job: {}, heartbeat: {} } },
    async run(ctx) {
      const id = ctx.args.id as string | undefined
      const beats = listHeartbeats(ctx.svc.config.paths.cache)
      if (!id) {
        const runs = beats.map((h) => ({ run_id: h.run_id, job_id: h.job_id, origin: h.origin, endpoint: h.endpoint, kind: h.kind, finished: !!h.finished, progress: h.progress, outcome: h.outcome }))
        const jobs = new Jobs(ctx.svc.config.paths.cache).list().slice(0, (ctx.args.jobs as number | undefined) ?? 20).map(jobView)
        const text = [
          ...(runs.length ? runs.map((h) => `${h.run_id}  ${h.progress.phase}  ${h.progress.suite ?? ""} ${h.progress.done}/${h.progress.total ?? "?"}  ${h.outcome ?? ""}`) : ["no active runs"]),
          ...(jobs.length ? ["", "jobs", ...jobs.map((j) => `  ${j.job_id}  ${j.status.padEnd(9)} ${j.run_id ?? ""} ${j.error ?? j.outcome ?? ""}`)] : []),
        ]
        return { data: { runs, jobs }, text: text.join("\n") }
      }
      const job = new Jobs(ctx.svc.config.paths.cache).get(id)
      const hb = beats.find((h) => h.run_id === id || (job && h.job_id === job.job_id))
      if (!job && !hb) throw new CliError("job_not_found", `no active run or job ${id}`)
      const data = { job: job ? jobView(job) : undefined, heartbeat: hb ? { ...hb, recent_lines: hb.recent_lines.slice(-20) } : undefined }
      return { data, text: `${job ? `job ${job.job_id}: ${job.status}${job.run_id ? ` → ${job.run_id}` : ""}\n` : ""}${hb ? `${hb.progress.phase} ${hb.progress.suite ?? ""} ${hb.progress.done}/${hb.progress.total ?? "?"}\n${hb.recent_lines.slice(-8).join("\n")}` : ""}` }
    },
  },
  {
    name: "cancel",
    summary: "Cancel a job (queued or running)",
    opts: [{ name: "job", type: "string", positional: true, required: true, description: "Job id" }],
    async run(ctx) {
      const j = new Jobs(ctx.svc.config.paths.cache).cancel(ctx.args.job as string)
      if (!j) throw new CliError("job_not_found", `no job ${String(ctx.args.job)}`)
      return { data: jobView(j), text: `job ${j.job_id}: ${j.status}` }
    },
  },
  {
    name: "events",
    summary: "The event log (NDJSON); --follow keeps streaming, and with --run <job_id> stops when that job ends",
    opts: [
      { name: "follow", alias: "f", type: "boolean", description: "Keep streaming new events" },
      { name: "since", type: "string", description: "Only events after this ISO time" },
      { name: "run", type: "string", description: "Only this run_id or job_id" },
      { name: "timeout", type: "number", description: "With --follow: seconds before giving up (exit 124)" },
    ],
    async run(ctx) {
      const cache = ctx.svc.config.paths.cache
      const file = eventsFile(cache)
      const since = ctx.args.since as string | undefined
      const only = ctx.args.run as string | undefined
      const keep = (e: { ts: string; run_id?: string; job_id?: string }) => (!since || e.ts > since) && (!only || e.run_id === only || e.job_id === only)
      if (ctx.args.follow) {
        const jobs = new Jobs(cache)
        const deadline = ctx.args.timeout ? Date.now() + (ctx.args.timeout as number) * 1000 : Infinity
        let offset = 0
        for (;;) {
          // Read the job before the events: whatever it did before it ended is printed.
          const job = only ? jobs.get(only) : undefined
          const r = readEvents(file, offset)
          offset = r.nextByte
          for (const e of r.events) if (keep(e)) process.stdout.write(`${JSON.stringify(e)}\n`)
          if (job && JOB_FINISHED.includes(job.status)) {
            // The last line is the job itself (with --json, as the envelope);
            // exit 0 only when it ran to the end.
            const end = { ts: new Date().toISOString(), event: "job_finished", origin: job.origin, job_id: job.job_id, run_id: job.run_id, status: job.status, outcome: job.outcome, error: job.error }
            return { data: jobView(job), text: JSON.stringify(end), exitCode: job.status === "done" ? 0 : 2 }
          }
          if (Date.now() > deadline) throw new CliError("timeout", only ? `${only} has not finished` : "timed out", { data: job ? jobView(job) : undefined })
          await new Promise((res) => setTimeout(res, 500))
        }
      }
      const events = readEvents(file).events.filter(keep)
      return { data: events, list: events, text: events.map((e) => JSON.stringify(e)).join("\n") }
    },
  },
)

