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

// gbench tui context | doctor | schema | suites

import { listHeartbeats } from "../../core/active.ts"
import { keyHint, listWithKey, needsKey } from "../../core/endpoints/autodetect.ts"
import { fetchTransport } from "../../core/endpoints/http.ts"
import { INSTALL } from "../../gbench/client.ts"
import { CliError, ERROR_CODES, SCHEMA_VERSION } from "../envelope.ts"
import { allCommands, findCommand, register, schemaOf, type Ctx } from "../registry.ts"

async function gbenchState(ctx: Ctx) {
  try {
    const info = await ctx.svc.gbench.load()
    return {
      installed: true as const,
      version: info.capabilities.version,
      bin: info.install.bin,
      flags: info.capabilities.flags.length,
      suites: info.catalog.suites.length,
    }
  } catch (e) {
    const err = e as Error & { hint?: string }
    return { installed: false as const, error: err.message, hint: err.hint }
  }
}

register(
  {
    name: "context",
    summary: "One-shot snapshot for agents: gbench, this machine, endpoints, active runs",
    opts: [],
    output: { type: "object", properties: { gbench: {}, machine: {}, endpoints: {}, active_runs: {}, just_finished: {}, guidance: {} } },
    async run(ctx) {
      const { svc } = ctx
      const [gbench, machine] = await Promise.all([gbenchState(ctx), svc.machine()])
      const beats = listHeartbeats(svc.config.paths.cache)
      const beatView = (h: (typeof beats)[number]) => ({ run_id: h.run_id, job_id: h.job_id, origin: h.origin, kind: h.kind, endpoint: h.endpoint, phase: h.progress.phase, done: h.progress.done, total: h.progress.total, outcome: h.outcome })
      const s = svc.config.settings
      const data = {
        gbtui_contract: SCHEMA_VERSION,
        gbench,
        machine,
        endpoints: s.endpoints.map((e) => ({ name: e.name, base_url: e.baseUrl, model: e.model, tokenizer: e.tokenizer, tokenizer_confidence: e.tokenizerConfidence, provider: e.provider, quant: e.quant, capabilities: e.capabilities, active: e.name === s.active })),
        results_dir: svc.config.resultsDir,
        // A finished run's heartbeat lingers a minute for watchers: it is not active.
        active_runs: beats.filter((h) => !h.finished).map(beatView),
        just_finished: beats.filter((h) => h.finished).map(beatView),
        guidance: [
          "Confirm base_url, model and tokenizer with the user before running.",
          "Plan first: gbench tui plan ... --json, then gbench tui run ... --background --idempotency-key <k> --json.",
          "Cite run_id, scaffold_id and leaderboard_comparable with every score; report gbench's numbers verbatim.",
          "Pass secrets by env var NAME (--api-key-env), never by value.",
        ],
      }
      const lines = [
        `gbench   ${gbench.installed ? `${gbench.version} (${gbench.bin})` : `missing: ${gbench.hint ?? gbench.error}`}`,
        `machine  ${machine.os} ${machine.arch} · bubblewrap ${machine.bwrap.ok ? "✓" : "·"} · docker ${machine.docker.ok ? "✓" : "·"}${machine.sandbox.inside ? ` · inside Docker Sandbox ${machine.sandbox.name ?? ""}` : ""}`,
        `results  ${svc.config.resultsDir}`,
        `endpoints ${s.endpoints.length ? "" : "none (gbench tui endpoint add --url URL --model ID)"}`,
        ...s.endpoints.map((e) => `  ${e.name === s.active ? "●" : "○"} ${e.name}  ${e.model} @ ${e.baseUrl}  tokenizer ${e.tokenizer ?? "?"}`),
      ]
      return { data, text: lines.join("\n") }
    },
  },
  {
    name: "doctor",
    summary: "Check gbench, its contract, this machine and endpoints; exit 1 on problems",
    opts: [{ name: "contract", type: "boolean", description: "Also run gbench --dry-run with a generated argv" }],
    async run(ctx) {
      const checks: { name: string; ok: boolean; detail: string; fix?: string }[] = []
      const g = await gbenchState(ctx)
      checks.push(g.installed
        ? { name: "gbench", ok: true, detail: `${g.version} at ${g.bin}` }
        : { name: "gbench", ok: false, detail: g.error, fix: g.hint ?? INSTALL })
      if (g.installed) {
        checks.push({ name: "catalog", ok: true, detail: `${g.suites} suites, ${g.flags} flags (python -m gbench.tui.catalog)` })
      }
      if (ctx.args.contract && g.installed) {
        const r = await ctx.svc.gbench.dryRun({ endpoint: { baseUrl: "http://127.0.0.1:9/v1", model: "m", tokenizer: "gpt2" }, resultsDir: ctx.svc.config.paths.cache, mode: { kind: "evals", suites: ["gsm8k"], maxOutputTokens: 64, limit: 1 } })
        checks.push({ name: "contract: --dry-run accepts gbtui argv", ok: r.ok, detail: r.ok ? "ok" : r.output.split("\n").slice(-3).join(" ") })
      }
      const m = await ctx.svc.machine(true)
      checks.push({ name: "bubblewrap (code-executing suites)", ok: m.bwrap.ok, detail: m.bwrap.reason })
      checks.push({ name: "docker (image-based suites)", ok: m.docker.ok, detail: m.docker.reason })
      for (const e of ctx.svc.config.settings.endpoints) {
        // With the endpoint's own key, as endpoint add and the runs send it: a server behind a
        // key answers a bare /models with 401, which is not "unreachable".
        const { served } = await listWithKey((u, i) => fetchTransport(u, { ...i, timeoutMs: 4000 }), e.baseUrl, ctx.svc.env, e.apiKeyEnv)
        checks.push(served.ok
          ? { name: `endpoint ${e.name}`, ok: true, detail: `${e.baseUrl} answers` }
          : needsKey(served)
            ? { name: `endpoint ${e.name}`, ok: false, detail: keyHint(e.baseUrl, e.apiKeyEnv, ctx.svc.env), fix: `gbench tui endpoint set ${e.name} --api-key-env <VAR>` }
            : { name: `endpoint ${e.name}`, ok: false, detail: `${e.baseUrl} unreachable` })
        if (!e.tokenizer) checks.push({ name: `tokenizer ${e.name}`, ok: false, detail: "missing", fix: `gbench tui endpoint add --name ${e.name} --url ${e.baseUrl} --model ${e.model}` })
      }
      const critical = checks.filter((c) => !c.ok && (c.name === "gbench" || c.name.startsWith("contract")))
      const text = checks.map((c) => `${c.ok ? "✓" : "✗"} ${c.name.padEnd(36)} ${c.detail}${!c.ok && c.fix ? `\n    fix: ${c.fix}` : ""}`).join("\n")
      return { data: { ok: critical.length === 0, checks }, text, exitCode: critical.length ? 1 : 0 }
    },
  },
  {
    name: "schema",
    summary: "JSON Schemas of commands (input/output) and the error codes",
    opts: [{ name: "command", type: "list", positional: true, description: "Command name (omit for all)" }],
    async run(ctx) {
      const words = (ctx.args.command as string[] | undefined) ?? []
      if (words.length) {
        const found = findCommand(words)
        if (!found) throw new CliError("not_found", `unknown command "${words.join(" ")}"`)
        return { data: schemaOf(found.cmd) }
      }
      return { data: { schema_version: SCHEMA_VERSION, error_codes: ERROR_CODES, exit_codes: { "0": "ok", "1": "verdict failed (gate, golden)", "2": "config, validation or harness error", "124": "timeout" }, commands: allCommands().map(schemaOf) } }
    },
  },
  {
    name: "suites",
    summary: "gbench's catalog: pillars, suites (with what each needs), golden tasks",
    opts: [
      { name: "pillar", type: "string", description: "Filter by pillar name (substring)" },
      { name: "search", alias: "s", type: "string", description: "Filter by suite name (substring)" },
      { name: "explain", type: "string", description: "One suite: what it measures and how it is scored (from gbench's docs/evals)" },
    ],
    async run(ctx) {
      const { plain, suiteDoc } = await import("../../gbench/suite-docs.ts")
      const explain = ctx.args.explain as string | undefined
      if (explain) {
        const d = suiteDoc(explain)
        if (!d) throw new CliError("not_found", `no notes for suite ${explain}`, { hint: "gbench tui suites" })
        const s = await ctx.svc.gbench.load().then((i) => i.catalog.suites.find((x) => x.name === explain), () => undefined)
        const text = [explain, "", plain(d.summary), ...(d.scoring ? ["", `Scoring: ${plain(d.scoring)}`] : []), "", `More: ${d.url}`].join("\n")
        return { data: { ...d, needs: s?.cls, amd64_only: s?.amd64Only, gemini: s?.gemini, completions: s?.completions, audio: s?.audio, agent: s?.agent }, text }
      }
      const { catalog } = await ctx.svc.gbench.load()
      const p = (ctx.args.pillar as string | undefined)?.toLowerCase()
      const q = (ctx.args.search as string | undefined)?.toLowerCase()
      const suites = catalog.suites
        .filter((s) => (!p || s.pillar?.toLowerCase().includes(p)) && (!q || s.name.includes(q)))
        .map((s) => ({ name: s.name, pillar: s.pillar, in_evals_all: s.inEvalsAll, tools: s.tools, provenance: s.provenance, synced: s.synced, needs: s.cls, amd64_only: s.amd64Only, gemini: s.gemini, completions: s.completions, audio: s.audio, agent: s.agent, docs: suiteDoc(s.name)?.url }))
      const text = suites.map((s) => `${s.name.padEnd(26)} ${(s.needs === "http" ? "" : s.needs).padEnd(8)} ${s.tools ? "[tools] " : "        "}${s.pillar ?? ""}${s.in_evals_all ? "" : "  (named only)"}`).join("\n")
      return { data: suites, list: suites, text: `${text}\n\n${suites.length} suites · golden tasks: ${catalog.golden.length} · pillars: ${catalog.pillars.map((x) => x.name).join(" / ")}` }
    },
  },
)
