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

// gbench tui endpoint add | list | rm | use

import { endpointNameFor } from "../../core/config.ts"
import { autodetectEndpoint } from "../../core/endpoints/autodetect.ts"
import { fetchTransport } from "../../core/endpoints/http.ts"
import { emitEvent } from "../../core/events.ts"
import { CliError } from "../envelope.ts"
import { detectCaller } from "../../core/origin.ts"
import { register } from "../registry.ts"
import { AgentNotAllowedError, agentSettings } from "../../core/agent.ts"
import { endpointView } from "../views.ts"

register(
  {
    name: "endpoint add",
    summary: "Add an endpoint from its URL and model id; provider, tokenizer, quant are detected",
    opts: [
      { name: "url", type: "string", required: true, description: "OpenAI-compatible base URL (…/v1 is added if missing)" },
      { name: "model", type: "string", required: true, description: "Model id the endpoint serves (e.g. lfm3:1.7b-nvfp4)" },
      { name: "name", type: "string", description: "Endpoint name (default: derived from the model)" },
      { name: "tokenizer", type: "string", description: "Override the detected Hugging Face tokenizer" },
      { name: "api-key-env", type: "string", description: "NAME of the env var holding the API key" },
      { name: "trust-remote-code", type: "boolean", description: "Allow gbench to run the tokenizer's Python code (only if you trust the repo)" },
      { name: "use", type: "boolean", default: true, description: "Make it the active endpoint" },
      { name: "verbose", alias: "v", type: "boolean", description: "Show how the tokenizer was chosen" },
    ],
    async run(ctx) {
      const { svc, args } = ctx
      if (args.trustRemoteCode && detectCaller(svc.env).origin === "agent" && !agentSettings(svc.config.settings).trustRemoteCode) {
        throw new AgentNotAllowedError("only the person enables --trust-remote-code: it runs the tokenizer repo's Python", "show the person the repo; they add the endpoint with --trust-remote-code themselves, or allow it in gbench tui: Settings → Agents")
      }
      const taken = svc.config.settings.endpoints.map((e) => e.name)
      // Adding the same URL and model again updates that endpoint instead of making a copy.
      const bare = (u: string) => u.replace(/\/+$/, "").replace(/\/v1$/, "")
      const same = svc.config.settings.endpoints.find((e) => e.model === args.model && bare(e.baseUrl) === bare(args.url as string))
      const name = (args.name as string | undefined) ?? same?.name ?? endpointNameFor(args.model as string, taken)
      const r = await autodetectEndpoint(
        { baseUrl: args.url as string, model: args.model as string, name, apiKeyEnv: args.apiKeyEnv as string | undefined, tokenizer: args.tokenizer as string | undefined },
        { http: fetchTransport, hfToken: svc.env.HF_TOKEN, env: svc.env },
      )
      const endpoint = args.trustRemoteCode ? { ...r.endpoint, tokenizerTrustRemoteCode: true } : r.endpoint
      const data = {
        endpoint: endpointView(endpoint),
        provider: r.provider,
        tokenizer: { repo: r.tokenizer.repo, confidence: r.tokenizer.confidence, source: r.tokenizer.source, remote_code: r.tokenizer.remoteCode ?? false, alternatives: r.tokenizer.alternatives.map((a) => ({ repo: a.repo, verified: a.verified, why: a.why })) },
        problems: r.problems,
        trace: args.verbose ? r.tokenizer.trace : undefined,
      }
      if (!r.served.ok) throw new CliError("endpoint_unreachable", r.problems[0] ?? "endpoint unreachable", { data })
      if (!endpoint.tokenizer) {
        throw new CliError("tokenizer_unresolved", "could not resolve the tokenizer automatically", { hint: "pass --tokenizer <hf-repo> (candidates in data.tokenizer.alternatives)", data })
      }
      await svc.config.upsertEndpoint(endpoint, args.use !== false)
      const caller = detectCaller(svc.env)
      emitEvent(svc.config.paths.cache, { event: "endpoint_added", origin: caller.origin, agent: caller.agent, endpoint: name, model: r.endpoint.model, tokenizer: r.endpoint.tokenizer })
      const lines = [
        `✓ ${name}: ${r.endpoint.model} @ ${r.endpoint.baseUrl}`,
        `  provider   ${r.provider}${r.endpoint.quant ? ` · ${r.endpoint.quant}` : ""}${r.endpoint.capabilities?.length ? ` · ${r.endpoint.capabilities.join(", ")}` : ""}`,
        `  tokenizer  ${r.endpoint.tokenizer} (${r.tokenizer.confidence ?? "manual"}: ${r.tokenizer.source})`,
        ...r.problems.map((p) => `  ⚠ ${p}`),
        ...(args.verbose ? r.tokenizer.trace.map((t) => `    · ${t}`) : []),
      ]
      return { data, text: lines.join("\n") }
    },
  },
  {
    name: "endpoint list",
    summary: "List saved endpoints",
    opts: [],
    async run(ctx) {
      const s = ctx.svc.config.settings
      const items = s.endpoints.map((e) => endpointView(e, s.active ?? ""))
      return { data: items, list: items, text: items.map((e) => `${e.active ? "●" : "○"} ${e.name.padEnd(28)} ${e.model} @ ${e.base_url}  tokenizer ${e.tokenizer ?? "?"}`).join("\n") || "no endpoints" }
    },
  },
  {
    name: "endpoint use",
    summary: "Make an endpoint the active one",
    opts: [{ name: "name", type: "string", positional: true, required: true, description: "Endpoint name" }],
    async run(ctx) {
      const name = ctx.args.name as string
      if (!ctx.svc.config.endpoint(name)) throw new CliError("not_found", `no endpoint named ${name}`)
      await ctx.svc.config.update((s) => {
        s.active = name
      })
      return { data: { active: name }, text: `active endpoint: ${name}` }
    },
  },
  {
    name: "endpoint set",
    summary: "Change an endpoint's settings: reasoning budget and end message, tokenizer, API key variable",
    opts: [
      { name: "name", type: "string", positional: true, required: true, description: "Endpoint name" },
      { name: "reasoning-budget", type: "number", description: "Reasoning tokens per reply when thinking is on (0 = no limit)" },
      { name: "reasoning-end-message", type: "string", description: "Text added when the budget runs out, before the answer (empty = gbench tui's default)" },
      { name: "tokenizer", type: "string", description: "Hugging Face repo id or local directory" },
      { name: "api-key-env", type: "string", description: "NAME of the env var with the API key (never the key)" },
    ],
    async run(ctx) {
      const name = ctx.args.name as string
      const e = ctx.svc.config.endpoint(name)
      if (!e) throw new CliError("not_found", `no endpoint named ${name}`)
      const next = { ...e }
      const budget = ctx.args.reasoningBudget as number | undefined
      if (budget !== undefined) {
        if (!Number.isFinite(budget) || budget < 0) throw new CliError("invalid_args", "--reasoning-budget must be a number of tokens ≥ 0")
        next.reasoningBudget = budget > 0 ? Math.floor(budget) : undefined
      }
      const msg = ctx.args.reasoningEndMessage as string | undefined
      if (msg !== undefined) next.reasoningEndMessage = msg.trim() || undefined
      if (ctx.args.tokenizer !== undefined) Object.assign(next, { tokenizer: (ctx.args.tokenizer as string) || undefined, tokenizerConfidence: "manual", tokenizerSource: "set by hand" })
      if (ctx.args.apiKeyEnv !== undefined) {
        const v = ctx.args.apiKeyEnv as string
        if (v && !/^[A-Za-z_][A-Za-z0-9_]*$/.test(v)) throw new CliError("invalid_args", "--api-key-env takes a variable NAME, not a key")
        next.apiKeyEnv = v || undefined
      }
      await ctx.svc.config.upsertEndpoint(next)
      const data = { name, reasoning_budget: next.reasoningBudget ?? null, reasoning_end_message: next.reasoningEndMessage ?? null, tokenizer: next.tokenizer ?? null, api_key_env: next.apiKeyEnv ?? null }
      return { data, text: `${name}: reasoning budget ${next.reasoningBudget ?? "none"}${next.reasoningEndMessage ? ` · end message "${next.reasoningEndMessage}"` : ""} · tokenizer ${next.tokenizer ?? "-"}` }
    },
  },
  {
    name: "endpoint rm",
    summary: "Remove a saved endpoint",
    opts: [{ name: "name", type: "string", positional: true, required: true, description: "Endpoint name" }],
    async run(ctx) {
      const ok = await ctx.svc.config.removeEndpoint(ctx.args.name as string)
      if (!ok) throw new CliError("not_found", `no endpoint named ${String(ctx.args.name)}`)
      return { data: { removed: ctx.args.name }, text: `removed ${String(ctx.args.name)}` }
    },
  },
)
