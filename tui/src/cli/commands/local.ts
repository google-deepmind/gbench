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

// gbench tui endpoint discover | pull | load | unload | loaded | serve | stop | import-gguf

import { resolve } from "node:path"
import { endpointNameFor } from "../../core/config.ts"
import { autodetectEndpoint, keyHint } from "../../core/endpoints/autodetect.ts"
import { readGguf } from "../../core/endpoints/gguf.ts"
import { fetchTransport } from "../../core/endpoints/http.ts"
import {
  discoverLocal, dockerModelPull, endpointForGguf, lmsLoad, lmsUnload, ollamaKeepAlive, ollamaLoaded, ollamaPull, startLlamaServer, stopLlamaServer,
} from "../../core/endpoints/local.ts"
import { CliError } from "../envelope.ts"
import { register, type Ctx } from "../registry.ts"
import { endpointView } from "../views.ts"

function hostsFor(ctx: Ctx): string[] {
  return ctx.svc.sandbox.inside ? ["host.docker.internal", "127.0.0.1"] : ["127.0.0.1"]
}

function endpointOrThrow(ctx: Ctx, name?: string) {
  const ep = ctx.svc.config.endpoint(name)
  if (!ep) throw new CliError("not_found", name ? `no endpoint named ${name}` : "no endpoint configured", { hint: "gbench tui endpoint list" })
  return ep
}

register(
  {
    name: "endpoint discover",
    summary: "Find local servers (Ollama, LM Studio, llama.cpp, vLLM, SGLang, Docker Model Runner) and what they serve",
    opts: [{ name: "add", type: "list", description: "Add these served model ids as endpoints (tokenizer auto-detected)" }],
    async run(ctx) {
      const found = await discoverLocal(fetchTransport, hostsFor(ctx), ctx.svc.env)
      const added: unknown[] = []
      for (const id of (ctx.args.add as string[] | undefined) ?? []) {
        const srv = found.find((f) => f.models.includes(id))
        if (!srv) throw new CliError("not_found", `${id} is not served by any discovered server`)
        const r = await autodetectEndpoint({ baseUrl: srv.baseUrl, model: id, name: endpointNameFor(id, ctx.svc.config.settings.endpoints.map((e) => e.name)) }, { http: fetchTransport, hfToken: ctx.svc.env.HF_TOKEN, env: ctx.svc.env })
        if (r.endpoint.tokenizer) await ctx.svc.config.upsertEndpoint(r.endpoint)
        added.push({ ...endpointView(r.endpoint), problems: r.problems })
      }
      const data = { servers: found.map((f) => ({ base_url: f.baseUrl, provider: f.provider, models: f.models, needs_api_key: !!f.needsKey, api_key_env: f.apiKeyEnv ?? null })), added }
      const text = found.map((f) => f.needsKey
        ? `● ${"needs API key".padEnd(17)} ${f.baseUrl}\n    ${keyHint(f.baseUrl, undefined, ctx.svc.env)}`
        : `● ${f.provider.padEnd(17)} ${f.baseUrl}${f.apiKeyEnv ? ` (key: $${f.apiKeyEnv})` : ""}\n${f.models.map((m) => `    ${m}`).join("\n")}`).join("\n") || "no local servers found"
      return { data, text }
    },
  },
  {
    name: "endpoint pull",
    summary: "Download a model into Ollama (or Docker Model Runner)",
    opts: [
      { name: "model", type: "string", positional: true, required: true, description: "Model to pull (e.g. lfm3:1.7b-nvfp4)" },
      { name: "url", type: "string", description: "Server URL (default: the active endpoint's)" },
      { name: "docker", type: "boolean", description: "Use docker model pull" },
    ],
    async run(ctx) {
      const model = ctx.args.model as string
      if (ctx.args.docker) {
        await dockerModelPull(model)
        return { data: { pulled: model, via: "docker model" }, text: `pulled ${model}` }
      }
      const url = (ctx.args.url as string | undefined) ?? ctx.svc.config.endpoint()?.baseUrl ?? (ctx.svc.sandbox.inside ? "http://host.docker.internal:11434" : "http://localhost:11434")
      let last = ""
      await ollamaPull(url, model, (p) => {
        const line = p.total ? `${p.status} ${Math.floor(((p.completed ?? 0) / p.total) * 100)}%` : p.status
        if (line !== last && !ctx.json) process.stderr.write(process.stderr.isTTY ? `\r\x1b[2K${line}` : `${line}\n`)
        last = line
      })
      if (!ctx.json && process.stderr.isTTY) process.stderr.write("\n")
      return { data: { pulled: model, via: "ollama", url }, text: `pulled ${model} into ${url}` }
    },
  },
  ...(["load", "unload"] as const).map((verb) => ({
    name: `endpoint ${verb}`,
    summary: verb === "load" ? "Load an endpoint's model into memory (Ollama keep-alive, LM Studio, llama-server)" : "Free an endpoint's model from memory",
    opts: [{ name: "name", type: "string" as const, positional: true, description: "Endpoint (default: active)" }],
    async run(ctx: Ctx) {
      const ep = endpointOrThrow(ctx, ctx.args.name as string | undefined)
      if (ep.provider === "ollama") await ollamaKeepAlive(fetchTransport, ep.baseUrl, ep.model, verb === "load" ? "30m" : 0)
      else if (ep.provider === "lmstudio") await (verb === "load" ? lmsLoad(ep.model, ep.ctx) : lmsUnload(ep.model))
      else if (ep.provider === "llamacpp" && ep.gguf) {
        if (verb === "load") await startLlamaServer(ctx.svc.config.paths.config, ep)
        else stopLlamaServer(ctx.svc.config.paths.config, ep.name)
      } else throw new CliError("invalid_args", `${ep.provider ?? "this"} endpoint cannot be ${verb}ed by gbtui`)
      return { data: { endpoint: ep.name, action: verb, done: true }, text: `${verb}ed ${ep.model}` }
    },
  })),
  {
    name: "endpoint loaded",
    summary: "Models currently loaded in an Ollama server",
    opts: [{ name: "url", type: "string", description: "Server URL (default: the active endpoint's)" }],
    async run(ctx) {
      const url = (ctx.args.url as string | undefined) ?? endpointOrThrow(ctx).baseUrl
      const items = (await ollamaLoaded(fetchTransport, url)).map((m) => ({ name: m.name, size_bytes: m.sizeBytes, vram_bytes: m.vramBytes, until: m.until }))
      return { data: items, list: items, text: items.map((m) => `${m.name}  ${((m.size_bytes ?? 0) / 1024 ** 3).toFixed(2)} GiB  until ${m.until ?? "?"}`).join("\n") || "nothing loaded" }
    },
  },
  {
    name: "endpoint import-gguf",
    summary: "Add a local GGUF file as an endpoint served by llama-server (started on demand)",
    opts: [
      { name: "path", type: "string", positional: true, required: true, description: "GGUF file" },
      { name: "port", type: "number", default: 8081, description: "llama-server port" },
      { name: "name", type: "string", description: "Endpoint name" },
    ],
    async run(ctx) {
      const path = resolve(ctx.args.path as string)
      const g = readGguf(path)
      const name = (ctx.args.name as string | undefined) ?? endpointNameFor(g.name ?? path, ctx.svc.config.settings.endpoints.map((e) => e.name))
      const base = endpointForGguf(g, name, ctx.args.port as number)
      const r = await autodetectEndpoint({ baseUrl: base.baseUrl, model: base.model, name, gguf: path }, { http: fetchTransport, hfToken: ctx.svc.env.HF_TOKEN, env: ctx.svc.env })
      const ep = { ...base, ...r.endpoint, gguf: path, provider: "llamacpp" as const }
      await ctx.svc.config.upsertEndpoint(ep)
      return { data: { endpoint: endpointView(ep), gguf: { name: g.name, architecture: g.architecture, quant: g.quant, context_length: g.contextLength, source_repo: g.sourceRepo }, problems: r.problems }, text: `✓ ${name}: ${g.name ?? path} (${g.architecture} · ${g.quant ?? "?"}) → ${ep.baseUrl}\n  tokenizer ${ep.tokenizer ?? "?"} (${r.tokenizer.source})${r.problems.map((p) => `\n  ⚠ ${p}`).join("")}` }
    },
  },
  ...(["serve", "stop"] as const).map((verb) => ({
    name: `endpoint ${verb}`,
    summary: verb === "serve" ? "Start llama-server for a GGUF endpoint" : "Stop a GGUF endpoint's llama-server",
    opts: [{ name: "name", type: "string" as const, positional: true, description: "Endpoint (default: active)" }],
    async run(ctx: Ctx) {
      const ep = endpointOrThrow(ctx, ctx.args.name as string | undefined)
      if (!ep.gguf) throw new CliError("invalid_args", `${ep.name} is not a GGUF endpoint`)
      if (verb === "stop") return { data: { stopped: stopLlamaServer(ctx.svc.config.paths.config, ep.name) }, text: `stopped ${ep.name}` }
      const st = await startLlamaServer(ctx.svc.config.paths.config, ep, (l) => (ctx.json ? undefined : process.stderr.write(`${l}\n`)))
      return { data: { pid: st.pid, port: st.port, log: st.log }, text: `llama-server pid ${st.pid} on :${st.port}` }
    },
  })),
)
