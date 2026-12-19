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

// "Endpoint URL + model id, nothing else": detects the serving engine, checks
// the model is served, reads its fingerprint and resolves the tokenizer.

import type { Endpoint, Provider } from "../config.ts"
import { fingerprintFromGguf, type Fingerprint } from "./fingerprint.ts"
import { readGguf } from "./gguf.ts"
import { HfClient } from "./hf.ts"
import type { Transport } from "./http.ts"
import { parseOllamaTag, resolveTokenizer, type ModelHints, type TokenizerResolution } from "./tokenizer-resolve.ts"

/** Normalises a base URL the way gbench does: no trailing slash, ends in /v1. */
export function normalizeBaseUrl(url: string): string {
  let u = url.trim().replace(/\/+$/, "")
  if (!/^https?:\/\//i.test(u)) u = `http://${u}`
  if (!/\/v1$/.test(u)) u = `${u}/v1`
  return u
}

/** Server root (without /v1) for engine-specific APIs. */
export function serverRoot(baseUrl: string): string {
  return normalizeBaseUrl(baseUrl).replace(/\/v1$/, "")
}

export interface ServedModels {
  ok: boolean
  ids: string[]
  error?: string
  /** HTTP status of /v1/models (0 when the server did not answer). */
  status?: number
  /** Raw /v1/models entries (root/owned_by help identify vLLM/SGLang). */
  raw: Record<string, unknown>[]
}

/**
 * The one variable gbtui falls back to when an endpoint asks for a key and the
 * endpoint names none: the convention of OpenAI clients, and the key gbench sends.
 */
export const DEFAULT_KEY_ENV = "OPENAI_API_KEY"

/** The server refused the request for lack of a (valid) API key. */
export function needsKey(s: Pick<ServedModels, "status">): boolean {
  return s.status === 401 || s.status === 403
}

/** What to tell the person when a server asks for a key gbtui does not have. */
export function keyHint(baseUrl: string, apiKeyEnv: string | undefined, env: NodeJS.ProcessEnv | undefined): string {
  const name = apiKeyEnv ?? DEFAULT_KEY_ENV
  if (env?.[name]) return `${baseUrl} rejected the key in $${name} (HTTP 401/403): check its value`
  return `${baseUrl} needs an API key: start it as ${name}=<key> gbench tui (sent as Bearer only to endpoints that ask for one)`
}

/**
 * Lists the served models, with the endpoint's own key when it names one. A
 * server that answers 401/403 without a key is asked again with
 * $OPENAI_API_KEY; `apiKeyEnv` says which variable worked (if any).
 */
export async function listWithKey(http: Transport, baseUrl: string, env: NodeJS.ProcessEnv | undefined, apiKeyEnv?: string): Promise<{ served: ServedModels; apiKeyEnv?: string }> {
  const own = apiKeyEnv ? env?.[apiKeyEnv] : undefined
  const served = await listServedModels(http, baseUrl, own)
  if (apiKeyEnv || !needsKey(served)) return { served, apiKeyEnv }
  const fallback = env?.[DEFAULT_KEY_ENV]
  if (!fallback) return { served }
  const again = await listServedModels(http, baseUrl, fallback)
  return again.ok ? { served: again, apiKeyEnv: DEFAULT_KEY_ENV } : { served: again }
}

export async function listServedModels(http: Transport, baseUrl: string, apiKey?: string): Promise<ServedModels> {
  const res = await http(`${normalizeBaseUrl(baseUrl)}/models`, { headers: apiKey ? { Authorization: `Bearer ${apiKey}` } : undefined, timeoutMs: 8000 })
  if (res.status !== 200) {
    return { ok: false, ids: [], raw: [], status: res.status, error: res.status === 0 ? res.text : `HTTP ${res.status}: ${res.text.slice(0, 200)}` }
  }
  const data = res.json && typeof res.json === "object" ? (res.json as Record<string, unknown>).data : undefined
  const raw = Array.isArray(data) ? data.filter((d): d is Record<string, unknown> => !!d && typeof d === "object") : []
  return { ok: true, ids: raw.map((d) => String(d.id ?? "")).filter(Boolean), raw, status: res.status }
}

export async function detectProvider(http: Transport, baseUrl: string, served?: ServedModels): Promise<Provider> {
  const root = serverRoot(baseUrl)
  const ollama = await http(`${root}/api/version`, { timeoutMs: 3000 })
  if (ollama.status === 200 && ollama.json && typeof (ollama.json as Record<string, unknown>).version === "string") return "ollama"
  const lms = await http(`${root}/api/v0/models`, { timeoutMs: 3000 })
  if (lms.status === 200 && lms.json && Array.isArray((lms.json as Record<string, unknown>).data)) return "lmstudio"
  const props = await http(`${root}/props`, { timeoutMs: 3000 })
  if (props.status === 200 && props.json && typeof props.json === "object" && "default_generation_settings" in (props.json as object)) return "llamacpp"
  const owned = served?.raw.map((r) => String(r.owned_by ?? "")) ?? []
  if (owned.includes("vllm")) return "vllm"
  if (owned.includes("sglang")) return "sglang"
  if (/:12434\b|\/engines(\/[^/]+)?\/v1$/.test(baseUrl) || owned.includes("docker")) return "docker-model"
  return "openai-compatible"
}

export interface ModelFacts {
  hints: ModelHints
  quant?: string
  capabilities: string[]
  contextLength?: number
  parameterCount?: number
}

function s(v: unknown): string | undefined {
  return typeof v === "string" && v ? v : undefined
}

/** Ollama /api/show → fingerprint, quant, capabilities, repo hints. */
export async function ollamaFacts(http: Transport, baseUrl: string, model: string): Promise<ModelFacts | undefined> {
  const res = await http(`${serverRoot(baseUrl)}/api/show`, { body: JSON.stringify({ model }), headers: { "Content-Type": "application/json" }, timeoutMs: 10_000 })
  if (res.status !== 200 || !res.json || typeof res.json !== "object") return undefined
  const show = res.json as Record<string, unknown>
  const info = (show.model_info && typeof show.model_info === "object" ? show.model_info : {}) as Record<string, unknown>
  const details = (show.details && typeof show.details === "object" ? show.details : {}) as Record<string, unknown>
  const fp: Fingerprint = fingerprintFromGguf(info)
  const tag = parseOllamaTag(model)
  const repoHints: string[] = []
  for (const [k, v] of Object.entries(info)) {
    if (/^general\.(base_model\.\d+\.repo_url|source\.(url|huggingface\.repository))$/.test(k) && typeof v === "string") repoHints.push(v)
  }
  const capabilities = Array.isArray(show.capabilities) ? show.capabilities.filter((c): c is string => typeof c === "string") : []
  const template = s(show.template) ?? ""
  return {
    hints: {
      servedId: model,
      fingerprint: fp,
      family: s(details.family) ?? fp.architecture ?? tag.family,
      size: s(info["general.size_label"]) ?? s(details.parameter_size) ?? tag.size,
      organization: s(info["general.organization"]),
      basename: s(info["general.basename"]),
      repoHints,
      chat: capabilities.includes("tools") || capabilities.includes("thinking") || /\.Messages|messages|<\|im_start\|>/.test(template) || !!s(show.renderer),
    },
    quant: s(details.quantization_level),
    capabilities,
    contextLength: fp.context,
    parameterCount: fp.parameters,
  }
}

/** A local GGUF file: everything comes from its header. */
export function ggufFacts(path: string, servedId: string): ModelFacts {
  const g = readGguf(path)
  const fp = fingerprintFromGguf(g.metadata)
  return {
    hints: {
      servedId,
      fingerprint: fp,
      family: g.architecture,
      size: typeof g.metadata["general.size_label"] === "string" ? (g.metadata["general.size_label"] as string) : undefined,
      organization: typeof g.metadata["general.organization"] === "string" ? (g.metadata["general.organization"] as string) : undefined,
      basename: typeof g.metadata["general.basename"] === "string" ? (g.metadata["general.basename"] as string) : undefined,
      repoHints: g.sourceRepo ? [g.sourceRepo] : [],
      chat: true,
    },
    quant: g.quant,
    capabilities: [],
    contextLength: g.contextLength,
  }
}

/** Docker Model Runner: GET <host>/models exposes the GGUF metadata (as strings). */
export async function dockerModelFacts(http: Transport, baseUrl: string, model: string): Promise<ModelFacts | undefined> {
  const host = normalizeBaseUrl(baseUrl).replace(/\/engines(\/[^/]+)?\/v1$/, "").replace(/\/v1$/, "")
  const res = await http(`${host}/models`, { timeoutMs: 8000 })
  if (res.status !== 200 || !Array.isArray(res.json)) return undefined
  const entry = (res.json as Record<string, unknown>[]).find((m) => Array.isArray(m.tags) && (m.tags as string[]).some((t) => t === model || t.endsWith(`/${model}`) || model.endsWith(t)))
  const cfg = entry?.config && typeof entry.config === "object" ? (entry.config as Record<string, unknown>) : undefined
  const raw = cfg?.gguf && typeof cfg.gguf === "object" ? (cfg.gguf as Record<string, unknown>) : undefined
  if (!raw) return undefined
  // Strings → numbers; "0, 0, 4, …" → per-layer arrays.
  const info: Record<string, unknown> = {}
  for (const [k, v] of Object.entries(raw)) {
    if (typeof v !== "string") info[k] = v
    else if (/^-?\d+(\.\d+)?$/.test(v.trim())) info[k] = Number(v)
    else if (/^-?\d+(\.\d+)?(,\s*-?\d+(\.\d+)?)+$/.test(v.trim())) info[k] = v.split(",").map((x) => Number(x.trim()))
    else info[k] = v
  }
  const fp = fingerprintFromGguf(info)
  const repoHints = Object.entries(info).filter(([k, v]) => /^general\.(base_model\.\d+\.repo_url|source\.(url|huggingface\.repository))$/.test(k) && typeof v === "string").map(([, v]) => v as string)
  return {
    hints: {
      servedId: model,
      fingerprint: fp,
      family: fp.architecture,
      size: typeof info["general.size_label"] === "string" ? (info["general.size_label"] as string) : undefined,
      basename: typeof info["general.basename"] === "string" ? (info["general.basename"] as string) : undefined,
      repoHints,
      chat: true,
    },
    quant: typeof cfg?.quantization === "string" ? (cfg.quantization as string).replace(/^MOSTLY_/, "") : undefined,
    capabilities: [],
    contextLength: typeof cfg?.context_size === "number" ? (cfg.context_size as number) : fp.context,
  }
}

/** Generic engines: only the id is known. */
export function genericFacts(model: string): ModelFacts {
  const tag = parseOllamaTag(model)
  return {
    hints: { servedId: model, fingerprint: {}, family: tag.family, size: tag.size, repoHints: [], chat: true },
    capabilities: [],
  }
}

export interface DetectResult {
  endpoint: Endpoint
  provider: Provider
  served: ServedModels
  facts: ModelFacts
  tokenizer: TokenizerResolution
  problems: string[]
}

export async function autodetectEndpoint(
  input: { baseUrl: string; model: string; name: string; apiKeyEnv?: string; tokenizer?: string; gguf?: string },
  deps: { http: Transport; hfToken?: string; env?: NodeJS.ProcessEnv },
): Promise<DetectResult> {
  const problems: string[] = []
  const baseUrl = normalizeBaseUrl(input.baseUrl)
  // A local GGUF is described by its own header; its server may not be running yet.
  const listed = input.gguf ? { served: { ok: true, ids: [input.model], raw: [] } as ServedModels, apiKeyEnv: input.apiKeyEnv } : await listWithKey(deps.http, baseUrl, deps.env, input.apiKeyEnv)
  const served = listed.served
  const apiKeyEnv = listed.apiKeyEnv
  if (!served.ok) problems.push(needsKey(served) ? keyHint(baseUrl, input.apiKeyEnv, deps.env) : `cannot list models at ${baseUrl}: ${served.error}`)
  else if (!served.ids.includes(input.model)) problems.push(`${input.model} is not served by ${baseUrl} (it serves: ${served.ids.slice(0, 6).join(", ")}${served.ids.length > 6 ? ", …" : ""})`)
  const provider: Provider = input.gguf ? "llamacpp" : served.ok ? await detectProvider(deps.http, baseUrl, served) : "openai-compatible"
  const facts = input.gguf
    ? ggufFacts(input.gguf, input.model)
    : (provider === "ollama" ? await ollamaFacts(deps.http, baseUrl, input.model)
      : provider === "docker-model" ? await dockerModelFacts(deps.http, baseUrl, input.model)
      : undefined) ?? genericFacts(input.model)
  // vLLM/SGLang usually serve the HF id itself (root).
  const root = served.raw.find((r) => r.id === input.model)?.root
  if (typeof root === "string") facts.hints.repoHints.push(root)

  const tokenizer: TokenizerResolution = input.tokenizer
    ? { repo: input.tokenizer, confidence: "exact", source: "given by the user", alternatives: [], trace: [] }
    : await resolveTokenizer(facts.hints, new HfClient(deps.http, deps.hfToken), { hasToken: !!deps.hfToken })
  if (!tokenizer.repo) problems.push("could not resolve the tokenizer automatically; pick one of the candidates or pass --tokenizer")
  if (tokenizer.remoteCode) {
    problems.push(`${tokenizer.repo}'s tokenizer ships Python code (tokenization_*.py); gbench can only load it with --tokenizer-trust-remote-code, which runs that code. Enable it explicitly if you trust the repo.`)
  }

  const endpoint: Endpoint = {
    name: input.name,
    baseUrl,
    model: input.model,
    tokenizer: tokenizer.repo,
    tokenizerSource: tokenizer.source,
    tokenizerConfidence: input.tokenizer ? "manual" : tokenizer.confidence,
    provider,
    quant: facts.quant,
    capabilities: facts.capabilities,
    contextLength: facts.contextLength,
    parameterCount: facts.parameterCount,
    hfRepo: tokenizer.repo,
    apiKeyEnv,
    ...(input.gguf ? { gguf: input.gguf, ctx: Math.min(facts.contextLength ?? 16384, 32768), parallel: 2 } : {}),
  }
  return { endpoint, provider, served, facts, tokenizer, problems }
}
