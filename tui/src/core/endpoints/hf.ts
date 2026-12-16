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

// Read-only Hugging Face Hub API client (search, model info, raw files).

import type { Transport } from "./http.ts"

export const HF = "https://huggingface.co"

export interface HfModel {
  id: string
  downloads: number
  gated: boolean
  tags: string[]
  /** base_model edges: relation (quantized|finetune|adapter|merge|plain) → parent ids. */
  parents: { relation: string; id: string }[]
  /** File names when known (model info endpoint). */
  files?: string[]
  pipeline?: string
}

function parseParents(tags: string[]): HfModel["parents"] {
  const out: HfModel["parents"] = []
  for (const t of tags) {
    const m = t.match(/^base_model:(?:(quantized|finetune|adapter|merge):)?(.+)$/)
    if (m?.[2] && !out.some((p) => p.id === m[2] && p.relation === (m[1] ?? "plain"))) out.push({ relation: m[1] ?? "plain", id: m[2] })
  }
  // A plain edge duplicated by a typed one adds nothing.
  return out.filter((p) => p.relation !== "plain" || !out.some((q) => q.id === p.id && q.relation !== "plain"))
}

function toModel(raw: unknown): HfModel | undefined {
  if (!raw || typeof raw !== "object") return undefined
  const r = raw as Record<string, unknown>
  const id = typeof r.id === "string" ? r.id : typeof r.modelId === "string" ? r.modelId : undefined
  if (!id) return undefined
  const tags = Array.isArray(r.tags) ? r.tags.filter((t): t is string => typeof t === "string") : []
  const siblings = Array.isArray(r.siblings)
    ? r.siblings.map((s) => (s && typeof s === "object" ? (s as Record<string, unknown>).rfilename : undefined)).filter((f): f is string => typeof f === "string")
    : undefined
  return {
    id,
    downloads: typeof r.downloads === "number" ? r.downloads : 0,
    gated: r.gated !== undefined && r.gated !== false,
    tags,
    parents: parseParents(tags),
    files: siblings,
    pipeline: typeof r.pipeline_tag === "string" ? r.pipeline_tag : undefined,
  }
}

export class HfClient {
  private readonly http: Transport
  private readonly token?: string
  constructor(http: Transport, token?: string) {
    this.http = http
    this.token = token
  }

  private headers(): Record<string, string> | undefined {
    return this.token ? { Authorization: `Bearer ${this.token}` } : undefined
  }

  async search(query: string, opts: { author?: string; limit?: number } = {}): Promise<HfModel[]> {
    const p = new URLSearchParams({ search: query, sort: "downloads", limit: String(opts.limit ?? 30) })
    if (opts.author) p.set("author", opts.author)
    const res = await this.http(`${HF}/api/models?${p.toString().replace(/\+/g, "%20")}`, { headers: this.headers() })
    return Array.isArray(res.json) ? res.json.map(toModel).filter((m): m is HfModel => !!m) : []
  }

  async model(id: string): Promise<HfModel | undefined> {
    const res = await this.http(`${HF}/api/models/${id}`, { headers: this.headers() })
    return res.status === 200 ? toModel(res.json) : undefined
  }

  async config(id: string): Promise<Record<string, unknown> | undefined> {
    const res = await this.http(`${HF}/${id}/resolve/main/config.json`, { headers: this.headers() })
    return res.status === 200 && res.json && typeof res.json === "object" ? (res.json as Record<string, unknown>) : undefined
  }
}

export function hasTokenizerFiles(files: readonly string[] | undefined): boolean | undefined {
  if (!files) return undefined
  const root = new Set(files.filter((f) => !f.includes("/")))
  return ["tokenizer.json", "tokenizer.model", "tiktoken.model", "vocab.json", "tokenizer_config.json"].some((f) => root.has(f))
}

/** The tokenizer ships Python code: loading it needs trust_remote_code (runs that code). */
export function tokenizerNeedsRemoteCode(files: readonly string[] | undefined): boolean {
  return !!files?.some((f) => /^tokenization_[\w-]+\.py$/.test(f))
}

export function isQuantizedRepo(id: string): boolean {
  return /(-|_)(GGUF|MLX|AWQ|GPTQ|EXL2|EXL3|NVFP4|FP8|INT4|INT8|bnb|[0-9]+bit)\b/i.test(id)
}

export function isBaseRepo(id: string): boolean {
  return /(-|_)Base$/i.test(id)
}
