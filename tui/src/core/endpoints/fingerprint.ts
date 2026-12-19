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

// A model's structural fingerprint: the numbers that identify an architecture
// instance (layers, widths, heads, vocabulary). Read from the serving engine's
// metadata, then compared with a Hugging Face config.json to find the repo
// whose tokenizer matches what the endpoint actually serves.

export interface Fingerprint {
  architecture?: string
  vocabSize?: number
  layers?: number
  hidden?: number
  heads?: number
  kvHeads?: number
  experts?: number
  /** Soft fields: they break ties but never reject a candidate. */
  ffn?: number
  context?: number
  parameters?: number
}

const HARD = ["vocabSize", "layers", "hidden", "heads", "kvHeads", "experts"] as const
const SOFT = ["ffn", "context"] as const

function n(v: unknown): number | undefined {
  return typeof v === "number" && Number.isFinite(v) ? v : undefined
}

/** From GGUF-style metadata (`<arch>.block_count`, ...), as Ollama's /api/show model_info or a GGUF header. */
export function fingerprintFromGguf(info: Record<string, unknown>): Fingerprint {
  const arch = typeof info["general.architecture"] === "string" ? info["general.architecture"] : undefined
  // Hybrid models store some values per layer (0 for layers without attention): use the max.
  const k = (key: string) => {
    const v = arch ? info[`${arch}.${key}`] : undefined
    if (Array.isArray(v)) {
      const nums = v.filter((x): x is number => typeof x === "number" && x > 0)
      return nums.length ? Math.max(...nums) : undefined
    }
    return n(v)
  }
  const tokens = info["tokenizer.ggml.tokens"]
  return {
    architecture: arch,
    vocabSize: k("vocab_size") ?? (Array.isArray(tokens) && tokens.length ? tokens.length : undefined),
    layers: k("block_count"),
    hidden: k("embedding_length"),
    heads: k("attention.head_count"),
    kvHeads: k("attention.head_count_kv"),
    experts: k("expert_count"),
    ffn: k("feed_forward_length") ?? k("expert_feed_forward_length"),
    context: k("context_length"),
    parameters: n(info["general.parameter_count"]),
  }
}

/** From a Hugging Face config.json (top level or text_config for multimodal models). */
export function fingerprintFromHfConfig(config: Record<string, unknown>): Fingerprint[] {
  const views: Record<string, unknown>[] = [config]
  for (const key of ["text_config", "llm_config", "language_config"]) {
    const sub = config[key]
    if (sub && typeof sub === "object" && !Array.isArray(sub)) views.push(sub as Record<string, unknown>)
  }
  return views.map((c) => ({
    architecture: typeof c.model_type === "string" ? c.model_type : undefined,
    vocabSize: n(c.vocab_size) ?? n(c.padded_vocab_size),
    layers: n(c.num_hidden_layers) ?? n(c.n_layer) ?? n(c.num_layers),
    hidden: n(c.hidden_size) ?? n(c.n_embd) ?? n(c.d_model),
    heads: n(c.num_attention_heads) ?? n(c.n_head),
    kvHeads: n(c.num_key_value_heads) ?? n(c.num_kv_heads) ?? n(c.multi_query_group_num),
    experts: n(c.num_experts) ?? n(c.n_routed_experts) ?? n(c.num_local_experts),
    ffn: n(c.intermediate_size) ?? n(c.moe_intermediate_size) ?? n(c.ffn_hidden_size),
    context: n(c.max_position_embeddings) ?? n(c.seq_length) ?? n(c.max_sequence_length),
  }))
}

export interface MatchResult {
  ok: boolean
  /** Evidence: hard fields compared plus positive architecture/context agreement. */
  compared: number
  /** Soft fields that also matched. */
  softMatches: number
  mismatches: string[]
}

/** "qwen4_moe_text" / "Qwen4MoeForCausalLM" → "qwen4moe". */
function archKey(a: string | undefined): string | undefined {
  return a?.toLowerCase().replace(/(forcausallm|forconditionalgeneration|_text|text)$/g, "").replace(/[^a-z0-9]/g, "") || undefined
}

/**
 * Every hard field known on both sides must be equal, and there must be at
 * least three pieces of evidence. The architecture name and the context length
 * only ever count FOR a candidate (engines rename architectures and some
 * override the context), never against it.
 */
export function matchFingerprint(served: Fingerprint, candidate: Fingerprint): MatchResult {
  const mismatches: string[] = []
  let compared = 0
  const sa = archKey(served.architecture)
  if (sa && sa === archKey(candidate.architecture)) compared++
  if (served.context !== undefined && served.context === candidate.context) compared++
  for (const f of HARD) {
    const a = served[f]
    const b = candidate[f]
    if (a === undefined || b === undefined) continue
    compared++
    if (a !== b) mismatches.push(`${f} ${a}≠${b}`)
  }
  let softMatches = 0
  for (const f of SOFT.filter((x) => x !== "context")) {
    const a = served[f]
    const b = candidate[f]
    if (a !== undefined && b !== undefined && a === b) softMatches++
  }
  return { ok: mismatches.length === 0 && compared >= 3, compared, softMatches, mismatches }
}

export function bestMatch(served: Fingerprint, views: Fingerprint[]): MatchResult {
  const results = views.map((v) => matchFingerprint(served, v))
  results.sort((a, b) => Number(b.ok) - Number(a.ok) || b.compared - a.compared || b.softMatches - a.softMatches)
  return results[0] ?? { ok: false, compared: 0, softMatches: 0, mismatches: ["no config"] }
}
