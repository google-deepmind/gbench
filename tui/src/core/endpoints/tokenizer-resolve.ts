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

// Resolves the Hugging Face tokenizer repo for a served model, so the user only
// types an endpoint URL and a model id. gbench needs --tokenizer for remote
// endpoints; picking the wrong one silently skews prompts and token counts, so
// a candidate is only accepted when its config.json matches the served model's
// structural fingerprint.
//
//   1. direct hints: the id is already a repo, or the metadata names one
//   2. search Hugging Face by family / basename / size
//   3. collapse quantized, fine-tuned and adapter repos onto their base_model
//      root (fine-tunes share the fingerprint, so structure alone cannot pick)
//   4. verify roots against the fingerprint; prefer the instruct model when
//      the endpoint serves chat, then the most-referenced, most-downloaded root

import { bestMatch, fingerprintFromHfConfig, type Fingerprint } from "./fingerprint.ts"
import { hasTokenizerFiles, HfClient, isBaseRepo, isQuantizedRepo, tokenizerNeedsRemoteCode, type HfModel } from "./hf.ts"

export interface ModelHints {
  /** Id the endpoint serves, e.g. "lfm3:1.7b-nvfp4" or "hf.co/org/X-GGUF:Q8_0". */
  servedId: string
  fingerprint: Fingerprint
  /** Family / architecture name (e.g. "lfm3"). */
  family?: string
  /** Size label (e.g. "1.7B"). */
  size?: string
  organization?: string
  basename?: string
  /** Repos the metadata names directly (general.base_model.*.repo_url, ...). */
  repoHints: string[]
  /** The endpoint serves chat (template, tools, thinking). */
  chat: boolean
}

export interface TokenizerCandidate {
  repo: string
  downloads: number
  /** How many searched repos point to this one through base_model. */
  references: number
  verified: boolean
  base: boolean
  gated: boolean
  /** Loading this tokenizer runs Python code from the repo (needs explicit consent). */
  remoteCode: boolean
  why: string
}

export interface TokenizerResolution {
  repo?: string
  confidence?: "exact" | "fingerprint" | "heuristic"
  /** The chosen tokenizer needs --tokenizer-trust-remote-code; never enabled automatically. */
  remoteCode?: boolean
  source: string
  alternatives: TokenizerCandidate[]
  /** Human-readable trace of the decision (shown in `gbench tui endpoint add --verbose`). */
  trace: string[]
}

const HF_ID = /^[A-Za-z0-9][\w.-]*\/[\w.-]+$/

/** "hf.co/org/X-GGUF:Q8_0" → "org/X-GGUF"; "org/name" stays; tags are dropped. */
export function repoFromServedId(id: string): string | undefined {
  const clean = id.replace(/^(https?:\/\/)?(huggingface\.co|hf\.co)\//, "").replace(/:[^/]*$/, "")
  return HF_ID.test(clean) ? clean : undefined
}

/** "lfm3:1.7b-nvfp4" → { family: "lfm3", size: "1.7B" }; "qwen4:35b-a3b-nvfp4" → size "35b-a3b". */
export function parseOllamaTag(id: string): { family?: string; size?: string } {
  const [name, tag] = id.split(":")
  const moe = tag?.match(/(\d+(?:\.\d+)?[bB]-[aA]\d+(?:\.\d+)?[bB])/)?.[1]
  const size = tag?.match(/(\d+(?:\.\d+)?)\s*[bB]\b/)?.[1]
  const fam = name?.split("/").pop()
  return { family: fam || undefined, size: moe ?? (size ? `${size}B` : undefined) }
}

/** Words of the served id that also appear in a repo id (tie-breaker). */
export function nameAffinity(servedId: string, repo: string): number {
  const words = servedId.toLowerCase().replace(/^hf\.co\//, "").split(/[^a-z0-9.]+/).filter((w) => w.length > 1 && !/^(q\d|nvfp4|fp8|fp16|bf16|gguf|mlx|latest|instruct|it)/.test(w))
  const r = repo.toLowerCase()
  return words.filter((w) => r.includes(w)).length
}

export async function resolveTokenizer(hints: ModelHints, hf: HfClient, opts: { hasToken?: boolean } = {}): Promise<TokenizerResolution> {
  const trace: string[] = []
  const models = new Map<string, HfModel>()
  const remember = (m: HfModel | undefined) => {
    if (m && !models.has(m.id)) models.set(m.id, m)
    return m
  }

  // 1. Direct hints.
  const direct = [repoFromServedId(hints.servedId), ...hints.repoHints.map(repoFromServedId)].filter((r): r is string => !!r)
  for (const repo of new Set(direct)) {
    const m = remember(await hf.model(repo))
    trace.push(m ? `hint ${repo}: found` : `hint ${repo}: not on the Hub`)
    // A quantized hint (GGUF/MLX) has no usable config; climb to its parent.
    for (const p of m?.parents ?? []) remember(await hf.model(p.id))
  }

  // 2. Search.
  const queries = new Set<string>()
  const tag = parseOllamaTag(hints.servedId)
  const fam = hints.basename ?? hints.family
  if (tag.family && tag.size && !repoFromServedId(hints.servedId)) queries.add(`${tag.family} ${tag.size}`)
  if (fam && hints.size) queries.add(`${fam} ${hints.size}`)
  if (tag.family && !repoFromServedId(hints.servedId)) queries.add(tag.family)
  if (fam) queries.add(fam)
  for (const q of queries) {
    const found = await hf.search(q, { author: undefined, limit: 30 })
    trace.push(`search "${q}": ${found.length} repos`)
    for (const m of found) remember(m)
    if (found.length >= 5) break
  }

  // 3. Collapse onto base_model roots (quantized and fine-tuned repos point to their parent).
  const refs = new Map<string, number>()
  for (const m of models.values()) {
    for (const p of m.parents) refs.set(p.id, (refs.get(p.id) ?? 0) + 1)
  }
  const rootOf = (id: string, seen = new Set<string>()): string => {
    const m = models.get(id)
    const parent = m?.parents.find((p) => p.relation === "quantized") ?? m?.parents.find((p) => p.relation !== "finetune" && p.relation !== "adapter" && p.relation !== "merge")
    if (!parent || seen.has(parent.id)) return id
    seen.add(id)
    return rootOf(parent.id, seen)
  }
  const roots = new Set<string>()
  for (const id of models.keys()) {
    const r = rootOf(id)
    if (!isQuantizedRepo(r)) roots.add(r)
  }
  // Parents named only by tags may not have been fetched yet.
  for (const id of [...refs.keys()]) if (!isQuantizedRepo(id)) roots.add(id)

  // Keep the family's own repos: a fine-tune whose parent is also a candidate is not a root.
  const familyRoots = [...roots].filter((id) => {
    const m = models.get(id)
    return !m?.parents.some((p) => (p.relation === "finetune" || p.relation === "adapter" || p.relation === "merge") && roots.has(p.id) && (refs.get(p.id) ?? 0) > (refs.get(id) ?? 0))
  })
  trace.push(`roots: ${familyRoots.join(", ") || "none"}`)

  // 4. Verify against the fingerprint (most-referenced first, bounded).
  const ranked = familyRoots
    .map((id) => ({ id, refs: refs.get(id) ?? 0, downloads: models.get(id)?.downloads ?? 0 }))
    .sort((a, b) => b.refs - a.refs || b.downloads - a.downloads)
    .slice(0, 8)
  const candidates: TokenizerCandidate[] = []
  const unverifiable = new Set<string>()
  for (const r of ranked) {
    const info = models.get(r.id)?.files ? models.get(r.id) : remember(await hf.model(r.id)) ?? models.get(r.id)
    const config = await hf.config(r.id)
    const match = config ? bestMatch(hints.fingerprint, fingerprintFromHfConfig(config)) : undefined
    const tokenizer = hasTokenizerFiles(info?.files)
    const verified = !!match?.ok && tokenizer !== false
    if (match && !match.ok && match.compared === 0 && match.mismatches.length === 0) unverifiable.add(r.id)
    const why = !config ? "no config.json" : !match?.ok ? `fingerprint ${match?.mismatches.join(", ") || `only ${match?.compared} fields comparable`}` : tokenizer === false ? "no tokenizer files" : `fingerprint matches (${match.compared} fields)`
    trace.push(`${r.id}: ${why}`)
    candidates.push({ repo: r.id, downloads: r.downloads, references: r.refs, verified, base: isBaseRepo(r.id), gated: info?.gated ?? false, remoteCode: tokenizerNeedsRemoteCode(info?.files), why })
  }

  const usable = candidates.filter((c) => c.verified && (!c.gated || opts.hasToken))
  usable.sort((a, b) =>
    Number(hints.chat && a.base) - Number(hints.chat && b.base) || // instruct before -Base for chat endpoints
    b.references - a.references ||
    nameAffinity(hints.servedId, b.repo) - nameAffinity(hints.servedId, a.repo) ||
    b.downloads - a.downloads)
  let pick: TokenizerCandidate | undefined = usable[0]
  let named = false
  if (!pick) {
    // The served id names a Hub repo, and the endpoint reports nothing to check it
    // against (no vocab size, layers…: 0 comparable fields, which is not a mismatch).
    // The repo the server names is then the answer, through its quantization parent.
    const roots = new Set(direct.flatMap((d) => [rootOf(d), d]))
    pick = candidates.find((c) => roots.has(c.repo) && unverifiable.has(c.repo) && c.why !== "no tokenizer files" && (!c.gated || opts.hasToken))
    if (!pick) {
      for (const d of direct) {
        const info = models.get(d)
        if (info && hasTokenizerFiles(info.files) && !(info.gated && !opts.hasToken)) {
          pick = { repo: d, downloads: info.downloads ?? 0, references: 0, verified: false, base: isBaseRepo(d), gated: info.gated ?? false, remoteCode: tokenizerNeedsRemoteCode(info.files), why: "the served id names it" }
          break
        }
      }
    }
    if (!pick) return { source: "none", alternatives: candidates, trace }
    named = true
    trace.push(`${pick.repo}: the served id names it and the endpoint reports no fingerprint`)
  }
  const alternatives = candidates.filter((c) => c.repo !== pick?.repo)
  if (named) {
    return { repo: pick.repo, confidence: "exact", remoteCode: pick.remoteCode, source: "the served id names the repo (the endpoint reports no fingerprint to check)", alternatives, trace }
  }
  const directHit = direct.some((d) => d === pick.repo || rootOf(d) === pick.repo)
  return {
    repo: pick.repo,
    confidence: directHit ? "exact" : "fingerprint",
    remoteCode: pick.remoteCode,
    source: directHit ? "metadata names the repo" : `fingerprint match among ${candidates.length} candidates`,
    alternatives,
    trace,
  }
}
