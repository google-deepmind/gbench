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

// gbench's catalog, as `python -m gbench.tui.catalog` prints it (that module
// lives in gbench, gbench/tui/catalog.py): the flags its CLI accepts, the
// pillars, every suite with its provenance and what it needs from the
// machine, and the Golden Set tasks.

import type { Capabilities, FlagSpec, Nargs } from "./capabilities.ts"

/** The catalog schema this TUI reads (gbench/tui/catalog.py SCHEMA). */
export const CATALOG_SCHEMA = 1

/** What a suite needs besides an endpoint: http (nothing), linux (bubblewrap), docker (images), special (more than Docker). */
export type SuiteClass = "http" | "linux" | "docker" | "special"

export interface Pillar {
  /** Position as gbench prints it (1-based). */
  index: number
  name: string
  suites: string[]
  /** Suites that run only when named. */
  namedOnly: string[]
}

export interface Suite {
  name: string
  /** Date it was last reconciled with its upstream, e.g. "2026-10-10.2". */
  synced?: string
  /** "pinned" | "date-only" | "unverified". */
  provenance?: string
  /** Sends native tools (a local run needs --tool-call-parser). */
  tools: boolean
  pillar?: string
  inEvalsAll: boolean
  /** Upstream revision, checksum or dataset reference. */
  upstreamRef?: string
  cls: SuiteClass
  /** Its images exist only for linux/amd64. */
  amd64Only: boolean
  /** Graded or simulated with gBench's Gemini cascade: needs GEMINI_API_KEY (gbench.smoke.GEMINI_SUITES). */
  gemini: boolean
  /** A base-model suite scored through /v1/completions (log-probabilities or raw text): gbench's builtin_pt_suites(). */
  completions: boolean
  /** Sends audio: gbench's builtin_audio_suites(). */
  audio: boolean
  /** An agent loop (gbench.smoke.AGENT_SUITES). */
  agent: boolean
}

export interface GoldenTask {
  id: string
  category: string
  description: string
  /** Runs the model's code in gbench's code sandbox. */
  needsLinux: boolean
}

export interface Preset {
  name: string
  description: string
}

export interface Catalog {
  pillars: Pillar[]
  suites: Suite[]
  golden: GoldenTask[]
  presets: Preset[]
}

/** The JSON `python -m gbench.tui.catalog` prints. */
export interface CatalogJson {
  schema: number
  version: string
  flags: { name: string; aliases: string[]; nargs: Nargs; choices: string[] | null; group: string; help: string; hidden?: boolean }[]
  pillars: { index: number; name: string; suites: string[]; named_only: string[] }[]
  suites: { name: string; pillar: string | null; in_evals_all: boolean; tools: boolean; synced: string | null; provenance: string; upstream: string | null; class: SuiteClass; amd64_only: boolean; gemini?: boolean; completions?: boolean; audio?: boolean; agent?: boolean }[]
  golden_tasks: { id: string; category: string; description: string; needs_linux: boolean }[]
  presets: string[]
}

const PRESETS: Record<string, string> = { quick: "reduced scenario set", default: "full scenario set" }

/** Reads the module's JSON; throws on a schema this TUI does not know. */
export function fromJson(j: CatalogJson): { capabilities: Capabilities; catalog: Catalog } {
  if (j.schema !== CATALOG_SCHEMA) throw new Error(`gbench's catalog is schema ${j.schema}; this gbench tui reads schema ${CATALOG_SCHEMA}`)
  const flags: FlagSpec[] = j.flags.map((f) => ({ name: f.name, aliases: f.aliases, choices: f.choices ?? undefined, nargs: f.nargs, group: f.group, help: f.help }))
  return {
    capabilities: { version: j.version, flags },
    catalog: {
      pillars: j.pillars.map((p) => ({ index: p.index, name: p.name, suites: p.suites, namedOnly: p.named_only })),
      suites: j.suites.map((s) => ({
        name: s.name,
        pillar: s.pillar ?? undefined,
        inEvalsAll: s.in_evals_all,
        tools: s.tools,
        synced: s.synced ?? undefined,
        provenance: s.provenance,
        upstreamRef: s.upstream ?? undefined,
        cls: s.class,
        amd64Only: s.amd64_only,
        gemini: s.gemini === true,
        completions: s.completions === true,
        audio: s.audio === true,
        agent: s.agent === true,
      })),
      golden: j.golden_tasks.map((g) => ({ id: g.id, category: g.category, description: g.description, needsLinux: g.needs_linux })),
      presets: j.presets.map((name) => ({ name, description: PRESETS[name] ?? "" })),
    },
  }
}

export function pillarOf(catalog: Catalog, suite: string): string | undefined {
  return catalog.suites.find((s) => s.name === suite)?.pillar
}

/** Short label for a pillar: "CODING & ALGORITHMIC DESIGN" → "coding". */
export function pillarKey(name: string): string {
  // "TOOL USE & AGENTIC WORKFLOWS" is the agentic pillar; "tool" still finds it (findPillar).
  if (/\bagentic\b/i.test(name)) return "agentic"
  return (name.toLowerCase().match(/[a-z]+/) ?? [name.toLowerCase()])[0]
}

/**
 * The pillar a query names: its number (as gbench prints it), its short key
 * ("coding", "math", "agentic", "long", "multimodal", "general") or any substring ("tool").
 */
export function findPillar(cat: Catalog, query: string): Pillar | undefined {
  const q = query.trim().toLowerCase()
  if (!q) return undefined
  if (/^\d+$/.test(q)) return cat.pillars.find((p) => p.index === Number(q))
  return cat.pillars.find((p) => pillarKey(p.name) === q) ?? cat.pillars.find((p) => p.name.toLowerCase().includes(q))
}

/** The suites a pillar runs with `--evals all` (named-only suites are left out). */
export function suitesOfPillar(p: Pillar): string[] {
  return p.suites.filter((s) => !p.namedOnly.includes(s))
}
