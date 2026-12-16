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

// What coding agents may do with gbench tui, set by the person (Settings →
// Agents) and applied to every call an agent makes through the CLI. These are
// guard rails for a cooperative agent, not a security boundary: the sandbox or
// VM gbench runs in is the boundary.

import type { RunMode } from "../gbench/argv.ts"
import type { Settings } from "./config.ts"

export type ExportFormat = "jsonl" | "parquet"

export interface AgentSettings {
  /** --eval-limit an agent's eval run gets when it names none (0 = the whole suite). */
  evalLimit: number
  /** Most samples per suite an agent may ask for (0 = no cap). */
  maxEvalLimit: number
  /** Suites agents may run (evals and preflight); empty = every suite. */
  suites: string[]
  /** May agents build grader images (--build-images, provision --yes)? */
  buildImages: boolean
  /** May agents let gBench run a tokenizer's Python code (--trust-remote-code)? */
  trustRemoteCode: boolean
  /** Format of `export` when the agent names none. */
  exportFormat: ExportFormat
}

export function defaultAgentSettings(): AgentSettings {
  return { evalLimit: 20, maxEvalLimit: 0, suites: [], buildImages: false, trustRemoteCode: false, exportFormat: "jsonl" }
}

const nat = (v: unknown, d: number) => (typeof v === "number" && Number.isFinite(v) && v >= 0 ? Math.floor(v) : d)
const strs = (v: unknown) => (Array.isArray(v) ? v.filter((x): x is string => typeof x === "string" && x.trim() !== "").map((x) => x.trim()) : [])

/** The agent settings of a config, with every field valid whatever the file holds. */
export function agentSettings(settings: Pick<Settings, "agent">): AgentSettings {
  const d = defaultAgentSettings()
  const a = (typeof settings.agent === "object" && settings.agent !== null ? settings.agent : {}) as Partial<Record<keyof AgentSettings, unknown>>
  return {
    evalLimit: nat(a.evalLimit, d.evalLimit),
    maxEvalLimit: nat(a.maxEvalLimit, d.maxEvalLimit),
    suites: strs(a.suites),
    buildImages: typeof a.buildImages === "boolean" ? a.buildImages : d.buildImages,
    trustRemoteCode: typeof a.trustRemoteCode === "boolean" ? a.trustRemoteCode : d.trustRemoteCode,
    exportFormat: a.exportFormat === "parquet" || a.exportFormat === "jsonl" ? a.exportFormat : d.exportFormat,
  }
}

export class AgentNotAllowedError extends Error {
  readonly hint: string
  constructor(message: string, hint = "the person can change it in gbench tui: Settings → Agents") {
    super(message)
    this.name = "AgentNotAllowedError"
    this.hint = hint
  }
}

/**
 * An agent's run as the settings allow it: the default --eval-limit when it
 * named none, refused above the cap or outside the allowed suites.
 */
export function guardAgentMode(mode: RunMode, a: AgentSettings): RunMode {
  if (mode.kind !== "evals" && mode.kind !== "preflight") return mode
  if (a.suites.length) {
    const outside = mode.suites.filter((s) => !a.suites.includes(s))
    if (outside.length) throw new AgentNotAllowedError(`agents may run only ${a.suites.join(", ")}; not ${outside.join(", ")}`)
  }
  if (mode.kind === "preflight") return mode
  const asked = mode.limit
  let limit = asked === undefined && a.evalLimit > 0 ? a.evalLimit : asked
  if (a.maxEvalLimit > 0) {
    if (asked !== undefined && asked > a.maxEvalLimit) throw new AgentNotAllowedError(`agents may run at most ${a.maxEvalLimit} samples per suite (asked for ${asked})`)
    // The default never goes past the cap, and "the whole suite" (none, or 0) becomes the cap.
    if (limit === undefined || limit === 0 || limit > a.maxEvalLimit) limit = a.maxEvalLimit
  }
  return limit === mode.limit ? mode : { ...mode, limit }
}
