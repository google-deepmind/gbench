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

// Builds the gbench argv for a run. Strict on write: every flag is checked
// against the installed gbench's --help before it is emitted, so a gbench
// update that renames or drops a flag fails with a precise, typed error
// instead of an opaque argparse exit.

import { findFlag, type Capabilities } from "./capabilities.ts"

export interface EndpointSpec {
  /** OpenAI-compatible base URL; gbench normalises it to end in /v1. */
  baseUrl: string
  /** Id the endpoint serves (e.g. an Ollama tag). */
  model: string
  servedModelId?: string
  /** Hugging Face repo id or local directory; required by gbench for remote endpoints. */
  tokenizer?: string
  tokenizerTrustRemoteCode?: boolean
}

export interface EvalsMode {
  kind: "evals"
  suites: string[]
  maxOutputTokens: number
  limit?: number
  concurrency?: number
  sandboxes?: number
  parallelSuites?: number
  suiteTimeout?: number
  shard?: string
  thinking?: boolean
  temperature?: number
  attemptCount?: number
  nShot?: number
  categories?: string
  pluginDirs?: string[]
  customJsonl?: string
}

export interface GoldenMode {
  kind: "golden"
  tasks?: string[]
}

export interface QualityMode {
  kind: "quality"
  scenarios?: string[]
}

export interface PerformanceMode {
  kind: "performance"
  profile: "personal" | "serving" | "stress" | "full"
  preset?: string
  campaigns?: string[]
  batchSizes?: number[]
  textOnly?: boolean
  thinking?: boolean
}

export interface PreflightMode {
  kind: "preflight"
  suites: string[]
  maxOutputTokens: number
}

export type RunMode = EvalsMode | GoldenMode | QualityMode | PerformanceMode | PreflightMode

export interface RunSpec {
  endpoint: EndpointSpec
  mode: RunMode
  resultsDir: string
  tags?: Record<string, string>
  skipExisting?: boolean
  dryRun?: boolean
  timeout?: number
}

export class UnsupportedFlagError extends Error {
  readonly flag: string
  readonly version: string
  constructor(flag: string, version: string) {
    super(`gbench ${version} does not support ${flag}`)
    this.name = "UnsupportedFlagError"
    this.flag = flag
    this.version = version
  }
}

export class InvalidSpecError extends Error {
  constructor(message: string) {
    super(message)
    this.name = "InvalidSpecError"
  }
}

class ArgvBuilder {
  readonly argv: string[] = []
  private readonly caps: Capabilities
  constructor(caps: Capabilities) {
    this.caps = caps
  }

  private check(flag: string): string {
    const spec = findFlag(this.caps, flag)
    if (!spec) throw new UnsupportedFlagError(flag, this.caps.version)
    return spec.name
  }

  bool(flag: string, on: boolean | undefined): this {
    if (on) this.argv.push(this.check(flag))
    return this
  }

  one(flag: string, value: string | number | undefined): this {
    if (value === undefined || value === "") return this
    const name = this.check(flag)
    const v = String(value)
    // `--flag=value` keeps values that start with "-" from being read as flags.
    this.argv.push(v.startsWith("-") ? `${name}=${v}` : name, ...(v.startsWith("-") ? [] : [v]))
    return this
  }

  many(flag: string, values: readonly (string | number)[] | undefined): this {
    if (!values || values.length === 0) return this
    this.argv.push(this.check(flag), ...values.map(String))
    return this
  }
}

/** Tag values gbench accepts as `key:value` without surprises. */
export function cleanTag(value: string): string {
  return value.replace(/[^A-Za-z0-9_./-]+/g, "-")
}

export function buildArgv(spec: RunSpec, caps: Capabilities): string[] {
  const { endpoint, mode } = spec
  if (!endpoint.baseUrl) throw new InvalidSpecError("endpoint.baseUrl is required")
  if (!endpoint.tokenizer) {
    throw new InvalidSpecError("a tokenizer is required for a remote endpoint (gbench --tokenizer)")
  }
  const b = new ArgvBuilder(caps)
  b.one("--remote-endpoint", endpoint.baseUrl)
    .many("--models", endpoint.model ? [endpoint.model] : undefined)
    .one("--served-model-id", endpoint.servedModelId)
    .one("--tokenizer", endpoint.tokenizer)
    .bool("--tokenizer-trust-remote-code", endpoint.tokenizerTrustRemoteCode)
    .one("--results-dir", spec.resultsDir)

  const tags = Object.entries(spec.tags ?? {}).map(([k, v]) => `${cleanTag(k)}:${cleanTag(v)}`)
  b.many("--tags", tags)

  switch (mode.kind) {
    case "evals": {
      if (mode.suites.length === 0) throw new InvalidSpecError("select at least one eval suite")
      if (!(mode.maxOutputTokens > 0)) throw new InvalidSpecError("maxOutputTokens is required for eval runs")
      // gbench refuses this pair: its suite pool joins one unsharded result per suite.
      if (mode.shard && mode.parallelSuites) throw new InvalidSpecError("--shard cannot be combined with --parallel-suites (gbench's suite pool joins one unsharded result per suite): run the shards as separate runs and join them with --merge, or leave Suites at once empty")
      b.bool("--evals-only", true)
        .many("--evals", mode.suites)
        .one("--max-output-tokens", mode.maxOutputTokens)
        .one("--eval-limit", mode.limit)
        .one("--eval-concurrency", mode.concurrency)
        .one("--sandboxes", mode.sandboxes)
        .one("--parallel-suites", mode.parallelSuites)
        .one("--suite-timeout", mode.suiteTimeout)
        .one("--shard", mode.shard)
        .bool("--eval-thinking", mode.thinking)
        .one("--temperature", mode.temperature)
        .one("--attempt-count", mode.attemptCount)
        .one("--eval-n-shot", mode.nShot)
        .one("--eval-categories", mode.categories)
        .many("--eval-plugins-dir", mode.pluginDirs)
        .one("--eval-custom-jsonl", mode.customJsonl)
      break
    }
    case "preflight": {
      if (!(mode.maxOutputTokens > 0)) throw new InvalidSpecError("maxOutputTokens is required for a preflight")
      b.bool("--evals-only", true)
        .many("--evals", mode.suites.length ? mode.suites : ["all"])
        .one("--max-output-tokens", mode.maxOutputTokens)
        .bool("--preflight", true)
      break
    }
    case "golden":
      b.bool("--golden-only", true).many("--golden-tasks", mode.tasks)
      break
    case "quality":
      b.bool("--quality-only", true).many("--scenarios", mode.scenarios)
      break
    case "performance": {
      if (mode.profile === "personal") {
        b.bool("--personal", true).bool("--text-only", mode.textOnly)
      } else {
        b.bool("--serving-only", mode.profile === "serving")
          .bool("--stress-test", mode.profile === "stress")
          .one("--preset", mode.preset)
          .many("--campaign", mode.campaigns)
          .many("--batch-sizes", mode.batchSizes)
          .bool("--text-only", mode.textOnly)
      }
      b.bool("--eval-thinking", mode.thinking)
      break
    }
  }
  b.bool("--skip-existing", spec.skipExisting)
    .one("--timeout", spec.timeout)
    .bool("--dry-run", spec.dryRun)
  return b.argv
}

/** Shell-quoted command line, for previews and logs (never contains secrets). */
export function formatCommand(argv: readonly string[], bin = "gbench"): string {
  const q = (s: string) => (/^[A-Za-z0-9_./:=@+,-]+$/.test(s) ? s : `'${s.replace(/'/g, `'\\''`)}'`)
  return [bin, ...argv].map(q).join(" ")
}
