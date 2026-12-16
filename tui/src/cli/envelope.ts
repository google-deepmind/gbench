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

// The agent contract (v2.0): every `--json` response is one envelope.
//   success: { schema_version, ok: true, data }
//   error:   { schema_version, ok: false, error: { code, message, hint? } }
// Exit codes: 0 ok · 1 verdict failed (gate, golden) · 2 config/validation/harness · 124 timeout.


export const SCHEMA_VERSION = "2.0"

export const ERROR_CODES = [
  "invalid_args",
  "not_found",
  "run_active",
  "job_not_found",
  "not_comparable",
  "gate_failed",
  "gbench_missing",
  "gbench_unsupported_flag",
  "tokenizer_unresolved",
  "endpoint_unreachable",
  "infra_missing",
  "not_allowed",
  "timeout",
  "internal_error",
] as const

export type ErrorCode = (typeof ERROR_CODES)[number]

export class CliError extends Error {
  readonly code: ErrorCode
  readonly hint?: string
  readonly exitCode: number
  readonly data?: unknown
  constructor(code: ErrorCode, message: string, opts: { hint?: string; exitCode?: number; data?: unknown } = {}) {
    super(message)
    this.name = "CliError"
    this.code = code
    // Hints are gbench tui's own commands; messages may quote user input, so they stay as they are.
    this.hint = opts.hint
    this.exitCode = opts.exitCode ?? (code === "gate_failed" ? 1 : code === "timeout" ? 124 : 2)
    this.data = opts.data
  }
}

export interface Envelope {
  schema_version: string
  ok: boolean
  data?: unknown
  error?: { code: ErrorCode; message: string; hint?: string; data?: unknown }
}

export function success(data: unknown): Envelope {
  return { schema_version: SCHEMA_VERSION, ok: true, data }
}

export function failure(e: CliError): Envelope {
  return { schema_version: SCHEMA_VERSION, ok: false, error: { code: e.code, message: e.message, ...(e.hint ? { hint: e.hint } : {}), ...(e.data !== undefined ? { data: e.data } : {}) } }
}

/** `--fields a,b.c` keeps only those (dotted) paths of each object. */
export function pickFields(data: unknown, fields: string[]): unknown {
  if (!fields.length) return data
  if (Array.isArray(data)) return data.map((d) => pickFields(d, fields))
  if (!data || typeof data !== "object") return data
  const out: Record<string, unknown> = {}
  for (const f of fields) {
    const parts = f.split(".")
    let src: unknown = data
    for (const p of parts) src = src && typeof src === "object" ? (src as Record<string, unknown>)[p] : undefined
    if (src === undefined) continue
    let dst = out
    parts.slice(0, -1).forEach((p) => {
      dst[p] = (dst[p] as Record<string, unknown>) ?? {}
      dst = dst[p] as Record<string, unknown>
    })
    dst[parts[parts.length - 1] as string] = src
  }
  return out
}

/** `--limit N --cursor C` over a list; the cursor is the next offset. */
export function paginate<T>(items: T[], limit?: number, cursor?: string): { items: T[]; next_cursor?: string; total: number } {
  const start = cursor ? Math.max(0, Number.parseInt(cursor, 10) || 0) : 0
  const end = limit ? start + limit : items.length
  return { items: items.slice(start, end), ...(end < items.length ? { next_cursor: String(end) } : {}), total: items.length }
}
