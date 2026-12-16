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

// Declarative command-line options: one definition drives parsing, help text
// and the JSON Schema that `gbench tui schema <cmd>` gives to agents.

import { CliError } from "./envelope.ts"

export type OptType = "string" | "number" | "boolean" | "list"

export interface OptSpec {
  name: string
  type: OptType
  description: string
  alias?: string
  required?: boolean
  default?: unknown
  choices?: readonly string[]
  /** Positional argument (by order) instead of a --flag. */
  positional?: boolean
}

export type Parsed = Record<string, unknown> & { _: string[] }

export const GLOBAL_OPTS: OptSpec[] = [
  { name: "json", type: "boolean", description: "Emit the 2.0 JSON envelope (compact when piped)" },
  { name: "fields", type: "list", description: "Keep only these dotted fields in data (comma-separated)" },
  { name: "limit", type: "number", description: "Page size for list outputs" },
  { name: "cursor", type: "string", description: "Cursor from a previous page's next_cursor" },
  { name: "help", alias: "h", type: "boolean", description: "Show help" },
]

const camel = (s: string) => s.replace(/-([a-z])/g, (_, c: string) => c.toUpperCase())

export function parseArgs(argv: string[], specs: OptSpec[]): Parsed {
  const all = [...specs, ...GLOBAL_OPTS]
  const byName = new Map<string, OptSpec>()
  for (const s of all) {
    byName.set(s.name, s)
    if (s.alias) byName.set(s.alias, s)
  }
  const out: Parsed = { _: [] }
  const positional = specs.filter((s) => s.positional)
  let pos = 0
  for (let i = 0; i < argv.length; i++) {
    const tok = argv[i] as string
    if (tok === "--") {
      out._.push(...argv.slice(i + 1))
      break
    }
    if (tok.startsWith("-") && tok.length > 1 && !/^-\d/.test(tok)) {
      const [rawName, inline] = tok.replace(/^--?/, "").split(/=(.*)/s, 2) as [string, string | undefined]
      const negated = rawName.startsWith("no-") && byName.get(rawName.slice(3))?.type === "boolean"
      const spec = byName.get(negated ? rawName.slice(3) : rawName)
      if (!spec) throw new CliError("invalid_args", `unknown option --${rawName}`, { hint: "gbench tui <command> --help" })
      const key = camel(spec.name)
      if (spec.type === "boolean") {
        out[key] = negated ? false : inline === undefined ? true : !/^(false|0|no)$/i.test(inline)
        continue
      }
      const value = inline ?? argv[++i]
      if (value === undefined) throw new CliError("invalid_args", `--${spec.name} needs a value`)
      out[key] = coerce(spec, value, out[key])
      continue
    }
    const spec = positional[pos]
    if (spec) {
      out[camel(spec.name)] = coerce(spec, tok, out[camel(spec.name)])
      if (spec.type !== "list") pos++
    } else {
      out._.push(tok)
    }
  }
  for (const s of specs) {
    const key = camel(s.name)
    if (out[key] === undefined && s.default !== undefined) out[key] = s.default
    if (s.required && (out[key] === undefined || (Array.isArray(out[key]) && (out[key] as unknown[]).length === 0)) && !out.help) {
      throw new CliError("invalid_args", `missing ${s.positional ? `<${s.name}>` : `--${s.name}`}`, { hint: "gbench tui <command> --help" })
    }
  }
  return out
}


function coerce(spec: OptSpec, value: string, prev: unknown): unknown {
  if (spec.type === "number") {
    const n = Number(value)
    if (!Number.isFinite(n)) throw new CliError("invalid_args", `--${spec.name} expects a number, got "${value}"`)
    return n
  }
  if (spec.type === "list") {
    const items = value.split(",").map((s) => s.trim()).filter(Boolean)
    return [...((prev as string[] | undefined) ?? []), ...items]
  }
  if (spec.choices && !spec.choices.includes(value)) {
    throw new CliError("invalid_args", `--${spec.name} must be one of ${spec.choices.join(", ")}`)
  }
  return value
}

/** JSON Schema (Draft 2020-12) for a command's input. */
export function inputSchema(specs: OptSpec[]): Record<string, unknown> {
  const properties: Record<string, unknown> = {}
  const required: string[] = []
  for (const s of specs) {
    const base: Record<string, unknown> = { description: s.description }
    if (s.type === "list") Object.assign(base, { type: "array", items: { type: "string" } })
    else Object.assign(base, { type: s.type === "number" ? "number" : s.type })
    if (s.choices) base.enum = s.choices
    if (s.default !== undefined) base.default = s.default
    properties[s.name] = base
    if (s.required) required.push(s.name)
  }
  return { $schema: "https://json-schema.org/draft/2020-12/schema", type: "object", properties, ...(required.length ? { required } : {}), additionalProperties: false }
}

export function helpText(name: string, summary: string, specs: OptSpec[]): string {
  const pos = specs.filter((s) => s.positional).map((s) => (s.required ? `<${s.name}>` : `[${s.name}]`))
  const lines = [`gbench tui ${name} ${pos.join(" ")}`.trim(), "", summary, ""]
  const opts = [...specs.filter((s) => !s.positional), ...GLOBAL_OPTS]
  const width = Math.max(...opts.map((s) => s.name.length + (s.type === "boolean" ? 0 : 6))) + 4
  for (const s of opts) {
    const flag = `--${s.name}${s.type === "boolean" ? "" : s.type === "list" ? " a,b" : s.type === "number" ? " N" : " VAL"}`
    lines.push(`  ${flag.padEnd(width)}${s.description}${s.choices ? ` (${s.choices.join("|")})` : ""}${s.default !== undefined ? ` [${String(s.default)}]` : ""}`)
  }
  return lines.join("\n")
}
