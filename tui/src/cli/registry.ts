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

// Command registry and dispatcher for `gbench tui <command>`.

import type { Services } from "../core/services.ts"
import { helpText, inputSchema, parseArgs, type OptSpec, type Parsed } from "./args.ts"
import { CliError, failure, paginate, pickFields, SCHEMA_VERSION, success, type Envelope } from "./envelope.ts"


export interface Ctx {
  svc: Services
  args: Parsed
  json: boolean
  /** Writes human output (suppressed in --json mode). */
  say(text: string): void
}

export interface CommandResult {
  data: unknown
  /** Human rendering; defaults to pretty JSON. */
  text?: string
  exitCode?: number
  /** For list outputs: paginate this array (data becomes {items, next_cursor, total}). */
  list?: unknown[]
}

export interface Command {
  name: string
  summary: string
  opts: OptSpec[]
  /** Short description of `data` for agents (shown by `gbench tui schema`). */
  output?: Record<string, unknown>
  run(ctx: Ctx): Promise<CommandResult>
}

const commands = new Map<string, Command>()

export function register(...cmds: Command[]): void {
  for (const c of cmds) commands.set(c.name, c)
}

export function allCommands(): Command[] {
  return [...commands.values()].sort((a, b) => a.name.localeCompare(b.name))
}

export function findCommand(words: string[]): { cmd: Command; rest: string[] } | undefined {
  // Two-word commands first ("endpoint add"), then one word.
  if (words.length >= 2) {
    const two = commands.get(`${words[0]} ${words[1]}`)
    if (two) return { cmd: two, rest: words.slice(2) }
  }
  const one = words[0] ? commands.get(words[0]) : undefined
  return one ? { cmd: one, rest: words.slice(1) } : undefined
}

export function schemaOf(cmd: Command): Record<string, unknown> {
  return { command: cmd.name, summary: cmd.summary, input: inputSchema(cmd.opts), output: cmd.output ?? { type: "object" } }
}

export function usage(): string {
  const lines = ["gbench tui: the terminal UI and agent CLI for gbench", "", "  gbench tui                 open the TUI", `  gbench tui <command> ...   run a command (add --json for the ${SCHEMA_VERSION} envelope)`, "", "Commands:"]
  const width = Math.max(...allCommands().map((c) => c.name.length)) + 2
  for (const c of allCommands()) lines.push(`  ${c.name.padEnd(width)}${c.summary}`)
  lines.push("", "gbench tui schema [command] --json   machine-readable input/output schemas")
  return lines.join("\n")
}

function write(stream: NodeJS.WriteStream, env: Envelope, pretty: boolean): void {
  stream.write(`${JSON.stringify(env, null, pretty ? 2 : undefined)}\n`)
}

/** Commands agents guess (or remember from contract 1.0), and what to run instead. */
const INSTEAD: Record<string, string> = {
  job: "gbench tui status <job_id> --json (or: events --follow --run <job_id> --json)",
  jobs: "gbench tui status --json",
  wait: "gbench tui events --follow --run <job_id> --timeout 3600 --json",
  logs: "gbench tui events --run <job_id> --json",
  results: "gbench tui show <run_id> --json",
  result: "gbench tui show <run_id> --json",
  list: "gbench tui runs --json",
  approve: "gbench tui status --json (contract 2.0 has no approvals)",
}

/** A hint for an unknown first word: a known replacement, or commands that start alike. */
export function suggest(word: string | undefined): string | undefined {
  if (!word) return undefined
  if (INSTEAD[word]) return `did you mean: ${INSTEAD[word]}`
  const close = allCommands().map((c) => c.name).filter((n) => n.startsWith(word.slice(0, 3)))
  return close.length ? `did you mean: ${close.slice(0, 4).map((n) => `gbench tui ${n}`).join(" | ")} (all: gbench tui --help)` : undefined
}

/** Runs a command line; returns the process exit code. */
export async function dispatch(argv: string[], makeServices: () => Services): Promise<number> {
  const words = argv.filter((a) => !a.startsWith("-"))
  const found = findCommand(words)
  const json = argv.includes("--json")
  const pretty = json && process.stdout.isTTY === true
  if (!found) {
    const e = new CliError("invalid_args", words[0] ? `unknown command "${words.join(" ")}"` : "no command given", { hint: suggest(words[0]) ?? "gbench tui --help" })
    if (json) write(process.stdout, failure(e), pretty)
    else process.stderr.write(`${e.message}\n\n${usage()}\n`)
    return e.exitCode
  }
  const { cmd: command } = found
  // Drop the command words from argv, keep everything else in order.
  const nameWords = command.name.split(" ")
  const rest = [...argv]
  // The name as one token ("endpoint add", from a script that quoted it) or as its words.
  const whole = rest.indexOf(command.name)
  if (whole >= 0) rest.splice(whole, 1)
  else for (const w of nameWords) {
    const i = rest.indexOf(w)
    if (i >= 0) rest.splice(i, 1)
  }
  try {
    const args = parseArgs(rest, command.opts)
    if (args.help) {
      process.stdout.write(`${helpText(command.name, command.summary, command.opts)}\n`)
      return 0
    }
    const ctx: Ctx = { svc: makeServices(), args, json, say: (t) => (json ? undefined : process.stdout.write(`${t}\n`)) }
    const result = await command.run(ctx)
    const data = shape(result, args)
    if (json) write(process.stdout, success(data), pretty)
    else if (result.text !== undefined) process.stdout.write(result.text ? `${result.text}\n` : "")
    else process.stdout.write(`${JSON.stringify(data, null, 2)}\n`)
    return result.exitCode ?? 0
  } catch (err) {
    const e = toCliError(err)
    if (json) write(process.stdout, failure(e), pretty)
    else process.stderr.write(`error: ${e.message}${e.hint ? `\nhint: ${e.hint}` : ""}\n`)
    return e.exitCode
  }
}

/** A command's data as the envelope carries it: one page of a list, only --fields. */
function shape(result: CommandResult, args: Parsed): unknown {
  if (result.list) {
    const page = paginate(result.list, args.limit as number | undefined, args.cursor as string | undefined)
    return { ...page, items: pickFields(page.items, (args.fields as string[] | undefined) ?? []) }
  }
  return pickFields(result.data, (args.fields as string[] | undefined) ?? [])
}

export function toCliError(err: unknown): CliError {
  if (err instanceof CliError) return err
  const e = err as Error & { hint?: string; flag?: string; holder?: { label?: string; pid?: number } }
  switch (e?.name) {
    case "GbenchMissingError":
      return new CliError("gbench_missing", e.message, { hint: e.hint })
    case "UnsupportedFlagError":
      return new CliError("gbench_unsupported_flag", e.message, { hint: "this gbench version lacks a flag gbtui needs; run gbench tui doctor", data: { flag: e.flag } })
    case "InvalidSpecError":
      return new CliError("invalid_args", e.message)
    case "AgentNotAllowedError":
      return new CliError("not_allowed", e.message, { hint: e.hint })
    case "RunActiveError":
      return new CliError("run_active", e.message, { hint: "gbench tui status / gbench tui cancel", data: e.holder })
    default:
      return new CliError("internal_error", e?.message ?? String(err))
  }
}
