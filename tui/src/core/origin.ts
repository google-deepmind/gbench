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

// Who is running gbench tui: a person at a shell, or a coding agent. Agents are
// recognised from the environment their harness sets, so the human watching
// the TUI sees which agent did what without the agent having to say so.

export interface Caller {
  origin: "agent" | "cli"
  /** Agent name when known (claude-code, codex, gemini-cli, …). */
  agent?: string
}

const AGENTS: [string, (env: NodeJS.ProcessEnv) => boolean][] = [
  ["claude-code", (e) => e.CLAUDECODE === "1" || !!e.CLAUDE_CODE_SESSION_ID],
  ["codex", (e) => !!e.CODEX_SANDBOX || !!e.CODEX_SANDBOX_NETWORK_DISABLED || !!e.CODEX_HOME && !!e.CODEX_THREAD_ID],
  ["gemini-cli", (e) => e.GEMINI_CLI === "1"],
  ["opencode", (e) => e.OPENCODE === "1" || !!e.OPENCODE_SESSION],
  ["cursor", (e) => !!e.CURSOR_AGENT || e.CURSOR_TRACE_ID !== undefined && e.TERM_PROGRAM === "cursor-agent"],
  ["aider", (e) => !!e.AIDER_MODEL || e.AIDER === "1"],
  ["copilot", (e) => !!e.COPILOT_AGENT || e.GITHUB_COPILOT_CLI === "1"],
]

export function detectCaller(env: NodeJS.ProcessEnv = process.env, explicit?: string): Caller {
  if (explicit === "cli") return { origin: "cli" }
  if (env.GBTUI_AGENT) return { origin: "agent", agent: env.GBTUI_AGENT }
  for (const [name, test] of AGENTS) if (test(env)) return { origin: "agent", agent: name }
  if (explicit === "agent" || env.GBTUI_ORIGIN === "agent") return { origin: "agent", agent: "agent" }
  return { origin: "cli" }
}
