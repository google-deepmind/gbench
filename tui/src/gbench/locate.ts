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

// Finds the gbench executable (and its Python) and builds the environment for
// gbench child processes. `gbench tui` sets GBTUI_GBENCH and GBTUI_PYTHON to
// the gbench it was started from; PATH is the fallback for development.

import { run } from "../core/proc.ts"
import { accessSync, constants, readFileSync } from "node:fs"
import { basename, delimiter, dirname, join } from "node:path"

export interface GbenchInstall {
  /** Absolute path, or the bare name when it came from PATH. */
  bin: string
  source: "env" | "path"
}

function executable(p: string): boolean {
  try {
    accessSync(p, constants.X_OK)
    return true
  } catch {
    return false
  }
}

function onPath(name: string, env: NodeJS.ProcessEnv): string | undefined {
  for (const dir of (env.PATH ?? "").split(delimiter)) {
    if (dir && executable(join(dir, name))) return join(dir, name)
  }
  return undefined
}

/** GBTUI_GBENCH (set by `gbench tui`), else `gbench` on PATH. */
export function locateGbench(env: NodeJS.ProcessEnv = process.env): GbenchInstall | undefined {
  if (env.GBTUI_GBENCH && executable(env.GBTUI_GBENCH)) return { bin: env.GBTUI_GBENCH, source: "env" }
  const fromPath = onPath("gbench", env)
  return fromPath ? { bin: fromPath, source: "path" } : undefined
}

/**
 * The Python that has gbench installed: GBTUI_PYTHON (set by `gbench tui`), else
 * the Python in the gbench script's shebang, else the `python` next to it.
 */
export function gbenchPython(bin: string, env: NodeJS.ProcessEnv = process.env): string {
  if (env.GBTUI_PYTHON && executable(env.GBTUI_PYTHON)) return env.GBTUI_PYTHON
  const path = bin.includes("/") ? bin : onPath(bin, env)
  if (path) {
    try {
      const first = readFileSync(path, "utf8").slice(0, 400).split("\n")[0] ?? ""
      const py = first.startsWith("#!") ? first.slice(2).trim().split(/\s+/)[0] : undefined
      if (py && py.startsWith("/") && /^python/.test(basename(py)) && executable(py)) return py
    } catch {
      // a binary or unreadable entry point: fall through
    }
    const sibling = join(dirname(path), "python")
    if (executable(sibling)) return sibling
  }
  return "python3"
}

/** Environment for a gbench child: unbuffered output, web tokens stripped, extra knobs applied. */
export function gbenchEnv(base: NodeJS.ProcessEnv, extra: Record<string, string> = {}): NodeJS.ProcessEnv {
  const env: NodeJS.ProcessEnv = { ...base, PYTHONUNBUFFERED: "1" }
  delete env.GBENCH_WEB_TOKEN
  delete env.GBENCH_WEB_AUTH_TOKEN
  // Wide, colourless logs are easier to parse and to show.
  env.COLUMNS ??= "200"
  env.NO_COLOR ??= "1"
  return { ...env, ...extra }
}

export interface ExecResult {
  code: number | null
  stdout: string
  stderr: string
}

/** Runs gbench to completion (for --version, --help, --list, --dry-run, --preflight). */
export function runGbench(
  bin: string,
  args: string[],
  opts: { env?: NodeJS.ProcessEnv; timeoutMs?: number; cwd?: string } = {},
): Promise<ExecResult> {
  return run(bin, args, { env: gbenchEnv(opts.env ?? process.env), timeoutMs: opts.timeoutMs ?? 60_000, cwd: opts.cwd })
}
