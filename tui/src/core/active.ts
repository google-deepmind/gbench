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

// Heartbeats of running runs (~/.cache/gbtui/active_runs/<run_id>.json).
// Any gbtui process (TUI, CLI, background job) writes them; the TUI reads them
// all, so a run started by an agent shows up live ("Mission Control").

import { mkdirSync, readdirSync, rmSync } from "node:fs"
import { join } from "node:path"
import type { ProgressState } from "../gbench/progress.ts"
import { readJsonFile, writeJsonAtomic } from "./fsx.ts"
import { pidAlive } from "./lock.ts"

export interface Heartbeat {
  run_id: string
  job_id?: string
  origin: string
  agent?: string
  pid: number
  child_pid?: number
  /** Heartbeats from older versions of gbench tui (host, docker or sbx). */
  runtime?: string
  endpoint: string
  model: string
  kind: string
  suites: string[]
  run_dir: string
  result_dir?: string
  started: string
  updated: string
  finished?: string
  exit_code?: number | null
  outcome?: string
  progress: ProgressState
  recent_lines: string[]
}

function dir(cacheDir: string): string {
  const d = join(cacheDir, "active_runs")
  mkdirSync(d, { recursive: true })
  return d
}

export function writeHeartbeat(cacheDir: string, hb: Heartbeat): void {
  writeJsonAtomic(join(dir(cacheDir), `${hb.run_id}.json`), hb)
}

export function removeHeartbeat(cacheDir: string, runId: string): void {
  rmSync(join(dir(cacheDir), `${runId}.json`), { force: true })
}

/** Live heartbeats; files whose writer died are pruned (a crash never leaves a ghost run). */
export function listHeartbeats(cacheDir: string): Heartbeat[] {
  const out: Heartbeat[] = []
  for (const f of readdirSync(dir(cacheDir))) {
    if (!f.endsWith(".json")) continue
    const hb = readJsonFile<Heartbeat>(join(dir(cacheDir), f))
    if (!hb) continue
    // A finished heartbeat lingers a minute so watchers see the outcome.
    const stale = hb.finished ? Date.now() - Date.parse(hb.finished) > 60_000 : !pidAlive(hb.pid)
    if (stale) {
      rmSync(join(dir(cacheDir), f), { force: true })
      continue
    }
    out.push(hb)
  }
  return out.sort((a, b) => b.started.localeCompare(a.started))
}
