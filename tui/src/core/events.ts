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

// Append-only event log (~/.cache/gbtui/events.jsonl), shared by the TUI, the
// CLI and background jobs. Agents follow it with `gbench tui events --follow`.

import { appendFileSync, mkdirSync, readFileSync, statSync } from "node:fs"
import { dirname, join } from "node:path"

export type EventName =
  | "run_started" | "suite_started" | "progress" | "error" | "run_finished"
  | "job_started" | "job_cancelled"
  | "gate_failed" | "endpoint_added"

export interface GbtEvent {
  ts: string
  event: EventName
  origin: string
  run_id?: string
  job_id?: string
  [k: string]: unknown
}

export function eventsFile(cacheDir: string): string {
  return join(cacheDir, "events.jsonl")
}

export function emitEvent(cacheDir: string, event: Omit<GbtEvent, "ts">, extraFile?: string): GbtEvent {
  const full = { ts: new Date().toISOString(), ...event } as GbtEvent
  const line = `${JSON.stringify(full)}\n`
  for (const f of [eventsFile(cacheDir), extraFile]) {
    if (!f) continue
    mkdirSync(dirname(f), { recursive: true })
    appendFileSync(f, line)
  }
  return full
}

/** Events after a byte offset (for following the file without re-reading it). */
export function readEvents(file: string, fromByte = 0): { events: GbtEvent[]; nextByte: number } {
  let size = 0
  try {
    size = statSync(file).size
  } catch {
    return { events: [], nextByte: 0 }
  }
  if (size <= fromByte) return { events: [], nextByte: size }
  const buf = readFileSync(file).subarray(fromByte)
  const text = buf.toString("utf8")
  const lastNl = text.lastIndexOf("\n")
  const complete = lastNl >= 0 ? text.slice(0, lastNl) : ""
  const events: GbtEvent[] = []
  for (const l of complete.split("\n")) {
    if (!l.trim()) continue
    try {
      events.push(JSON.parse(l) as GbtEvent)
    } catch {
      // a torn line from a concurrent writer: skip it
    }
  }
  return { events, nextByte: fromByte + Buffer.byteLength(complete) + (lastNl >= 0 ? 1 : 0) }
}
