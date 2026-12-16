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

// Memory in use, the way the OS reports it. os.freemem() is misleading on
// macOS (it leaves out inactive, purgeable and cached pages, so RAM always
// looks ~99% full) and on Linux (it ignores reclaimable cache).
//   macOS: vm_stat: used = active + wired + compressed (Activity Monitor's "Memory Used")
//   Linux: /proc/meminfo: used = MemTotal − MemAvailable

import { readFileSync } from "node:fs"
import { freemem, platform, totalmem } from "node:os"
import { run } from "../proc.ts"

export interface MemUsage {
  totalBytes: number
  usedBytes: number
  /** 0..1 */
  used: number
  source: "vm_stat" | "meminfo" | "os"
}

/** Parses `vm_stat` output into bytes in use (active + wired + compressed). */
export function parseVmStat(text: string, total: number): number | undefined {
  const page = Number(text.match(/page size of (\d+) bytes/)?.[1] ?? 16384)
  const pages = (label: string) => {
    const m = text.match(new RegExp(`${label}:\\s+(\\d+)`))
    return m ? Number(m[1]) : undefined
  }
  const active = pages("Pages active")
  const wired = pages("Pages wired down")
  const compressed = pages("Pages occupied by compressor") ?? 0
  if (active === undefined || wired === undefined) return undefined
  return Math.min(total, (active + wired + compressed) * page)
}

/** Parses /proc/meminfo into bytes in use (MemTotal − MemAvailable). */
export function parseMeminfo(text: string): { total: number; used: number } | undefined {
  const kb = (k: string) => {
    const m = text.match(new RegExp(`^${k}:\\s+(\\d+) kB`, "m"))
    return m ? Number(m[1]) * 1024 : undefined
  }
  const total = kb("MemTotal")
  const avail = kb("MemAvailable")
  return total !== undefined && avail !== undefined ? { total, used: total - avail } : undefined
}

export async function memoryUsage(): Promise<MemUsage> {
  const total = totalmem()
  if (platform() === "darwin") {
    const r = await run("vm_stat", [], { timeoutMs: 3000 })
    const used = r.code === 0 ? parseVmStat(r.stdout, total) : undefined
    if (used !== undefined) return { totalBytes: total, usedBytes: used, used: used / total, source: "vm_stat" }
  } else if (platform() === "linux") {
    try {
      const m = parseMeminfo(readFileSync("/proc/meminfo", "utf8"))
      if (m) return { totalBytes: m.total, usedBytes: m.used, used: m.used / m.total, source: "meminfo" }
    } catch {
      // fall through
    }
  }
  const used = total - freemem()
  return { totalBytes: total, usedBytes: used, used: used / total, source: "os" }
}
