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

// Cross-process exclusive locks (O_EXCL lockfiles). A lock whose owner pid is
// gone is stale and is taken over. Used for the run lock and config writes.

import { closeSync, openSync, readFileSync, rmSync, writeSync } from "node:fs"

export interface LockInfo {
  pid: number
  started: string
  label?: string
}

export function pidAlive(pid: number): boolean {
  if (!Number.isInteger(pid) || pid <= 0) return false
  try {
    process.kill(pid, 0)
    return true
  } catch (e) {
    return (e as NodeJS.ErrnoException).code === "EPERM"
  }
}

export function readLock(path: string): LockInfo | undefined {
  try {
    const parsed = JSON.parse(readFileSync(path, "utf8")) as LockInfo
    return typeof parsed.pid === "number" ? parsed : undefined
  } catch {
    return undefined
  }
}

/** Tries once. Returns a release function, or the current holder. */
export function tryLock(path: string, label?: string): { release: () => void } | { holder: LockInfo } {
  for (let attempt = 0; attempt < 2; attempt++) {
    try {
      const fd = openSync(path, "wx")
      writeSync(fd, JSON.stringify({ pid: process.pid, started: new Date().toISOString(), label } satisfies LockInfo))
      closeSync(fd)
      return {
        release: () => {
          if (readLock(path)?.pid === process.pid) rmSync(path, { force: true })
        },
      }
    } catch (e) {
      if ((e as NodeJS.ErrnoException).code !== "EEXIST") throw e
      const holder = readLock(path)
      if (holder && pidAlive(holder.pid)) return { holder }
      rmSync(path, { force: true }) // stale or unreadable: take it over
    }
  }
  const holder = readLock(path)
  return { holder: holder ?? { pid: -1, started: "" } }
}

/** Blocks (spinning briefly) until the lock is free; for short critical sections. */
export async function withLock<T>(path: string, fn: () => T | Promise<T>, timeoutMs = 5000): Promise<T> {
  const deadline = Date.now() + timeoutMs
  for (;;) {
    const r = tryLock(path)
    if ("release" in r) {
      try {
        return await fn()
      } finally {
        r.release()
      }
    }
    if (Date.now() > deadline) throw new Error(`timed out waiting for lock ${path} (held by pid ${r.holder.pid})`)
    await new Promise((res) => setTimeout(res, 25))
  }
}
