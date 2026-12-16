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

// What this machine can run. gbench always runs where gbench tui runs (your own
// sandbox or VM): these probes only explain, before a run, which suites will
// meet a missing prerequisite. `gbench --preflight` stays the final word.

import { existsSync } from "node:fs"
import { platform } from "node:os"
import { run } from "./proc.ts"
import { detectSandbox, type SandboxEnv } from "./endpoints/sandbox-env.ts"

/** CPU architecture of the machine (and of the images its Docker builds). */
export type Arch = "arm64" | "amd64"

/** `uname -m` / `docker info` / process.arch spellings → Arch. */
export function normArch(s: string | undefined): Arch | undefined {
  const v = (s ?? "").trim().toLowerCase()
  if (/^(aarch64|arm64|armv8.*)$/.test(v)) return "arm64"
  if (/^(x86_64|amd64|x64)$/.test(v)) return "amd64"
  return undefined
}

export function hostArch(): Arch {
  return process.arch === "arm64" ? "arm64" : "amd64"
}

export interface Probe {
  ok: boolean
  /** One line: why it works or what is missing. */
  reason: string
}

export interface MachineStatus {
  os: string
  arch: Arch
  /** Linux kernel isolation for code-executing suites (bubblewrap + prctl). */
  bwrap: Probe
  /** A Docker daemon for image-based suites. */
  docker: Probe & { version?: string; arch?: Arch }
  /** gbench tui itself runs inside a Docker Sandbox. */
  sandbox: SandboxEnv
}

export async function probeBwrap(): Promise<Probe> {
  if (platform() !== "linux") return { ok: false, reason: `${platform()} has no bubblewrap/prctl` }
  const r = await run("bwrap", ["--ro-bind", "/", "/", "--unshare-all", "--unshare-user", "true"], { timeoutMs: 10_000 })
  if (r.spawnError) return { ok: false, reason: "bubblewrap is not installed (apt install bubblewrap)" }
  if (r.code !== 0) return { ok: false, reason: `bubblewrap cannot create namespaces: ${(r.stderr || r.stdout).trim().split("\n")[0]}` }
  return { ok: true, reason: "bubblewrap works" }
}

export async function probeDocker(): Promise<MachineStatus["docker"]> {
  const r = await run("docker", ["info", "--format", "{{.ServerVersion}}|{{.Architecture}}"], { timeoutMs: 8000 })
  if (r.spawnError) return { ok: false, reason: "docker CLI not found" }
  if (r.code !== 0) return { ok: false, reason: (r.stderr || "docker daemon not running").trim().split("\n")[0] ?? "docker daemon not running" }
  const [version = "", archRaw] = r.stdout.trim().split("|")
  const arch = normArch(archRaw)
  return { ok: true, reason: `docker ${version}${arch ? ` (${arch})` : ""}`, version, arch }
}

export async function probeMachine(env: NodeJS.ProcessEnv = process.env): Promise<MachineStatus> {
  const [bwrap, docker] = await Promise.all([probeBwrap(), probeDocker()])
  return { os: platform(), arch: hostArch(), bwrap, docker, sandbox: detectSandbox(env, existsSync) }
}

/** probeMachine with a 60 s cache (docker info takes a moment). */
export function cachedMachine(env: NodeJS.ProcessEnv = process.env): (force?: boolean) => Promise<MachineStatus> {
  let hit: { at: number; status: Promise<MachineStatus> } | undefined
  return (force = false) => {
    if (force || !hit || Date.now() - hit.at > 60_000) hit = { at: Date.now(), status: probeMachine(env) }
    return hit.status
  }
}
