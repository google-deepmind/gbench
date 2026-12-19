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

// What a run needs from the machine, from gbench's catalog (each suite's class
// and whether its images are amd64-only: gbench/tui/catalog.py). It only
// explains, before a run, what this machine lacks; `gbench --preflight` is
// the truth.

import type { Catalog, SuiteClass } from "../gbench/catalog.ts"
import type { MachineStatus } from "./machine.ts"

export type { SuiteClass }

/** A suite's class; http when the catalog is not loaded or does not know it. */
export function classOf(catalog: Catalog | undefined, suite: string): SuiteClass {
  return catalog?.suites.find((s) => s.name === suite)?.cls ?? "http"
}

export interface Needs {
  linux: boolean
  docker: boolean
  special: string[]
  /** Suites whose images exist only for linux/amd64. */
  amd64: string[]
  /** Suites graded with gBench's Gemini cascade (GEMINI_API_KEY). */
  gemini: string[]
  /** Base-model suites scored through /v1/completions. */
  completions: string[]
  /** Suites that send audio. */
  audio: string[]
}

export function needsOf(catalog: Catalog | undefined, suites: readonly string[], opts: { golden?: boolean; goldenTasks?: readonly string[]; quality?: boolean } = {}): Needs {
  const known = new Map((catalog?.suites ?? []).map((s) => [s.name, s]))
  const cls = (s: string) => known.get(s)?.cls ?? "http"
  const codeTasks = (catalog?.golden ?? []).filter((g) => g.needsLinux).map((g) => g.id)
  const goldenLinux = opts.golden === true && (!opts.goldenTasks?.length ? codeTasks.length > 0 : opts.goldenTasks.some((t) => codeTasks.includes(t)))
  return {
    linux: suites.some((s) => cls(s) === "linux") || goldenLinux,
    docker: suites.some((s) => cls(s) === "docker") || opts.quality === true,
    special: suites.filter((s) => cls(s) === "special"),
    amd64: suites.filter((s) => known.get(s)?.amd64Only === true),
    gemini: suites.filter((s) => known.get(s)?.gemini === true),
    completions: suites.filter((s) => known.get(s)?.completions === true),
    audio: suites.filter((s) => known.get(s)?.audio === true),
  }
}

/** What this machine lacks for these needs, one line each (never silent, never blocking). */
export function machineWarnings(needs: Needs, m: MachineStatus | undefined, env: NodeJS.ProcessEnv = {}): string[] {
  const out: string[] = []
  // gbench reads GEMINI_API_KEYS, else GEMINI_API_KEY (gbench.runners.eval_suites.base.gemini_api_keys).
  if (needs.gemini.length && !/\S/.test(`${env.GEMINI_API_KEYS ?? ""}${env.GEMINI_API_KEY ?? ""}`)) {
    out.push(`${needs.gemini.join(", ")} ${needs.gemini.length === 1 ? "grades" : "grade"} with gBench's Gemini cascade: GEMINI_API_KEY is unset, so gBench refuses ${needs.gemini.length === 1 ? "it" : "them"} ([INFRA REQUIRED])`)
  }
  if (needs.completions.length) out.push(`${needs.completions.join(", ")} ${needs.completions.length === 1 ? "is a base-model suite" : "are base-model suites"} scored through /v1/completions (log-probabilities or raw text): the endpoint must serve it (chat-only servers do not)`)
  if (needs.audio.length) out.push(`${needs.audio.join(", ")} ${needs.audio.length === 1 ? "sends" : "send"} audio: the endpoint must accept audio input`)
  if (needs.special.length) out.push(`${needs.special.join(", ")} need host prerequisites beyond Docker (/dev/kvm or host iptables); gbench --preflight will say what is missing`)
  if (!m) return out
  if (needs.linux && !m.bwrap.ok) out.push(`code-executing suites need the Linux sandbox: ${m.bwrap.reason}`)
  if (needs.docker && !m.docker.ok) out.push(`image-based suites need Docker: ${m.docker.reason}`)
  const arch = m.docker.arch ?? m.arch
  if (needs.amd64.length && arch === "arm64" && /^linux\/amd64$/.test((env.DOCKER_DEFAULT_PLATFORM ?? "").trim())) {
    out.push(`${needs.amd64.join(", ")} ${needs.amd64.length === 1 ? "runs" : "run"} under amd64 emulation (DOCKER_DEFAULT_PLATFORM=linux/amd64): expect slower builds and runs`)
  } else if (needs.amd64.length && arch === "arm64") {
    out.push(`${needs.amd64.join(", ")} ${needs.amd64.length === 1 ? "has" : "have"} x86_64-only images and this machine is arm64: if your Docker emulates amd64, set DOCKER_DEFAULT_PLATFORM=linux/amd64 in Settings → gBench environment`)
  }
  return out
}
