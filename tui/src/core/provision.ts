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

// Infrastructure some suites need before they can run: grader/harness images
// that gbench builds from its own repository and never pulls. Before a run,
// gbench tui asks gbench's preflight which of the selected suites are missing
// something, and lists the images to build. Nothing is built without the
// user's consent (TUI: y; CLI: a prompt or --build-images). Images are built in
// this machine's Docker from a checkout of gbench at the installed commit.

import { parsePyJson } from "../gbench/pyjson.ts"
import { spawn } from "node:child_process"
import { mkdirSync } from "node:fs"
import { join } from "node:path"
import type { RunMode } from "../gbench/argv.ts"
import { gbenchEnv, gbenchPython } from "../gbench/locate.ts"
import { machineWarnings, needsOf } from "./requirements.ts"
import { suitesOf, withEndpointKey, type RunRequest } from "./runner.ts"
import type { Services } from "./services.ts"

export const GBENCH_REPO = "https://github.com/google-deepmind/gbench"

/** One image to build: `docker build -t tag -f dockerfile context` from the gbench repo root (or a piped two-step build). */
export interface ImageBuild {
  tag: string
  dockerfile: string
  context: string
  /** multipl_e-style: build `tag` from the output of running `source` (`docker run --rm source | docker build -t tag -`). */
  pipeFrom?: string
  suites: string[]
}

/** Something gbtui cannot do for you (a dataset checkout, a key, /dev/kvm…): shown, not run. */
export interface ManualStep {
  suites: string[]
  text: string
}

export interface InfraPlan {
  gbenchVersion?: string
  commit?: string
  /** The local directory gbench is installed from (editable or a path): images build from it. */
  source?: string
  builds: ImageBuild[]
  manual: ManualStep[]
  /** Suites whose check failed only on images gbtui can build. */
  buildable: string[]
  checked: string[]
  /** What this machine lacks for the images to build (x86_64-only images on arm64), shown before building. */
  warnings?: string[]
  error?: string
}

const SNIPPET = [
  // gbench's run_preflight checks in parallel threads, which can deadlock on
  // lazy imports when called outside its CLI: check one suite at a time.
  "import json,sys",
  "from importlib import metadata",
  "from gbench.smoke import check_suite, check_docker",
  "suites=[s for s in sys.argv[1].split(',') if s]",
  "base=(sys.argv[2] if len(sys.argv)>2 else '') or None",
  "checks=[]",
  "d=check_docker(); d.kind='global'; checks.append(d.__dict__)",
  // Requirements gbench only enforces once the suite starts (its preflight
  // passes them): call gbench's own checks so the message is gbench's.
  "import importlib",
  "EXTRA={'cyberseceval':('gbench.runners.eval_suites.cyberseceval','check_icd_image'),",
  "       'codeforces':('gbench.runners.eval_suites.codeforces','_require_generated_tests_mirror')}",
  "for s in suites:",
  "  c=check_suite(s, base); c.kind='suite'",
  "  if c.ok and s in EXTRA:",
  "    try:",
  "      getattr(importlib.import_module(EXTRA[s][0]), EXTRA[s][1])()",
  "    except AttributeError:",
  "      pass",
  "    except Exception as e:",
  "      c.ok=False; c.reason=str(e)",
  "  checks.append(c.__dict__)",
  "try:",
  "  du=json.loads(metadata.distribution('gbench').read_text('direct_url.json') or '{}')",
  "except Exception:",
  "  du={}",
  "commit=(du.get('vcs_info') or {}).get('commit_id')",
  // Installed from a local directory (pip install -e ., or pip install /path): that directory is
  // the code that runs, so its Dockerfiles are the ones to build, edits included.
  "source=None",
  "if 'dir_info' in du and str(du.get('url','')).startswith('file://'):",
  "  import os",
  "  from urllib.parse import urlparse, unquote",
  "  p=unquote(urlparse(du['url']).path)",
  "  if os.path.isdir(os.path.join(p,'docker')) and os.path.isdir(os.path.join(p,'gbench')): source=p",
  "print('GBTUI_PREFLIGHT '+json.dumps({'report':{'checks':checks},'commit':commit,'source':source,'version':metadata.version('gbench')},default=str))",
].join("\n")

export interface Check {
  name: string
  ok: boolean
  reason?: string
  kind?: string
  fatal?: boolean
}

function capture(file: string, args: string[], env?: NodeJS.ProcessEnv, timeoutMs = 180_000): Promise<{ code: number | null; out: string }> {
  return new Promise((resolve) => {
    const child = spawn(file, args, { env, stdio: ["ignore", "pipe", "pipe"] })
    let out = ""
    child.stdout?.on("data", (d: Buffer) => (out += d.toString("utf8")))
    child.stderr?.on("data", (d: Buffer) => (out += d.toString("utf8")))
    const timer = setTimeout(() => child.kill("SIGKILL"), timeoutMs)
    child.on("close", (code) => {
      clearTimeout(timer)
      resolve({ code, out })
    })
    child.on("error", (e) => {
      clearTimeout(timer)
      resolve({ code: null, out: e.message })
    })
  })
}

const BUILD = /docker build -t (\S+) -f (\S+?) (\S+?)(?=[`'".;,)]*(?:\s|$))/g
const PIPE = /docker run --rm (\S+) \| docker build -t (\S+) -/

/** A relative path inside the gbench checkout: no root, home, variable, placeholder or "..". */
function inRepo(path: string): boolean {
  return !/^[/~$]/.test(path) && !/[<$`]/.test(path) && !path.split("/").includes("..")
}

/** Images to build and manual steps, from gbench's preflight checks. */
export function parseChecks(checks: Check[]): Pick<InfraPlan, "builds" | "manual" | "buildable"> {
  const builds = new Map<string, ImageBuild>()
  const manual: ManualStep[] = []
  const buildable: string[] = []
  for (const c of checks) {
    if (c.ok) continue
    const reason = (c.reason ?? "").replace(/\s+/g, " ").trim()
    if (c.kind === "global") {
      // Only the ones that stop suites matter here (a missing key, no Docker daemon).
      if (c.fatal || /GEMINI_API_KEY/.test(reason)) manual.push({ suites: [], text: `${c.name}: ${reason}` })
      continue
    }
    const found: ImageBuild[] = []
    const pipe = reason.match(PIPE)
    for (const m of reason.matchAll(BUILD)) {
      const [, tag, dockerfile, context] = m as unknown as [string, string, string, string]
      // A context outside the gbench repo (/path/to/LiveBench, $GBENCH_PREREQS_DIR/OmniDocBench,
      // ~/src/x) needs a checkout first: manual. The build script quotes paths, so a variable
      // there would never expand.
      if (!inRepo(context) || !inRepo(dockerfile)) continue
      found.push({ tag, dockerfile, context, suites: [c.name] })
    }
    if (pipe) {
      const [, source, tag] = pipe as unknown as [string, string, string]
      const src = found.find((b) => b.tag === source)
      if (src) found.push({ tag, dockerfile: src.dockerfile, context: src.context, pipeFrom: source, suites: [c.name] })
    }
    for (const b of found.filter((x, i) => found.findIndex((y) => y.tag === x.tag) === i)) {
      const prev = builds.get(b.tag)
      if (prev) {
        if (!prev.suites.includes(c.name)) prev.suites.push(c.name)
      }
      else builds.set(b.tag, b)
    }
    // Anything else the reason asks for is left to the person (and still shown).
    const extra = /git clone|git -C|GBENCH_[A-Z_]+_DIR|export |pip install|\/dev\/kvm|GEMINI_API_KEY|lfs pull|hf download|bubblewrap|not installed/i.test(reason)
    if (!found.length || extra) manual.push({ suites: [c.name], text: reason.length > 400 ? `${reason.slice(0, 397)}…` : reason })
    else buildable.push(c.name)
  }
  return { builds: [...builds.values()], manual, buildable }
}

function suitesNeedingCheck(mode: RunMode, catalog?: Parameters<typeof suitesOf>[1]): string[] {
  if (mode.kind !== "evals" && mode.kind !== "preflight") return []
  // Every suite: the suite classes don't track which suites need an image
  // (bfcl is HTTP for the model, yet grades in a local image). gbench's check is ~1 s.
  return suitesOf(mode, catalog)
}

/**
 * What the run's suites still need on this machine. Undefined for runs without
 * eval suites (no process is started).
 */
export async function checkInfra(svc: Services, req: RunRequest): Promise<InfraPlan | undefined> {
  const info = await svc.gbench.load()
  const suites = suitesNeedingCheck(req.mode, info.catalog)
  if (!suites.length) return undefined
  // Some checks (bfcl) only look at their image when given the endpoint: the
  // endpoint itself (not the adapter, which is not running yet).
  const pre = await preflightChecks(svc, suites, req.endpoint.baseUrl, req.endpoint.apiKeyEnv)
  if ("error" in pre) return { builds: [], manual: [], buildable: [], checked: suites, error: pre.error }
  const plan: InfraPlan = { gbenchVersion: pre.version, commit: pre.commit, source: pre.source, checked: suites, ...parseChecks(pre.checks) }
  const warnings = await buildWarnings(svc, plan)
  return warnings.length ? { ...plan, warnings } : plan
}

/**
 * An x86_64-only image built on arm64 without DOCKER_DEFAULT_PLATFORM=linux/amd64 is built for
 * arm64 and its Dockerfile fails (swe_bench_pro's apt sources are archive.ubuntu.com only on
 * amd64): say so before the build, as `plan` does before a run. It never picks the platform.
 */
export async function buildWarnings(svc: Services, plan: InfraPlan): Promise<string[]> {
  const suites = [...new Set(plan.builds.flatMap((b) => b.suites))]
  if (!suites.length) return []
  const needs = needsOf((await svc.gbench.load()).catalog, suites)
  if (!needs.amd64.length) return []
  const amd64Only = { ...needsOf(undefined, []), amd64: needs.amd64 }
  return machineWarnings(amd64Only, await svc.machine(), { ...svc.env, ...svc.config.settings.gbenchEnv })
}

export interface PreflightChecks {
  checks: Check[]
  version?: string
  commit?: string
  source?: string
}

/**
 * gbench's own per-suite checks (gbench.smoke.check_suite, check_docker, and
 * the checks gbench only runs when a suite starts), run with gbench's own
 * interpreter. Part of the TUI's contract with gbench: the contract tests call
 * this against the installed gbench.
 */
export async function preflightChecks(svc: Services, suites: string[], baseUrl = "", apiKeyEnv?: string): Promise<PreflightChecks | { error: string }> {
  const info = await svc.gbench.load()
  // The env the run will get: Settings → gBench environment, and the endpoint's own key, so a check
  // that calls the endpoint (bfcl's) is not refused with 401 when the run would not be.
  const env = withEndpointKey(gbenchEnv({ ...svc.env, ...svc.config.settings.gbenchEnv }), { apiKeyEnv })
  const r = await capture(gbenchPython(info.install.bin, svc.env), ["-P", "-c", SNIPPET, suites.join(","), baseUrl], env)
  const line = r.out.split("\n").find((l) => l.startsWith("GBTUI_PREFLIGHT "))
  if (!line) return { error: `could not run gbench's preflight: ${r.out.trim().split("\n").pop() ?? `exit ${r.code}`}` }
  const parsed = parsePyJson(line.slice("GBTUI_PREFLIGHT ".length)) as { report: { checks: Check[] }; commit?: string; source?: string; version?: string }
  return { checks: parsed.report.checks, version: parsed.version, commit: parsed.commit ?? undefined, source: parsed.source ?? undefined }
}

/** gBench's own pre-run guard for --sandboxes (gbench.utils.calibrate), with what it counted. */
const GUARD = `
import json, sys
from gbench.utils.calibrate import check_oversubscription, detect_hardware, max_safe_sandboxes
n = int(sys.argv[1]); suites = [s for s in sys.argv[2].split(",") if s]
hw = detect_hardware()
ok, msg = check_oversubscription(n, hw, suites=suites)
nets = hw.get("docker_networks") or {}
print("GBTUI_GUARD " + json.dumps({"ok": ok, "message": msg, "recommended": max_safe_sandboxes(hw, suites) if hw.get("docker") else None, "free": nets.get("free"), "capacity": nets.get("capacity")}))
`

export interface SandboxGuard {
  ok: boolean
  message: string
  recommended?: number
  /** Free docker networks in the daemon's address pools, and how many there are. */
  free?: number
  capacity?: number
}

/**
 * What gBench's pre-run guard says of `--sandboxes n` for these suites on this machine: CPU and
 * RAM, and for the suites that create one Docker network per task, the free networks of the
 * daemon's address pools (docs/evals/docker-sandboxes.md). Undefined when it cannot run.
 */
export async function sandboxGuard(python: string, env: NodeJS.ProcessEnv, n: number, suites: string[]): Promise<SandboxGuard | undefined> {
  const r = await capture(python, ["-P", "-c", GUARD, String(n), suites.join(",")], env, 60_000)
  const line = r.out.split("\n").find((l) => l.startsWith("GBTUI_GUARD "))
  if (!line) return undefined
  const g = parsePyJson(line.slice("GBTUI_GUARD ".length)) as { ok: boolean; message: string; recommended?: number | null; free?: number | null; capacity?: number | null }
  return { ok: g.ok, message: g.message, recommended: g.recommended ?? undefined, free: g.free ?? undefined, capacity: g.capacity ?? undefined }
}

/** The shell steps that build the images (also shown to the person before they accept). */
export function buildScript(plan: InfraPlan, srcDir: string): string {
  const ref = plan.commit ?? (plan.gbenchVersion ? `v${plan.gbenchVersion}` : "HEAD")
  const q = (s: string) => `'${s.replace(/'/g, `'\\''`)}'`
  // gbench installed from a local directory builds from that directory, as it stands: cloning
  // the release would build other Dockerfiles than the code that runs.
  const lines = plan.source ? ["set -euo pipefail", `cd ${q(plan.source)}`] : [
    "set -euo pipefail",
    `SRC=${srcDir.startsWith("~") ? `"$HOME${srcDir.slice(1)}"` : q(srcDir)}`,
    `if [ ! -d "$SRC/.git" ]; then git clone --quiet --filter=blob:none --no-checkout ${GBENCH_REPO} "$SRC"; fi`,
    `git -C "$SRC" fetch --quiet origin ${q(ref)} 2>/dev/null || true`,
    // The whole tree at that commit, even if the folder was left partial or edited.
    `git -C "$SRC" -c advice.detachedHead=false checkout --quiet --force ${q(ref)}`,
    `git -C "$SRC" reset --quiet --hard ${q(ref)}`,
    `cd "$SRC"`,
  ]
  for (const b of plan.builds) {
    lines.push(`echo ">>> building ${b.tag} (for ${b.suites.join(", ")})"`)
    if (b.pipeFrom) lines.push(`docker run --rm ${q(b.pipeFrom)} | docker build -t ${q(b.tag)} -`)
    else lines.push(`docker build -t ${q(b.tag)} -f ${q(b.dockerfile)} ${q(b.context)}`)
  }
  lines.push('echo ">>> all images built"')
  return lines.join("\n")
}

/** Where the gbench checkout lives for image builds. */
export function sourceDir(svc: Services, plan: InfraPlan): string {
  const ref = (plan.commit ?? plan.gbenchVersion ?? "head").slice(0, 12)
  const dir = join(svc.config.paths.cache, "gbench-src")
  mkdirSync(dir, { recursive: true })
  return join(dir, ref)
}

/** Builds every image in the plan, streaming output to `onLine`. Resolves true when all were built. */
export async function buildImages(svc: Services, plan: InfraPlan, onLine: (line: string) => void): Promise<boolean> {
  if (!plan.builds.length) return true
  const script = buildScript(plan, sourceDir(svc, plan))
  // Settings → gBench environment (e.g. DOCKER_DEFAULT_PLATFORM) applies to builds as it does to runs.
  const env = { ...svc.env, ...svc.config.settings.gbenchEnv }
  return new Promise((resolve) => {
    const child = spawn("bash", ["-c", script], { env, stdio: ["ignore", "pipe", "pipe"] })
    let buf = ""
    const feed = (d: Buffer) => {
      buf += d.toString("utf8")
      const parts = buf.split(/\r\n|\n|\r/)
      buf = parts.pop() ?? ""
      for (const p of parts) if (p.trim()) onLine(p)
    }
    child.stdout?.on("data", feed)
    child.stderr?.on("data", feed)
    child.on("close", (code) => {
      if (buf.trim()) onLine(buf)
      resolve(code === 0)
    })
    child.on("error", (e) => {
      onLine(e.message)
      resolve(false)
    })
  })
}

/**
 * Builds the plan's images, then asks gBench again: its check names one missing
 * image per suite at a time (swe_bench_live needs gbench-swe-bench-live and then
 * gbench-sweagent-for-eval), so the next one only shows up once the first exists.
 * Builds each newly named image in turn, at most `rounds` times; never the same
 * one twice.
 */
export async function buildUntilReady(
  svc: Services,
  plan: InfraPlan,
  req: RunRequest,
  onLine: (line: string) => void,
  opts: { rounds?: number; build?: typeof buildImages; check?: typeof checkInfra } = {},
): Promise<{ ok: boolean; built: string[]; remaining?: InfraPlan }> {
  const { rounds = 5, build = buildImages, check = checkInfra } = opts
  const built: string[] = []
  let current = plan
  for (let round = 0; round < rounds; round++) {
    if (!(await build(svc, current, onLine))) return { ok: false, built, remaining: current }
    built.push(...current.builds.map((b) => b.tag))
    const after = await check(svc, req)
    const next = after?.builds.filter((b) => !built.includes(b.tag)) ?? []
    if (!after || !next.length) return { ok: !after?.builds.length, built, remaining: after }
    onLine(`>>> gBench now asks for ${next.length === 1 ? "another image" : `${next.length} more images`}: ${next.map((b) => b.tag).join(", ")}`)
    current = { ...after, builds: next }
  }
  return { ok: false, built, remaining: current }
}

/** One-paragraph summary for prompts and errors. */
export function describePlan(plan: InfraPlan): string {
  const lines: string[] = (plan.warnings ?? []).map((w) => `⚠ ${w}`)
  if (plan.builds.length) {
    lines.push(`${plan.builds.length} image(s) to build in this machine's Docker (from ${plan.source ?? `gbench ${plan.commit?.slice(0, 8) ?? plan.gbenchVersion ?? ""}`}):`)
    for (const b of plan.builds) lines.push(`  • ${b.tag}  ← ${b.suites.join(", ")}`)
  }
  if (plan.manual.length) {
    lines.push("Needs a manual step (gbtui does not do these):")
    for (const m of plan.manual) lines.push(`  • ${m.suites.length ? `${m.suites.join(", ")}: ` : ""}${m.text}`)
  }
  return lines.join("\n")
}
