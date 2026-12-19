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

// Local serving engines: find them, pull and (un)load models, and run
// llama-server for a GGUF file. gbench only ever sees the resulting
// OpenAI-compatible URL.

import { spawn } from "node:child_process"
import { mkdirSync, openSync } from "node:fs"
import { basename, join } from "node:path"
import { readJsonFile, writeJsonAtomic } from "../fsx.ts"
import { pidAlive } from "../lock.ts"
import { run, which } from "../proc.ts"
import type { Endpoint, Provider } from "../config.ts"
import { detectProvider, listWithKey, needsKey, serverRoot } from "./autodetect.ts"
import type { Transport } from "./http.ts"

export const KNOWN_PORTS: { port: number; path: string; hint: Provider }[] = [
  { port: 11434, path: "/v1", hint: "ollama" },
  { port: 1234, path: "/v1", hint: "lmstudio" },
  { port: 8080, path: "/v1", hint: "llamacpp" },
  { port: 8000, path: "/v1", hint: "vllm" },
  { port: 30000, path: "/v1", hint: "sglang" },
  { port: 12434, path: "/engines/v1", hint: "docker-model" },
]

export interface Discovered {
  baseUrl: string
  provider: Provider
  models: string[]
  /** It answered 401/403 and no key gbtui has opens it (models is then empty). */
  needsKey?: boolean
  /** The variable whose key opened it, when one was needed. */
  apiKeyEnv?: string
}

/**
 * Probes the usual local ports (and the host gateway when inside a container/sandbox).
 * A server that wants an API key is listed with $OPENAI_API_KEY when that opens it,
 * and as `needsKey` otherwise: it is there, it just needs the key.
 */
export async function discoverLocal(http: Transport, hosts: string[] = ["localhost"], env?: NodeJS.ProcessEnv): Promise<Discovered[]> {
  const found: Discovered[] = []
  await Promise.all(hosts.flatMap((h) => KNOWN_PORTS.map(async (k) => {
    const baseUrl = `http://${h}:${k.port}${k.path}`
    const { served, apiKeyEnv } = await listWithKey((u, i) => http(u, { ...i, timeoutMs: 1200 }), baseUrl, env)
    if (!served.ok && needsKey(served)) {
      found.push({ baseUrl, provider: "openai-compatible", models: [], needsKey: true })
      return
    }
    if (!served.ok) return
    const provider = k.hint === "docker-model" ? "docker-model" : await detectProvider(http, baseUrl, served)
    found.push({ baseUrl, provider, models: served.ids, ...(apiKeyEnv ? { apiKeyEnv } : {}) })
  })))
  return found.sort((a, b) => a.baseUrl.localeCompare(b.baseUrl))
}

// ---- Ollama --------------------------------------------------------------

export interface PullProgress {
  status: string
  completed?: number
  total?: number
}

/** Streams `POST /api/pull`; calls `onProgress` for every NDJSON line. */
export async function ollamaPull(baseUrl: string, model: string, onProgress: (p: PullProgress) => void): Promise<void> {
  const res = await fetch(`${serverRoot(baseUrl)}/api/pull`, { method: "POST", body: JSON.stringify({ model, stream: true }), headers: { "Content-Type": "application/json" } })
  if (!res.ok || !res.body) throw new Error(`ollama pull failed: HTTP ${res.status}`)
  const decoder = new TextDecoder()
  let buf = ""
  for await (const chunk of res.body as unknown as AsyncIterable<Uint8Array>) {
    buf += decoder.decode(chunk, { stream: true })
    const lines = buf.split("\n")
    buf = lines.pop() ?? ""
    for (const l of lines) {
      if (!l.trim()) continue
      const j = JSON.parse(l) as { status?: string; completed?: number; total?: number; error?: string }
      if (j.error) throw new Error(j.error)
      onProgress({ status: j.status ?? "", completed: j.completed, total: j.total })
    }
  }
}

/** Loads (keep_alive) or unloads (keep_alive 0) a model in Ollama. */
export async function ollamaKeepAlive(http: Transport, baseUrl: string, model: string, keepAlive: string | number): Promise<void> {
  const res = await http(`${serverRoot(baseUrl)}/api/generate`, { body: JSON.stringify({ model, prompt: "", keep_alive: keepAlive, stream: false }), headers: { "Content-Type": "application/json" }, timeoutMs: 300_000 })
  if (res.status !== 200) throw new Error(`ollama: HTTP ${res.status} ${res.text.slice(0, 200)}`)
}

export interface LoadedModel {
  name: string
  sizeBytes?: number
  vramBytes?: number
  until?: string
}

export async function ollamaLoaded(http: Transport, baseUrl: string): Promise<LoadedModel[]> {
  const res = await http(`${serverRoot(baseUrl)}/api/ps`, { timeoutMs: 4000 })
  const models = res.json && typeof res.json === "object" ? (res.json as { models?: Record<string, unknown>[] }).models : undefined
  return (models ?? []).map((m) => ({ name: String(m.name ?? m.model ?? ""), sizeBytes: Number(m.size) || undefined, vramBytes: Number(m.size_vram) || undefined, until: typeof m.expires_at === "string" ? m.expires_at : undefined }))
}

// ---- LM Studio / Docker Model Runner (their CLIs) ------------------------

export async function lmsLoad(model: string, context?: number): Promise<string> {
  if (!(await which("lms"))) throw new Error("LM Studio's `lms` CLI is not on PATH")
  const r = await run("lms", ["load", model, "-y", ...(context ? ["--context-length", String(context)] : [])], { timeoutMs: 600_000 })
  if (r.code !== 0) throw new Error((r.stderr || r.stdout).trim().split("\n").pop() ?? "lms load failed")
  return r.stdout.trim()
}

export async function lmsUnload(model?: string): Promise<void> {
  const r = await run("lms", ["unload", ...(model ? [model] : ["--all"])], { timeoutMs: 120_000 })
  if (r.code !== 0) throw new Error((r.stderr || r.stdout).trim().split("\n").pop() ?? "lms unload failed")
}

export async function dockerModelPull(model: string): Promise<void> {
  const r = await run("docker", ["model", "pull", model], { timeoutMs: 3_600_000 })
  if (r.code !== 0) throw new Error((r.stderr || r.stdout).trim().split("\n").pop() ?? "docker model pull failed")
}

// ---- llama-server --------------------------------------------------------

export interface ServerState {
  name: string
  pid: number
  port: number
  gguf: string
  cmd: string[]
  started: string
  log: string
}

function stateFile(configDir: string, name: string): string {
  return join(configDir, "servers", `${name.replace(/[^\w.-]+/g, "-")}.json`)
}

export function serverState(configDir: string, name: string): ServerState | undefined {
  const s = readJsonFile<ServerState>(stateFile(configDir, name))
  return s && pidAlive(s.pid) ? s : undefined
}

export function llamaServerCommand(ep: Endpoint, port: number): string[] {
  if (!ep.gguf) throw new Error(`${ep.name} has no GGUF file`)
  const extra = (ep.extraArgs ?? "").match(/(?:[^\s"']+|"[^"]*"|'[^']*')+/g)?.map((a) => a.replace(/^["']|["']$/g, "")) ?? []
  return ["llama-server", "-m", ep.gguf, "--alias", ep.model, "--host", "127.0.0.1", "--port", String(port), "-c", String(Math.max(512, ep.ctx ?? 16384)), "-np", String(Math.max(1, ep.parallel ?? 2)), "--jinja", "-ngl", "99", "--no-webui", ...extra]
}

/** Starts llama-server detached and waits until /health answers (up to 3 minutes). */
export async function startLlamaServer(configDir: string, ep: Endpoint, onLine?: (l: string) => void): Promise<ServerState> {
  const running = serverState(configDir, ep.name)
  const port = Number(new URL(ep.baseUrl).port || 8080)
  const cmd = llamaServerCommand(ep, port)
  if (running && JSON.stringify(running.cmd) === JSON.stringify(cmd)) return running
  if (running) stopLlamaServer(configDir, ep.name)
  if (!(await which("llama-server"))) throw new Error("llama-server is not on PATH (install llama.cpp)")
  const logDir = join(configDir, "logs")
  mkdirSync(logDir, { recursive: true })
  const log = join(logDir, `llama-server-${ep.name}.log`)
  const out = openSync(log, "a")
  const child = spawn(cmd[0] as string, cmd.slice(1), { detached: true, stdio: ["ignore", out, out] })
  child.unref()
  const state: ServerState = { name: ep.name, pid: child.pid ?? -1, port, gguf: ep.gguf ?? "", cmd, started: new Date().toISOString(), log }
  writeJsonAtomic(stateFile(configDir, ep.name), state)
  const deadline = Date.now() + 180_000
  while (Date.now() < deadline) {
    if (!pidAlive(state.pid)) throw new Error(`llama-server exited; see ${log}`)
    const ok = await fetch(`http://127.0.0.1:${port}/health`).then((r) => r.ok, () => false)
    if (ok) return state
    onLine?.(`waiting for llama-server on :${port}…`)
    await new Promise((r) => setTimeout(r, 1000))
  }
  stopLlamaServer(configDir, ep.name)
  throw new Error(`llama-server did not become healthy in 3 minutes; see ${log}`)
}

export function stopLlamaServer(configDir: string, name: string): boolean {
  const s = readJsonFile<ServerState>(stateFile(configDir, name))
  if (!s || !pidAlive(s.pid)) return false
  try {
    process.kill(-s.pid, "SIGTERM")
  } catch {
    try {
      process.kill(s.pid, "SIGTERM")
    } catch {
      return false
    }
  }
  return true
}

/** An endpoint for a local GGUF served by llama-server. */
export function endpointForGguf(info: { path: string; name?: string; quant?: string; contextLength?: number }, name: string, port: number): Endpoint {
  const model = (info.name ?? basename(info.path).replace(/\.gguf$/i, "")).replace(/\s+/g, "-")
  return { name, baseUrl: `http://127.0.0.1:${port}/v1`, model, gguf: info.path, provider: "llamacpp", quant: info.quant, contextLength: info.contextLength, ctx: Math.min(info.contextLength ?? 16384, 32768), parallel: 2 }
}
