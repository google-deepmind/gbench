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

// Hides credential values in text and JSON before gbtui stores or shows them
// (logs, heartbeats, exports). Mirrors gbench's documented rules: a variable
// is secret by name (a fixed list, or a suffix such as _API_KEY / _TOKEN), and
// every non-trivial value is replaced in raw, JSON-escaped and URL-encoded form.

import { readFileSync } from "node:fs"
import { homedir } from "node:os"
import { join } from "node:path"

const SECRET_NAMES = new Set([
  "OPENAI_API_KEY", "VLLM_API_KEY", "HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HUGGINGFACE_HUB_TOKEN",
  "GEMINI_API_KEY", "GEMINI_API_KEYS", "GOOGLE_API_KEY", "ANTHROPIC_API_KEY", "OPENROUTER_API_KEY",
  "GBENCH_MODEL_API_KEY", "GBENCH_TAU_AGENT_KEY", "GBENCH_WEB_TOKEN", "GBENCH_WEB_AUTH_TOKEN",
  "MONGODB_CONNECTION_STRING", "GITHUB_TOKEN", "GH_TOKEN",
])
const SECRET_SUFFIX = /(_API_KEYS?|_TOKENS?|_SECRETS?|_SECRET_KEY|_ACCESS_KEY|_PASSWORD|_PASSWD|_CREDENTIALS?)$/i
const PLACEHOLDERS = new Set(["empty", "dummy", "none", "null", "sk-no-key-required", "no-key", "changeme", "placeholder", "token", "xxx"])
const URL_PASSWORD = /[a-z][a-z0-9+.-]*:\/\/[^\s:/@]+:([^\s@/]+)@/gi

export const REDACTED = "[REDACTED]"

export function isSecretName(name: string): boolean {
  return SECRET_NAMES.has(name.toUpperCase()) || SECRET_SUFFIX.test(name)
}

function usable(v: string): boolean {
  const t = v.trim()
  return t.length >= 8 && !/^\d+$/.test(t) && !PLACEHOLDERS.has(t.toLowerCase())
}

/** Python's quote(): unreserved chars plus "/" (safe="/") or nothing (safe=""). */
function pyQuote(s: string, safe: string): string {
  return Array.from(new TextEncoder().encode(s))
    .map((b) => {
      const c = String.fromCharCode(b)
      return /[A-Za-z0-9_.~-]/.test(c) || safe.includes(c) ? c : `%${b.toString(16).toUpperCase().padStart(2, "0")}`
    })
    .join("")
}

function forms(secret: string): string[] {
  const out = new Set<string>([secret])
  out.add(JSON.stringify(secret).slice(1, -1))
  out.add(pyQuote(secret, ""))
  out.add(pyQuote(secret, "/"))
  out.add(pyQuote(secret, "").replace(/%20/g, "+"))
  return [...out].filter((f) => f.length > 0)
}

function hfTokenFile(env: NodeJS.ProcessEnv): string | undefined {
  const path = env.HF_TOKEN_PATH
    ?? (env.HF_HOME ? join(env.HF_HOME, "token") : join(env.XDG_CACHE_HOME ?? join(homedir(), ".cache"), "huggingface", "token"))
  try {
    return readFileSync(path, "utf8").trim() || undefined
  } catch {
    return undefined
  }
}

export interface Redactor {
  text(s: string): string
  json<T>(v: T): T
  /** Number of distinct secret values being hidden. */
  size: number
}

/** Walks JSON, redacting every string (keys included; colliding keys get #2, #3…). */
function redactJson(x: unknown, text: (s: string) => string): unknown {
  if (typeof x === "string") return text(x)
  if (Array.isArray(x)) return x.map((v) => redactJson(v, text))
  if (x && typeof x === "object") {
    const o: Record<string, unknown> = {}
    for (const [k, val] of Object.entries(x)) {
      let key = text(k)
      for (let n = 2; key in o; n++) key = `${text(k)}#${n}`
      o[key] = redactJson(val, text)
    }
    return o
  }
  return x
}

export function createRedactor(env: NodeJS.ProcessEnv = process.env, extra: string[] = []): Redactor {
  const values = new Set<string>()
  const add = (v: string | undefined) => {
    if (!v || !usable(v)) return
    values.add(v)
    for (const part of v.split(/[,;\s]+/)) if (usable(part)) values.add(part)
  }
  for (const [k, v] of Object.entries(env)) {
    if (!v) continue
    if (isSecretName(k)) add(v)
    for (const m of v.matchAll(URL_PASSWORD)) add(m[1])
  }
  add(hfTokenFile(env))
  for (const v of extra) add(v)

  // Longest first so a secret that contains another is hidden whole.
  const patterns = [...values].flatMap(forms).sort((a, b) => b.length - a.length)
  const text = (s: string): string => {
    let out = s
    for (const p of patterns) if (out.includes(p)) out = out.split(p).join(REDACTED)
    return out.replace(URL_PASSWORD, (whole, pw: string) => whole.replace(`:${pw}@`, `:${REDACTED}@`))
  }
  return {
    text,
    json<T>(v: T): T {
      return redactJson(v, text) as T
    },
    size: values.size,
  }
}
