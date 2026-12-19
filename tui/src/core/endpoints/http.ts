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

// Minimal JSON-over-HTTP with an injectable transport, so endpoint and
// Hugging Face logic can be tested against recorded responses.

export interface HttpResponse {
  status: number
  json?: unknown
  text: string
}

export type Transport = (url: string, init?: { method?: string; body?: string; headers?: Record<string, string>; timeoutMs?: number }) => Promise<HttpResponse>

/** `localhost` can resolve to ::1 first (macOS) while the server listens on IPv4 only. */
export const fetchTransport: Transport = async (url, init = {}) => {
  const r = await fetchOnce(url, init)
  if (r.status === 0 && /^https?:\/\/localhost[:/]/.test(url)) return fetchOnce(url.replace("://localhost", "://127.0.0.1"), init)
  return r
}

const fetchOnce: Transport = async (url, init = {}) => {
  const ctrl = new AbortController()
  const timer = setTimeout(() => ctrl.abort(), init.timeoutMs ?? 10_000)
  try {
    const res = await fetch(url, {
      method: init.method ?? (init.body ? "POST" : "GET"),
      body: init.body,
      headers: init.headers,
      signal: ctrl.signal,
      redirect: "follow",
    })
    const text = await res.text()
    let json: unknown
    try {
      json = JSON.parse(text)
    } catch {
      json = undefined
    }
    return { status: res.status, json, text }
  } catch (e) {
    return { status: 0, text: e instanceof Error ? e.message : String(e) }
  } finally {
    clearTimeout(timer)
  }
}

/** Records every exchange (for building test fixtures from a live run). */
export function recordingTransport(inner: Transport, sink: Record<string, HttpResponse>): Transport {
  return async (url, init) => {
    const res = await inner(url, init)
    sink[keyOf(url, init?.body)] = { status: res.status, json: res.json, text: res.json === undefined ? res.text.slice(0, 2000) : "" }
    return res
  }
}

/** Replays recorded exchanges; unknown URLs answer 404. */
export function replayTransport(recorded: Record<string, HttpResponse>): Transport {
  return async (url, init) => recorded[keyOf(url, init?.body)] ?? { status: 404, text: `not recorded: ${url}` }
}

function keyOf(url: string, body?: string): string {
  return body ? `${url} ${body}` : url
}
