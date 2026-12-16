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

// Endpoint adapter: a small OpenAI-compatible proxy gbtui puts between gbench
// and the model server for a run. gbench talks to it as if it were the
// endpoint; every request is forwarded unchanged except chat completions,
// where the adapter can
//
//   * enforce a reasoning token budget ("budget forcing"): the reply is
//     streamed from the server, reasoning deltas are counted, and when the
//     budget runs out before the answer starts, the server is stopped and
//     asked again with the reasoning so far + the end message as a prefilled
//     assistant turn (thinking off), so the model answers from what it has.
//     The client gets one reply: reasoning (with the end message) + answer.
//   * translate gbench's thinking switch for Ollama, which ignores
//     chat_template_kwargs.enable_thinking: off becomes reasoning_effort
//     "none" (otherwise a reasoning model thinks anyway and a 256-token suite
//     cap truncates every reply before the answer).
//
// Token counts during streaming are deltas (one per token on Ollama, vLLM,
// SGLang, llama.cpp); the final usage is the server's own where it gives one.

import { createServer, type IncomingMessage, type Server, type ServerResponse } from "node:http"
import type { AddressInfo } from "node:net"
import type { Provider } from "./config.ts"

export const DEFAULT_END_MESSAGE = "Considering the limited time by the user, I have to give the solution based on the thinking directly now."

export interface AdapterOptions {
  /** The endpoint's base URL as the host sees it (with or without /v1). */
  upstream: string
  provider?: Provider
  /** Reasoning tokens allowed per reply; undefined/0 = no budget. */
  budget?: number
  endMessage?: string
  /** Map enable_thinking=false to reasoning_effort "none" (Ollama). Default: provider === "ollama". */
  ollamaThinkingFix?: boolean
  host?: string
  /** 0 = any free port. */
  port?: number
  log?: (line: string) => void
}

export interface AdapterStats {
  requests: number
  chat: number
  budget_hits: number
  thinking_off_translated: number
  upstream_errors: number
}

export interface Adapter {
  url: string
  port: number
  stats: AdapterStats
  close(): Promise<void>
}

type Json = Record<string, unknown>
interface ToolCall { index: number; id?: string; type?: string; function: { name: string; arguments: string } }

const HOP = new Set(["host", "connection", "content-length", "transfer-encoding", "keep-alive", "accept-encoding"])

/** Base URL of the server's /v1 API and its origin. */
export function upstreamBases(url: string): { v1: string; origin: string } {
  const u = new URL(url)
  const path = u.pathname.replace(/\/+$/, "")
  const v1 = path.endsWith("/v1") ? path : `${path}/v1`
  return { v1: `${u.origin}${v1}`, origin: u.origin }
}

function targetFor(path: string, bases: { v1: string; origin: string }): string {
  if (path === "/v1" || path.startsWith("/v1/") || path.startsWith("/v1?")) return bases.v1 + path.slice(3)
  return bases.origin + path
}

function readBody(req: IncomingMessage): Promise<Buffer> {
  return new Promise((res, rej) => {
    const parts: Buffer[] = []
    req.on("data", (c: Buffer) => parts.push(c))
    req.on("end", () => res(Buffer.concat(parts)))
    req.on("error", rej)
  })
}

function forwardHeaders(req: IncomingMessage): Record<string, string> {
  const h: Record<string, string> = {}
  for (const [k, v] of Object.entries(req.headers)) if (!HOP.has(k) && typeof v === "string") h[k] = v
  return h
}

async function pipeResponse(r: Response, res: ServerResponse): Promise<void> {
  const headers: Record<string, string> = {}
  r.headers.forEach((v, k) => {
    if (!HOP.has(k) && k !== "content-encoding") headers[k] = v
  })
  res.writeHead(r.status, headers)
  if (!r.body) {
    res.end()
    return
  }
  for await (const chunk of r.body as unknown as AsyncIterable<Uint8Array>) res.write(chunk)
  res.end()
}

/** Splits an SSE byte stream into `data:` payloads. */
async function* sseData(body: ReadableStream<Uint8Array>): AsyncGenerator<string> {
  const dec = new TextDecoder()
  let buf = ""
  for await (const chunk of body as unknown as AsyncIterable<Uint8Array>) {
    buf += dec.decode(chunk, { stream: true })
    let i: number
    while ((i = buf.indexOf("\n")) >= 0) {
      const line = buf.slice(0, i).replace(/\r$/, "")
      buf = buf.slice(i + 1)
      if (line.startsWith("data:")) yield line.slice(5).trim()
    }
  }
  if (buf.startsWith("data:")) yield buf.slice(5).trim()
}

function mergeToolCalls(into: ToolCall[], deltas: unknown): void {
  if (!Array.isArray(deltas)) return
  for (const d of deltas as Json[]) {
    const index = typeof d.index === "number" ? d.index : into.length
    let tc = into.find((x) => x.index === index)
    if (!tc) {
      tc = { index, function: { name: "", arguments: "" } }
      into.push(tc)
    }
    if (typeof d.id === "string") tc.id = d.id
    if (typeof d.type === "string") tc.type = d.type
    const f = (d.function ?? {}) as Json
    if (typeof f.name === "string") tc.function.name += f.name
    if (typeof f.arguments === "string") tc.function.arguments += f.arguments
  }
}

interface Pass {
  reasoning: string
  content: string
  tokens: number
  field: "reasoning" | "reasoning_content"
  tools: ToolCall[]
  finish?: string
  usage?: Json
  id?: string
  model?: string
  created?: number
  /** The answer (or a tool call) started: the budget no longer applies. */
  answered: boolean
  /** Reasoning arrives inline in content as <think>…</think>. */
  inline: boolean
}

function sse(res: ServerResponse, obj: unknown): void {
  res.write(`data: ${JSON.stringify(obj)}\n\n`)
}

export async function startAdapter(o: AdapterOptions): Promise<Adapter> {
  const bases = upstreamBases(o.upstream)
  const stats: AdapterStats = { requests: 0, chat: 0, budget_hits: 0, thinking_off_translated: 0, upstream_errors: 0 }
  const budget = o.budget && o.budget > 0 ? Math.floor(o.budget) : 0
  const endMessage = o.endMessage?.trim() || DEFAULT_END_MESSAGE
  const fixOllama = o.ollamaThinkingFix ?? o.provider === "ollama"
  const log = o.log ?? (() => {})

  async function chat(req: IncomingMessage, res: ServerResponse, target: string, raw: Buffer): Promise<void> {
    let body: Json
    try {
      body = JSON.parse(raw.toString("utf8")) as Json
    } catch {
      return pipeResponse(await fetch(target, { method: "POST", headers: forwardHeaders(req), body: raw ? new Uint8Array(raw) : undefined }), res)
    }
    stats.chat++
    const ctk = (body.chat_template_kwargs ?? {}) as Json
    const thinkingOff = ctk.enable_thinking === false
    if (fixOllama && thinkingOff && body.reasoning_effort === undefined && body.reasoning === undefined) {
      body.reasoning_effort = "none"
      stats.thinking_off_translated++
    }
    const headers = { ...forwardHeaders(req), "content-type": "application/json" }
    if (!budget || thinkingOff || (typeof body.n === "number" && body.n > 1)) {
      return pipeResponse(await fetch(target, { method: "POST", headers, body: JSON.stringify(body) }), res)
    }

    const wantStream = body.stream === true
    const wantUsage = wantStream && (body.stream_options as Json | undefined)?.include_usage === true
    const maxKey = body.max_completion_tokens !== undefined ? "max_completion_tokens" : "max_tokens"
    const maxTotal = typeof body[maxKey] === "number" ? (body[maxKey] as number) : undefined
    let headersSent = false
    const startStream = () => {
      if (!wantStream || headersSent) return
      headersSent = true
      res.writeHead(200, { "content-type": "text/event-stream", "cache-control": "no-cache" })
    }

    // Pass 1: stream, count reasoning, stop at the budget if no answer yet.
    const ac = new AbortController()
    const r1 = await fetch(target, { method: "POST", headers, signal: ac.signal, body: JSON.stringify({ ...body, stream: true, stream_options: { include_usage: true } }) })
    if (!r1.ok || !r1.body) {
      stats.upstream_errors++
      return pipeResponse(r1, res)
    }
    const p: Pass = { reasoning: "", content: "", tokens: 0, field: "reasoning_content", tools: [], answered: false, inline: false }
    let hit = false
    try {
      for await (const data of sseData(r1.body)) {
        if (data === "[DONE]") break
        let chunk: Json
        try {
          chunk = JSON.parse(data) as Json
        } catch {
          continue
        }
        p.id ??= chunk.id as string | undefined
        p.model ??= chunk.model as string | undefined
        p.created ??= chunk.created as number | undefined
        if (chunk.usage) p.usage = chunk.usage as Json
        const choice = (chunk.choices as Json[] | undefined)?.[0]
        if (!choice) continue // usage-only chunk: re-emitted at the end with both passes counted
        const delta = (choice.delta ?? {}) as Json
        if (typeof choice.finish_reason === "string") p.finish = choice.finish_reason
        const r = (delta.reasoning_content ?? delta.reasoning) as string | undefined
        if (typeof r === "string" && r) {
          p.field = typeof delta.reasoning_content === "string" ? "reasoning_content" : "reasoning"
          p.reasoning += r
          p.tokens++
        }
        if (delta.tool_calls) {
          mergeToolCalls(p.tools, delta.tool_calls)
          p.answered = true
        }
        if (typeof delta.content === "string" && delta.content) {
          p.content += delta.content
          const lead = p.content.trimStart()
          if (!p.answered && !p.reasoning && (lead.startsWith("<think>") || "<think>".startsWith(lead))) {
            p.inline = true
            if (lead.includes("</think>")) p.answered = true
            else p.tokens++
          } else if (delta.content.trim() || p.content.trim()) p.answered = true
        }
        if (wantStream) {
          startStream()
          sse(res, chunk)
        }
        if (!p.answered && p.tokens >= budget && !p.finish) {
          hit = true
          ac.abort()
          break
        }
      }
    } catch (e) {
      if (!hit) {
        stats.upstream_errors++
        throw e
      }
    }

    let answer = p.content
    let reasoning = p.reasoning
    let finish = p.finish ?? "stop"
    let usage2: Json | undefined
    let pass2 = false
    const tools = p.tools
    if (hit) {
      stats.budget_hits++
      const thought = p.inline ? p.content.trimStart().replace(/^<think>/, "") : p.reasoning
      const prefill = `<think>\n${thought.trim()}\n\n${endMessage}\n</think>\n\n`
      const injected = p.inline ? `\n\n${endMessage}\n</think>\n\n` : `\n\n${endMessage}`
      reasoning = p.inline ? "" : `${p.reasoning}\n\n${endMessage}`
      answer = p.inline ? p.content + injected : ""
      if (wantStream) {
        startStream()
        sse(res, { id: p.id, object: "chat.completion.chunk", created: p.created, model: p.model, choices: [{ index: 0, delta: p.inline ? { content: injected } : { [p.field]: injected }, finish_reason: null }] })
      }
      const remaining = maxTotal !== undefined ? maxTotal - p.tokens : undefined
      if (remaining !== undefined && remaining <= 0) {
        finish = "length"
      } else {
        // Pass 2: the reasoning so far as a prefilled assistant turn, thinking off.
        const b2: Json = {
          ...body,
          messages: [...((body.messages as unknown[]) ?? []), { role: "assistant", content: prefill }],
          stream: true,
          stream_options: { include_usage: true },
          chat_template_kwargs: { ...ctk, enable_thinking: false },
        }
        if (remaining !== undefined) b2[maxKey] = remaining
        if (o.provider === "ollama") b2.reasoning_effort = "none"
        if (o.provider === "vllm" || o.provider === "sglang") {
          b2.continue_final_message = true
          b2.add_generation_prompt = false
        }
        const r2 = await fetch(target, { method: "POST", headers, body: JSON.stringify(b2) })
        if (!r2.ok || !r2.body) {
          stats.upstream_errors++
          log(`adapter: answer pass failed with HTTP ${r2.status}`)
          if (!headersSent) return pipeResponse(r2, res)
          finish = "length"
        } else {
          finish = "stop"
          pass2 = true
          for await (const data of sseData(r2.body)) {
            if (data === "[DONE]") break
            let chunk: Json
            try {
              chunk = JSON.parse(data) as Json
            } catch {
              continue
            }
            if (chunk.usage) usage2 = chunk.usage as Json
            const choice = (chunk.choices as Json[] | undefined)?.[0]
            if (!choice) continue
            const delta = (choice.delta ?? {}) as Json
            if (typeof choice.finish_reason === "string") finish = choice.finish_reason
            // Whatever pass 2 produces is the answer, even if a server labels it reasoning.
            const text = [delta.content, delta.reasoning_content, delta.reasoning].filter((x): x is string => typeof x === "string").join("")
            if (text) answer += text
            if (delta.tool_calls) mergeToolCalls(tools, delta.tool_calls)
            if (wantStream) {
              startStream()
              const d: Json = {}
              if (text) d.content = text
              if (delta.tool_calls) d.tool_calls = delta.tool_calls
              if (delta.role) d.role = delta.role
              sse(res, { ...chunk, id: p.id ?? chunk.id, choices: [{ ...choice, delta: d }] })
            }
          }
        }
      }
    }

    const u1 = p.usage ?? {}
    const completion = (hit ? p.tokens : Number(u1.completion_tokens ?? p.tokens)) + Number(usage2?.completion_tokens ?? 0)
    const prompt = Number(u1.prompt_tokens ?? usage2?.prompt_tokens ?? 0)
    const usage = { prompt_tokens: prompt, completion_tokens: completion, total_tokens: prompt + completion, ...(hit ? { completion_tokens_details: { reasoning_tokens: p.tokens } } : {}) }
    if (wantStream) {
      startStream()
      if (hit && !pass2) sse(res, { id: p.id, object: "chat.completion.chunk", created: p.created, model: p.model, choices: [{ index: 0, delta: {}, finish_reason: finish }] })
      if (wantUsage) sse(res, { id: p.id, object: "chat.completion.chunk", created: p.created, model: p.model, choices: [], usage })
      res.end("data: [DONE]\n\n")
      return
    }
    const message: Json = { role: "assistant", content: answer }
    if (reasoning) message[p.field] = reasoning
    if (tools.length) message.tool_calls = tools.map(({ index: _i, ...t }) => ({ ...t, type: t.type ?? "function" }))
    if (tools.length && finish === "stop") finish = "tool_calls"
    res.writeHead(200, { "content-type": "application/json" })
    res.end(JSON.stringify({ id: p.id ?? `chatcmpl-gbtui-${Date.now()}`, object: "chat.completion", created: p.created ?? Math.floor(Date.now() / 1000), model: p.model ?? body.model, choices: [{ index: 0, message, finish_reason: finish }], usage }))
  }

  const server: Server = createServer((req, res) => {
    stats.requests++
    const path = req.url ?? "/"
    const target = targetFor(path, bases)
    void (async () => {
      try {
        const raw = req.method === "GET" || req.method === "HEAD" ? undefined : await readBody(req)
        if (req.method === "POST" && /\/chat\/completions\/?(\?|$)/.test(path) && raw) return await chat(req, res, target, raw)
        await pipeResponse(await fetch(target, { method: req.method, headers: forwardHeaders(req), body: raw ? new Uint8Array(raw) : undefined }), res)
      } catch (e) {
        stats.upstream_errors++
        log(`adapter: ${req.method} ${path}: ${(e as Error).message}`)
        if (!res.headersSent) res.writeHead(502, { "content-type": "application/json" })
        res.end(JSON.stringify({ error: { message: `gbtui adapter: ${(e as Error).message}`, type: "upstream_error" } }))
      }
    })()
  })
  server.keepAliveTimeout = 65_000
  const host = o.host ?? "127.0.0.1"
  await new Promise<void>((res, rej) => {
    server.once("error", rej)
    server.listen(o.port ?? 0, host, () => res())
  })
  const port = (server.address() as AddressInfo).port
  return {
    url: `http://${host === "0.0.0.0" ? "127.0.0.1" : host}:${port}/v1`,
    port,
    stats,
    close: () => new Promise((res) => {
      server.closeAllConnections()
      server.close(() => res())
    }),
  }
}
