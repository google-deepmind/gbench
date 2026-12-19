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

// The endpoint adapter against a fake OpenAI-compatible server that streams
// reasoning one token per chunk (like Ollama / vLLM / llama.cpp).

import { test } from "node:test"
import assert from "node:assert/strict"
import { createServer, type IncomingMessage } from "node:http"
import type { AddressInfo } from "node:net"
import { DEFAULT_END_MESSAGE, startAdapter, upstreamBases } from "../../src/core/adapter.ts"
import { adapterPlanFor } from "../../src/core/runner.ts"
import { defaultSettings, type Endpoint } from "../../src/core/config.ts"

type Body = Record<string, unknown>

/** Pass 1 thinks forever ("t0 t1 …"); a request with an assistant prefill answers "42". */
async function fakeServer(opts: { field?: "reasoning" | "reasoning_content"; answerAfter?: number } = {}) {
  const seen: Body[] = []
  const field = opts.field ?? "reasoning"
  const server = createServer((req: IncomingMessage, res) => {
    let raw = ""
    req.on("data", (c) => (raw += c))
    req.on("end", () => {
      if (req.url?.endsWith("/models")) return res.end(JSON.stringify({ data: [{ id: "m" }] }))
      const body = JSON.parse(raw) as Body
      seen.push(body)
      const msgs = body.messages as { role: string; content: string }[]
      const prefilled = msgs.at(-1)?.role === "assistant"
      res.writeHead(200, { "content-type": "text/event-stream" })
      const chunk = (delta: Body, finish: string | null = null) => res.write(`data: ${JSON.stringify({ id: "c1", object: "chat.completion.chunk", created: 1, model: "m", choices: [{ index: 0, delta, finish_reason: finish }] })}\n\n`)
      let n = 0
      const tick = () => {
        if (res.destroyed) return
        if (prefilled || (opts.answerAfter !== undefined && n >= opts.answerAfter)) {
          chunk({ content: "The answer is " })
          chunk({ content: "42." }, "stop")
          res.write(`data: ${JSON.stringify({ id: "c1", choices: [], usage: { prompt_tokens: 10, completion_tokens: 2 } })}\n\n`)
          return res.end("data: [DONE]\n\n")
        }
        chunk({ [field]: `t${n++} ` })
        if (n > 500) return res.end("data: [DONE]\n\n")
        setImmediate(tick)
      }
      tick()
    })
  })
  await new Promise<void>((r) => server.listen(0, "127.0.0.1", () => r()))
  const port = (server.address() as AddressInfo).port
  return { url: `http://127.0.0.1:${port}/v1`, seen, close: () => new Promise<void>((r) => server.close(() => r())) }
}

const post = (url: string, body: Body) => fetch(`${url}/chat/completions`, { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify(body) })
const base = { model: "m", messages: [{ role: "user", content: "q" }], max_tokens: 100, chat_template_kwargs: { enable_thinking: true } }

test("upstream base keeps or adds /v1", () => {
  assert.deepEqual(upstreamBases("http://h:1/v1"), { v1: "http://h:1/v1", origin: "http://h:1" })
  assert.deepEqual(upstreamBases("http://h:1/"), { v1: "http://h:1/v1", origin: "http://h:1" })
})

test("budget: stops the reasoning, adds the end message, answers from a prefill", async () => {
  const up = await fakeServer()
  const a = await startAdapter({ upstream: up.url, provider: "vllm", budget: 5, endMessage: "Answer now." })
  try {
    const r = (await (await post(a.url, base)).json()) as { choices: { message: Body; finish_reason: string }[]; usage: Body }
    const m = r.choices[0]!.message
    assert.equal(m.content, "The answer is 42.")
    assert.equal(m.reasoning, "t0 t1 t2 t3 t4 \n\nAnswer now.")
    assert.equal(r.choices[0]!.finish_reason, "stop")
    assert.equal(r.usage.completion_tokens, 7, "5 reasoning + 2 answer tokens")
    const pass2 = up.seen.at(-1)!
    const last = (pass2.messages as { role: string; content: string }[]).at(-1)!
    assert.equal(last.role, "assistant")
    assert.match(last.content, /^<think>\nt0 t1 t2 t3 t4\n\nAnswer now.\n<\/think>/)
    assert.equal(pass2.max_tokens, 95, "what is left of max_tokens")
    assert.deepEqual(pass2.chat_template_kwargs, { enable_thinking: false })
    assert.equal(pass2.continue_final_message, true, "vLLM continues the prefilled turn")
    assert.equal(a.stats.budget_hits, 1)
  } finally {
    await a.close()
    await up.close()
  }
})

test("budget with a streaming client: one coherent SSE stream, usage once", async () => {
  const up = await fakeServer({ field: "reasoning_content" })
  const a = await startAdapter({ upstream: up.url, provider: "llamacpp", budget: 3 })
  try {
    const text = await (await post(a.url, { ...base, stream: true, stream_options: { include_usage: true } })).text()
    const events = text.split("\n\n").filter((l) => l.startsWith("data: ")).map((l) => l.slice(6))
    assert.equal(events.at(-1), "[DONE]")
    const chunks = events.slice(0, -1).map((e) => JSON.parse(e) as { choices: { delta: Body; finish_reason: string | null }[]; usage?: Body })
    const reasoning = chunks.map((c) => c.choices[0]?.delta.reasoning_content ?? "").join("")
    const content = chunks.map((c) => c.choices[0]?.delta.content ?? "").join("")
    assert.equal(reasoning, `t0 t1 t2 \n\n${DEFAULT_END_MESSAGE}`)
    assert.equal(content, "The answer is 42.")
    assert.equal(chunks.filter((c) => c.choices[0]?.finish_reason).length, 1, "a single finish")
    assert.equal(chunks.filter((c) => c.usage).length, 1)
  } finally {
    await a.close()
    await up.close()
  }
})

test("no budget hit when the answer starts in time; other paths pass through", async () => {
  const up = await fakeServer({ answerAfter: 2 })
  const a = await startAdapter({ upstream: up.url, budget: 50 })
  try {
    const r = (await (await post(a.url, base)).json()) as { choices: { message: Body }[] }
    assert.equal(r.choices[0]!.message.content, "The answer is 42.")
    assert.equal(r.choices[0]!.message.reasoning, "t0 t1 ")
    assert.equal(a.stats.budget_hits, 0)
    const models = (await (await fetch(`${a.url}/models`)).json()) as { data: unknown[] }
    assert.equal(models.data.length, 1)
  } finally {
    await a.close()
    await up.close()
  }
})

test("Ollama: Thinking off becomes reasoning_effort none", async () => {
  const up = await fakeServer({ answerAfter: 0 })
  const a = await startAdapter({ upstream: up.url, provider: "ollama" })
  try {
    await (await post(a.url, { ...base, chat_template_kwargs: { enable_thinking: false } })).text()
    assert.equal(up.seen.at(-1)!.reasoning_effort, "none")
    assert.equal(a.stats.thinking_off_translated, 1)
    await (await post(a.url, base)).text()
    assert.equal(up.seen.at(-1)!.reasoning_effort, undefined, "Thinking on is left alone")
  } finally {
    await a.close()
    await up.close()
  }
})

test("adapterPlanFor: budget only with thinking, never for performance, Ollama fix for reasoning models", () => {
  const s = defaultSettings()
  const ep: Endpoint = { name: "e", baseUrl: "http://127.0.0.1:11434/v1", model: "m", provider: "ollama", capabilities: ["completion", "thinking"], reasoningBudget: 512 }
  const evals = (thinking: boolean) => ({ kind: "evals" as const, suites: ["gsm8k"], maxOutputTokens: 1000, thinking })
  assert.equal(adapterPlanFor({ endpoint: ep, mode: evals(true), origin: "tui" }, s)?.budget, 512)
  assert.equal(adapterPlanFor({ endpoint: ep, mode: evals(true), origin: "tui", reasoning: { budget: 64 } }, s)?.budget, 64)
  assert.equal(adapterPlanFor({ endpoint: ep, mode: evals(true), origin: "tui", reasoning: { budget: 0 } }, s), undefined, "0 = no limit")
  const off = adapterPlanFor({ endpoint: ep, mode: evals(false), origin: "tui" }, s)
  assert.equal(off?.budget, undefined)
  assert.equal(off?.ollamaThinkingFix, true)
  assert.equal(adapterPlanFor({ endpoint: { ...ep, capabilities: ["completion"] }, mode: evals(false), origin: "tui" }, s), undefined, "not a reasoning model")
  assert.equal(adapterPlanFor({ endpoint: { ...ep, provider: "vllm" }, mode: evals(false), origin: "tui" }, s), undefined)
  assert.equal(adapterPlanFor({ endpoint: ep, mode: { kind: "performance", profile: "personal", thinking: true }, origin: "tui" }, s), undefined)
})
