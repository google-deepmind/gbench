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

import { test } from "node:test"
import assert from "node:assert/strict"
import { readFileSync } from "node:fs"
import { autodetectEndpoint, normalizeBaseUrl } from "../../src/core/endpoints/autodetect.ts"
import { fingerprintFromHfConfig, matchFingerprint } from "../../src/core/endpoints/fingerprint.ts"
import { replayTransport, type HttpResponse, type Transport } from "../../src/core/endpoints/http.ts"
import { discoverLocal } from "../../src/core/endpoints/local.ts"
import { nameAffinity, parseOllamaTag, repoFromServedId } from "../../src/core/endpoints/tokenizer-resolve.ts"

const recorded = (name: string) =>
  replayTransport(JSON.parse(readFileSync(new URL(`../fixtures/endpoints/recorded-${name}.json`, import.meta.url), "utf8")) as Record<string, HttpResponse>)
const base = "http://host.docker.internal:11434"

test("lfm3 on Ollama: only URL + id → tokenizer, quant, capabilities", async () => {
  const r = await autodetectEndpoint({ baseUrl: base, model: "lfm3:1.7b-nvfp4", name: "lfm3" }, { http: recorded("lfm3") })
  assert.deepEqual(r.problems, [])
  assert.equal(r.provider, "ollama")
  assert.equal(r.endpoint.baseUrl, "http://host.docker.internal:11434/v1")
  assert.equal(r.endpoint.tokenizer, "LiquidAI/LFM3-1.7B", r.tokenizer.trace.join("\n"))
  assert.equal(r.endpoint.quant, "nvfp4")
  assert.ok(r.endpoint.capabilities?.includes("thinking"))
  assert.equal(r.endpoint.contextLength, 262144)
  // Fine-tunes share the fingerprint; the family root and -Base were candidates too.
  assert.ok(r.tokenizer.alternatives.some((a) => a.repo === "LiquidAI/LFM3-1.7B-Base" && a.verified))
})

test("a GGUF pulled from hf.co climbs base_model to the original repo", async () => {
  const r = await autodetectEndpoint({ baseUrl: base, model: "hf.co/openbmb/MiniCPM5-15B-A2.5B-GGUF:Q8_0", name: "m" }, { http: recorded("minicpm") })
  assert.equal(r.endpoint.tokenizer, "openbmb/MiniCPM5-15B-A2.5B", r.tokenizer.trace.join("\n"))
  assert.equal(r.endpoint.quant, "Q8_0")
})

test("sparse metadata still resolves; remote-code tokenizers are flagged, not enabled", async () => {
  const r = await autodetectEndpoint({ baseUrl: base, model: "qwen4:35b-a3b-nvfp4", name: "q" }, { http: recorded("qwen4") })
  assert.equal(r.endpoint.tokenizer, "Qwen/Qwen4-35B-A3B", r.tokenizer.trace.join("\n"))
  assert.equal(r.tokenizer.remoteCode, true)
  assert.equal(r.endpoint.tokenizerTrustRemoteCode, undefined)
  assert.ok(r.problems.some((p) => p.includes("--tokenizer-trust-remote-code")))
})

test("an id the endpoint does not serve is reported", async () => {
  const r = await autodetectEndpoint({ baseUrl: base, model: "nope:1b", name: "n", tokenizer: "x/y" }, { http: recorded("lfm3") })
  assert.ok(r.problems.some((p) => p.includes("is not served")))
  assert.equal(r.endpoint.tokenizerConfidence, "manual")
})

test("helpers", () => {
  assert.equal(normalizeBaseUrl("localhost:11434/"), "http://localhost:11434/v1")
  assert.equal(normalizeBaseUrl("https://api.x.com/v1"), "https://api.x.com/v1")
  assert.equal(repoFromServedId("hf.co/org/X-GGUF:Q8_0"), "org/X-GGUF")
  assert.equal(repoFromServedId("lfm3:1.7b"), undefined)
  assert.deepEqual(parseOllamaTag("qwen4:35b-a3b-nvfp4"), { family: "qwen4", size: "35b-a3b" })
  assert.deepEqual(parseOllamaTag("lfm3:1.7b-nvfp4"), { family: "lfm3", size: "1.7B" })
  assert.ok(nameAffinity("qwen4:35b-a3b-nvfp4", "Qwen/Qwen4-35B-A3B") > nameAffinity("qwen4:35b-a3b-nvfp4", "Qwen/Qwen3.6-35B-A3B"))
})

test("fingerprints: a hard mismatch rejects, architecture/context only add evidence", () => {
  const [hf] = fingerprintFromHfConfig({ model_type: "lfm3", vocab_size: 128000, num_hidden_layers: 24, hidden_size: 2048, num_attention_heads: 16, num_key_value_heads: 4, max_position_embeddings: 262144 })
  assert.ok(hf)
  assert.equal(matchFingerprint({ architecture: "lfm3", layers: 24, hidden: 2048, vocabSize: 128000 }, hf).ok, true)
  assert.equal(matchFingerprint({ layers: 28, hidden: 2048, vocabSize: 128000 }, hf).ok, false)
  assert.equal(matchFingerprint({ architecture: "other", layers: 24, hidden: 2048 }, hf).ok, false, "two fields are not enough evidence")
})

test("Docker Model Runner: GGUF metadata from its native API (string values, per-layer lists)", async () => {
  const r = await autodetectEndpoint({ baseUrl: "http://localhost:12434/engines/v1", model: "docker.io/ai/lfm3:q4", name: "dmr" }, { http: recorded("dmr") })
  assert.equal(r.provider, "docker-model")
  assert.equal(r.endpoint.quant, "Q4_K_M")
  assert.equal(r.endpoint.contextLength, 16384)
  // The GGUF names LFM3-1.7B-Base as its base; a chat endpoint still gets the instruct tokenizer.
  assert.equal(r.endpoint.tokenizer, "LiquidAI/LFM3-1.7B", r.tokenizer.trace.join("\n"))
})

// A server like oMLX: every route answers 401 unless the request carries its key.
function keyedServer(key: string | undefined, seen: (string | undefined)[] = []): Transport {
  return async (url, init) => {
    const auth = init?.headers?.Authorization
    if (url.endsWith("/v1/models")) seen.push(auth)
    if (key && auth !== `Bearer ${key}`) return { status: 401, json: { error: { message: "API key required" } }, text: '{"error":{"message":"API key required"}}' }
    if (url.endsWith("/v1/models")) return { status: 200, json: { data: [{ id: "Qwen4-35B-A3B-oQ4h-mtp", owned_by: "omlx" }] }, text: "" }
    return { status: 404, text: "not found" }
  }
}
const omlx = "http://127.0.0.1:8000"
const qwen = { baseUrl: omlx, model: "Qwen4-35B-A3B-oQ4h-mtp", name: "q", tokenizer: "Qwen/Qwen4-35B-A3B" }

test("401 without a key: retried with $OPENAI_API_KEY, which the endpoint then keeps", async () => {
  const seen: (string | undefined)[] = []
  const r = await autodetectEndpoint(qwen, { http: keyedServer("sk-omlx", seen), env: { OPENAI_API_KEY: "sk-omlx" } })
  assert.deepEqual(r.problems, [])
  assert.equal(r.served.ok, true)
  assert.equal(r.endpoint.apiKeyEnv, "OPENAI_API_KEY")
  assert.deepEqual(seen, [undefined, "Bearer sk-omlx"], "first without a key, then with it")
  assert.ok(!JSON.stringify(r.endpoint).includes("sk-omlx"), "the key itself is never stored")
})

test("a server that asks for no key never receives one", async () => {
  const seen: (string | undefined)[] = []
  const r = await autodetectEndpoint(qwen, { http: keyedServer(undefined, seen), env: { OPENAI_API_KEY: "sk-real-openai" } })
  assert.deepEqual(seen, [undefined])
  assert.equal(r.endpoint.apiKeyEnv, undefined)
})

test("401 with no key, or a wrong one, says what to do", async () => {
  const none = await autodetectEndpoint(qwen, { http: keyedServer("sk-omlx"), env: {} })
  assert.equal(none.served.ok, false)
  assert.match(none.problems[0] ?? "", /needs an API key: start it as OPENAI_API_KEY=<key> gbench tui/)
  const wrong = await autodetectEndpoint(qwen, { http: keyedServer("sk-omlx"), env: { OPENAI_API_KEY: "sk-nope" } })
  assert.match(wrong.problems[0] ?? "", /rejected the key in \$OPENAI_API_KEY/)
  assert.equal(wrong.endpoint.apiKeyEnv, undefined)
  // An endpoint's own variable is used as is, and never swapped for OPENAI_API_KEY.
  const own = await autodetectEndpoint({ ...qwen, apiKeyEnv: "OMLX_KEY" }, { http: keyedServer("sk-omlx"), env: { OMLX_KEY: "sk-omlx", OPENAI_API_KEY: "sk-other" } })
  assert.equal(own.served.ok, true)
  assert.equal(own.endpoint.apiKeyEnv, "OMLX_KEY")
})

test("discovery lists a keyed server: its models with the key, 'needs a key' without it", async () => {
  const onlyOmlx: Transport = (url, init) => url.startsWith(`${omlx}/`) ? keyedServer("sk-omlx")(url, init) : Promise.resolve({ status: 0, text: "ECONNREFUSED" })
  const withKey = await discoverLocal(onlyOmlx, ["127.0.0.1"], { OPENAI_API_KEY: "sk-omlx" })
  assert.deepEqual(withKey.map((f) => [f.baseUrl, f.models, f.apiKeyEnv, f.needsKey]), [[`${omlx}/v1`, ["Qwen4-35B-A3B-oQ4h-mtp"], "OPENAI_API_KEY", undefined]])
  const without = await discoverLocal(onlyOmlx, ["127.0.0.1"], {})
  assert.deepEqual(without.map((f) => [f.baseUrl, f.models, f.needsKey]), [[`${omlx}/v1`, [], true]])
})
