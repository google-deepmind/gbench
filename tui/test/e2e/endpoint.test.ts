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

// Endpoints against a tiny OpenAI-compatible server that wants a key: the
// probe the Endpoints screen makes uses the endpoint's own key, falls back to
// $OPENAI_API_KEY, and says when the key is refused.

import { test } from "node:test"
import assert from "node:assert/strict"
import { createServer } from "node:http"
import type { AddressInfo } from "node:net"
import { keyHint, listWithKey, needsKey } from "../../src/core/endpoints/autodetect.ts"
import { fetchTransport } from "../../src/core/endpoints/http.ts"

test("an endpoint's key is used, the fallback found, and a refused key named", { timeout: 60_000 }, async (t) => {
  const server = createServer((q, r) => {
    r.setHeader("content-type", "application/json")
    if (q.headers.authorization !== "Bearer sk-right") {
      r.statusCode = 401
      r.end(JSON.stringify({ detail: "Invalid or expired API key" }))
      return
    }
    r.end(JSON.stringify(q.url?.endsWith("/models") ? { object: "list", data: [{ id: "m", object: "model" }] } : {}))
  })
  await new Promise<void>((ok) => server.listen(0, "127.0.0.1", ok))
  t.after(() => server.close())
  const url = `http://127.0.0.1:${(server.address() as AddressInfo).port}/v1`

  const own = await listWithKey(fetchTransport, url, { STUDIO_KEY: "sk-right" }, "STUDIO_KEY")
  assert.deepEqual([own.served.ok, own.served.ids, own.apiKeyEnv], [true, ["m"], "STUDIO_KEY"], "answers with $STUDIO_KEY")

  const fallback = await listWithKey(fetchTransport, url, { OPENAI_API_KEY: "sk-right" })
  assert.equal(fallback.apiKeyEnv, "OPENAI_API_KEY", "no key named: $OPENAI_API_KEY is tried and remembered")

  const wrong = await listWithKey(fetchTransport, url, { STUDIO_KEY: "sk-wrong" }, "STUDIO_KEY")
  assert.equal(wrong.served.ok, false)
  assert.ok(needsKey(wrong.served))
  assert.match(keyHint(url, "STUDIO_KEY", { STUDIO_KEY: "sk-wrong" }), /rejected the key in \$STUDIO_KEY/)
  assert.match(keyHint(url, undefined, {}), /needs an API key: start it as OPENAI_API_KEY=<key> gbench tui/)
})
