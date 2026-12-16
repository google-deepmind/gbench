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

// `gbench tui endpoint add` against a tiny OpenAI-compatible server: adding
// the same URL and model again updates that endpoint instead of making a copy.

import { test } from "node:test"
import assert from "node:assert/strict"
import { execFile } from "node:child_process"
import { createServer } from "node:http"
import { mkdtempSync } from "node:fs"
import type { AddressInfo } from "node:net"
import { tmpdir } from "node:os"
import { join } from "node:path"
import { fileURLToPath } from "node:url"

const MAIN = fileURLToPath(new URL("../../src/main.ts", import.meta.url))

function gbt(e: NodeJS.ProcessEnv, ...args: string[]): Promise<any> {
  return new Promise((resolve) => execFile(process.execPath, [MAIN, ...args, "--json"], { env: e }, (_err, stdout) => resolve(JSON.parse(stdout))))
}

test("adding the same URL and model again updates the endpoint", { timeout: 60_000 }, async (t) => {
  const server = createServer((q, r) => {
    r.setHeader("content-type", "application/json")
    r.end(JSON.stringify(q.url?.endsWith("/models") ? { object: "list", data: [{ id: "m", object: "model" }] } : {}))
  })
  await new Promise<void>((ok) => server.listen(0, "127.0.0.1", ok))
  t.after(() => server.close())
  const port = (server.address() as AddressInfo).port
  const root = mkdtempSync(join(tmpdir(), "gbtui-ep-"))
  const e = {
    PATH: process.env.PATH, HOME: root, HF_HUB_OFFLINE: "1", NO_COLOR: "1",
    GBTUI_HOME: join(root, "config"), GBTUI_CACHE: join(root, "cache"), GBTUI_DATA: join(root, "data"),
  }
  const a = await gbt(e, "endpoint", "add", "--url", `http://127.0.0.1:${port}`, "--model", "m", "--tokenizer", "org/tok")
  assert.equal(a.ok, true, JSON.stringify(a.error))
  const b = await gbt(e, "endpoint", "add", "--url", `http://127.0.0.1:${port}/v1/`, "--model", "m", "--tokenizer", "org/other")
  assert.equal(b.data.endpoint.name, a.data.endpoint.name, "the same endpoint, with or without /v1")
  const list = await gbt(e, "endpoint", "list")
  assert.equal(list.data.total, 1)
  assert.equal(list.data.items[0].tokenizer, "org/other", "updated")
  const named = await gbt(e, "endpoint", "add", "--url", `http://127.0.0.1:${port}`, "--model", "m", "--tokenizer", "org/tok", "--name", "second")
  assert.equal(named.data.endpoint.name, "second", "an explicit --name still makes another")
})

test("doctor probes an endpoint with its own key, and says when the key is refused", { timeout: 60_000 }, async (t) => {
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
  const port = (server.address() as AddressInfo).port
  const root = mkdtempSync(join(tmpdir(), "gbtui-ep-"))
  const e = {
    PATH: process.env.PATH, HOME: root, HF_HUB_OFFLINE: "1", NO_COLOR: "1", STUDIO_KEY: "sk-right",
    GBTUI_HOME: join(root, "config"), GBTUI_CACHE: join(root, "cache"), GBTUI_DATA: join(root, "data"),
    GBTUI_GBENCH: fileURLToPath(new URL("../fake/gbench", import.meta.url)), FAKE_GBENCH_MODE: "ok",
  }
  const a = await gbt(e, "endpoint", "add", "--url", `http://127.0.0.1:${port}`, "--model", "m", "--tokenizer", "org/tok", "--name", "keyed", "--api-key-env", "STUDIO_KEY")
  assert.equal(a.ok, true, JSON.stringify(a.error))
  const check = (d: any) => d.data.checks.find((c: { name: string }) => c.name === "endpoint keyed")
  assert.equal(check(await gbt(e, "doctor")).ok, true, "answers with $STUDIO_KEY: not unreachable")
  const wrong = check(await gbt({ ...e, STUDIO_KEY: "sk-wrong" }, "doctor"))
  assert.equal(wrong.ok, false)
  assert.match(wrong.detail, /rejected the key in \$STUDIO_KEY/)
})
