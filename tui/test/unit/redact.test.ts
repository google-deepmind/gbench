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
import { createRedactor, isSecretName, REDACTED } from "../../src/gbench/redact.ts"
import { chmodSync, mkdirSync, mkdtempSync, writeFileSync } from "node:fs"
import { tmpdir } from "node:os"
import { join } from "node:path"
import { gbenchEnv, gbenchPython, locateGbench } from "../../src/gbench/locate.ts"

const env = {
  OPENAI_API_KEY: "sk-live-abcdef123456",
  MY_SERVICE_TOKEN: "tok_9f8e7d6c5b4a",
  GEMINI_API_KEYS: "key-one-11111111,key-two-22222222",
  SHORT_TOKEN: "abc",
  OTHER: "not secret at all",
  DB_URL: "postgres://user:hunter2hunter2@db:5432/x",
  HF_TOKEN_PATH: "/nonexistent",
}

test("secret names follow the list and the suffix rule", () => {
  assert.ok(isSecretName("OPENAI_API_KEY"))
  assert.ok(isSecretName("FOO_ACCESS_KEY"))
  assert.ok(!isSecretName("HF_HOME"))
})

test("values are hidden raw, per part, url-encoded and in URLs", () => {
  const r = createRedactor(env)
  const line = "auth sk-live-abcdef123456 / key-two-22222222 / tok_9f8e7d6c5b4a / postgres://user:hunter2hunter2@db / abc / not secret at all"
  const out = r.text(line)
  assert.ok(!out.includes("sk-live"), out)
  assert.ok(!out.includes("key-two"), out)
  assert.ok(!out.includes("hunter2"), out)
  assert.ok(out.includes(" abc "), "short values are not secrets")
  assert.ok(out.includes("not secret at all"))
  assert.equal(r.text("q=sk-live-abcdef123456"), `q=${REDACTED}`)
})

test("json is walked, keys included", () => {
  const r = createRedactor(env)
  const out = r.json({ a: ["sk-live-abcdef123456"], "tok_9f8e7d6c5b4a": 1, n: 3 })
  assert.deepEqual(out, { a: [REDACTED], [REDACTED]: 1, n: 3 })
})

test("child env is unbuffered and drops web tokens", () => {
  const e = gbenchEnv({ GBENCH_WEB_TOKEN: "x", PATH: "/bin" }, { GBENCH_SANDBOX: "required" })
  assert.equal(e.PYTHONUNBUFFERED, "1")
  assert.equal(e.GBENCH_WEB_TOKEN, undefined)
  assert.equal(e.GBENCH_SANDBOX, "required")
})

test("gbench and its Python: GBTUI_GBENCH / GBTUI_PYTHON, else PATH and the script's shebang", () => {
  const dir = mkdtempSync(join(tmpdir(), "gbtui-locate-"))
  const bin = join(dir, "venv", "bin")
  mkdirSync(bin, { recursive: true })
  const exe = (p: string, text: string) => {
    writeFileSync(p, text)
    chmodSync(p, 0o755)
    return p
  }
  const py = exe(join(bin, "python3.12"), "#!/bin/sh\n")
  const gbench = exe(join(bin, "gbench"), `#!${py}\nimport gbench.cli\n`)
  assert.deepEqual(locateGbench({ GBTUI_GBENCH: gbench, PATH: "" }), { bin: gbench, source: "env" })
  assert.deepEqual(locateGbench({ PATH: bin }), { bin: gbench, source: "path" })
  assert.equal(locateGbench({ PATH: "" }), undefined)
  assert.equal(gbenchPython(gbench, { PATH: "" }), py, "the shebang's interpreter")
  assert.equal(gbenchPython("gbench", { PATH: bin }), py)
  assert.equal(gbenchPython(gbench, { GBTUI_PYTHON: py }), py, "GBTUI_PYTHON wins")
  const env = exe(join(bin, "gbench-env"), "#!/usr/bin/env python3\n")
  const sibling = exe(join(bin, "python"), "#!/bin/sh\n")
  assert.equal(gbenchPython(env, { PATH: "" }), sibling, "an env shebang falls back to the python next to it")
})
