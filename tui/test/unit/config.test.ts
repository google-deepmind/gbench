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
import { mkdtempSync, readFileSync, readdirSync, writeFileSync, mkdirSync } from "node:fs"
import { tmpdir } from "node:os"
import { join } from "node:path"
import { Config, endpointNameFor } from "../../src/core/config.ts"
import { pidAlive, tryLock } from "../../src/core/lock.ts"
import { resolvePaths } from "../../src/core/paths.ts"

const fresh = () => resolvePaths({ GBTUI_HOME: mkdtempSync(join(tmpdir(), "gbtui-cfg-")), GBTUI_CACHE: "/tmp/x", GBTUI_DATA: "/tmp/y" })

test("defaults when there is no file; endpoints round-trip", async () => {
  const paths = fresh()
  const c = new Config(paths)
  assert.equal(c.settings.theme, "gdm")
  await c.upsertEndpoint({ name: "lfm3", baseUrl: "http://host.docker.internal:11434/v1", model: "lfm3:1.7b-nvfp4" })
  const again = new Config(paths)
  assert.equal(again.settings.active, "lfm3")
  assert.equal(again.endpoint()?.model, "lfm3:1.7b-nvfp4")
  assert.equal(await again.removeEndpoint("lfm3"), true)
  assert.equal(new Config(paths).settings.endpoints.length, 0)
})

test("unknown keys survive, missing nested keys get defaults", () => {
  const paths = fresh()
  mkdirSync(paths.config, { recursive: true })
  writeFileSync(join(paths.config, "config.json"), JSON.stringify({ theme: "nord", future: { x: 1 }, docker: { image: "custom" } }))
  const c = new Config(paths)
  assert.equal(c.settings.theme, "nord")
  assert.deepEqual(c.settings.future, { x: 1 })
  assert.deepEqual(c.settings.docker, { image: "custom" }, "keys from older versions survive untouched")
})

test("a corrupt file is backed up, not fatal", () => {
  const paths = fresh()
  mkdirSync(paths.config, { recursive: true })
  writeFileSync(join(paths.config, "config.json"), "{ not json")
  const c = new Config(paths)
  assert.equal(c.settings.theme, "gdm")
  assert.ok(readdirSync(paths.config).some((f) => f.startsWith("config.json.corrupt-")))
})

test("locks: exclusive, stale ones are taken over", () => {
  const dir = mkdtempSync(join(tmpdir(), "gbtui-lock-"))
  const p = join(dir, "run.lock")
  const a = tryLock(p, "a")
  assert.ok("release" in a)
  const b = tryLock(p, "b")
  assert.ok("holder" in b && b.holder.pid === process.pid)
  if ("release" in a) a.release()
  writeFileSync(p, JSON.stringify({ pid: 999999, started: "" }))
  assert.equal(pidAlive(999999), false)
  const c = tryLock(p, "c")
  assert.ok("release" in c, "stale lock taken over")
  assert.match(readFileSync(p, "utf8"), /"label":"c"/)
})

test("endpoint names are safe and unique", () => {
  assert.equal(endpointNameFor("lfm3:1.7b-nvfp4"), "lfm3-1.7b-nvfp4")
  assert.equal(endpointNameFor("hf.co/openbmb/MiniCPM5-GGUF:Q8_0"), "openbmb-MiniCPM5-GGUF-Q8_0")
  assert.equal(endpointNameFor("a", ["a", "a-2"]), "a-3")
})
