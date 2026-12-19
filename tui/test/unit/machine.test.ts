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
import { machineWarnings, needsOf as needsIn } from "../../src/core/requirements.ts"
import { fromJson, type CatalogJson } from "../../src/gbench/catalog.ts"
import { detectSandbox } from "../../src/core/endpoints/sandbox-env.ts"
import { normArch, probeMachine, type MachineStatus } from "../../src/core/machine.ts"

const { catalog } = fromJson(JSON.parse(readFileSync(new URL("../fixtures/gbench-0.7.1/catalog.json", import.meta.url), "utf8")) as CatalogJson)
const needsOf = (suites: string[]) => needsIn(catalog, suites)

const machine = (over: Partial<MachineStatus> = {}): MachineStatus => ({
  os: "linux",
  arch: "amd64",
  bwrap: { ok: true, reason: "bubblewrap works" },
  docker: { ok: true, reason: "docker 28.0 (amd64)", arch: "amd64" },
  sandbox: { inside: false },
  ...over,
})

test("machine warnings say what this machine lacks, and only that", () => {
  assert.deepEqual(machineWarnings(needsOf(["gsm8k"]), machine()), [])
  assert.deepEqual(machineWarnings(needsOf(["cruxeval", "bfcl"]), machine()), [])
  const mac = machine({ os: "darwin", arch: "arm64", bwrap: { ok: false, reason: "darwin has no bubblewrap/prctl" }, docker: { ok: false, reason: "docker CLI not found" } })
  const w = machineWarnings(needsOf(["cruxeval", "bfcl"]), mac)
  assert.equal(w.length, 2)
  assert.match(w[0] ?? "", /Linux sandbox: darwin has no bubblewrap/)
  assert.match(w[1] ?? "", /need Docker: docker CLI not found/)
  // x86_64-only images on an arm64 Docker: a hint, never a block.
  const arm = machine({ arch: "arm64", docker: { ok: true, reason: "docker 28.0 (arm64)", arch: "arm64" } })
  const [amd] = machineWarnings(needsOf(["swe_bench_pro"]), arm)
  assert.match(amd ?? "", /swe_bench_pro has x86_64-only images.*DOCKER_DEFAULT_PLATFORM=linux\/amd64/)
  assert.deepEqual(machineWarnings(needsOf(["swe_bench_pro"]), machine()), [], "an amd64 Docker builds them natively")
  // Emulation already chosen (Settings → gBench environment, or the shell): say so, do not ask for it again.
  const emulated = machineWarnings(needsOf(["swe_bench_pro"]), arm, { DOCKER_DEFAULT_PLATFORM: "linux/amd64" })
  assert.equal(emulated.length, 1)
  assert.match(emulated[0] ?? "", /swe_bench_pro runs under amd64 emulation/)
  assert.doesNotMatch(emulated[0] ?? "", /set DOCKER_DEFAULT_PLATFORM/)
  assert.match(machineWarnings(needsOf(["swe_lancer"]), undefined)[0] ?? "", /swe_lancer need host prerequisites/)
})

test("architecture spellings", () => {
  assert.equal(normArch("aarch64"), "arm64")
  assert.equal(normArch("x86_64"), "amd64")
  assert.equal(normArch("riscv64"), undefined)
})

test("sandbox detection", () => {
  assert.deepEqual(detectSandbox({ SANDBOX_NAME: "dev" }, () => false), { inside: true, name: "dev" })
  assert.deepEqual(detectSandbox({}, (p) => p === "/etc/sandbox-persistent.sh"), { inside: true })
  assert.deepEqual(detectSandbox({}, () => false), { inside: false })
})

test("machine probe runs on this machine", async () => {
  const m = await probeMachine()
  assert.equal(typeof m.bwrap.ok, "boolean")
  assert.equal(typeof m.docker.ok, "boolean")
  assert.ok(m.arch === "arm64" || m.arch === "amd64")
})
