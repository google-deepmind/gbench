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
import { parseHelp, findFlag } from "../../src/gbench/capabilities.ts"
import { parseHfMemJson, pickForQuant } from "../../src/hfmem/hfmem.ts"

const fx = (f: string) => readFileSync(new URL(`../fixtures/hfmem-1.1.3/${f}`, import.meta.url), "utf8")

test("safetensors estimate is read as hf-mem reports it", () => {
  const r = parseHfMemJson(fx("lfm3-32k.json"))
  const e = r.estimates[0]
  assert.equal(r.version, "hf-mem@1.1.3")
  assert.equal(e?.totalBytes, 5301830225)
  assert.equal(e?.kvBytes, 716800000)
  assert.deepEqual(e?.layers, { full: 6, sliding: 5, state: 13 })
  assert.equal(e?.engine, "vllm")
})

test("fit against a GPU budget", () => {
  const e = parseHfMemJson(fx("lfm3-fit-4g.json")).estimates[0]
  assert.equal(e?.fit?.fits, false)
  assert.equal(e?.fit?.gpuMemory, 4294967296)
})

test("GGUF: one estimate per file; the served quant picks the file", () => {
  const r = parseHfMemJson(fx("lfm3-gguf.json"))
  assert.ok(r.estimates.length >= 3)
  assert.equal(pickForQuant(r.estimates, "nvfp4")?.file, "LFM3-1.7B-NVFP4.gguf")
  assert.equal(pickForQuant(r.estimates, "Q9_Z"), undefined)
  assert.equal(r.estimates[0]?.engine, "llama.cpp")
})

test("hf-mem's argparse help is understood by the same parser as gbench's", () => {
  const flags = parseHelp(fx("help.txt"))
  for (const f of ["--max-model-len", "--ctx-size", "--batch-size", "--kv-cache-dtype", "--gpu-memory", "--format", "--output"]) {
    assert.ok(findFlag({ version: "x", flags }, f), `missing ${f}`)
  }
})

test("non-JSON output becomes a clear error", () => {
  assert.throws(() => parseHfMemJson("hf-mem: error: The download server returned HTTP 403\n"), /403/)
})
