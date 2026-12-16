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
import { mkdtempSync, writeFileSync } from "node:fs"
import { tmpdir } from "node:os"
import { join } from "node:path"
import { buildGguf, quantFromName, readGguf } from "../../src/core/endpoints/gguf.ts"
import { fingerprintFromGguf } from "../../src/core/endpoints/fingerprint.ts"
import { endpointForGguf, llamaServerCommand } from "../../src/core/endpoints/local.ts"

test("GGUF header: name, arch, quant from the name, source repo, fingerprint", () => {
  const dir = mkdtempSync(join(tmpdir(), "gbtui-gguf-"))
  const path = join(dir, "m.gguf")
  writeFileSync(path, buildGguf({
    "general.architecture": "lfm3",
    "general.name": "LFM3 1.7B NVFP4",
    "general.file_type": 7,
    "general.base_model.0.repo_url": "https://huggingface.co/LiquidAI/LFM3-1.7B",
    "lfm3.block_count": 24,
    "lfm3.embedding_length": 2048,
    "lfm3.attention.head_count": 16,
    "lfm3.context_length": 262144,
    "tokenizer.ggml.tokens": ["a", "b", "c"],
  }))
  const g = readGguf(path)
  assert.equal(g.architecture, "lfm3")
  assert.equal(g.quant, "NVFP4", "the name wins over the numeric file type")
  assert.equal(g.sourceRepo, "LiquidAI/LFM3-1.7B")
  assert.equal(g.contextLength, 262144)
  const fp = fingerprintFromGguf(g.metadata)
  assert.deepEqual([fp.layers, fp.hidden, fp.heads, fp.vocabSize], [24, 2048, 16, 3])
  const ep = endpointForGguf(g, "lfm3-gguf", 8081)
  assert.equal(ep.baseUrl, "http://127.0.0.1:8081/v1")
  const cmd = llamaServerCommand({ ...ep, extraArgs: '--temp 0 --chat-template-file "a b.jinja"' }, 8081)
  assert.deepEqual(cmd.slice(0, 3), ["llama-server", "-m", path])
  assert.deepEqual(cmd.slice(-4), ["--temp", "0", "--chat-template-file", "a b.jinja"])
})

test("per-layer kv heads (hybrid models) use the max", () => {
  const fp = fingerprintFromGguf({ "general.architecture": "x", "x.attention.head_count_kv": [0, 0, 4, 0, 4], "x.block_count": 5 })
  assert.equal(fp.kvHeads, 4)
})

test("quantization names", () => {
  assert.equal(quantFromName("Qwen-7B-Q4_K_M.gguf"), "Q4_K_M")
  assert.equal(quantFromName("model-IQ3_XS"), "IQ3_XS")
  assert.equal(quantFromName("plain"), undefined)
})
