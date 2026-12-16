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

// gbench tui mem | hardware: memory fit via hf-mem, against this machine.

import { detectHardware } from "../../core/mem/hardware.ts"
import { estimateServed, HfMem, HfMemError } from "../../hfmem/hfmem.ts"
import { CliError } from "../envelope.ts"
import { register } from "../registry.ts"

const GB = 1024 ** 3
const gb = (b: number | undefined) => (b === undefined ? "-" : `${(b / GB).toFixed(2)} GiB`)

register(
  {
    name: "hardware",
    summary: "This machine: RAM, GPUs, memory usable by a model",
    opts: [],
    async run() {
      const h = await detectHardware()
      return {
        data: { platform: h.platform, cpu: h.cpu, cores: h.cores, ram_gb: h.ramGb, free_ram_gb: h.freeRamGb, gpus: h.gpus.map((g) => ({ name: g.name, memory_gb: g.memoryGb, used_gb: g.usedGb, vendor: g.vendor })), usable_gb: h.usableGb, unified_memory: h.unified },
        text: [`${h.platform} · ${h.cpu} × ${h.cores}`, `RAM ${h.ramGb.toFixed(1)} GiB (${h.freeRamGb.toFixed(1)} free)`, ...h.gpus.map((g) => `GPU ${g.name} · ${g.memoryGb.toFixed(1)} GiB`), `usable for a model: ${h.usableGb.toFixed(1)} GiB${h.unified ? " (75% of unified memory)" : ""}`].join("\n"),
      }
    },
  },
  {
    name: "mem",
    summary: "Memory needed to serve a model (hf-mem), and whether it fits here",
    opts: [
      { name: "model", type: "string", positional: true, description: "HF repo (default: the active endpoint's)" },
      { name: "endpoint", alias: "e", type: "string", description: "Use this endpoint's repo and quantization" },
      { name: "context", type: "number", description: "Context length (tokens)" },
      { name: "batch", type: "number", description: "Concurrent sequences" },
      { name: "kv-dtype", type: "string", description: "KV cache dtype (auto, fp8, q8_0, ...)" },
      { name: "gpu-memory", type: "number", description: "GiB available (default: detected)" },
    ],
    async run(ctx) {
      const { svc, args } = ctx
      const ep = args.model ? undefined : svc.config.endpoint(args.endpoint as string | undefined)
      const repo = (args.model as string | undefined) ?? ep?.hfRepo ?? ep?.tokenizer
      if (!repo) throw new CliError("invalid_args", "give a Hugging Face repo, or add an endpoint first")
      const hw = await detectHardware()
      const gpuMemoryGb = (args.gpuMemory as number | undefined) ?? hw.usableGb
      try {
        const r = await estimateServed(new HfMem(), repo, ep?.quant, { context: args.context as number | undefined, batch: args.batch as number | undefined, kvDtype: args.kvDtype as string | undefined, gpuMemoryGb, hfToken: svc.env.HF_TOKEN })
        const e = r.estimate
        const fits = e.fit?.fits ?? (e.recommendedBytes ?? e.totalBytes) <= gpuMemoryGb * GB
        const data = {
          hf_mem: r.version, source: r.source, model: e.model, file: e.file, format: e.format, engine: e.engine,
          total_bytes: e.totalBytes, recommended_bytes: e.recommendedBytes, weights_bytes: e.weightsBytes, kv_cache_bytes: e.kvBytes, kv_dtype: e.kvDtype,
          context_length: e.contextLength, batch_size: e.batch, layers: e.layers, overhead_bytes: e.overheadBytes,
          available_gb: gpuMemoryGb, fits, fit: e.fit, warnings: e.warnings,
        }
        const text = [
          `${e.model}${e.file ? ` · ${e.file}` : ""} (${r.version}, ${e.engine ?? "?"} reference)`,
          `  weights   ${gb(e.weightsBytes)}`,
          `  KV cache  ${gb(e.kvBytes)}  (${e.kvDtype ?? "?"} · ctx ${e.contextLength ?? "?"} · batch ${e.batch ?? "?"}${e.layers ? ` · layers full ${e.layers.full ?? 0}/sliding ${e.layers.sliding ?? 0}/state ${e.layers.state ?? 0}` : ""})`,
          `  overhead  ${gb(e.overheadBytes)}`,
          `  total     ${gb(e.totalBytes)}   recommended ${gb(e.recommendedBytes)}`,
          `  ${fits ? "✓ fits" : "✗ does not fit"} in ${gpuMemoryGb.toFixed(1)} GiB`,
          ...e.warnings.map((w) => `  ⚠ ${w}`),
        ].join("\n")
        return { data, text }
      } catch (err) {
        if (err instanceof HfMemError) throw new CliError("internal_error", `hf-mem: ${err.message}`, { hint: err.hint })
        throw err
      }
    },
  },
)
