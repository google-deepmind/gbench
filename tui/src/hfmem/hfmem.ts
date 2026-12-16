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

// The only module that knows hf-mem (https://github.com/alvarobartt/hf-mem).
// gbtui consumes its CLI (`-o json`) exactly as it consumes gbench's: flags are
// checked against its --help, output is read leniently, nothing is re-computed.

import { findFlag, parseHelp, type FlagSpec } from "../gbench/capabilities.ts"
import { arr, isObj, num, str, type Json } from "../gbench/artifacts.ts"
import { run, which } from "../core/proc.ts"

export interface MemEstimate {
  model: string
  format: string
  file?: string
  totalBytes: number
  recommendedBytes?: number
  weightsBytes?: number
  params?: number
  kvBytes?: number
  kvDtype?: string
  contextLength?: number
  batch?: number
  layers?: { full?: number; sliding?: number; state?: number }
  overheadBytes?: number
  engine?: string
  fit?: { gpuMemory: number; usable?: number; required?: number; fits?: boolean; maxContext?: number; gpusNeeded?: number }
  warnings: string[]
  raw: Json
}

export interface MemResult {
  version: string
  estimates: MemEstimate[]
}

export class HfMemError extends Error {
  readonly hint?: string
  constructor(message: string, hint?: string) {
    super(message)
    this.name = "HfMemError"
    this.hint = hint
  }
}

function one(raw: Json, model: string, format: string): MemEstimate {
  const w = isObj(raw.weights) ? raw.weights : {}
  const kv = isObj(raw.kv_cache) ? raw.kv_cache : {}
  const ov = isObj(raw.overhead) ? raw.overhead : {}
  const fit = isObj(raw.fit) ? raw.fit : undefined
  const layers = isObj(kv.layers) ? kv.layers : undefined
  return {
    model,
    format,
    file: str(raw.file),
    totalBytes: num(raw.total) ?? 0,
    recommendedBytes: num(raw.recommended_gpu_memory),
    weightsBytes: num(w.bytes),
    params: num(w.params),
    kvBytes: num(kv.bytes),
    kvDtype: str(kv.dtype),
    contextLength: num(kv.max_model_len),
    batch: num(kv.batch_size),
    layers: layers ? { full: num(layers.full), sliding: num(layers.sliding), state: num(layers.state) } : undefined,
    overheadBytes: num(ov.bytes),
    engine: str(ov.reference_engine),
    fit: fit ? { gpuMemory: num(fit.gpu_memory) ?? 0, usable: num(fit.usable), required: num(fit.required), fits: typeof fit.fits === "boolean" ? fit.fits : undefined, maxContext: num(fit.max_model_len), gpusNeeded: num(fit.needed) } : undefined,
    warnings: arr(raw.warnings).map((x) => String(x)),
    raw,
  }
}

/** Reads hf-mem's JSON: one estimate (safetensors) or one per file (GGUF). */
export function parseHfMemJson(text: string): MemResult {
  let raw: unknown
  try {
    raw = JSON.parse(text)
  } catch {
    throw new HfMemError(text.trim().split("\n").slice(-1)[0] || "hf-mem returned no JSON")
  }
  if (!isObj(raw)) throw new HfMemError("unexpected hf-mem output")
  const model = str(raw.model) ?? "?"
  const format = str(raw.format) ?? "?"
  const files = arr(raw.files).filter(isObj)
  return { version: str(raw.version) ?? "hf-mem", estimates: files.length ? files.map((f) => one(f, model, format)) : [one(raw, model, format)] }
}

/** Picks the GGUF file that matches a served quantization (e.g. nvfp4, Q4_K_M). */
export function pickForQuant(estimates: MemEstimate[], quant: string | undefined): MemEstimate | undefined {
  if (!quant) return estimates[0]
  const q = quant.toLowerCase().replace(/[^a-z0-9]/g, "")
  return estimates.find((e) => (e.file ?? "").toLowerCase().replace(/[^a-z0-9]/g, "").includes(q)) ?? undefined
}

export interface HfMemOptions {
  context?: number
  batch?: number
  kvDtype?: string
  gpuMemoryGb?: number
  format?: "safetensors" | "gguf"
  engine?: "vllm" | "sglang"
  hfToken?: string
}

export class HfMem {
  private cmd?: string[]
  private flags?: FlagSpec[]

  /** hf-mem on PATH, else `uvx hf-mem` (no install needed). */
  async locate(): Promise<string[]> {
    if (this.cmd) return this.cmd
    if (await which("hf-mem")) this.cmd = ["hf-mem"]
    else if (await which("uvx")) this.cmd = ["uvx", "hf-mem"]
    else throw new HfMemError("hf-mem is not available", "install uv (https://docs.astral.sh/uv/) or: uv tool install hf-mem")
    return this.cmd
  }

  private async exec(args: string[], timeoutMs = 180_000, env: NodeJS.ProcessEnv = process.env): Promise<{ code: number | null; stdout: string; stderr: string }> {
    const cmd = await this.locate()
    return run(cmd[0] as string, [...cmd.slice(1), ...args], { timeoutMs, env })
  }

  async capabilities(): Promise<FlagSpec[]> {
    if (!this.flags) this.flags = parseHelp((await this.exec(["--help"], 120_000)).stdout)
    return this.flags
  }

  async estimate(model: string, o: HfMemOptions = {}): Promise<MemResult> {
    const flags = await this.capabilities()
    const args = [model, "-o", "json"]
    const add = (flag: string, value: string | number | undefined) => {
      if (value === undefined) return
      if (!findFlag({ version: "hf-mem", flags }, flag)) throw new HfMemError(`this hf-mem has no ${flag}`, "upgrade: uv tool upgrade hf-mem (or clear uvx's cache)")
      args.push(flag, String(value))
    }
    add("--format", o.format)
    add(o.format === "gguf" ? "--ctx-size" : "--max-model-len", o.context)
    add("--batch-size", o.batch)
    if (o.kvDtype && o.kvDtype !== "auto") add(o.format === "gguf" ? "--cache-type-k" : "--kv-cache-dtype", o.kvDtype)
    if (o.kvDtype && o.kvDtype !== "auto" && o.format === "gguf") add("--cache-type-v", o.kvDtype)
    add("--gpu-memory", o.gpuMemoryGb !== undefined ? `${o.gpuMemoryGb.toFixed(1)}GiB` : undefined)
    add("--engine", o.engine)
    // The token travels by environment, never on the command line.
    const env = o.hfToken ? { ...process.env, HF_TOKEN: o.hfToken } : process.env
    const r = await this.exec(args, 240_000, env)
    if (r.code !== 0) throw new HfMemError((r.stderr || r.stdout).trim().split("\n").slice(-1)[0] || `hf-mem exited ${r.code}`)
    return parseHfMemJson(r.stdout)
  }
}

/** For a served endpoint: the GGUF file matching its quant when one exists, else the safetensors repo. */
export async function estimateServed(hm: HfMem, repo: string, quant: string | undefined, o: HfMemOptions): Promise<{ estimate: MemEstimate; source: string; version: string }> {
  const ggufQuant = quant && !/^(bf16|f16|fp16|f32)$/i.test(quant)
  if (ggufQuant) {
    for (const candidate of [`${repo}-GGUF`, repo]) {
      try {
        const r = await hm.estimate(candidate, { ...o, format: "gguf" })
        const e = pickForQuant(r.estimates, quant)
        if (e) return { estimate: e, source: `${candidate} · ${e.file} (matches ${quant})`, version: r.version }
      } catch {
        // no GGUF there: try the next source
      }
    }
  }
  const r = await hm.estimate(repo, { ...o, format: "safetensors" })
  const e = r.estimates[0]
  if (!e) throw new HfMemError(`hf-mem returned no estimate for ${repo}`)
  return { estimate: e, source: `${repo} (safetensors${quant ? `; ${quant} weights not found, unquantized size shown` : ""})`, version: r.version }
}
