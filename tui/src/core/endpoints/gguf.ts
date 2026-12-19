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

// Reads the metadata header of a GGUF file (v2/v3) without loading tensors:
// name, architecture, quantization, context and the structural fingerprint.

import { closeSync, openSync, readSync, statSync } from "node:fs"

const FILE_TYPES: Record<number, string> = {
  0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 7: "Q8_0", 8: "Q5_0", 9: "Q5_1", 10: "Q2_K", 11: "Q3_K_S", 12: "Q3_K_M", 13: "Q3_K_L",
  14: "Q4_K_S", 15: "Q4_K_M", 16: "Q5_K_S", 17: "Q5_K_M", 18: "Q6_K", 19: "IQ2_XXS", 20: "IQ2_XS", 21: "Q2_K_S", 22: "IQ3_XS",
  23: "IQ3_XXS", 24: "IQ1_S", 25: "IQ4_NL", 26: "IQ3_S", 27: "IQ3_M", 28: "IQ2_S", 29: "IQ2_M", 30: "IQ4_XS", 31: "IQ1_M", 32: "BF16",
}

export interface GgufInfo {
  path: string
  version: number
  sizeBytes: number
  tensorCount: number
  metadata: Record<string, unknown>
  name?: string
  architecture?: string
  quant?: string
  contextLength?: number
  /** HF repo the file says it came from, when recorded. */
  sourceRepo?: string
}

class Reader {
  private fd: number
  private buf = Buffer.alloc(0)
  private bufStart = 0
  pos = 0
  constructor(path: string) {
    this.fd = openSync(path, "r")
  }
  close(): void {
    closeSync(this.fd)
  }
  private need(n: number): void {
    const end = this.pos + n
    if (this.pos >= this.bufStart && end <= this.bufStart + this.buf.length) return
    const size = Math.max(n, 4 * 1024 * 1024)
    const b = Buffer.alloc(size)
    const read = readSync(this.fd, b, 0, size, this.pos)
    if (read < n) throw new Error("unexpected end of GGUF header")
    this.buf = b.subarray(0, read)
    this.bufStart = this.pos
  }
  private at(): number {
    return this.pos - this.bufStart
  }
  u8(): number {
    this.need(1)
    const v = this.buf.readUInt8(this.at())
    this.pos += 1
    return v
  }
  u32(): number {
    this.need(4)
    const v = this.buf.readUInt32LE(this.at())
    this.pos += 4
    return v
  }
  u64(): number {
    this.need(8)
    const v = Number(this.buf.readBigUInt64LE(this.at()))
    this.pos += 8
    return v
  }
  skip(n: number): void {
    this.pos += n
  }
  str(): string {
    const n = this.u64()
    if (n > 64 * 1024 * 1024) throw new Error("GGUF string too long")
    this.need(n)
    const s = this.buf.toString("utf8", this.at(), this.at() + n)
    this.pos += n
    return s
  }
  value(type: number, depth = 0): unknown {
    switch (type) {
      case 0: return this.u8()
      case 1: { const v = this.u8(); return v > 127 ? v - 256 : v }
      case 2: this.need(2); { const v = this.buf.readUInt16LE(this.at()); this.pos += 2; return v }
      case 3: this.need(2); { const v = this.buf.readInt16LE(this.at()); this.pos += 2; return v }
      case 4: return this.u32()
      case 5: this.need(4); { const v = this.buf.readInt32LE(this.at()); this.pos += 4; return v }
      case 6: this.need(4); { const v = this.buf.readFloatLE(this.at()); this.pos += 4; return v }
      case 7: return this.u8() !== 0
      case 8: return this.str()
      case 9: {
        const itemType = this.u32()
        const n = this.u64()
        // Large arrays (tokenizer vocab, merges) are skipped; only their length is kept.
        if (n > 256 || depth > 0) {
          const width: Record<number, number> = { 0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8 }
          if (itemType === 8) for (let i = 0; i < n; i++) this.skip(this.u64())
          else if (width[itemType]) this.skip(n * (width[itemType] ?? 0))
          else for (let i = 0; i < n; i++) this.value(itemType, depth + 1)
          return { length: n }
        }
        return Array.from({ length: n }, () => this.value(itemType, depth + 1))
      }
      case 10: return this.u64()
      case 11: return this.u64()
      case 12: this.need(8); { const v = this.buf.readDoubleLE(this.at()); this.pos += 8; return v }
      default: throw new Error(`unknown GGUF value type ${type}`)
    }
  }
}

/** Quantization named in a model name or file name (NVFP4, Q4_K_M, IQ3_XS, BF16…). */
export function quantFromName(s: string): string | undefined {
  const m = s.match(/\b(NVFP4|MXFP4|IQ\d_[A-Z]+|Q\d_K_[SML]|Q\d_K|Q\d_\d|BF16|F16|F32)\b/i)
  return m?.[1]?.toUpperCase()
}

export function readGguf(path: string): GgufInfo {
  const r = new Reader(path)
  try {
    const magic = r.u32()
    if (magic !== 0x46554747) throw new Error(`${path} is not a GGUF file`)
    const version = r.u32()
    if (version < 2) throw new Error(`GGUF v${version} is not supported`)
    const tensorCount = r.u64()
    const kvCount = r.u64()
    const metadata: Record<string, unknown> = {}
    for (let i = 0; i < kvCount; i++) {
      const key = r.str()
      const type = r.u32()
      const v = r.value(type)
      // Keep the vocabulary size where fingerprints expect it.
      if (key === "tokenizer.ggml.tokens" && v && typeof v === "object" && "length" in v) metadata["tokenizer.ggml.tokens"] = new Array((v as { length: number }).length)
      else metadata[key] = v
    }
    const arch = typeof metadata["general.architecture"] === "string" ? (metadata["general.architecture"] as string) : undefined
    const ft = metadata["general.file_type"]
    const repoUrl = Object.entries(metadata).find(([k, v]) => /general\.(base_model\.0\.repo_url|source\.url|source\.huggingface\.repository)/.test(k) && typeof v === "string")?.[1] as string | undefined
    return {
      path,
      version,
      sizeBytes: statSync(path).size,
      tensorCount,
      metadata,
      name: (metadata["general.name"] as string | undefined) ?? (metadata["general.basename"] as string | undefined),
      architecture: arch,
      quant: quantFromName(`${String(metadata["general.name"] ?? "")} ${path}`) ?? (typeof ft === "number" ? FILE_TYPES[ft] : undefined),
      contextLength: arch ? (metadata[`${arch}.context_length`] as number | undefined) : undefined,
      sourceRepo: repoUrl?.replace(/^https?:\/\/huggingface\.co\//, ""),
    }
  } finally {
    r.close()
  }
}

/** Writes a minimal GGUF header (for tests and fixtures). */
export function buildGguf(meta: Record<string, string | number | string[]>): Buffer {
  const parts: Buffer[] = []
  const u32 = (n: number) => { const b = Buffer.alloc(4); b.writeUInt32LE(n); return b }
  const u64 = (n: number) => { const b = Buffer.alloc(8); b.writeBigUInt64LE(BigInt(n)); return b }
  const str = (s: string) => Buffer.concat([u64(Buffer.byteLength(s)), Buffer.from(s)])
  parts.push(u32(0x46554747), u32(3), u64(0), u64(Object.keys(meta).length))
  for (const [k, v] of Object.entries(meta)) {
    parts.push(str(k))
    if (typeof v === "string") parts.push(u32(8), str(v))
    else if (Array.isArray(v)) parts.push(u32(9), u32(8), u64(v.length), ...v.map(str))
    else parts.push(u32(4), u32(v))
  }
  return Buffer.concat(parts)
}
