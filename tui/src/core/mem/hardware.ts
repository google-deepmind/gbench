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

// What this machine has: RAM, GPUs (NVIDIA / AMD), Apple unified memory.

import { cpus, platform } from "node:os"
import { run } from "../proc.ts"
import { memoryUsage } from "./sysmem.ts"

export interface Gpu {
  name: string
  memoryGb: number
  usedGb?: number
  vendor: "nvidia" | "amd" | "apple"
}

export interface Hardware {
  platform: string
  cpu: string
  cores: number
  ramGb: number
  freeRamGb: number
  gpus: Gpu[]
  /** Memory a model can use: total VRAM, or ~75% of unified memory on Apple silicon. */
  usableGb: number
  unified: boolean
}

const GB = 1024 ** 3

export async function detectHardware(): Promise<Hardware> {
  const gpus: Gpu[] = []
  const nv = await run("nvidia-smi", ["--query-gpu=name,memory.total,memory.used", "--format=csv,noheader,nounits"], { timeoutMs: 5000 })
  if (nv.code === 0) {
    for (const line of nv.stdout.trim().split("\n")) {
      const [name, total, used] = line.split(",").map((s) => s.trim())
      if (name) gpus.push({ name, memoryGb: Number(total) / 1024, usedGb: Number(used) / 1024, vendor: "nvidia" })
    }
  }
  if (!gpus.length) {
    const amd = await run("rocm-smi", ["--showmeminfo", "vram", "--json"], { timeoutMs: 5000 })
    if (amd.code === 0) {
      try {
        const j = JSON.parse(amd.stdout) as Record<string, Record<string, string>>
        for (const [card, v] of Object.entries(j)) {
          const total = Number(v["VRAM Total Memory (B)"] ?? 0)
          if (total) gpus.push({ name: card, memoryGb: total / GB, usedGb: Number(v["VRAM Total Used Memory (B)"] ?? 0) / GB, vendor: "amd" })
        }
      } catch {
        // unknown rocm-smi format
      }
    }
  }
  const mem = await memoryUsage()
  const ramGb = mem.totalBytes / GB
  const unified = platform() === "darwin" && process.arch === "arm64"
  if (unified) gpus.push({ name: cpus()[0]?.model ?? "Apple silicon", memoryGb: ramGb, vendor: "apple" })
  const vram = gpus.filter((g) => g.vendor !== "apple").reduce((a, g) => a + g.memoryGb, 0)
  return {
    platform: `${platform()} ${process.arch}`,
    cpu: cpus()[0]?.model ?? "?",
    cores: cpus().length,
    ramGb,
    freeRamGb: (mem.totalBytes - mem.usedBytes) / GB,
    gpus,
    usableGb: vram || (unified ? ramGb * 0.75 : ramGb),
    unified,
  }
}
