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

// Renders a TUI screen headless to a PNG (one 8×16 block per cell: background,
// half blocks, glyphs approximated as coloured strokes). For checking colours
// and animation frames without a terminal:
//   node scripts/snapshot.ts out.png [screen] [cols]x[rows] [ms]

import { writeFileSync } from "node:fs"
import { deflateSync } from "node:zlib"
import { createServices } from "../src/core/services.ts"
import { renderHeadless } from "../src/ui/app.ts"
import type { Screen } from "../src/ui/state.ts"

const [out = "snapshot.png", screen = "home", size = "120x40", ms = "1500"] = process.argv.slice(2)
const [cols, rows] = size.split("x").map(Number) as [number, number]
const svc = createServices(process.env)
const { app, ui } = await renderHeadless(svc, { columns: cols, rows })
ui.reduced = process.env.REDUCED === "1"
if (screen !== "home") {
  const mod = (await import(`../src/ui/screens/${screen}.ts`)) as { default: () => Screen }
  ui.push(mod.default())
  await new Promise((r) => setTimeout(r, 400))
}
for (let t = 0; t < Number(ms); t += 100) app.advance(100)
app.settle()

const CW = 8
const CH = 16
const W = cols * CW
const H = rows * CH
const px = Buffer.alloc(W * H * 3)
const parse = (c: unknown, fallback: number): number => {
  if (typeof c === "string" && c.startsWith("#")) return Number.parseInt(c.slice(1), 16)
  if (typeof c === "number" && c < 0x1000000 && c > 255) return c
  return fallback
}
const fill = (x0: number, y0: number, w: number, h: number, c: number) => {
  for (let y = y0; y < y0 + h; y++) for (let x = x0; x < x0 + w; x++) {
    if (x < 0 || y < 0 || x >= W || y >= H) continue
    const i = (y * W + x) * 3
    px[i] = (c >> 16) & 255
    px[i + 1] = (c >> 8) & 255
    px[i + 2] = c & 255
  }
}
for (let y = 0; y < rows; y++) for (let x = 0; x < cols; x++) {
  const cell = app.cell(x, y)
  const bg = parse(cell.bg, 0x0b0e17)
  const fg = parse(cell.fg, 0xdddddd)
  fill(x * CW, y * CH, CW, CH, bg)
  const ch = cell.text
  if (!ch || ch === " ") continue
  const cp = ch.codePointAt(0) ?? 32
  if (cp === 0x2580) fill(x * CW, y * CH, CW, CH / 2, fg) // upper half
  else if (cp >= 0x2581 && cp <= 0x2588) { const h = Math.round(((cp - 0x2580) / 8) * CH); fill(x * CW, y * CH + CH - h, CW, h, fg) }
  else if (cp >= 0x2589 && cp <= 0x258f) { const w = Math.round(((0x2590 - cp) / 8) * CW); fill(x * CW, y * CH, w, CH, fg) }
  else if (cp === 0x2500 || cp === 0x2501 || cp === 0x2501) fill(x * CW, y * CH + CH / 2, CW, 1, fg)
  else if (cp === 0x2502) fill(x * CW + CW / 2, y * CH, 1, CH, fg)
  else if (cp >= 0x2800 && cp <= 0x28ff) {
    const b = cp - 0x2800
    const dots = [[0x01, 0, 0], [0x02, 0, 1], [0x04, 0, 2], [0x40, 0, 3], [0x08, 1, 0], [0x10, 1, 1], [0x20, 1, 2], [0x80, 1, 3]] as const
    for (const [bit, dx, dy] of dots) if (b & bit) fill(x * CW + dx * 4 + 1, y * CH + dy * 4 + 1, 2, 2, fg)
  }
  else fill(x * CW + 1, y * CH + 4, CW - 2, CH - 8, fg) // a glyph: a soft stroke of its colour
}
// PNG encoder (RGB, no filter).
const raw = Buffer.alloc((W * 3 + 1) * H)
for (let y = 0; y < H; y++) px.copy(raw, y * (W * 3 + 1) + 1, y * W * 3, (y + 1) * W * 3)
const crcTable = Array.from({ length: 256 }, (_, n) => { let c = n; for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1; return c >>> 0 })
const crc = (b: Buffer) => { let c = 0xffffffff; for (const v of b) c = (crcTable[(c ^ v) & 255] as number) ^ (c >>> 8); return (c ^ 0xffffffff) >>> 0 }
const chunk = (type: string, data: Buffer) => { const len = Buffer.alloc(4); len.writeUInt32BE(data.length); const td = Buffer.concat([Buffer.from(type), data]); const c = Buffer.alloc(4); c.writeUInt32BE(crc(td)); return Buffer.concat([len, td, c]) }
const ihdr = Buffer.alloc(13)
ihdr.writeUInt32BE(W, 0); ihdr.writeUInt32BE(H, 4); ihdr[8] = 8; ihdr[9] = 2
writeFileSync(out, Buffer.concat([Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]), chunk("IHDR", ihdr), chunk("IDAT", deflateSync(raw)), chunk("IEND", Buffer.alloc(0))]))
console.log(out)
process.exit(0)
