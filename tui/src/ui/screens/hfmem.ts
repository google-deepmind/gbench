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

// Memory fit: hf-mem's estimate for the active endpoint's model (or any repo),
// as a stacked bar against what this machine can give it. Change context,
// batch or KV dtype and the estimate is recomputed.

import { split, truncate, wrap } from "tui"
import { detectHardware, type Hardware } from "../../core/mem/hardware.ts"
import { estimateServed, HfMem, type MemEstimate } from "../../hfmem/hfmem.ts"
import type { Screen, UiState } from "../state.ts"
import { fillRect, panel, pill, put, spinner, thousands } from "../theme/fx.ts"
import { mix } from "../theme/theme.ts"
import { sectionTitle } from "../widgets/chrome.ts"
import { Form, Prompt, type Field } from "../widgets/forms.ts"

const GB = 1024 ** 3
const hm = new HfMem()

export default function hfmemScreen(): Screen {
  const form = new Form("hfmem")
  const prompt = new Prompt()
  let repo = ""
  let quant: string | undefined
  let context = 32768
  let batch = 1
  let kv = "auto"
  let hw: Hardware | undefined
  let result: { estimate: MemEstimate; source: string; version: string } | undefined
  let error: string | undefined
  let busy = false
  let key = ""

  const recompute = (ui: UiState) => {
    const k = JSON.stringify([repo, quant, context, batch, kv, hw?.usableGb])
    if (k === key || !repo || !hw) return
    key = k
    busy = true
    error = undefined
    void estimateServed(hm, repo, quant, { context, batch, kvDtype: kv, gpuMemoryGb: hw.usableGb, hfToken: ui.svc.env.HF_TOKEN }).then(
      (r) => {
        result = r
        busy = false
        ui.redraw()
      },
      (e: Error & { hint?: string }) => {
        error = `${e.message}${e.hint ? `: ${e.hint}` : ""}`
        busy = false
        ui.redraw()
      },
    )
  }

  const fields = (ui: UiState): Field[] => [
    { kind: "text", label: "Model", value: () => repo, set: (v) => {
      repo = v
      quant = undefined
    }, placeholder: "org/name", hint: "defaults to the active endpoint" },
    { kind: "choice", label: "Context", value: () => String(context), options: () => ["4096", "8192", "16384", "32768", "65536", "131072", "262144"], set: (v) => (context = Number(v)) },
    { kind: "number", label: "Batch", value: () => batch, set: (v) => (batch = Math.max(1, v ?? 1)), min: 1 },
    { kind: "choice", label: "KV dtype", value: () => kv, options: () => ["auto", "fp8", "q8_0", "q4_0"], set: (v) => (kv = v) },
    { kind: "action", label: "Recompute", run: () => {
      key = ""
      recompute(ui)
    } },
  ]

  return {
    id: "hfmem",
    title: "Memory fit",
    overlay: (frame, area, ui) => prompt.draw(frame, area, ui),
    capturing: () => prompt.active,
    enter(ui) {
      const ep = ui.svc.config.endpoint()
      if (!repo && ep) {
        repo = ep.hfRepo ?? ep.tokenizer ?? ""
        quant = ep.quant
        if (ep.contextLength) context = Math.min(ep.contextLength, context)
      }
      void detectHardware().then((h) => {
        hw = h
        ui.redraw()
      })
    },
    view(frame, area, ui) {
      const t = ui.theme
      recompute(ui)
      const page = { x: area.x + 2, y: area.y + 1, columns: area.columns - 4, rows: area.rows - 1 }
      sectionTitle(frame, page.x, page.y, "Memory fit", ui, t.bg, result ? `estimates by ${result.version}` : "estimates by hf-mem")
      const body = { x: page.x, y: page.y + 2, columns: page.columns, rows: page.rows - 2 }
      const [left, right] = split(body, "columns", [Math.min(46, Math.floor(body.columns * 0.38)), -1], 2)
      if (!left || !right) return
      const fi = panel(frame, left, t.raised, t.rule, "Model", t.text, t.accent)
      form.draw(frame, { x: fi.x - 1, y: fi.y, columns: fi.columns + 2, rows: 6 }, ui, fields(ui), t.raised)
      let y = fi.y + 7
      put(frame, fi.x, y++, "this machine", t.faint, t.raised, { bold: true })
      if (hw) {
        put(frame, fi.x, y++, truncate(`${hw.platform} · RAM ${hw.ramGb.toFixed(1)} GiB`, fi.columns), t.soft, t.raised)
        for (const g of hw.gpus) put(frame, fi.x, y++, truncate(`${g.name} · ${g.memoryGb.toFixed(1)} GiB`, fi.columns), t.soft, t.raised)
        put(frame, fi.x, y++, `usable ${hw.usableGb.toFixed(1)} GiB`, t.text, t.raised, { bold: true })
      } else put(frame, fi.x, y++, "detecting…", t.faint, t.raised)

      const ri = panel(frame, right, t.raised, t.rule, result?.estimate.file ?? result?.estimate.model ?? "Estimate", t.text, t.accent2)
      if (busy) {
        put(frame, ri.x, ri.y, `${spinner(frame.time)} asking hf-mem (reads the safetensors/GGUF headers, no download)…`, t.info, t.raised)
        ui.ambient()
        return
      }
      if (error) {
        let ey = ri.y
        for (const l of wrap(error, ri.columns)) put(frame, ri.x, ey++, l, t.bad, t.raised)
        return
      }
      if (!result || !hw) {
        put(frame, ri.x, ri.y, repo ? "…" : "pick a model (or add an endpoint first)", t.faint, t.raised)
        return
      }
      const e = result.estimate
      const avail = hw.usableGb * GB
      const need = e.recommendedBytes ?? e.totalBytes
      const fits = e.fit?.fits ?? need <= avail
      let ry = ri.y
      put(frame, ri.x, ry++, truncate(result.source, ri.columns), t.muted, t.raised)
      ry++
      // Stacked bar: weights | KV | overhead, scaled to max(need, available).
      const scale = Math.max(need, avail) * 1.05
      const barW = ri.columns
      const seg = (bytes: number | undefined) => Math.round(((bytes ?? 0) / scale) * barW)
      const parts: [string, number | undefined, number][] = [["weights", e.weightsBytes, t.accent], ["KV cache", e.kvBytes, t.accent2], ["overhead", e.overheadBytes, t.accent3]]
      let bx = ri.x
      for (const [, bytes, color] of parts) {
        const w = ui.anim(frame, `mem:${color}`, seg(bytes), 160, 22)
        fillRect(frame, { x: bx, y: ry, columns: Math.round(w), rows: 2 }, color)
        bx += Math.round(w)
      }
      fillRect(frame, { x: bx, y: ry, columns: Math.max(0, ri.x + barW - bx), rows: 2 }, mix(t.raised, t.ruleDim, 0.6))
      const ax = ri.x + Math.min(barW - 1, Math.round((avail / scale) * barW))
      put(frame, ax, ry - 1, "▼", fits ? t.good : t.bad, t.raised)
      put(frame, Math.max(ri.x, ax - 16), ry + 2, `available ${hw.usableGb.toFixed(1)} GiB`.padStart(17), fits ? t.good : t.bad, t.raised)
      ry += 4
      for (const [label, bytes, color] of parts) {
        put(frame, ri.x, ry, "██", color, t.raised)
        put(frame, ri.x + 3, ry, label.padEnd(10), t.soft, t.raised)
        put(frame, ri.x + 14, ry++, `${((bytes ?? 0) / GB).toFixed(2)} GiB`.padStart(10), t.text, t.raised, { bold: true })
      }
      put(frame, ri.x + 3, ry, "total", t.soft, t.raised)
      put(frame, ri.x + 14, ry++, `${(e.totalBytes / GB).toFixed(2)} GiB`.padStart(10), t.text, t.raised, { bold: true })
      ry++
      pill(frame, ri.x, ry++, fits ? "fits" : "does not fit", fits ? t.good : t.bad, t.bg, t.raised)
      ry++
      const facts = [
        `KV ${e.kvDtype ?? "?"} · context ${thousands(e.contextLength)} · batch ${e.batch ?? "?"}`,
        e.layers ? `cached layers: ${e.layers.full ?? 0} full · ${e.layers.sliding ?? 0} sliding · ${e.layers.state ?? 0} state (no KV)` : "",
        `reference engine ${e.engine ?? "?"}${e.recommendedBytes ? ` · recommended ${(e.recommendedBytes / GB).toFixed(2)} GiB` : ""}`,
        ...e.warnings.map((w) => `⚠ ${w}`),
      ].filter(Boolean)
      for (const f of facts) for (const l of wrap(f, ri.columns)) if (ry < ri.y + ri.rows) put(frame, ri.x, ry++, l, f.startsWith("⚠") ? t.warn : t.muted, t.raised)
    },
    keys(key2, ui) {
      if (prompt.active) return prompt.keys(key2)
      return form.keys(key2, fields(ui), prompt)
    },
    help: () => [
      { keys: "↑↓", label: "field" },
      { keys: "←→", label: "change" },
      { keys: "Enter", label: "edit" },
    ],
  }
}
