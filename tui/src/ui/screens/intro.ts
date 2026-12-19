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

// Loading screen: the GBENCH wordmark, "Google DeepMind", and what the TUI is
// loading, line by line, as it really happens (gBench, its catalog, this
// machine, the results folder). It hands over to Home once everything has
// answered (at least MIN ms, at most MAX ms); any key skips it.

import { truncate, type Frame } from "tui"
import type { Services } from "../../core/services.ts"
import type { Screen, UiState } from "../state.ts"
import { gradBar, put, shimmerArt, spinner } from "../theme/fx.ts"
import { mix } from "../theme/theme.ts"
import { WORDMARK } from "../theme/palettes.ts"
import { ORG } from "../theme/brand.ts"

const MIN = 1100
const MAX = 7000
const FADE = 260

export function wantsIntro(svc: Services): boolean {
  const out = process.stdout
  return svc.config.settings.intro !== false && out.isTTY === true && (out.columns ?? 0) >= 72 && (out.rows ?? 0) >= 22 && !svc.config.settings.reducedMotion && svc.env.GBTUI_NO_INTRO !== "1" && !svc.env.NO_COLOR
}

/** 0 before `from` ms, 1 after `to`, eased in between. */
function ease(el: number, from: number, to: number): number {
  const k = Math.max(0, Math.min(1, (el - from) / (to - from)))
  return 1 - (1 - k) ** 3
}

type Step = { label: string; state: "wait" | "ok" | "bad"; detail: string }

/** What is loaded so far, from the UI state the loaders fill in. */
export function loadingSteps(ui: UiState): Step[] {
  const g = ui.gbench
  const m = ui.machine
  const runs = ui.runs.list().length
  return [
    g
      ? { label: "gBench", state: "ok", detail: `${g.capabilities.version} · ${g.install.bin}` }
      : ui.gbenchError
        ? { label: "gBench", state: "bad", detail: ui.gbenchError }
        : { label: "gBench", state: "wait", detail: "looking for the gbench next to this TUI…" },
    ui.catalog
      ? { label: "Catalog", state: "ok", detail: `${ui.catalog.suites.length} suites · ${ui.catalog.pillars.length} pillars` }
      : { label: "Catalog", state: ui.gbenchError ? "bad" : "wait", detail: ui.gbenchError ? "needs gBench" : "python -m gbench.tui.catalog…" },
    m
      ? { label: "This machine", state: "ok", detail: `${m.arch} · docker ${m.docker.ok ? "✓" : "✗"} · bubblewrap ${m.bwrap.ok ? "✓" : "✗"}` }
      : { label: "This machine", state: "wait", detail: "probing Docker and bubblewrap…" },
    { label: "Results", state: "ok", detail: `${runs} run${runs === 1 ? "" : "s"} · ${ui.svc.config.resultsDir}` },
  ]
}

export function introScreen(): Screen {
  let start = -1
  let doneAt = -1
  return {
    id: "intro",
    title: "",
    view(frame: Frame, area, ui: UiState) {
      const t = ui.theme
      if (start < 0) start = frame.time
      const el = frame.time - start
      const steps = loadingSteps(ui)
      const settled = steps.every((s) => s.state !== "wait")
      if (doneAt < 0 && ((settled && el >= MIN) || el >= MAX)) doneAt = el
      const out = doneAt < 0 ? 1 : 1 - ease(el, doneAt, doneAt + FADE)
      const fade = (c: number, k = 1) => mix(t.bg, c, k * out)

      const wordW = Array.from(WORDMARK[0] ?? "").length
      const listW = Math.min(area.columns - 8, Math.max(wordW, 64))
      const blockH = WORDMARK.length + 3 + steps.length + 4
      const y0 = area.y + Math.max(1, Math.floor((area.rows - blockH) / 2))
      const wx = area.x + Math.floor((area.columns - wordW) / 2)
      const lx = area.x + Math.floor((area.columns - listW) / 2)

      // The wordmark sweeps in, then the organisation under it.
      shimmerArt(frame, wx, y0, WORDMARK, (t.brand.length ? t.brand : t.gradient).map((c) => fade(c)), t.bg, frame.time, ease(el, 0, 650) * 1.1)
      const org = [...ORG.toUpperCase()].join(" ")
      put(frame, area.x + Math.floor((area.columns - org.length) / 2), y0 + WORDMARK.length + 1, org, fade(t.muted, ease(el, 250, 650)), t.bg, { bold: true })

      // What is loading, one line each.
      let y = y0 + WORDMARK.length + 3
      steps.forEach((s, i) => {
        const k = ease(el, 300 + i * 90, 600 + i * 90)
        const icon = s.state === "ok" ? "✓" : s.state === "bad" ? "✗" : spinner(frame.time)
        const ic = s.state === "ok" ? t.good : s.state === "bad" ? t.bad : t.info
        put(frame, lx, y, icon, fade(ic, k), t.bg, { bold: true })
        put(frame, lx + 2, y, s.label.padEnd(14), fade(t.text, k), t.bg, { bold: true })
        put(frame, lx + 16, y, truncate(s.detail, listW - 16), fade(s.state === "bad" ? t.warn : t.muted, k), t.bg)
        y++
      })

      // A thin bar: the share of steps that answered.
      const share = steps.filter((s) => s.state !== "wait").length / steps.length
      gradBar(frame, { x: lx, y: y + 1, columns: listW, rows: 1 }, ui.anim(frame, "intro:bar", share, 160, 24), t.gradient.map((c) => fade(c)), fade(t.ruleDim), t.bg)
      const hint = "any key to skip"
      put(frame, area.x + Math.floor((area.columns - hint.length) / 2), y + 3, hint, fade(t.faint, ease(el, 700, 1100)), t.bg)

      if (doneAt >= 0 && el >= doneAt + FADE) ui.pop()
      else frame.animate()
    },
    keys(_key, ui) {
      ui.pop()
      return true
    },
  }
}
