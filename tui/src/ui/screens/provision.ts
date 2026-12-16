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

// Before a run: the suites' grader/harness images that are missing in this
// machine's Docker. Nothing is built until the person accepts:
//   y / Enter  build them, then start the run
//   s          start the run anyway (those suites will fail as infra missing)
//   Esc        back to the form

import { truncate, wrap } from "tui"
import { buildImages, buildUntilReady, type InfraPlan } from "../../core/provision.ts"
import type { RunRequest } from "../../core/runner.ts"
import type { Screen, UiState } from "../state.ts"
import { panel, pill, put, spinner } from "../theme/fx.ts"
import { sectionTitle } from "../widgets/chrome.ts"
import { logColor } from "./live.ts"

export function provisionScreen(plan: InfraPlan, launch: (ui: UiState) => void, req?: RunRequest): Screen {
  let phase: "ask" | "building" | "failed" | "done" = "ask"
  // Nothing gbtui can build here: "build & run" would just start a run that fails.
  const canBuild = plan.builds.length > 0
  const log: string[] = []
  let started = 0

  const build = (ui: UiState) => {
    phase = "building"
    started = Date.now()
    const onLine = (l: string) => {
      log.push(l)
      if (log.length > 2000) log.shift()
      ui.redraw()
    }
    // With the run's request, keep building while gBench names further images.
    void (req ? buildUntilReady(ui.svc, plan, req, onLine) : buildImages(ui.svc, plan, onLine).then((ok) => ({ ok, built: plan.builds.map((b) => b.tag) }))).then(({ ok, built }) => {
      phase = ok ? "done" : "failed"
      ui.redraw()
      if (ok) {
        ui.toast(`${built.length} image(s) built; starting the run`, "good", 6000)
        ui.pop()
        launch(ui)
      }
    })
  }

  return {
    id: "provision",
    title: "Images",
    view(frame, area, ui) {
      const t = ui.theme
      const page = { x: area.x + 2, y: area.y + 1, columns: area.columns - 4, rows: area.rows - 1 }
      sectionTitle(frame, page.x, page.y, "Images needed", ui, t.bg, "these suites need local images in this machine's Docker: gbench never pulls them")
      let y = page.y + 2

      const warnings = (plan.warnings ?? []).flatMap((w) => wrap(`⚠ ${w}`, page.columns - 4).slice(0, 3))
      const listH = Math.min(page.rows - 8, 4 + warnings.length + (warnings.length ? 1 : 0) + plan.builds.length + (plan.manual.length ? 2 + plan.manual.length * 2 : 0))
      const box = panel(frame, { x: page.x, y, columns: page.columns, rows: Math.max(5, listH) }, t.raised, t.rule, `${plan.builds.length} to build`, t.text, t.warn)
      let by = box.y
      put(frame, box.x, by++, truncate(plan.source ? `from ${plan.source} (the gbench checkout installed here), built with its own Dockerfiles` : `from gbench ${plan.commit?.slice(0, 8) ?? plan.gbenchVersion ?? ""} (the exact commit installed here), built with its own Dockerfiles`, box.columns), t.muted, t.raised)
      by++
      if (warnings.length) {
        for (const w of warnings) if (by < box.y + box.rows) put(frame, box.x, by++, truncate(w, box.columns), t.warn, t.raised, { bold: true })
        by++
      }
      for (const b of plan.builds) {
        if (by >= box.y + box.rows) break
        const x = pill(frame, box.x, by, "grader image", t.accent2, t.bg, t.raised)
        const end = put(frame, x + 1, by, truncate(b.tag, Math.floor(box.columns * 0.55)), t.text, t.raised, { bold: true })
        put(frame, end + 2, by++, truncate(`← ${b.suites.join(", ")}`, box.x + box.columns - end - 2), t.soft, t.raised)
      }
      if (plan.manual.length && by < box.y + box.rows - 1) {
        by++
        put(frame, box.x, by++, "Not done by gbtui (do it yourself, or those suites fail):", t.warn, t.raised, { bold: true })
        for (const m of plan.manual) {
          for (const [i, line] of wrap(`${m.suites.length ? `${m.suites.join(", ")}: ` : ""}${m.text}`, box.columns - 2).slice(0, 2).entries()) {
            if (by >= box.y + box.rows) break
            put(frame, box.x, by++, `${i ? "  " : "• "}${line}`, t.muted, t.raised)
          }
        }
      }
      y += box.rows + 3

      const logR = { x: page.x, y: y + 1, columns: page.columns, rows: page.y + page.rows - y - 1 }
      if (phase === "ask") {
        const lr = panel(frame, logR, t.raised, t.rule, canBuild ? "Build these images now?" : "Nothing gbtui can build here", t.text, canBuild ? t.accent : t.warn)
        const opt = (row: number, key: string, color: number, text: string) => {
          put(frame, lr.x, lr.y + row, key, color, t.raised, { bold: true })
          put(frame, lr.x + 12, lr.y + row, truncate(text, lr.columns - 12), t.text, t.raised)
        }
        let row = 0
        if (canBuild) opt(row++, "y / Enter", t.good, `build ${plan.builds.length === 1 ? "it" : `these ${plan.builds.length}`}, then start the run (can take minutes; images can be several GB)`)
        opt(row++, "s", t.warn, "start the run anyway: those suites end as \"infrastructure missing\"")
        opt(row++, "Esc", t.muted, "back to the form")
        if (lr.rows > row + 2) put(frame, lr.x, lr.y + row + 1, truncate("same from the CLI: gbench tui provision --evals … --yes  ·  gbench tui run … --build-images", lr.columns), t.faint, t.raised)
        return
      }
      const secs = Math.round((Date.now() - started) / 1000)
      const title = phase === "building" ? `${spinner(frame.time)} building · ${Math.floor(secs / 60)}m${String(secs % 60).padStart(2, "0")}s` : phase === "failed" ? "build failed · s: run anyway · r: retry · Esc: back" : "built"
      const lr = panel(frame, logR, t.raised, t.rule, title, t.text, phase === "failed" ? t.bad : t.info)
      // A failed build on a machine the plan warned about: the likely cause goes above the log.
      const cause = phase === "failed" ? (plan.warnings ?? []).flatMap((w) => wrap(`⚠ likely cause: ${w}`, lr.columns).slice(0, 3)) : []
      cause.forEach((l, i) => put(frame, lr.x, lr.y + i, truncate(l, lr.columns), t.warn, t.raised, { bold: true }))
      const top = cause.length ? cause.length + 1 : 0
      log.slice(-(lr.rows - top)).forEach((l, i) => {
        const c = /^>>> /.test(l) ? t.accent : /error|failed/i.test(l) ? t.bad : logColor(t, l).color
        put(frame, lr.x, lr.y + top + i, truncate(l, lr.columns), c, t.raised, { bold: /^>>> /.test(l) })
      })
      if (phase === "building") ui.ambient()
    },
    keys(key, ui) {
      const ch = key.name === "char" ? key.text : ""
      if (phase === "building") return key.name === "escape" ? (ui.toast("the build keeps running in the background of this screen; wait for it", "warn"), true) : false
      if (key.name === "escape") {
        ui.pop()
        return true
      }
      if (phase === "ask" && canBuild && (ch === "y" || key.name === "enter")) build(ui)
      else if ((phase === "ask" || phase === "failed") && ch === "s") {
        ui.pop()
        launch(ui)
      } else if (phase === "failed" && ch === "r") build(ui)
      else return false
      return true
    },
    help: () =>
      phase === "ask"
        ? [...(canBuild ? [{ keys: "y", label: "build & run" }] : []), { keys: "s", label: "run anyway" }, { keys: "Esc", label: "back" }]
        : phase === "failed"
          ? [{ keys: "r", label: "retry" }, { keys: "s", label: "run anyway" }, { keys: "Esc", label: "back" }]
          : [],
  }
}
