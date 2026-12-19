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

// Suites: gbench's catalog by pillar, with what each suite needs (HTTP only,
// Linux sandbox, Docker). Also used as a multi-picker by New run.

import { split, truncate, wrap, type Frame, type Rect } from "tui"
import { plain, suiteDoc } from "../../gbench/suite-docs.ts"
import { pillarKey, suitesOfPillar } from "../../gbench/catalog.ts"
import type { SuiteClass } from "../../core/requirements.ts"
import type { MachineStatus } from "../../core/machine.ts"
import type { Screen, UiState } from "../state.ts"
import { panel, put } from "../theme/fx.ts"
import type { Rgb } from "../theme/theme.ts"
import { sectionTitle } from "../widgets/chrome.ts"
import { DataList } from "../widgets/datalist.ts"
import { mix } from "../theme/theme.ts"
import { classBadge, classColor, CLASS_TEXT } from "../widgets/suite-class.ts"

/** Can this machine meet the class's needs? undefined: not probed yet, or only gbench's preflight can say. */
function canHere(c: SuiteClass, m: MachineStatus | undefined): boolean | undefined {
  if (c === "http") return true
  if (!m || c === "special") return undefined
  return c === "linux" ? m.bwrap.ok : m.docker.ok
}

let probing = false

function build(ui: UiState, list: DataList, pickMode: boolean): Screen["view"] {
  return (frame, area) => {
    const t = ui.theme
    const cat = ui.catalog
    const page = { x: area.x + 2, y: area.y + 1, columns: area.columns - 4, rows: area.rows - 1 }
    sectionTitle(frame, page.x, page.y, pickMode ? "Pick suites" : "Suites", ui, t.bg, cat ? `${cat.suites.length} suites · ${cat.pillars.length} pillars · from gbench --list` : ui.gbenchError ?? "loading…")
    if (!cat) return
    if (!ui.machine && !probing) {
      probing = true
      void ui.probeMachine().then(() => ui.redraw())
    }
    // Legend: what each "needs" tag means.
    {
      const items: [SuiteClass, string][] = [["http", "anywhere"], ["linux", "Linux sandbox"], ["docker", "helper containers"], ["special", "/dev/kvm"]]
      const w = items.reduce((n, [, l]) => n + 8 + l.length + 3, 0)
      let x = page.x + page.columns - w
      if (x > page.x + 60) for (const [c, l] of items) {
        x = classBadge(frame, x, page.y, t, c, t.bg)
        x = put(frame, x + 1, page.y, l, t.faint, t.bg) + 2
      }
    }
    const body = { x: page.x, y: page.y + 2, columns: page.columns, rows: page.rows - 2 }
    const [left, right] = split(body, "columns", [-3, -2], 2)
    if (!left || !right) return
    const pillarIndex = new Map(cat.pillars.map((p, i) => [p.name, i]))
    const rows = [...cat.suites]
      .sort((a, b) => (pillarIndex.get(a.pillar ?? "") ?? 99) - (pillarIndex.get(b.pillar ?? "") ?? 99) || a.name.localeCompare(b.name))
      .map((s) => {
        const c = s.cls
        const pc: Rgb = t.pillars[pillarIndex.get(s.pillar ?? "") ?? 0] ?? t.accent
        return {
          id: s.name,
          cells: [s.name, CLASS_TEXT[c], "", s.tools ? "tools" : "", s.pillar ?? "(named only)"],
          search: `${s.name} ${s.pillar ?? ""} ${c}`,
          colors: [undefined, classColor(t, c), t.faint, t.faint, t.muted],
          dim: !s.inEvalsAll,
          draw: (fr: Frame, col: number, rect: Rect, bg: Rgb) => {
            if (col === 1) {
              classBadge(fr, rect.x, rect.y, t, c, bg)
              return true
            }
            if (col === 2) {
              // Can it run on this machine? ✓ yes · ✗ a prerequisite is missing · ? preflight decides.
              const can = canHere(c, ui.machine)
              put(fr, rect.x, rect.y, can === undefined ? "?" : can ? "✓" : "✗", can === undefined ? mix(bg, t.faint, 0.6) : can ? t.good : t.warn, bg, { bold: true })
              return true
            }
            if (col !== 4) return false
            put(fr, rect.x, rect.y, "■", pc, bg)
            put(fr, rect.x + 2, rect.y, truncate((s.pillar ?? "named only").toLowerCase(), rect.columns - 2), t.muted, bg)
            return true
          },
        }
      })
    // In the picker, say how much of each pillar is selected.
    const pickTitle = pickMode
      ? `${list.marked.size} selected${list.marked.size ? ` · ${cat.pillars.map((p) => [pillarKey(p.name), p.suites.filter((x) => list.marked.has(x)).length] as const).filter(([, n]) => n).map(([k, n]) => `${k} ${n}`).join(" · ")}` : ""}`
      : undefined
    const li = panel(frame, left, t.raised, t.rule, pickTitle, t.text, t.accent)
    list.draw(frame, { x: li.x - 1, y: li.y, columns: li.columns + 2, rows: li.rows }, ui, [
      { label: "suite", width: 22 },
      { label: "needs", width: 8 },
      { label: "here", width: 5 },
      { label: "", width: 5 },
      { label: "pillar", width: "flex" },
    ], rows, { checkboxes: pickMode })
    const s = cat.suites.find((x) => x.name === list.selected?.id)
    const ri = panel(frame, right, t.raised, t.rule, s?.name ?? "suite", t.text, t.accent2)
    if (!s) return
    const c = s.cls
    const lines: [string, string, Rgb][] = [
      ["pillar", s.pillar ?? "runs only when named", t.soft],
      ["in --evals all", s.inEvalsAll ? "yes" : "no", s.inEvalsAll ? t.good : t.warn],
      ["provenance", `${s.provenance ?? "?"}${s.synced ? ` · synced ${s.synced}` : ""}`, t.soft],
      ["upstream", s.upstreamRef ?? "-", t.faint],
      ["tools", s.tools ? "sends native tools (a local server needs --tool-call-parser)" : "no", t.soft],
      ["needs", c === "http" ? "only HTTP, runs anywhere" : c === "linux" ? `Linux sandbox (bubblewrap + prctl)${ui.machine ? `; here: ${ui.machine.bwrap.reason}` : ""}` : c === "docker" ? `grader: gbench starts helper containers from images built from its repo (never pulled): needs a Docker daemon${ui.machine ? `; here: ${ui.machine.docker.reason}` : ""}` : "/dev/kvm or host iptables", c === "http" ? t.good : canHere(c, ui.machine) === false ? t.warn : t.info],
    ]
    let y = ri.y
    const bottom = ri.y + ri.rows
    const para = (text: string, color: Rgb, indent = 0, bold = false) => {
      for (const l of wrap(text, ri.columns - indent)) {
        if (y >= bottom) return
        put(frame, ri.x + indent, y++, l, color, t.raised, { bold })
      }
    }
    const d = suiteDoc(s.name)
    if (d) {
      para(plain(d.summary), t.muted)
      y++
      if (d.scoring) {
        put(frame, ri.x, y++, "scoring", t.faint, t.raised, { bold: true })
        para(plain(d.scoring), t.soft)
        y++
      }
    }
    for (const [k, v, col] of lines) {
      if (y >= bottom) break
      put(frame, ri.x, y, k, t.faint, t.raised, { bold: true })
      for (const l of wrap(v, ri.columns - 16)) {
        if (y >= bottom) break
        put(frame, ri.x + 16, y++, l, col, t.raised)
      }
    }
    if (y < bottom) put(frame, ri.x, y, truncate(`docs: ${(d?.url ?? `docs/evals/${s.name}.md`).replace("https://", "")}`, ri.columns), t.faint, t.raised)
  }
}

export default function suitesScreen(): Screen {
  const list = new DataList("suites")
  return {
    id: "suites",
    title: "Suites",
    capturing: () => list.filtering,
    view(frame, area, ui) {
      build(ui, list, false)(frame, area, ui)
    },
    keys(key, ui) {
      if (!list.filtering && key.name === "char" && key.text === "m") {
        void import("./metrics.ts").then((m) => ui.push(m.default()))
        return true
      }
      return list.keys(key)
    },
    help: () => [{ keys: "/", label: "filter" }, { keys: "m", label: "metrics" }],
  }
}

export function pickSuites(initial: string[], done: (s: string[]) => void): Screen {
  const list = new DataList("pick-suites")
  for (const s of initial) list.marked.add(s)
  return {
    id: "pick-suites",
    title: "Pick suites",
    capturing: () => list.filtering,
    view(frame, area, ui) {
      build(ui, list, true)(frame, area, ui)
    },
    keys(key, ui) {
      if (list.keys(key, { multi: true })) return true
      // p: the highlighted suite's whole pillar (again: unselect it).
      if (key.name === "char" && key.text === "p" && list.selected && ui.catalog) {
        const pillar = ui.catalog.pillars.find((x) => x.suites.includes(list.selected?.id ?? ""))
        if (!pillar) return true
        const members = suitesOfPillar(pillar)
        const all = members.every((m) => list.marked.has(m))
        for (const m of members) all ? list.marked.delete(m) : list.marked.add(m)
        ui.toast(`${all ? "unselected" : "selected"} ${pillarKey(pillar.name)}: ${members.length} suites`, "info", 2500)
        return true
      }
      if (key.name === "char" && key.text === "c") {
        list.marked.clear()
        return true
      }
      if (key.name === "enter") {
        if (!list.marked.size && list.selected) list.marked.add(list.selected.id)
        done([...list.marked])
        ui.pop()
        return true
      }
      return false
    },
    help: () => [
      { keys: "Space", label: "toggle" },
      { keys: "p", label: "whole pillar" },
      { keys: "c", label: "clear" },
      { keys: "Enter", label: "done" },
      { keys: "/", label: "filter" },
    ],
  }
}
