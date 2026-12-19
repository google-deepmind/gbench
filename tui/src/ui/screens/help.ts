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

// `?`: every key binding, grouped.

import type { Screen } from "../state.ts"
import { truncate } from "tui"
import { panel, put } from "../theme/fx.ts"
import { sectionTitle } from "../widgets/chrome.ts"

const GROUPS: [string, [string, string][]][] = [
  ["Everywhere", [["?", "this help"], ["w (Home, Help)", "docs in the browser"], ["t / T", "next / previous theme"], ["q / Esc", "back (quit on Home)"], ["Ctrl+C", "quit"]]],
  ["Lists", [["↑↓ / j k", "move"], ["g / G", "top / bottom"], ["/", "filter"], ["Enter", "open"], ["Space", "mark (compare, batch)"]]],
  ["Home", [["1-9 0", "sections"], ["r", "new run"], ["l", "live run"], ["m", "metrics"], ["w", "docs"]]],
  ["Live Run", [["c", "cancel"], ["f", "follow log"], ["w", "wrap"], ["r", "open results"]]],
  ["Results", [["Enter", "detail"], ["d", "compare two marked runs"], ["n", "note"], ["v", "toggle valid"], ["a", "archive"], ["o", "HTML report (marked or all)"], ["D", "delete (marked or selected)"]]],
  ["Leaderboard", [["v", "charts / table"], ["← →", "rank by a suite (charts) · scroll suites (table)"], ["f", "all / full runs only"], ["p", "pillar"], ["Enter", "latest run"], ["o", "HTML report"]]],
  ["Data", [["Tab", "queries ⇄ rows"], ["e", "write SQL"], ["w", "save as CSV"], ["S", "re-sync"], ["x", "export runs"]]],
  ["Settings", [["Tab", "next section"], ["←→", "change a value"], ["a / x", "add / remove a variable"]]],
  ["Dialogs", [["y", "confirm (delete, remove)"], ["n / Esc", "keep"]]],
]

export function helpScreen(): Screen {
  return {
    id: "help",
    title: "Help",
    keys(key, ui) {
      if (key.name === "char" && key.text === "w") {
        void import("./home.ts").then((m) => m.openDocs(ui))
        return true
      }
      return false
    },
    help: () => [{ keys: "w", label: "docs (browser)" }],
    view(frame, area, ui) {
      const t = ui.theme
      sectionTitle(frame, area.x + 2, area.y + 1, "Keys", ui, t.bg, "w: full docs in the browser · gbench tui --help")
      // As many columns as fit (≥ 34 wide), the groups spread evenly over them.
      const top = area.y + 3
      const n = Math.max(1, Math.min(GROUPS.length, Math.floor((area.columns - 2) / 36)))
      const total = GROUPS.reduce((a, g) => a + g[1].length + 3, 0)
      const cols: [string, [string, string][]][][] = [[]]
      let used = 0
      for (const g of GROUPS) {
        const h = g[1].length + 3
        if (cols[cols.length - 1]!.length && cols.length < n && (used + h / 2 > total / n || used + h - 1 > area.y + area.rows - top)) {
          cols.push([])
          used = 0
        }
        cols[cols.length - 1]!.push(g)
        used += h
      }
      const w = Math.min(46, Math.floor((area.columns - 4 - (cols.length - 1) * 2) / cols.length))
      const keyW = Math.min(12, Math.floor(w / 3))
      let hidden = 0
      cols.forEach((col, c) => {
        let y = top
        const x = area.x + 2 + c * (w + 2)
        for (const [title, rows] of col) {
          const h = rows.length + 2
          if (y + h > area.y + area.rows) {
            hidden++
            continue
          }
          const inner = panel(frame, { x, y, columns: w, rows: h }, t.raised, t.rule, title, t.text)
          rows.forEach(([k, d], i) => {
            put(frame, inner.x, inner.y + i, truncate(k, keyW - 1).padEnd(keyW), t.accent, t.raised, { bold: true })
            put(frame, inner.x + keyW, inner.y + i, truncate(d, inner.columns - keyW), t.soft, t.raised)
          })
          y += h + 1
        }
      })
      if (hidden) put(frame, area.x + 2, area.y + area.rows - 1, `${hidden} more group${hidden === 1 ? "" : "s"}: a larger window shows them, or w for the docs`, t.faint, t.bg, { italic: true })
    },
  }
}
