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

// Metrics: what each suite measures, as gbench recorded it.

import { split, truncate, wrap } from "tui"
import { collectMetrics, type SuiteMetrics } from "../../core/metrics.ts"
import type { Screen } from "../state.ts"
import { panel, put } from "../theme/fx.ts"
import { scoreColor } from "../theme/theme.ts"
import { sectionTitle } from "../widgets/chrome.ts"
import { DataList } from "../widgets/datalist.ts"

export default function metricsScreen(): Screen {
  const list = new DataList("metrics")
  let items: SuiteMetrics[] = []
  return {
    id: "metrics",
    title: "Metrics",
    capturing: () => list.filtering,
    enter(ui) {
      items = collectMetrics(ui.runs, ui.catalog)
    },
    view(frame, area, ui) {
      const t = ui.theme
      const page = { x: area.x + 2, y: area.y + 1, columns: area.columns - 4, rows: area.rows - 1 }
      sectionTitle(frame, page.x, page.y, "Metrics", ui, t.bg, "per suite, as gbench recorded it in its result files")
      const body = { x: page.x, y: page.y + 2, columns: page.columns, rows: page.rows - 2 }
      const [left, right] = split(body, "columns", [-3, -2], 2)
      if (!left || !right) return
      const li = panel(frame, left, t.raised, t.rule)
      list.draw(frame, { x: li.x - 1, y: li.y, columns: li.columns + 2, rows: li.rows }, ui, [
        { label: "suite", width: 20 }, { label: "headline", width: "flex" }, { label: "runs", width: 5, align: "right" }, { label: "latest", width: 7, align: "right" },
      ], items.map((m) => ({
        id: m.suite,
        cells: [m.suite, m.headline.join(", ") || "accuracy", String(m.runs), m.latest?.accuracy === null || m.latest?.accuracy === undefined ? "-" : m.latest.accuracy.toFixed(1)],
        colors: [undefined, t.soft, t.faint, scoreColor(t, m.latest?.accuracy)],
      })), { empty: "no eval results yet: the metrics appear once a suite has run" })
      const m = items.find((x) => x.suite === list.selected?.id)
      const ri = panel(frame, right, t.raised, t.rule, m?.suite ?? "suite", t.text, t.accent2)
      if (!m) return
      let y = ri.y
      const line = (k: string, v: string, c = t.soft) => {
        put(frame, ri.x, y, k, t.faint, t.raised, { bold: true })
        for (const l of wrap(v, ri.columns - 12)) if (y < ri.y + ri.rows) put(frame, ri.x + 12, y++, l, c, t.raised)
      }
      line("pillar", m.pillar ?? "-")
      line("headline", m.headline.join(", ") || "accuracy (correct/total)")
      line("categories", m.categories.slice(0, 12).join(", ") + (m.categories.length > 12 ? ` (+${m.categories.length - 12})` : "") || "-")
      if (m.latest) {
        y++
        line("latest", `${m.latest.model} · ${m.latest.runId}`)
        for (const [k, v] of Object.entries(m.latest.headline)) if (y < ri.y + ri.rows) line(truncate(k, 11), typeof v === "number" ? v.toFixed(3) : JSON.stringify(v), t.text)
      }
    },
    keys(key) {
      return list.keys(key)
    },
    help: () => [{ keys: "/", label: "filter" }],
  }
}
