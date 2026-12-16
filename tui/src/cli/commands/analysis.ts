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

// gbench tui metrics · gbench tui report

import { writeFileSync } from "node:fs"
import { buildLeaderboard } from "../../core/leaderboard.ts"
import { collectMetrics } from "../../core/metrics.ts"
import { renderReport } from "../../core/report.ts"
import { RunIndex } from "../../core/runs.ts"
import { webColors } from "../../ui/theme/theme.ts"
import { register, type Ctx } from "../registry.ts"

async function index(ctx: Ctx) {
  const idx = new RunIndex(ctx.svc.config.resultsDir)
  let catalog
  try {
    catalog = (await ctx.svc.gbench.load()).catalog
    idx.setCatalog(catalog)
  } catch {
    catalog = undefined
  }
  return { idx, catalog }
}

register(
  {
    name: "docs",
    summary: "Open gbench tui's documentation in the browser (one offline HTML page: TUI, endpoints, reasoning budget, every benchmark's metrics)",
    opts: [
      { name: "out", type: "string", description: "Write the page here instead of the cache" },
      { name: "no-open", type: "boolean", description: "Only write it; print the path" },
    ],
    async run(ctx) {
      const { writeDocs, openInBrowser } = await import("../../core/docs.ts")
      const { allCommands } = await import("../registry.ts")
      const file = await writeDocs(ctx.svc, allCommands().map((c) => ({ name: c.name, summary: c.summary })), ctx.args.out as string | undefined)
      const opened = ctx.args.noOpen ? false : await openInBrowser(file, ctx.svc.env)
      return { data: { path: file, opened }, text: opened ? `opened ${file}` : file }
    },
  },
  {
    name: "metrics",
    summary: "What each suite measures, as gbench recorded it (headline metrics, categories)",
    opts: [],
    async run(ctx) {
      const { idx, catalog } = await index(ctx)
      const items = collectMetrics(idx, catalog).map((m) => ({ suite: m.suite, pillar: m.pillar, headline_metrics: m.headline, categories: m.categories, runs: m.runs, latest: m.latest ? { run_id: m.latest.runId, model: m.latest.model, accuracy: m.latest.accuracy, headline: m.latest.headline } : undefined }))
      return { data: items, list: items, text: items.map((m) => `${m.suite.padEnd(24)} ${(m.headline_metrics.join(", ") || "accuracy").padEnd(40)} ${m.runs} run(s)`).join("\n") || "no eval results yet" }
    },
  },
  {
    name: "report",
    summary: "Write a standalone HTML report (leaderboard + runs), themed like the TUI",
    opts: [
      { name: "out", type: "string", description: "Output file (default: <results>/report.html)" },
      { name: "comparable", type: "boolean", description: "Leaderboard with comparable results only" },
    ],
    async run(ctx) {
      const { idx } = await index(ctx)
      const runs = idx.list()
      const html = renderReport(buildLeaderboard(runs, { comparableOnly: ctx.args.comparable === true }), runs, webColors(ctx.svc.config.settings.theme))
      const out = (ctx.args.out as string | undefined) ?? `${ctx.svc.config.resultsDir}/report.html`
      writeFileSync(out, html)
      return { data: { path: out, bytes: html.length }, text: `wrote ${out}` }
    },
  },
)
