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

// `o` on Leaderboard, Results and a run: write the HTML report and open it in
// the browser. Without a browser (a sandbox, SSH) the toast says where it is.

import { writeFileSync } from "node:fs"
import { join } from "node:path"
import { buildLeaderboard } from "../core/leaderboard.ts"
import { openInBrowser } from "../core/docs.ts"
import { renderReport } from "../core/report.ts"
import type { RunSummary } from "../core/runs.ts"
import type { UiState } from "./state.ts"
import { webColors } from "./theme/theme.ts"

/** Writes report.html (in `dir`, default the results folder) for these runs and opens it. */
export async function openReport(ui: UiState, runs: RunSummary[], opts: { comparableOnly?: boolean; dir?: string } = {}): Promise<string | undefined> {
  if (!runs.length) {
    ui.toast("no runs to report", "warn")
    return undefined
  }
  const path = join(opts.dir ?? ui.svc.config.resultsDir, "report.html")
  try {
    writeFileSync(path, renderReport(buildLeaderboard(runs, { comparableOnly: opts.comparableOnly }), runs, webColors(ui.theme.name)))
  } catch (e) {
    ui.toast(`could not write the report: ${(e as Error).message}`, "bad", 8000)
    return undefined
  }
  const opened = await openInBrowser(path, ui.svc.env)
  ui.toast(opened ? `report opened in the browser · ${path}` : `no browser here: report written to ${path}`, opened ? "good" : "info", 8000)
  return path
}
