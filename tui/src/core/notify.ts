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

// Desktop notification and on-complete hook when a run finishes.

import { spawn } from "node:child_process"
import { platform } from "node:os"
import type { RunMeta } from "./runner.ts"

function fire(cmd: string, args: string[], env?: NodeJS.ProcessEnv): void {
  try {
    const c = spawn(cmd, args, { stdio: "ignore", detached: true, env: env ?? process.env })
    c.on("error", () => undefined)
    c.unref()
  } catch {
    // no notifier available: nothing to do
  }
}

export function notifyFinished(meta: RunMeta): void {
  const title = meta.status === "ok" ? "gbench run finished" : meta.status === "cancelled" ? "gbench run cancelled" : "gbench run needs attention"
  const body = `${meta.endpoint?.model ?? ""} · ${meta.mode?.kind ?? ""}: ${meta.outcome_label ?? meta.status}`
  if (platform() === "darwin") fire("osascript", ["-e", `display notification ${JSON.stringify(body)} with title ${JSON.stringify(title)}`])
  else if (platform() === "linux") fire("notify-send", ["-a", "gbtui", title, body])
}

/** Runs the user's hook with the run described in environment variables (never in argv). */
export function runHook(hook: string, meta: RunMeta): void {
  fire("sh", ["-c", hook], {
    ...process.env,
    GBTUI_RUN_ID: meta.run_id,
    GBTUI_STATUS: meta.status,
    GBTUI_EXIT_CODE: String(meta.exit_code ?? ""),
    GBTUI_RESULT_DIR: meta.result_dir ?? "",
    GBTUI_EVENT_JSON: JSON.stringify(meta),
  })
}
