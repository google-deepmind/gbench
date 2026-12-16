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

// Writes the documentation page of gbench tui and opens it in the browser (TUI `0` on Home, `gbench tui docs`).

import { spawn } from "node:child_process"
import { mkdirSync, writeFileSync } from "node:fs"
import { join } from "node:path"
import { VERSION } from "../assets.ts"
import { renderDocs } from "./docs-site.ts"
import type { Services } from "./services.ts"

/** Renders the page with the live gbench catalog when gbench is installed. */
export async function writeDocs(svc: Services, commands?: { name: string; summary: string }[], out?: string): Promise<string> {
  let info: Awaited<ReturnType<Services["gbench"]["load"]>> | undefined
  try {
    info = await svc.gbench.load()
  } catch {
    // no gbench: the page still has every suite's notes, ungrouped
  }
  const cat = info?.catalog
  const html = renderDocs({
    version: VERSION,
    gbenchVersion: info?.capabilities.version,
    pillars: cat?.pillars.map((p) => ({ name: p.name, suites: p.suites })),
    suite: cat
      ? (name) => {
          const s = cat.suites.find((x) => x.name === name)
          return s && { cls: s.cls, tools: s.tools, amd64Only: s.amd64Only, gemini: s.gemini, completions: s.completions, audio: s.audio, agent: s.agent }
        }
      : undefined,
    commands,
  })
  const file = out ?? join(svc.config.paths.cache, "docs", "index.html")
  mkdirSync(join(file, ".."), { recursive: true })
  writeFileSync(file, html)
  return file
}

/** Opens a file or URL with the desktop's default handler; false when there is none. */
export function openInBrowser(target: string, env: NodeJS.ProcessEnv = process.env): Promise<boolean> {
  const cmd = process.platform === "darwin" ? "open" : process.platform === "win32" ? "cmd" : "xdg-open"
  const args = process.platform === "win32" ? ["/c", "start", "", target] : [target]
  // GBTUI_NO_BROWSER=1: never open one (tests, scripts).
  if (env.GBTUI_NO_BROWSER === "1" || (process.platform === "linux" && !env.DISPLAY && !env.WAYLAND_DISPLAY)) return Promise.resolve(false)
  return new Promise((resolve) => {
    const child = spawn(cmd, args, { stdio: "ignore", detached: true })
    child.on("error", () => resolve(false))
    child.on("spawn", () => {
      child.unref()
      resolve(true)
    })
  })
}
