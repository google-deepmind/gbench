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

// The TUI: one runApp, a screen stack, global keys, periodic polling.

import { createTestApp, matchesShortcut, runApp, split, type Frame, type Key } from "tui"
import type { Services } from "../core/services.ts"
import { homeScreen } from "./screens/home.ts"
import { introScreen, wantsIntro } from "./screens/intro.ts"
import { UiState } from "./state.ts"
import { fillRect } from "./theme/fx.ts"
import { themeNames } from "./theme/theme.ts"
import { drawFooter, drawHeader, drawToasts } from "./widgets/chrome.ts"

const GLOBAL_HELP = [
  { keys: "?", label: "help" },
  { keys: "t/T", label: "theme" },
  { keys: "q", label: "back" },
]

export function view(ui: UiState) {
  return (frame: Frame): void => {
    const t = ui.theme
    fillRect(frame, frame.rect, t.bg)
    const screen = ui.screen
    if (!screen) return
    if (screen.id === "intro") {
      screen.view(frame, frame.rect, ui)
      return
    }
    const [header, body, footer] = split(frame.rect, "rows", [2, -1, 1])
    if (!header || !body || !footer) return
    drawHeader(frame, header, ui)
    // Screen transition: the new screen slides in from the side it came from.
    const p = ui.reduced ? 1 : ui.transition.update(frame)
    const dx = Math.round((1 - p) * 10 * ui.direction)
    const area = { x: body.x + dx, y: body.y, columns: body.columns, rows: body.rows }
    screen.view(frame, area, ui)
    screen.overlay?.(frame, body, ui)
    if (dx !== 0) fillRect(frame, dx > 0 ? { x: body.x, y: body.y, columns: dx, rows: body.rows } : { x: body.x + body.columns + dx, y: body.y, columns: -dx, rows: body.rows }, t.bg)
    drawFooter(frame, footer, ui, [...(screen.help?.(ui) ?? []), ...GLOBAL_HELP])
    drawToasts(frame, body, ui)
  }
}

export function keys(ui: UiState) {
  return (key: Key, frame: Frame): boolean => {
    const screen = ui.screen
    if (!screen) return false
    if (screen.keys?.(key, ui, frame)) {
      ui.redraw()
      return true
    }
    if (screen.capturing?.(ui)) return false
    if (matchesShortcut(key, "ctrl+c")) {
      ui.exit()
      return true
    }
    if (key.name === "escape" || matchesShortcut(key, "q")) {
      if (ui.stack.length > 1) ui.pop()
      else if (matchesShortcut(key, "q")) ui.exit()
      return true
    }
    if (matchesShortcut(key, "t") || matchesShortcut(key, "shift+t")) {
      const names = themeNames()
      const i = names.indexOf(ui.theme.name)
      const next = names[(i + (matchesShortcut(key, "t") ? 1 : names.length - 1)) % names.length]
      if (next) {
        ui.setTheme(next)
        ui.toast(`theme: ${ui.theme.label}`, "info", 1600)
      }
      return true
    }
    if (matchesShortcut(key, "?")) {
      void import("./screens/help.ts").then((m) => ui.push(m.helpScreen()))
      return true
    }
    return false
  }
}

export function createUi(svc: Services): UiState {
  const ui = new UiState(svc)
  ui.stack = [homeScreen()]
  if (wantsIntro(svc)) ui.stack.push(introScreen())
  return ui
}

export async function runTui(svc: Services): Promise<void> {
  const ui = createUi(svc)
  const app = runApp({
    view: view(ui),
    keys: keys(ui),
    theme: ui.theme.tui,
    surfaces: false,
    mouse: { motion: false },
    onSignal: () => undefined,
  })
  ui.redraw = () => app.redraw()
  ui.exit = () => app.exit(0)
  const poll = setInterval(() => ui.poll(), 500)
  ui.poll()
  void ui.loadGbench()
  void ui.probeMachine()
  await app.done()
  clearInterval(poll)
}

/** Headless rendering, for the screen tests. */
export async function renderHeadless(svc: Services, opts: { columns: number; rows: number; screen?: (ui: UiState) => void; time?: number }): Promise<{ ui: UiState; app: ReturnType<typeof createTestApp> }> {
  const ui = new UiState(svc)
  ui.reduced = true
  ui.stack = [homeScreen()]
  await ui.loadGbench()
  ui.poll()
  opts.screen?.(ui)
  const app = createTestApp({ columns: opts.columns, rows: opts.rows, view: view(ui), keys: keys(ui), theme: ui.theme.tui, surfaces: false })
  ui.redraw = () => app.frame.redraw()
  if (opts.time) app.advance(opts.time)
  await app.settle()
  return { ui, app }
}
