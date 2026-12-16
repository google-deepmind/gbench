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

import { EventEmitter } from "node:events"
import { runApp } from "tui"
import { createServices } from "../../src/core/services.ts"
import { UiState } from "../../src/ui/state.ts"
import { homeScreen } from "../../src/ui/screens/home.ts"
import { keys, view } from "../../src/ui/app.ts"
class Out extends EventEmitter { columns = 160; rows = 48; isTTY = true; bytes = 0; writes = 0; write(d: string | Uint8Array) { this.bytes += typeof d === "string" ? Buffer.byteLength(d) : d.length; this.writes++; return true } }
class In extends EventEmitter { isTTY = true; setRawMode() { return this } resume() { return this } pause() { return this } setEncoding() { return this } ref() { return this } unref() { return this } }
const svc = createServices(process.env)
const ui = new UiState(svc); ui.stack = [homeScreen()]; await ui.loadGbench(); ui.poll()
const SCREEN = process.argv[2]
if (SCREEN) ui.stack.push((await (await import("../../src/ui/screens/index.ts")).screens[SCREEN]!()))
const out = new Out()
const app = runApp({ view: view(ui), keys: keys(ui), theme: ui.theme.tui, surfaces: false, output: out as any, input: new In() as any, colors: "truecolor" } as any)
ui.redraw = () => app.redraw()
await new Promise((r) => setTimeout(r, 500)); const b0 = out.bytes, w0 = out.writes
await new Promise((r) => setTimeout(r, 2000))
console.log(`${SCREEN ?? "home"}: ${((out.bytes - b0) / 2 / 1024).toFixed(0)} KiB/s, ${((out.writes - w0) / 2).toFixed(0)} writes/s`)
app.stop(); process.exit(0)
