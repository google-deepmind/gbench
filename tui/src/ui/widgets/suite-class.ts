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

// What a suite needs, as a coloured tag: shared by Suites, New run and the docs.

import type { Frame } from "tui"
import { put } from "../theme/fx.ts"
import { hex, mix, readable, type Rgb, type UiTheme } from "../theme/theme.ts"
import type { SuiteClass } from "../../core/requirements.ts"

function readableOn(c: Rgb): Rgb {
  const r = (c >> 16) & 255, g = (c >> 8) & 255, b = c & 255
  return 0.299 * r + 0.587 * g + 0.114 * b > 150 ? 0x101018 : 0xffffff
}

const CLASS_HUE: Record<SuiteClass, string> = { http: "#3ddc97", linux: "#22c3c9", docker: "#2496ed", special: "#ff5c7a" }
export const CLASS_TEXT: Record<SuiteClass, string> = { http: "http", linux: "bwrap", docker: "grader", special: "kvm" }

export function classColor(t: UiTheme, c: SuiteClass): Rgb {
  return readable(hex(CLASS_HUE[c]), t.raised, 3.2)
}

/** What a suite needs, as a tag: http (runs anywhere, quiet) · bwrap (Linux sandbox) · grader (gbench starts helper containers from images built locally) · kvm. */
export function classBadge(frame: Frame, x: number, y: number, t: UiTheme, c: SuiteClass, bg: Rgb): number {
  const col = classColor(t, c)
  const label = ` ${CLASS_TEXT[c]} `.padEnd(8)
  // http is the common case: tinted, not solid, so the suites that need more stand out.
  if (c === "http") return put(frame, x, y, label, col, mix(bg, col, 0.16))
  return put(frame, x, y, label, readableOn(col), col, { bold: true })
}
