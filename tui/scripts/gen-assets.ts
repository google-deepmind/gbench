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

// Embeds the files gbench tui needs at runtime into the bundle: its version,
// the docs page's images, and from each suite's notes in gbench's docs
// (docs/evals/<suite>.md) its opening paragraph and how it is scored, and gBench's
// environment variables (docs/environment-variables.md, docs/evals/env-knobs.md).
//   node scripts/gen-assets.ts   (npm run assets)

import { readdirSync, readFileSync, writeFileSync } from "node:fs"

const read = (p: string) => readFileSync(new URL(`../${p}`, import.meta.url), "utf8")
const pkg = JSON.parse(read("package.json")) as { version: string }
/** One line of markdown text: links reduced to their text, whitespace collapsed. */
const flat = (md: string) => md.replace(/\[([^\]]+)\]\([^)]*\)/g, "$1").replace(/\s+/g, " ").trim()

/** Notes in docs/evals/ that are about every suite, not one (test/unit/suite-docs.test.ts keeps this honest). */
const NOT_SUITES = new Set(["answer_in_thinking", "docker-sandboxes", "env-knobs", "large-sweep-setup", "plugins", "toolchains"])

/** docs/evals/<suite>.md → { summary, scoring? } (markdown: **bold** and `code` kept). */
function suiteNotes(): Record<string, { summary: string; scoring?: string }> {
  const dir = new URL("../../docs/evals/", import.meta.url)
  const notes: Record<string, { summary: string; scoring?: string }> = {}
  // A "**Label:** value" line (or list item), as some notes open.
  const LABEL = /^(?:[*-]\s+)?\*\*([^*]+?):?\*\*:?\s*(.*)$/
  for (const f of readdirSync(dir).filter((x) => x.endsWith(".md") && !NOT_SUITES.has(x.slice(0, -3))).sort()) {
    const text = readFileSync(new URL(f, dir), "utf8")
    // Paragraphs without their heading lines ("## Overview\ntext" → "text").
    const paras = text.split(/\n\s*\n/).map((p) => p.split("\n").filter((l) => !/^#{1,6}\s/.test(l)).join("\n").trim()).filter(Boolean)
    const prose = (p: string) => !/^(>|\||[*-]\s|\d+\.\s|```|---|\*\*[^*]+[:.]\*\*)/.test(p)
    const labels = (p: string) => p.split("\n").map((l) => l.match(LABEL)).filter((m): m is RegExpMatchArray => !!m)
    // A note that opens with labels ("**Pillar:** … **Dataset:** …") and goes on with a
    // description right after them is summed up by that description; else by the labels.
    const head = paras.findIndex((p) => prose(p) || labels(p).length > 1)
    const after = head >= 0 && !prose(paras[head] ?? "") ? paras[head + 1] : undefined
    const describes = after !== undefined && prose(after) && !/:\s*$/.test(after) && !/^\*\*/.test(after) && /^(?:This|The|It|A|An)?\s*[A-Z`]/.test(after)
    const intro = (describes ? after : paras[head]) ?? ""
    // Notes that open with labels get their title ("# `x`: Title") in front.
    const title = text.match(/^#\s+(?:`[^`]+`:\s*)?(.+)$/m)?.[1]?.trim()
    const fields = labels(intro).filter((m) => !/^(pillar|scoring|runner)$/i.test(m[1] ?? "")).map((m) => `${m[1]}: ${flat(m[2] ?? "")}`)
    let summary = prose(intro) ? flat(intro) : [title && !title.includes(f.slice(0, -3)) ? `${flat(title)}.` : "", fields.join(" · ")].filter(Boolean).join(" ")
    // How it is scored: "**Scoring: …**" in the summary, a "* **Scoring:** …" line, or a "## Scoring…" section's first paragraph.
    let scoring: string | undefined
    const bold = summary.match(/\*\*Scoring:?\s*([^*]+?)\*\*/)
    const line = text.split("\n").map((l) => l.match(LABEL)).find((m) => m && /^scoring$/i.test(m[1] ?? ""))
    const section = text.match(/^##\s+Scoring\b[^\n]*\n+((?:(?!#|\||```)[^\n]+\n?)+)/m)
    if (bold?.[1]) {
      scoring = bold[1].trim()
      summary = summary.replace(bold[0], "").replace(/\s+/g, " ").trim()
    } else if (line?.[2]) scoring = flat(line[2])
    else if (section?.[1]) scoring = flat(section[1])
    notes[f.slice(0, -3)] = scoring ? { summary, scoring } : { summary }
  }
  return notes
}

/** One of gBench's environment variables, as its docs describe it. */
interface EnvVar { name: string; group: string; about: string; default?: string; suites?: string[]; secret?: boolean }

/** The first sentence of a markdown description, as plain text (never cut inside parentheses). */
function firstSentence(md: string): string {
  const text = flat(md).replace(/\*\*/g, "").replace(/`([^`]*)`/g, "$1")
  let depth = 0
  let end = text.length
  for (let i = 0; i < text.length; i++) {
    const c = text[i]
    if (c === "(") depth++
    else if (c === ")") depth = Math.max(0, depth - 1)
    else if (depth === 0 && /[.;]/.test(c!) && (i + 1 === text.length || text[i + 1] === " ")) {
      end = i + 1
      break
    }
  }
  let one = text.slice(0, end).replace(/;$/, ".")
  one = one.charAt(0).toUpperCase() + one.slice(1)
  return one.length > 240 ? `${one.slice(0, 237).replace(/\s+\S*$/, "")}…` : one
}

const SECRET = /(KEY|KEYS|TOKEN|SECRET|PASSWORD)$/

/**
 * gBench's environment variables from its own docs: the tables of docs/environment-variables.md
 * and the knob lists of docs/evals/env-knobs.md (first mention wins).
 */
function gbenchEnvVars(): EnvVar[] {
  const vars = new Map<string, EnvVar>()
  const add = (v: EnvVar) => {
    if (!v.group) return
    if (v.default && /^none$/i.test(v.default)) v = { ...v, default: undefined }
    if (!vars.has(v.name)) vars.set(v.name, SECRET.test(v.name) ? { ...v, secret: true } : v)
  }
  const general = readFileSync(new URL("../../docs/environment-variables.md", import.meta.url), "utf8")
  for (const line of general.split("\n")) {
    if (!/^\|\s*`/.test(line)) continue
    const cells = line.split(/(?<!\\)\|/).slice(1, -1).map((c) => c.trim())
    const names = [...(cells[0] ?? "").matchAll(/`([A-Z][A-Z0-9_]+)`/g)].map((m) => m[1]!)
    if (cells.length >= 4) {
      // | Variable | Type | Default | Description |
      for (const name of names) add({ name, group: "General", about: firstSentence(cells[3]!), default: flat(cells[2]!).replace(/`/g, "") || undefined })
    } else if (cells.length === 3) {
      // | Variable | Used by | Description |
      const suites = [...(cells[1] ?? "").matchAll(/`([a-z0-9_]+)`/g)].map((m) => m[1]!)
      for (const name of names) add({ name, group: "Suite assets", about: firstSentence(cells[2]!), suites })
    }
  }
  const knobs = readFileSync(new URL("../../docs/evals/env-knobs.md", import.meta.url), "utf8")
  let group = ""
  let item = ""
  const flush = () => {
    if (!item) return
    // "- suite: `GBENCH_X` (default …), …" or "- `GBENCH_X` (default …): what it does".
    const suite = item.match(/^-\s+([a-z0-9_]+(?:\s*\/\s*[a-z0-9_]+)*):\s/)?.[1]
    for (const m of item.matchAll(/`(GBENCH_[A-Z0-9_]+)`(?:=\S+)?(?:\s*\((default[^)]*)\))?/g)) {
      const after = item.slice((m.index ?? 0) + m[0].length)
      const about = suite ? `Knob of ${suite.split(/\s*\/\s*/).join(", ")}.` : firstSentence(after.replace(/^[\s:,]+/, "") || item)
      add({ name: m[1]!, group: suite || /^Pillar|^Cross pillar/.test(group) ? "Per-suite knobs" : group, about, default: m[2]?.replace(/^default\s*/, "").replace(/`/g, "") || undefined, suites: suite ? suite.split(/\s*\/\s*/) : undefined })
    }
    item = ""
  }
  for (const line of knobs.split("\n")) {
    if (/^##\s/.test(line) && !/^###/.test(line)) {
      flush()
      group = ""
      continue
    }
    const h = line.match(/^###\s+(.+)$/)
    if (h) {
      flush()
      group = h[1]!.replace(/\s*\(.*\)$/, "").trim()
      continue
    }
    if (/^-\s/.test(line)) {
      flush()
      item = line
    } else if (item && /^\s+\S/.test(line)) item += ` ${line.trim()}`
    else flush()
  }
  flush()
  return [...vars.values()]
}

const out = `// Copyright 2026 Google LLC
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

// Generated by scripts/gen-assets.ts (do not edit): run \`npm run assets\`.

export const VERSION = ${JSON.stringify(pkg.version)}


/** From gbench's docs/evals/<suite>.md: the opening paragraph and how the suite is scored (markdown). */
export const SUITE_NOTES: Record<string, { summary: string; scoring?: string }> = ${JSON.stringify(suiteNotes(), null, 1)}

/** gBench's environment variables, from docs/environment-variables.md and docs/evals/env-knobs.md. */
export const GBENCH_ENV: { name: string; group: string; about: string; default?: string; suites?: string[]; secret?: boolean }[] = ${JSON.stringify(gbenchEnvVars(), null, 1)}
`
writeFileSync(new URL("../src/assets.ts", import.meta.url), out)
console.log("src/assets.ts")
