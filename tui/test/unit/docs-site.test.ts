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

// The offline docs page (renderDocs): every page and link is there, nothing
// is hidden behind an animation, the branding and screen names are current,
// and the benchmark cards say what a suite measures in one clean sentence.

import { test } from "node:test"
import assert from "node:assert/strict"
import { blurbOf, renderDocs, scoringOf, suiteBlurb, suiteScoring, type SuiteMeta } from "../../src/core/docs-site.ts"
import { SUITE_DOCS } from "../../src/gbench/suite-docs.ts"

const names = Object.keys(SUITE_DOCS)
const half = Math.ceil(names.length / 2)
const META: Record<string, SuiteMeta> = Object.fromEntries(
  names.map((n, k) => [n, { cls: ["http", "linux", "docker", "special"][k % 4], tools: k % 3 === 0, amd64Only: k % 5 === 0, gemini: k % 2 === 0, agent: k % 7 === 0, completions: k % 11 === 0 }]),
)
const html = renderDocs({
  version: "9.9.9",
  gbenchVersion: "1.2.3",
  pillars: [
    { name: "CODING & ALGORITHMIC DESIGN", suites: names.slice(0, half) },
    { name: "SAFETY & ALIGNMENT", suites: names.slice(half) },
  ],
  suite: (s) => META[s],
  commands: [{ name: "run", summary: "Run gBench" }],
})

/** The HTML of every benchmark card. */
const cards = () => {
  const page = html.slice(html.indexOf('data-route="/benchmarks"'), html.indexOf('data-route="/benchmarks/'))
  return [...page.matchAll(/<a class="sc"[\s\S]*?<\/a>/g)].map((m) => m[0])
}
/** Visible text: tags, scripts and styles stripped. */
const text = (h: string) => h.replace(/<script[\s\S]*?<\/script>|<style[\s\S]*?<\/style>/g, "").replace(/<[^>]+>/g, " ")

test("every internal link points at a page that exists", () => {
  const routes = new Set([...html.matchAll(/data-route="([^"]+)"/g)].map((m) => m[1]))
  const ids = new Set([...html.matchAll(/id="([^"]+)"/g)].map((m) => m[1]))
  const broken: string[] = []
  for (const [, href] of html.matchAll(/href="#(\/[^"]*)"/g)) {
    const [path, query] = (href ?? "").split("?")
    if (!routes.has(path)) broken.push(href ?? "")
    const pillar = query?.match(/^pillar=(.+)$/)?.[1]
    if (pillar && !ids.has(`pillar-${pillar}`)) broken.push(href ?? "")
  }
  assert.deepEqual(broken, [])
  assert.equal(cards().length, names.length)
})

test("content is visible without JavaScript and without motion", () => {
  assert.match(html, /<noscript><style>\.page\[hidden\]\{display:block!important\}/)
  // no keyframes that fade content in from (near) invisible
  for (const [, body] of html.matchAll(/@keyframes\s+[\w-]+\s*\{([\s\S]*?\})\s*\}/g)) assert.doesNotMatch(body ?? "", /opacity\s*:\s*0?\.?[0-4]/)
  assert.doesNotMatch(html, /animation:(?:rise|fade)/)
  assert.match(html, /prefers-reduced-motion:reduce/)
})

test("branding is gBench and the live screen is Live Run", () => {
  assert.doesNotMatch(html, /gbtui/i)
  assert.doesNotMatch(html, /Observatory/i)
  assert.doesNotMatch(html, /mascot|data:image\/png/i)
  assert.match(html, /<span class="wm">g<b>Bench<\/b><\/span>/)
  assert.match(html, /<title>gBench tui 9\.9\.9/)
  assert.match(text(html), /Live Run/)
  // the Home menu keys
  for (const [k, screen] of [["1", "New run"], ["2", "Live Run"], ["3", "Endpoints"], ["4", "Memory fit"], ["5", "Results"], ["6", "Leaderboard"], ["7", "Suites"], ["8", "Data"], ["9", "Settings"], ["0", "Docs"]]) {
    assert.match(html, new RegExp(`<td><kbd>${k}</kbd></td><td>${screen}</td>`), `key ${k} → ${screen}`)
  }
  assert.match(html, /Suites, <kbd>7<\/kbd>/)
})

test("the Additional security page is in the guide, the pager and the search", () => {
  assert.match(html, /data-route="\/security" data-title="Additional security"/)
  const side = html.slice(html.indexOf('<nav class="side"'), html.indexOf("</nav>", html.indexOf('<nav class="side"')))
  assert.ok(side.indexOf('href="#/where"') < side.indexOf('href="#/security"') && side.indexOf('href="#/security"') < side.indexOf('href="#/images"'), "after Where gBench runs")
  assert.match(side, /href="#\/security" data-s="[^"]*\bsbx\b[^"]*\bsecrets\b/)
  const page = html.slice(html.indexOf('data-route="/security"'), html.indexOf('data-route="/images"'))
  for (const cmd of [
    'sbx create --name bench shell ./workspace          # or an agent: sbx create --name bench opencode ./workspace',
    'sbx policy allow network --sandbox bench &quot;huggingface.co,**.huggingface.co,hf.co,**.hf.co,**.xethub.hf.co&quot;   # datasets, tokenizers',
    'sbx policy allow network --sandbox bench &quot;pypi.org,files.pythonhosted.org,**.astral.sh,github.com,**.githubusercontent.com&quot;   # installing gbench',
    'sbx policy allow network --sandbox bench &quot;localhost:8890&quot;   # the model server on your machine (its port)',
    'sbx exec bench -- ~/venv/bin/gbench tui doctor',
    'sbx exec -it bench -- ~/venv/bin/gbench tui            # the TUI, inside the sandbox',
    'gbench tui endpoint add --url http://host.docker.internal:8890/v1 --model …',
    'sbx exec --env-file ~/.config/bench.env bench -- …',
  ]) assert.ok(page.includes(cmd), cmd)
  assert.doesNotMatch(page, /tui (mcp|skill) /)
  assert.match(page, /169\.254\.169\.254/)
  assert.match(page, /No space left on device/)
  assert.match(page, /worker exited unexpectedly/)
  assert.match(page, /<h2 class="h2s">Checklist<\/h2>/)
  assert.match(page, /href="#\/where"><small>← previous/)
})

test("benchmark cards: one clean sentence, consistent badges, never 'canonical'", () => {
  for (const c of cards()) {
    assert.doesNotMatch(c, /canonical/i)
    const d = c.match(/<span class="sc-d">([\s\S]*?)<\/span>\n/)?.[1] ?? ""
    assert.doesNotMatch(d, /https?:|github\.com|@|\b[0-9a-f]{12,}\b|arXiv/i, d)
    assert.ok(c.includes('class="bdg b-'), "every card says what the suite needs")
    assert.match(c, /style="--pc:var\(--p-(?:coding|safety)\)"/)
  }
  // badges and filters follow the catalog
  const amd = names.find((n) => META[n]?.amd64Only)!
  assert.match(html, new RegExp(`href="#/benchmarks/${amd}"[^>]*data-needs="[^"]*\\bamd64\\b`))
  for (const need of ["http", "linux", "docker", "special", "amd64", "gemini", "tools", "agent", "base"]) assert.match(html, new RegExp(`data-need="${need}"`))
})

test("every suite gets a short, clean card sentence and scoring line", () => {
  for (const d of Object.values(SUITE_DOCS)) {
    const b = suiteBlurb(d)
    assert.ok(b.length > 0 && b.length <= 160, `${d.name}: ${b}`)
    assert.doesNotMatch(b, /canonical|https?:|@|\b[0-9a-f]{12,}\b/i, d.name)
    assert.match(b, /[.?!…”"]$/, d.name)
    const s = suiteScoring(d)
    if (s) {
      assert.ok(s.length <= 130, `${d.name}: ${s}`)
      assert.doesNotMatch(s, /canonical|https?:|\b[0-9a-f]{12,}\b/i, d.name)
    }
  }
})

test("blurbOf derives one sentence from any note", () => {
  // the derived sentence is clean for every note gBench ships, even unused
  for (const d of Object.values(SUITE_DOCS)) {
    const b = blurbOf(d.summary)
    if (!b) continue
    assert.ok(b.length <= 160, `${d.name}: ${b}`)
    assert.doesNotMatch(b, /canonical|https?:\/\/|github\.com|\b[0-9a-f]{12,}\b|@|\(\s*\)|\(\s*,/i, `${d.name}: ${b}`)
    assert.match(b, /[.?!…”"]$/, `${d.name}: ${b}`)
    assert.doesNotMatch(b, /\w…$/, `${d.name}: no mid-word cut`)
  }
  assert.equal(blurbOf("Dataset: `allenai/ai2_arc` (`ARC-Easy`, `test` split, pinned revision `210d026f`)"), "")
  assert.equal(blurbOf("Upstream harness: `a/b` (`2e91edd3cd26baa35a38127c90c8e5241dfbe62f`) · Tasks: 122"), "")
  assert.equal(blurbOf("Canonical Foo (`org/foo`, arXiv:2501.12851): grade-school word problems. More text follows here."), "Foo: grade-school word problems.")
  assert.equal(
    blurbOf("A **gbench composite, not a canonical benchmark**: AMC 12 (2022-2023) problems, prompted and scored by gbench."),
    "AMC 12 problems, prompted and scored by gBench.",
  )
  assert.equal(blurbOf("Bar (`x/y` @ `f3283f727488ad98fe575ea6a5ac981e4a188e49`) measures things. Dataset: `x/y`"), "Bar measures things.")
  const long = blurbOf(`Baz: ${"alpha beta gamma, ".repeat(20)}end.`)
  assert.ok(long.length <= 150 && /[.…]$/.test(long), long)
})

test("scoringOf keeps a clean line and drops fragments", () => {
  assert.equal(scoringOf("exact integer match against the gold answer (pass@1; avg@k with `--attempt-count k`)."), "Exact integer match against the gold answer.")
  assert.equal(scoringOf("(`bfcl.single_turn_verdicts`, run in the harness image): each reply becomes the"), undefined)
  assert.equal(scoringOf("splits on what the reference contains:"), undefined)
  assert.equal(scoringOf("the canonical MRCR metric."), "The MRCR metric.")
  assert.equal(scoringOf(undefined), undefined)
})
