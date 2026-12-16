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

// Settings, by section: the sections on the left (Tab / Shift+Tab), the
// section's fields in the middle, and on the right what the selected field
// does. "gBench environment" is its own editor: one variable per row, a
// searchable list of the variables gBench documents, and which keys your shell
// holds (never their values: keys are never stored here).

import { split, truncate, widthOf, wrap, type Frame, type Key, type Rect } from "tui"
import type { Screen, UiState } from "../state.ts"
import { fillRect, panel, put } from "../theme/fx.ts"
import { mix, themeNames } from "../theme/theme.ts"
import { sectionTitle } from "../widgets/chrome.ts"
import { agentSettings, type AgentSettings } from "../../core/agent.ts"
import { GBENCH_ENV } from "../../assets.ts"
import { Form, Prompt, type Field } from "../widgets/forms.ts"

/** What each setting does, in a sentence or two (shown beside the form). */
const DETAILS: Record<string, string> = {
  Theme: "Colours for the whole TUI. ←→ previews live; t / T change it on any screen.",
  "Reduced motion": "Turns off transitions, shimmer and glides. Also honoured: GBTUI_REDUCED_MOTION=1 and NO_COLOR.",
  "Loading screen": "The GBENCH wordmark and what is loading (gBench, its catalog, this machine) when the TUI opens. Any key skips it.",
  "Notify on finish": "A desktop notification when a run ends (osascript on macOS, notify-send on Linux).",
  "Samples / suite": "Default --eval-limit for new runs. Empty runs every sample: slow, but the only number comparable with full runs.",
  "Max output tokens": "Default --max-output-tokens. High (64000) so reasoning models are not cut off; it applies with Thinking on; without it each suite keeps its official cap.",
  Thinking: "Default --thinking: lets reasoning models think, with Max output tokens as the budget.",
  "Parallel requests": "Requests each suite sends to the endpoint at once (--eval-concurrency). gBench's default is 1. More only helps if the server answers in parallel: vLLM and SGLang batch them, llama.cpp needs -np N, Ollama OLLAMA_NUM_PARALLEL; a server that serves one at a time just queues them.",
  Sandboxes: "Containers at once in the suites that run in Docker (terminal_bench, the SWE-bench family…), --sandboxes. Each takes about 2 cores and 8 GB, and terminal_bench, swe_bench_pro and the other Harbor suites one Docker network each: Docker's default pools hold about 31. New run checks the value with gBench's own guard before it starts. docs/evals/docker-sandboxes.md: a larger address pool, and prune before a sweep. Empty = gBench's default.",
  "Suites at once": "Suites gBench runs at the same time (--parallel-suites). Empty = one after another. Their requests add up at the endpoint: Suites at once × Parallel requests.",
  "Results folder": "Where gBench writes run folders and the TUI indexes them. Empty = the default under your data folder.",
  "Ollama thinking switch": "Ollama ignores gBench's thinking switch (chat_template_kwargs.enable_thinking), so a reasoning model thinks anyway and short suite caps cut its replies. The endpoint adapter turns Thinking off into reasoning_effort \"none\" for Ollama reasoning models.",
  "Adapter port": "Port (127.0.0.1) of the endpoint adapter, the local proxy that enforces reasoning budgets and the Ollama thinking switch. Per-model budgets: Endpoints → R.",
  "Samples / suite (agents)": "--eval-limit an agent's run gets when it names none, through the CLI. Empty or 0 = the whole suite. Same as gbench tui skill config --eval-limit.",
  "Max samples": "Most samples per suite an agent may ask for; more is refused (not_allowed) and \"the whole suite\" becomes this many. Empty = no cap.",
  "Allowed suites": "Suites agents may run, comma-separated (e.g. gsm8k,mmlu_pro). Empty = every suite. Others are refused with not_allowed.",
  "Build images": "Lets agents build grader images (--build-images, provision --yes). Off: they get infra_missing and must ask you.",
  "Remote code": "Lets agents add an endpoint with --trust-remote-code, which makes gBench run the tokenizer repository's Python. Off: refused from an agent (not_allowed).",
  "Export format": "The format of gbench tui export (and gbench_export) when the agent names none: JSONL or Parquet.",
}

type EnvDoc = (typeof GBENCH_ENV)[number]
/** Variables that are not gBench's but shape its runs (Docker, Hugging Face). */
const OTHER_ENV: EnvDoc[] = [
  { name: "DOCKER_DEFAULT_PLATFORM", group: "Docker", about: "Platform for image builds and containers. linux/amd64 builds x86_64-only images on an arm64 machine whose Docker emulates amd64 (Docker Desktop with Rosetta)." },
  { name: "HF_HOME", group: "Hugging Face", about: "Where datasets and tokenizers are cached. Point it at a big disk (in a sandbox: the workspace)." },
  { name: "HF_HUB_OFFLINE", group: "Hugging Face", about: "1: use only what is cached; nothing is downloaded." },
]
const KNOWN: EnvDoc[] = [...OTHER_ENV, ...GBENCH_ENV]
const SECRET = /(KEY|KEYS|TOKEN|SECRET|PASSWORD)$/
/** Keys gBench reads from the environment: shown as set / not set, never stored. */
const SECRETS = ["VLLM_API_KEY", "OPENAI_API_KEY", "GEMINI_API_KEY", "GEMINI_API_KEYS", "HF_TOKEN", "RAPID_API_KEY"]

type Section = "Appearance" | "Runs" | "Endpoint adapter" | "Agents" | "gBench environment" | "Installation"
export const SECTIONS: { name: Section; blurb: string }[] = [
  { name: "Appearance", blurb: "theme, motion, loading screen" },
  { name: "Runs", blurb: "defaults for new runs" },
  { name: "Endpoint adapter", blurb: "reasoning budgets, Ollama" },
  { name: "Agents", blurb: "what coding agents may do" },
  { name: "gBench environment", blurb: "variables for every run" },
  { name: "Installation", blurb: "gBench, this machine, folders" },
]

function isSet(v: string | undefined): boolean {
  return !!v && !/^(|empty|dummy|none|null)$/i.test(v.trim())
}

/** Documented variables matching every word of the query (name, group, suites, description); keys excluded. */
export function searchEnv(query: string): EnvDoc[] {
  const words = query.toLowerCase().split(/\s+/).filter(Boolean)
  return KNOWN.filter((v) => !v.secret && !SECRET.test(v.name) && words.every((w) => `${v.name} ${v.group} ${v.about} ${(v.suites ?? []).join(" ")}`.toLowerCase().includes(w)))
}

export default function settingsScreen(): Screen {
  let section = 0
  const forms = new Map<Section, Form>()
  const formOf = (s: Section): Form => {
    let f = forms.get(s)
    if (!f) forms.set(s, (f = new Form(`settings:${s}`)))
    return f
  }
  const prompt = new Prompt()
  // gBench environment editor.
  let envIndex = 0
  let picker: { query: string; index: number } | undefined

  const save = (ui: UiState, fn: (s: UiState["svc"]["config"]["settings"]) => void) => void ui.svc.config.update(fn).then(() => ui.redraw())
  /** One agent setting. */
  const saveAgent = (ui: UiState, change: Partial<AgentSettings>) =>
    void ui.svc.config.update((x) => {
      x.agent = { ...agentSettings(x), ...change }
    }).then(() => ui.redraw())

  const fields = (ui: UiState, s: Section): Field[] => {
    const c = ui.svc.config.settings
    const a = agentSettings(c)
    switch (s) {
      case "Appearance":
        return [
          { kind: "choice", label: "Theme", value: () => ui.theme.name, options: () => [...themeNames()], set: (v) => ui.setTheme(v as never), hint: "←→ previews live" },
          { kind: "toggle", label: "Reduced motion", value: () => c.reducedMotion, set: (v) => {
            ui.reduced = v
            save(ui, (x) => (x.reducedMotion = v))
          } },
          { kind: "toggle", label: "Loading screen", value: () => c.intro !== false, set: (v) => save(ui, (x) => (x.intro = v)) },
          { kind: "toggle", label: "Notify on finish", value: () => c.notifyOnFinish, set: (v) => save(ui, (x) => (x.notifyOnFinish = v)) },
        ]
      case "Runs":
        return [
          { kind: "number", label: "Samples / suite", value: () => c.run.limit, set: (v) => save(ui, (x) => (x.run.limit = v)), hint: "--eval-limit" },
          { kind: "number", label: "Max output tokens", value: () => c.run.maxOutputTokens, set: (v) => save(ui, (x) => (x.run.maxOutputTokens = v ?? 64000)), min: 1 },
          { kind: "toggle", label: "Thinking", value: () => c.run.thinking, set: (v) => save(ui, (x) => (x.run.thinking = v)) },
          { kind: "number", label: "Parallel requests", value: () => c.run.concurrency, set: (v) => save(ui, (x) => (x.run.concurrency = v)), min: 1, hint: "per suite · empty = 1" },
          { kind: "number", label: "Sandboxes", value: () => c.run.sandboxes, set: (v) => save(ui, (x) => (x.run.sandboxes = v)), min: 1, hint: "Docker suites" },
          { kind: "number", label: "Suites at once", value: () => c.run.parallelSuites, set: (v) => save(ui, (x) => (x.run.parallelSuites = v)), min: 1, hint: "empty = one by one" },
          { kind: "text", label: "Results folder", value: () => c.resultsDir ?? "", set: (v) => save(ui, (x) => (x.resultsDir = v || undefined)), placeholder: ui.svc.config.paths.results },
        ]
      case "Endpoint adapter":
        return [
          { kind: "toggle", label: "Ollama thinking switch", value: () => c.adapter?.ollamaThinkingFix !== false, set: (v) => save(ui, (x) => (x.adapter = { port: x.adapter?.port ?? 11439, ollamaThinkingFix: v })) },
          { kind: "number", label: "Adapter port", value: () => c.adapter?.port ?? 11439, set: (v) => save(ui, (x) => (x.adapter = { ollamaThinkingFix: x.adapter?.ollamaThinkingFix ?? true, port: v ?? 11439 })), min: 1024 },
        ]
      case "Agents":
        return [
          { kind: "number", label: "Samples / suite (agents)", value: () => a.evalLimit || undefined, set: (v) => saveAgent(ui, { evalLimit: v ?? 0 }), hint: "empty = whole suite" },
          { kind: "number", label: "Max samples", value: () => a.maxEvalLimit || undefined, set: (v) => saveAgent(ui, { maxEvalLimit: v ?? 0 }), hint: "empty = no cap" },
          { kind: "text", label: "Allowed suites", value: () => a.suites.join(","), set: (v) => saveAgent(ui, { suites: v.split(/[\s,]+/).filter(Boolean) }), placeholder: "every suite" },
          { kind: "toggle", label: "Build images", value: () => a.buildImages, set: (v) => saveAgent(ui, { buildImages: v }) },
          { kind: "toggle", label: "Remote code", value: () => a.trustRemoteCode, set: (v) => saveAgent(ui, { trustRemoteCode: v }), hint: "--trust-remote-code" },
          { kind: "choice", label: "Export format", value: () => a.exportFormat, options: () => ["jsonl", "parquet"], set: (v) => saveAgent(ui, { exportFormat: v as AgentSettings["exportFormat"] }) },
        ]
      default:
        return []
    }
  }

  const envRows = (ui: UiState) => Object.entries(ui.svc.config.settings.gbenchEnv ?? {}).sort(([a], [b]) => a.localeCompare(b))
  const known = (name: string) => KNOWN.find((v) => v.name === name)

  /** Sets one variable after asking for its value; keys are refused (they belong in the shell). */
  const editVar = (ui: UiState, name: string, current = "") => {
    if (SECRET.test(name) || known(name)?.secret) {
      ui.toast(`${name} is a key: export it in your shell (or sbx exec --env-file) before gbench tui; it is never saved here`, "warn", 8000)
      return
    }
    const k = known(name)
    prompt.open({
      title: name,
      label: truncate(k ? `${k.about}${k.default ? ` Default: ${k.default}` : ""}` : "Value for every run and image build", 66),
      value: current,
      placeholder: k?.default,
      onSubmit: (v) => {
        save(ui, (x) => {
          const env = { ...(x.gbenchEnv ?? {}) }
          if (v === "") delete env[name]
          else env[name] = v
          x.gbenchEnv = env
        })
        ui.toast(v === "" ? `${name} removed` : `${name} set for every run`, "good")
      },
    })
  }

  function drawNav(frame: Frame, r: Rect, ui: UiState): void {
    const t = ui.theme
    const inner = panel(frame, r, t.raised, t.rule)
    // Name and blurb with a gap; on a short window name and blurb; shorter still, names only.
    const room = inner.rows - 2
    const step = room >= SECTIONS.length * 3 ? 3 : room >= SECTIONS.length * 2 ? 2 : 1
    const h = Math.min(step, 2)
    SECTIONS.forEach((s, i) => {
      const y = inner.y + i * step
      if (y + h > inner.y + room) return
      const on = i === section
      const bg = on ? mix(t.raised, t.accent, 0.14) : t.raised
      fillRect(frame, { x: inner.x - 1, y, columns: inner.columns + 2, rows: h }, bg)
      if (on) for (let k = 0; k < h; k++) put(frame, inner.x - 1, y + k, "▌", t.accent, bg)
      put(frame, inner.x + 1, y, truncate(s.name, inner.columns - 2), on ? t.text : t.soft, bg, { bold: on })
      if (h > 1) put(frame, inner.x + 1, y + 1, truncate(s.blurb, inner.columns - 2), on ? t.muted : t.faint, bg)
    })
    put(frame, inner.x, inner.y + inner.rows - 1, truncate("Tab / Shift+Tab: section", inner.columns), t.faint, t.raised)
  }

  function drawEnv(frame: Frame, r: Rect, ui: UiState): void {
    const t = ui.theme
    const inner = panel(frame, r, t.raised, t.rule, "gBench environment", t.text)
    put(frame, inner.x, inner.y, truncate("Set for every run and image build. Keys stay in your shell.", inner.columns), t.muted, t.raised)
    const rows = envRows(ui)
    envIndex = Math.max(0, Math.min(envIndex, rows.length))
    const nameW = Math.min(34, Math.max(12, ...rows.map(([k]) => widthOf(k))))
    let y = inner.y + 2
    if (!rows.length) put(frame, inner.x + 1, y++, "No variables yet.", t.faint, t.raised, { italic: true })
    rows.forEach(([k, v], i) => {
      if (y >= inner.y + inner.rows - 2) return
      const on = i === envIndex
      const bg = on ? t.sel : t.raised
      fillRect(frame, { x: inner.x - 1, y, columns: inner.columns + 2, rows: 1 }, bg)
      if (on) put(frame, inner.x - 1, y, "▌", t.accent, bg)
      put(frame, inner.x + 1, y, truncate(k, nameW), known(k) ? t.accent2 : t.text, bg, { bold: true })
      put(frame, inner.x + nameW + 3, y, truncate(v, inner.columns - nameW - 4), t.text, bg)
      y++
    })
    // The last row adds one.
    y++
    const addOn = envIndex === rows.length
    if (y < inner.y + inner.rows - 1) {
      const bg = addOn ? t.sel : t.raised
      fillRect(frame, { x: inner.x - 1, y, columns: inner.columns + 2, rows: 1 }, bg)
      if (addOn) put(frame, inner.x - 1, y, "▌", t.accent, bg)
      const end = put(frame, inner.x + 1, y, "+ add a variable", addOn ? t.accent : t.muted, bg, { bold: addOn })
      put(frame, end + 2, y, truncate(`search the ${KNOWN.length} documented by gBench, Docker and Hugging Face`, inner.x + inner.columns - end - 2), t.faint, bg)
    }
    put(frame, inner.x, inner.y + inner.rows - 1, truncate("Enter edit · a add · x remove · an empty value removes it", inner.columns), t.faint, t.raised)
  }

  function drawPicker(frame: Frame, area: Rect, ui: UiState): void {
    if (!picker) return
    const t = ui.theme
    const w = Math.min(112, area.columns - 6)
    const h = Math.min(area.rows - 4, 26)
    const r = { x: area.x + Math.floor((area.columns - w) / 2), y: area.y + Math.floor((area.rows - h) / 2), columns: w, rows: h }
    fillRect(frame, { x: r.x + 1, y: r.y + 1, columns: r.columns, rows: r.rows }, mix(t.bg, 0x000000, 0.5))
    const inner = panel(frame, r, t.overlay, t.accent, "Add a variable", t.text, t.accent)
    const list = searchEnv(picker.query)
    picker.index = Math.max(0, Math.min(picker.index, list.length - 1))
    const fieldBg = mix(t.overlay, t.bg, 0.5)
    fillRect(frame, { x: inner.x, y: inner.y, columns: inner.columns, rows: 1 }, fieldBg)
    put(frame, inner.x + 1, inner.y, picker.query ? `${picker.query}▏` : "type to search: a name, a suite, what it does▏", picker.query ? t.text : t.faint, fieldBg)
    put(frame, inner.x + inner.columns - 12, inner.y, `${list.length}`.padStart(11), t.faint, fieldBg)
    const rows = inner.rows - 4
    const first = Math.max(0, Math.min(picker.index - Math.floor(rows / 2), list.length - rows))
    list.slice(first, first + rows).forEach((v, k) => {
      const y = inner.y + 2 + k
      const on = first + k === picker!.index
      const bg = on ? t.sel : t.overlay
      fillRect(frame, { x: inner.x - 1, y, columns: inner.columns + 2, rows: 1 }, bg)
      put(frame, inner.x + 1, y, truncate(v.name, 40), on ? t.text : t.accent2, bg, { bold: true })
      put(frame, inner.x + 43, y, truncate(`${v.group} · ${v.about}`, inner.columns - 44), on ? t.muted : t.faint, bg)
    })
    put(frame, inner.x, inner.y + inner.rows - 1, truncate("↑↓ choose · Enter set its value · Esc close · not listed? type its full name and Enter", inner.columns), t.faint, t.overlay)
  }

  function drawInstallation(frame: Frame, r: Rect, ui: UiState): void {
    const t = ui.theme
    const inner = panel(frame, r, t.raised, t.rule, "Installation", t.text)
    let y = inner.y
    const row = (k: string, v: string, c = t.text) => {
      if (y >= inner.y + inner.rows) return
      put(frame, inner.x, y, k.padEnd(13), t.faint, t.raised)
      put(frame, inner.x + 13, y++, truncate(v, inner.columns - 13), c, t.raised)
    }
    const gb = ui.gbench
    row("gBench", gb ? gb.capabilities.version : ui.gbenchError ? `⚠ ${ui.gbenchError}` : "checking…", gb ? t.text : ui.gbenchError ? t.warn : t.faint)
    if (gb) row("", gb.install.bin, t.muted)
    y++
    const m = ui.machine
    row("machine", `${process.platform} ${m?.arch ?? ""}${ui.svc.sandbox.inside ? ` · inside sandbox ${ui.svc.sandbox.name ?? ""}` : ""}`)
    row("bubblewrap", m ? `${m.bwrap.ok ? "●" : "○"} ${m.bwrap.reason}` : "checking…", m?.bwrap.ok ? t.good : t.faint)
    row("docker", m ? `${m.docker.ok ? "●" : "○"} ${m.docker.reason}` : "checking…", m?.docker.ok ? t.good : t.faint)
    y++
    const runs = ui.runs.list()
    row("results", `${runs.length} run${runs.length === 1 ? "" : "s"}`)
    row("", ui.svc.config.resultsDir, t.muted)
    row("config", ui.svc.config.file, t.muted)
    row("cache", ui.svc.config.paths.cache, t.muted)
  }

  function drawDetails(frame: Frame, r: Rect, ui: UiState, s: Section): void {
    const t = ui.theme
    const inner = panel(frame, r, t.raised, t.rule)
    let y = inner.y
    const text = (s2: string, c = t.muted) => {
      for (const l of wrap(s2, inner.columns)) {
        if (y >= inner.y + inner.rows) return
        put(frame, inner.x, y++, l, c, t.raised)
      }
    }
    const head = (s2: string, c = t.accent) => {
      if (y < inner.y + inner.rows) put(frame, inner.x, y++, truncate(s2, inner.columns), c, t.raised, { bold: true })
    }
    if (s === "gBench environment") {
      const name = envRows(ui)[envIndex]?.[0]
      const k = name ? known(name) : undefined
      if (name) {
        head(name)
        if (k) {
          put(frame, inner.x, y++, truncate(`${k.group}${k.suites?.length ? ` · ${k.suites.join(", ")}` : ""}`, inner.columns), t.faint, t.raised)
          text(k.about)
          if (k.default) text(`Default: ${k.default}`, t.faint)
        } else text("Not in gBench's docs: passed as is to gBench and to image builds.")
      } else {
        head("Add a variable")
        text("Search the variables gBench documents (docs/environment-variables.md, docs/evals/env-knobs.md), and Docker's and Hugging Face's, then set a value.")
      }
      y++
      head("Keys in your shell", t.accent2)
      text("gBench reads keys from the environment the TUI starts in; they are never saved here. Export them before gbench tui (in a sandbox: sbx exec --env-file).", t.faint)
      const names = [...new Set([...SECRETS, ...ui.svc.config.settings.endpoints.map((e) => e.apiKeyEnv).filter((x): x is string => !!x)])]
      for (const n of names) {
        if (y >= inner.y + inner.rows) break
        const ok = isSet(ui.svc.env[n])
        put(frame, inner.x, y, ok ? "●" : "○", ok ? t.good : t.faint, t.raised, { bold: true })
        put(frame, inner.x + 2, y, n.padEnd(17), ok ? t.text : t.muted, t.raised)
        put(frame, inner.x + 20, y++, ok ? "set" : "not set", ok ? t.good : t.faint, t.raised)
      }
      return
    }
    if (s === "Installation") {
      head("Where things are")
      text("Runs live in the results folder (Runs → Results folder moves it). The config file holds endpoints and these settings; the cache holds gBench's catalog and the docs page.")
      y++
      head("Theme")
      text(`${t.label} · t / T on any screen`)
      return
    }
    const f = fields(ui, s)[formOf(s).index]
    if (!f) return
    head(f.label)
    text(DETAILS[f.label] ?? f.hint ?? "")
    if (s === "Agents") {
      y++
      text("Applied to every call a coding agent makes through the CLI. Guard rails for a cooperative agent: the sandbox gBench runs in is the boundary.", t.faint)
    }
  }

  return {
    id: "settings",
    title: "Settings",
    overlay: (frame, area, ui) => {
      drawPicker(frame, area, ui)
      prompt.draw(frame, area, ui)
    },
    capturing: () => prompt.active || picker !== undefined,
    view(frame, area, ui) {
      const t = ui.theme
      const page = { x: area.x + 2, y: area.y + 1, columns: area.columns - 4, rows: area.rows - 1 }
      sectionTitle(frame, page.x, page.y, "Settings", ui, t.bg, truncate(ui.svc.config.file, page.columns - 12))
      const body = { x: page.x, y: page.y + 2, columns: page.columns, rows: page.rows - 2 }
      const wide = body.columns >= 110
      const [nav, rest] = split(body, "columns", [wide ? 32 : 26, -1], 2)
      if (!nav || !rest) return
      drawNav(frame, nav, ui)
      const s = SECTIONS[section]!.name
      const [main, side] = wide ? split(rest, "columns", [-3, -2], 2) : [rest, undefined]
      if (!main) return
      if (s === "gBench environment") drawEnv(frame, main, ui)
      else if (s === "Installation") drawInstallation(frame, main, ui)
      else {
        const inner = panel(frame, main, t.raised, t.rule, s, t.text)
        formOf(s).draw(frame, { x: inner.x - 1, y: inner.y, columns: inner.columns + 2, rows: inner.rows }, ui, fields(ui, s), t.raised)
      }
      if (side) drawDetails(frame, side, ui, s)
    },
    keys(key: Key, ui) {
      if (prompt.active) return prompt.keys(key)
      if (picker) {
        const list = searchEnv(picker.query)
        if (key.name === "escape") picker = undefined
        else if (key.name === "up") picker.index = Math.max(0, picker.index - 1)
        else if (key.name === "down") picker.index = Math.min(list.length - 1, picker.index + 1)
        else if (key.name === "backspace") picker.query = picker.query.slice(0, -1)
        else if (key.name === "enter") {
          const typed = picker.query.trim()
          const pick = list[picker.index]?.name ?? (/^[A-Za-z_][A-Za-z0-9_]*$/.test(typed) ? typed.toUpperCase() : undefined)
          picker = undefined
          if (pick) editVar(ui, pick, ui.svc.config.settings.gbenchEnv?.[pick])
        } else if (key.name === "char" && key.text) {
          picker.query += key.text
          picker.index = 0
        }
        return true
      }
      if (key.name === "tab") {
        section = (section + (key.shift ? SECTIONS.length - 1 : 1)) % SECTIONS.length
        return true
      }
      const s = SECTIONS[section]!.name
      if (s === "gBench environment") {
        const rows = envRows(ui)
        if (key.name === "up" || key.text === "k") envIndex = Math.max(0, envIndex - 1)
        else if (key.name === "down" || key.text === "j") envIndex = Math.min(rows.length, envIndex + 1)
        else if (key.name === "enter") {
          const row = rows[envIndex]
          if (row) editVar(ui, row[0], row[1])
          else picker = { query: "", index: 0 }
        } else if (key.name === "char" && key.text === "a") picker = { query: "", index: 0 }
        else if ((key.name === "char" && key.text === "x") || key.name === "delete") {
          const row = rows[envIndex]
          if (!row) return true
          save(ui, (x) => {
            const env = { ...(x.gbenchEnv ?? {}) }
            delete env[row[0]]
            x.gbenchEnv = env
          })
          ui.toast(`${row[0]} removed`, "good")
        } else return false
        return true
      }
      if (s === "Installation") return false
      return formOf(s).keys(key, fields(ui, s), prompt)
    },
    help: () => {
      const s = SECTIONS[section]!.name
      return [
        { keys: "Tab", label: "section" },
        ...(s === "gBench environment"
          ? [{ keys: "↑↓", label: "variable" }, { keys: "Enter", label: "edit" }, { keys: "a", label: "add" }, { keys: "x", label: "remove" }]
          : s === "Installation"
            ? []
            : [{ keys: "↑↓", label: "field" }, { keys: "←→", label: "change" }, { keys: "Enter", label: "edit" }]),
      ]
    },
  }
}
