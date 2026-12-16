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

// Endpoints: add one from just its URL and model id (provider, quant,
// capabilities and tokenizer are detected), see which are up, pick the active one.

import { split, truncate, wrap, type Frame, type Rect } from "tui"
import { endpointNameFor, type Endpoint } from "../../core/config.ts"
import { autodetectEndpoint, keyHint, listServedModels, needsKey } from "../../core/endpoints/autodetect.ts"
import { readGguf } from "../../core/endpoints/gguf.ts"
import { discoverLocal, endpointForGguf, lmsLoad, lmsUnload, ollamaKeepAlive, ollamaLoaded, ollamaPull, serverState, startLlamaServer, stopLlamaServer, type Discovered } from "../../core/endpoints/local.ts"
import { fetchTransport } from "../../core/endpoints/http.ts"
import type { Screen, UiState } from "../state.ts"
import { gradBar, panel, pill, put, spinner, thousands } from "../theme/fx.ts"
import type { Rgb } from "../theme/theme.ts"
import { sectionTitle } from "../widgets/chrome.ts"
import { DataList } from "../widgets/datalist.ts"
import { Prompt } from "../widgets/forms.ts"
import { Confirm } from "../widgets/confirm.ts"

type Health = { ok: boolean; models: string[]; checked: number; error?: string }

export default function endpointsScreen(): Screen {
  const list = new DataList("endpoints")
  const prompt = new Prompt()
  const health = new Map<string, Health>()
  let detecting: string | undefined
  let trace: string[] = []
  const confirm = new Confirm()
  let timer: ReturnType<typeof setInterval> | undefined
  let pull: { model: string; status: string; frac?: number } | undefined
  const loaded = new Set<string>()

  const probeAll = (ui: UiState) => {
    const ollamaUrls = new Set(ui.svc.config.settings.endpoints.filter((e) => e.provider === "ollama").map((e) => e.baseUrl))
    for (const u of ollamaUrls) {
      void ollamaLoaded(fetchTransport, u).then((ms) => {
        for (const e of ui.svc.config.settings.endpoints) if (e.baseUrl === u) loaded.delete(e.name)
        for (const m of ms) for (const e of ui.svc.config.settings.endpoints) if (e.baseUrl === u && e.model === m.name) loaded.add(e.name)
        ui.redraw()
      })
    }
    for (const e of ui.svc.config.settings.endpoints) if (e.gguf && serverState(ui.svc.config.paths.config, e.name)) loaded.add(e.name)
    for (const e of ui.svc.config.settings.endpoints) {
      void listServedModels(fetchTransport, e.baseUrl, e.apiKeyEnv ? ui.svc.env[e.apiKeyEnv] : undefined).then((r) => {
        const error = r.ok ? (r.ids.includes(e.model) ? undefined : "model not served") : needsKey(r) ? (e.apiKeyEnv && ui.svc.env[e.apiKeyEnv] ? `key in $${e.apiKeyEnv} rejected` : `needs API key ($${e.apiKeyEnv ?? "OPENAI_API_KEY"})`) : r.error
        health.set(e.name, { ok: r.ok && r.ids.includes(e.model), models: r.ids, checked: Date.now(), error })
        ui.redraw()
      })
    }
  }

  const add = (ui: UiState, url: string, model: string) => {
    const taken = ui.svc.config.settings.endpoints.map((e) => e.name)
    const name = endpointNameFor(model, taken)
    detecting = `${model} @ ${url}`
    trace = []
    ui.redraw()
    void autodetectEndpoint({ baseUrl: url, model, name }, { http: fetchTransport, hfToken: ui.svc.env.HF_TOKEN, env: ui.svc.env }).then(
      async (r) => {
        detecting = undefined
        trace = [...r.tokenizer.trace, ...r.problems.map((p) => `⚠ ${p}`)]
        if (!r.served.ok) {
          ui.toast(r.problems[0] ?? "endpoint unreachable", "bad", 8000)
          return
        }
        if (!r.endpoint.tokenizer) {
          ui.toast("tokenizer not resolved: press T on the endpoint to set it", "warn", 8000)
        }
        await ui.svc.config.upsertEndpoint(r.endpoint, true)
        list.select(name)
        ui.toast(`added ${name} · tokenizer ${r.endpoint.tokenizer ?? "?"}${r.endpoint.apiKeyEnv ? ` · key $${r.endpoint.apiKeyEnv}` : ""}`, r.problems.length ? "warn" : "good", 7000)
        probeAll(ui)
      },
      (e: Error) => {
        detecting = undefined
        ui.toast(e.message, "bad")
      },
    )
  }

  const startAdd = (ui: UiState) => {
    // A real, editable value (not a placeholder): change the port or the host in place.
    prompt.open({
      title: "Endpoint URL",
      label: "OpenAI-compatible base URL · a key, if asked, comes from $OPENAI_API_KEY",
      value: ui.svc.sandbox.inside ? "http://host.docker.internal:11434" : "http://localhost:11434",
      onSubmit: (url) => {
        if (!url) return
        prompt.open({ title: "Model id", label: `the id ${url} serves (e.g. lfm3:1.7b-nvfp4)`, value: "", onSubmit: (model) => model && add(ui, url, model) })
      },
    })
  }

  return {
    id: "endpoints",
    title: "Endpoints",
    overlay: (frame, area, ui) => {
      prompt.draw(frame, area, ui)
      confirm.draw(frame, area, ui)
    },
    capturing: () => prompt.active || confirm.active || list.filtering,
    enter(ui) {
      probeAll(ui)
      timer = setInterval(() => probeAll(ui), 5000)
      timer.unref()
    },
    leave() {
      if (timer) clearInterval(timer)
    },
    view(frame, area, ui) {
      const t = ui.theme
      const eps = ui.svc.config.settings.endpoints
      const active = ui.svc.config.settings.active
      const page = { x: area.x + 2, y: area.y + 1, columns: area.columns - 4, rows: area.rows - 1 }
      sectionTitle(frame, page.x, page.y, "Endpoints", ui, t.bg, "URL + model id: gbench tui detects the rest")
      const body = { x: page.x, y: page.y + 2, columns: page.columns, rows: page.rows - 2 }
      const [left, right] = split(body, "columns", [-3, -2], 2)
      if (!left || !right) return
      const li = panel(frame, left, t.raised, t.rule)
      const rows = eps.map((e) => {
        const h = health.get(e.name)
        return {
          id: e.name,
          cells: [e.name, e.model, e.quant ?? "", e.tokenizer ?? "-"],
          search: `${e.name} ${e.model} ${e.provider ?? ""} ${e.tokenizer ?? ""}`,
          colors: [undefined, t.soft, t.accent2, e.tokenizer ? t.faint : t.warn],
          draw: (fr: Frame, col: number, rect: Rect, bg: Rgb) => {
            if (col !== 0) return false
            // Status dot, loaded ▴, active ✦, then the name. Narrow glyphs only, a cell
            // apart: ▲ and ★ are ambiguous-width and many fonts draw them over the next cell.
            put(fr, rect.x, rect.y, h ? "●" : "○", h ? (h.ok ? t.good : t.bad) : t.faint, bg)
            put(fr, rect.x + 2, rect.y, loaded.has(e.name) ? "▴" : " ", t.info, bg)
            put(fr, rect.x + 4, rect.y, e.name === active ? "✦" : " ", t.warn, bg)
            put(fr, rect.x + 6, rect.y, truncate(e.name, Math.max(0, rect.columns - 6)), e.name === active ? t.text : t.soft, bg, { bold: e.name === active })
            return true
          },
        }
      })
      list.draw(frame, { x: li.x - 1, y: li.y, columns: li.columns + 2, rows: li.rows }, ui, [
        { label: "      name", width: 30 },
        { label: "model", width: "flex" },
        { label: "quant", width: 7 },
        { label: "tokenizer", width: Math.max(14, Math.floor(li.columns * 0.28)) },
      ], rows, { empty: "no endpoints: press a and type just a URL and a model id" })

      const e: Endpoint | undefined = eps.find((x) => x.name === list.selected?.id)
      const ri = panel(frame, right, t.raised, t.rule, detecting ? "Detecting" : (e?.name ?? "Endpoint"), t.text, detecting ? t.info : t.accent2)
      let y = ri.y
      if (pull) {
        put(frame, ri.x, y++, `${spinner(frame.time)} pulling ${truncate(pull.model, ri.columns - 12)}`, t.info, t.raised)
        if (pull.frac !== undefined) gradBar(frame, { x: ri.x, y: y++, columns: ri.columns, rows: 1 }, pull.frac, t.gradient, t.ruleDim, t.raised)
        put(frame, ri.x, y++, truncate(pull.status, ri.columns), t.muted, t.raised)
        y++
        ui.ambient()
      }
      if (detecting) {
        put(frame, ri.x, y++, `${spinner(frame.time)} ${truncate(detecting, ri.columns - 2)}`, t.info, t.raised)
        put(frame, ri.x, y++, "provider → fingerprint → Hugging Face → verify", t.faint, t.raised)
        ui.ambient()
        return
      }
      if (!e) return
      const h = health.get(e.name)
      const kv: [string, string, Rgb][] = [
        ["url", e.baseUrl, t.soft],
        ["model", e.model, t.text],
        ["status", `${h ? (h.ok ? "● serving" : `● ${h.error ?? "down"}`) : "○ checking…"}${loaded.has(e.name) ? " · ▴ loaded in memory" : ""}${e.name === active ? " · ✦ active" : ""}`, h ? (h.ok ? t.good : t.bad) : t.faint],
        ["provider", `${e.provider ?? "?"}${e.quant ? ` · ${e.quant}` : ""}`, t.soft],
        ["capabilities", (e.capabilities ?? []).join(", ") || "-", t.soft],
        ["context", e.contextLength ? thousands(e.contextLength) : "-", t.soft],
        ["tokenizer", e.tokenizer ?? "not resolved (T to set)", e.tokenizer ? t.accent2 : t.warn],
        ["chosen by", `${e.tokenizerConfidence ?? "?"}: ${e.tokenizerSource ?? ""}`, t.faint],
        ["api key", e.apiKeyEnv ? `$${e.apiKeyEnv}` : "none", t.faint],
        ["reasoning", e.reasoningBudget ? `budget ${thousands(e.reasoningBudget)} tokens (with Thinking on) · R to change` : "no budget · R to set one", e.reasoningBudget ? t.info : t.faint],
        ...(e.reasoningBudget ? [["end message", e.reasoningEndMessage ?? "gbench tui's default", t.faint] as [string, string, Rgb]] : []),
      ]
      for (const [k, v, c] of kv) {
        if (y >= ri.y + ri.rows) break
        put(frame, ri.x, y, k, t.faint, t.raised, { bold: true })
        put(frame, ri.x + 13, y++, truncate(v, ri.columns - 13), c, t.raised)
      }
      if (e.tokenizerTrustRemoteCode) {
        const end = pill(frame, ri.x, y, "trust_remote_code", t.warn, t.bg, t.raised)
        put(frame, end + 1, y++, "gbench runs this tokenizer's Python code", t.warn, t.raised)
      }
      if (trace.length && y + 2 < ri.y + ri.rows) {
        y++
        put(frame, ri.x, y++, "last detection", t.faint, t.raised, { bold: true })
        for (const l of trace.flatMap((x) => wrap(x, ri.columns - 2))) {
          if (y >= ri.y + ri.rows) break
          put(frame, ri.x, y++, `· ${l}`, l.startsWith("⚠") ? t.warn : t.muted, t.raised)
        }
      }
    },
    keys(key, ui) {
      if (prompt.active) return prompt.keys(key)
      if (confirm.active) return confirm.keys(key)
      if (list.keys(key)) return true
      const sel = list.selected?.id
      if (key.name === "char" && key.text === "a") startAdd(ui)
      else if ((key.name === "enter" || key.text === " ") && sel) {
        void ui.svc.config.update((s) => {
          s.active = sel
        })
        ui.toast(`active endpoint: ${sel}`, "good", 2000)
      } else if (key.name === "char" && key.text === "d" && sel) {
        const e = ui.svc.config.endpoint(sel)
        confirm.open({
          title: `Remove endpoint ${sel}?`,
          body: [`${e?.model ?? sel} at ${e?.baseUrl ?? "?"}`, "Only gbench tui's entry is removed: the server, its model and past results stay."],
          confirm: "Remove",
          danger: true,
          onConfirm: () => void ui.svc.config.removeEndpoint(sel).then(() => ui.toast(`removed ${sel}`, "info")),
        })
      }
      else if (key.name === "char" && key.text === "t") {
        probeAll(ui)
        ui.toast("checking endpoints…", "info", 1500)
      } else if (key.name === "char" && key.text === "T" && sel) {
        const e = ui.svc.config.endpoint(sel)
        if (e) prompt.open({ title: "Tokenizer", label: "Hugging Face repo id or a local directory", value: e.tokenizer ?? "", onSubmit: (v) => void ui.svc.config.upsertEndpoint({ ...e, tokenizer: v || undefined, tokenizerConfidence: "manual", tokenizerSource: "set by hand" }) })
      } else if (key.name === "char" && key.text === "R" && sel) {
        const e = ui.svc.config.endpoint(sel)
        if (e) prompt.open({ title: "Reasoning budget", label: "reasoning tokens per reply when Thinking is on (empty or 0 = no limit)", value: e.reasoningBudget ? String(e.reasoningBudget) : "", onSubmit: (v) => {
          const n = v.trim() ? Number(v) : 0
          if (!Number.isFinite(n) || n < 0) return ui.toast("the budget is a number of tokens", "bad")
          const budget = n > 0 ? Math.floor(n) : undefined
          void ui.svc.config.upsertEndpoint({ ...e, reasoningBudget: budget })
          if (!budget) return ui.toast(`${e.name}: no reasoning budget`, "info")
          setTimeout(() => prompt.open({ title: "End message", label: "added to the reasoning when the budget runs out (empty = gbench tui's default)", value: e.reasoningEndMessage ?? "", onSubmit: (m) => {
            void ui.svc.config.upsertEndpoint({ ...e, reasoningBudget: budget, reasoningEndMessage: m.trim() || undefined })
            ui.toast(`${e.name}: reasoning budget ${budget} tokens`, "good")
          } }), 0)
        } })
      } else if (key.name === "char" && key.text === "D") {
        ui.push(discoverScreen((url, model) => add(ui, url, model)))
      } else if (key.name === "char" && key.text === "P") {
        const base = ui.svc.config.endpoint(sel)?.baseUrl ?? (ui.svc.sandbox.inside ? "http://host.docker.internal:11434" : "http://localhost:11434")
        prompt.open({ title: "Pull into Ollama", label: base, value: "", placeholder: "lfm3:1.7b-nvfp4", onSubmit: (model) => {
          if (!model) return
          pull = { model, status: "starting" }
          void ollamaPull(base, model, (p) => {
            pull = { model, status: p.status, frac: p.total ? (p.completed ?? 0) / p.total : undefined }
            ui.redraw()
          }).then(() => {
            pull = undefined
            ui.toast(`pulled ${model}; a to add it`, "good", 6000)
          }, (e: Error) => {
            pull = undefined
            ui.toast(e.message, "bad")
          })
        } })
      } else if ((key.name === "char" && (key.text === "s" || key.text === "u")) && sel) {
        const e = ui.svc.config.endpoint(sel)
        if (!e) return true
        const loading = key.text === "s"
        const cfg = ui.svc.config.paths.config
        const job = e.provider === "ollama" ? ollamaKeepAlive(fetchTransport, e.baseUrl, e.model, loading ? "30m" : 0)
          : e.provider === "lmstudio" ? (loading ? lmsLoad(e.model, e.ctx).then(() => undefined) : lmsUnload(e.model))
          : e.gguf ? (loading ? startLlamaServer(cfg, e).then(() => undefined) : Promise.resolve(void stopLlamaServer(cfg, e.name)))
          : Promise.reject(new Error(`${e.provider ?? "this"} endpoint is managed elsewhere`))
        ui.toast(`${loading ? "loading" : "unloading"} ${e.model}…`, "info", 2500)
        void job.then(() => {
          ui.toast(`${loading ? "loaded" : "unloaded"} ${e.model}`, "good")
          if (!loading) loaded.delete(e.name)
          probeAll(ui)
        }, (err: Error) => ui.toast(err.message, "bad", 7000))
      } else if (key.name === "char" && key.text === "g") {
        prompt.open({ title: "Import GGUF", label: "path to a .gguf file (served with llama-server on demand)", value: "", onSubmit: (path) => {
          if (!path) return
          try {
            const g = readGguf(path)
            const name = endpointNameFor(g.name ?? path, ui.svc.config.settings.endpoints.map((x) => x.name))
            const base = endpointForGguf(g, name, 8081 + ui.svc.config.settings.endpoints.filter((x) => x.gguf).length)
            detecting = `${g.name ?? path} (GGUF)`
            void autodetectEndpoint({ baseUrl: base.baseUrl, model: base.model, name, gguf: path }, { http: fetchTransport, hfToken: ui.svc.env.HF_TOKEN, env: ui.svc.env }).then(async (r) => {
              detecting = undefined
              trace = r.tokenizer.trace
              await ui.svc.config.upsertEndpoint({ ...base, ...r.endpoint, gguf: path, provider: "llamacpp" })
              ui.toast(`imported ${name} · tokenizer ${r.endpoint.tokenizer ?? "?"}`, "good", 6000)
            })
          } catch (err) {
            ui.toast((err as Error).message, "bad")
          }
        } })
      } else if (key.name === "char" && key.text === "r" && sel) {
        const e = ui.svc.config.endpoint(sel)
        if (e) {
          void ui.svc.config.removeEndpoint(sel).then(() => add(ui, e.baseUrl, e.model))
        }
      } else return false
      return true
    },
    help: () => [
      { keys: "a", label: "add" },
      { keys: "D", label: "discover" },
      { keys: "P", label: "pull" },
      { keys: "s/u", label: "load/unload" },
      { keys: "g", label: "gguf" },
      { keys: "T", label: "tokenizer" },
      { keys: "R", label: "reasoning" },
      { keys: "d", label: "remove" },
    ],
  }
}

/** Local servers found on the usual ports; Enter adds the highlighted model. */
function discoverScreen(onAdd: (url: string, model: string) => void): Screen {
  const list = new DataList("discover")
  let found: Discovered[] | undefined
  return {
    id: "discover",
    title: "Discover",
    enter(ui) {
      void discoverLocal(fetchTransport, ui.svc.sandbox.inside ? ["host.docker.internal", "127.0.0.1"] : ["127.0.0.1"], ui.svc.env).then((f) => {
        found = f
        ui.redraw()
      })
    },
    view(frame, area, ui) {
      const t = ui.theme
      const page = { x: area.x + 2, y: area.y + 1, columns: area.columns - 4, rows: area.rows - 1 }
      sectionTitle(frame, page.x, page.y, "Discover", ui, t.bg, "Ollama · LM Studio · llama.cpp · vLLM · SGLang · Docker Model Runner")
      const inner = panel(frame, { x: page.x, y: page.y + 2, columns: page.columns, rows: page.rows - 2 }, t.raised, t.rule)
      if (!found) {
        put(frame, inner.x, inner.y, `${spinner(frame.time)} probing local ports…`, t.info, t.raised)
        ui.ambient()
        return
      }
      const known = new Set(ui.svc.config.settings.endpoints.map((e) => `${e.baseUrl}|${e.model}`))
      const rows = found.flatMap((f) => f.needsKey
        ? [{ id: `key|${f.baseUrl}`, cells: ["needs an API key: start with OPENAI_API_KEY=…", "?", f.baseUrl, ""], colors: [t.warn, t.faint, t.faint, t.good] }]
        : f.models.map((m) => ({
          id: `${f.baseUrl}|${m}`,
          cells: [m, f.provider, f.baseUrl, known.has(`${f.baseUrl}|${m}`) ? "added" : ""],
          colors: [undefined, t.accent2, t.faint, t.good],
        })))
      list.draw(frame, { x: inner.x - 1, y: inner.y, columns: inner.columns + 2, rows: inner.rows }, ui, [
        { label: "model", width: "flex" }, { label: "provider", width: 14 }, { label: "url", width: 38 }, { label: "", width: 6 },
      ], rows, { empty: "no local servers answered on the usual ports" })
    },
    keys(key, ui) {
      if (list.keys(key)) return true
      if (key.name === "enter" && list.selected) {
        const [url, model] = list.selected.id.split("|") as [string, string]
        if (url === "key") {
          ui.toast(keyHint(model, undefined, ui.svc.env), "warn", 9000)
          return true
        }
        ui.pop()
        onAdd(url, model)
        return true
      }
      return false
    },
    help: () => [{ keys: "Enter", label: "add" }, { keys: "/", label: "filter" }],
  }
}
