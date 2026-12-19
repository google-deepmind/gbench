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

// A standalone HTML report (leaderboard + runs), themed like the TUI. One file,
// no scripts or fonts from elsewhere: the charts are inline SVG and a few lines
// of JS show the tooltips. Scores are gBench's; means are gbench tui's summary.

import type { Leaderboard, LeaderRow } from "./leaderboard.ts"
import type { RunSummary } from "./runs.ts"

const esc = (s: unknown) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c] as string)

export interface ReportColors {
  bg: string
  card: string
  ink: string
  muted: string
  rule: string
  accent: string
  good: string
  warn: string
  bad: string
  gradient: string[]
}

type Rgb = [number, number, number]
const rgb = (h: string): Rgb => {
  const n = Number.parseInt(h.replace("#", "").padEnd(6, "0").slice(0, 6), 16)
  return [(n >> 16) & 255, (n >> 8) & 255, n & 255]
}
const hexOf = ([r, g, b]: Rgb) => `#${[r, g, b].map((v) => Math.round(Math.max(0, Math.min(255, v))).toString(16).padStart(2, "0")).join("")}`
const mixHex = (a: string, b: string, t: number) => {
  const x = rgb(a)
  const y = rgb(b)
  return hexOf([x[0] + (y[0] - x[0]) * t, x[1] + (y[1] - x[1]) * t, x[2] + (y[2] - x[2]) * t])
}
const lum = (h: string) => {
  const [r, g, b] = rgb(h).map((v) => {
    const c = v / 255
    return c <= 0.03928 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4
  }) as Rgb
  return 0.2126 * r + 0.7152 * g + 0.0722 * b
}

/** Score 0..100 → one hue, from the card surface to the accent (sequential, never a status colour). */
function heat(v: number, c: ReportColors): string {
  return mixHex(c.card, c.accent, 0.12 + 0.78 * Math.max(0, Math.min(1, v / 100)))
}
/** The text ink that reads on `fill`. */
function inkOn(fill: string, c: ReportColors): string {
  const contrast = (a: string, b: string) => {
    const [hi, lo] = [lum(a), lum(b)].sort((x, y) => y - x) as [number, number]
    return (hi + 0.05) / (lo + 0.05)
  }
  return contrast(c.ink, fill) >= contrast(c.bg, fill) ? c.ink : c.bg
}

const fmt = (v: number | undefined | null) => (v === undefined || v === null ? "-" : v.toFixed(1))
const day = (iso: string) => iso.replace("T", " ").slice(0, 16)

/** A bar anchored at the baseline (left), rounded only at its data end. */
function bar(x: number, y: number, w: number, h: number, fill: string, tip: string): string {
  const r = Math.min(4, h / 2, w)
  const d = w <= 0.5 ? "" : `M${x},${y}h${(w - r).toFixed(1)}a${r},${r} 0 0 1 ${r},${r}v${(h - 2 * r).toFixed(1)}a${r},${r} 0 0 1 -${r},${r}h-${(w - r).toFixed(1)}z`
  return d ? `<path d="${d}" fill="${fill}" data-tip="${esc(tip)}" tabindex="0"/>` : ""
}

/** Horizontal bars, one series, labelled at their ends. */
function barChart(items: { label: string; sub?: string; value: number; tip: string }[], c: ReportColors, opts: { width?: number; row?: number; labelW?: number } = {}): string {
  const W = opts.width ?? 1040
  const row = opts.row ?? 24
  const labelW = opts.labelW ?? Math.min(300, Math.max(120, 8 + 7.4 * Math.max(...items.map((i) => i.label.length + (i.sub ? i.sub.length + 1 : 0)))))
  const plotX = labelW + 12
  const plotW = W - plotX - 52
  const H = items.length * row + 26
  const x = (v: number) => plotX + (plotW * Math.max(0, Math.min(100, v))) / 100
  const grid = [0, 25, 50, 75, 100].map((t) => `<line x1="${x(t)}" x2="${x(t)}" y1="0" y2="${H - 22}" stroke="${c.rule}" stroke-width="1"${t ? ' stroke-dasharray="2 4"' : ""}/><text x="${x(t)}" y="${H - 6}" text-anchor="middle" class="axis">${t}</text>`).join("")
  const bars = items.map((it, i) => {
    const y = i * row + 6
    const h = row - 12
    // Monospace 12px ≈ 7.3px a character: cut the name's end so it never runs off the left.
    const room = Math.floor((labelW - 4) / 7.3)
    const sub = it.sub && it.sub.length + 8 < room ? it.sub : undefined
    const nameRoom = room - (sub ? sub.length + 1 : 0)
    const name = it.label.length > nameRoom ? `${it.label.slice(0, Math.max(1, nameRoom - 1))}…` : it.label
    const label = `<text x="${labelW}" y="${y + h / 2 + 4}" text-anchor="end" class="lbl">${esc(name)}${sub ? `<tspan class="sub"> ${esc(sub)}</tspan>` : ""}</text>`
    return `${label}<rect x="${plotX}" y="${y - 4}" width="${plotW}" height="${h + 8}" fill="transparent" data-tip="${esc(it.tip)}"/>${bar(plotX, y, x(it.value) - plotX, h, c.accent, it.tip)}<text x="${x(it.value) + 6}" y="${y + h / 2 + 4}" class="val">${it.value.toFixed(1)}</text>`
  }).join("")
  return `<svg width="${W}" height="${H}" viewBox="0 0 ${W} ${H}" role="img" class="chart">${grid}${bars}</svg>`
}

function rankingChart(lb: Leaderboard, c: ReportColors): string {
  const rows = lb.rows.filter((r) => r.mean !== undefined)
  if (!rows.length) return ""
  return barChart(rows.map((r, i) => ({
    label: `${i + 1}. ${r.model}`,
    sub: r.quant,
    value: r.mean as number,
    tip: `${r.model}${r.quant ? ` · ${r.quant}` : ""}\nmean ${fmt(r.mean)} over ${Object.keys(r.scores).length} suite(s) · ${r.runs} run(s)`,
  })), c)
}

/** One small chart per pillar: the models' mean within it. */
function pillarMultiples(lb: Leaderboard, c: ReportColors): string {
  const pillars = [...new Set(lb.rows.flatMap((r) => Object.keys(r.pillarMeans)))].sort()
  if (!pillars.length) return ""
  const cards = pillars.map((p) => {
    const rows = lb.rows.filter((r) => r.pillarMeans[p] !== undefined).sort((a, b) => (b.pillarMeans[p] as number) - (a.pillarMeans[p] as number)).slice(0, 8)
    const chart = barChart(rows.map((r) => ({ label: r.model, sub: r.quant, value: r.pillarMeans[p] as number, tip: `${r.model}${r.quant ? ` · ${r.quant}` : ""}\n${p.toLowerCase()}: ${fmt(r.pillarMeans[p])}` })), c, { width: 500, row: 22, labelW: 190 })
    return `<div class="mini"><h3>${esc(p.toLowerCase())}</h3>${chart}</div>`
  })
  return `<div class="grid">${cards.join("")}</div>`
}

/** Every scored run over time: its mean, one dot each. */
function timeline(runs: RunSummary[], c: ReportColors): string {
  const pts = runs
    .filter((r) => r.meanPct !== undefined && !Number.isNaN(Date.parse(r.started)) && r.kind !== "preflight")
    .map((r) => ({ r, t: Date.parse(r.started), v: r.meanPct as number }))
    .sort((a, b) => a.t - b.t)
  if (pts.length < 2) return ""
  const W = 1040
  const H = 220
  const L = 40
  const R = 16
  const T = 12
  const B = 28
  // Runs in order, evenly spaced (runs come in bursts: a time axis piles them up); the date
  // is marked where the day changes.
  const gap = Math.min(48, (W - L - R - 24) / Math.max(1, pts.length - 1))
  const x = (i: number) => L + 12 + i * gap
  const y = (v: number) => T + ((H - T - B) * (100 - v)) / 100
  const grid = [0, 25, 50, 75, 100].map((v) => `<line x1="${L}" x2="${W - R}" y1="${y(v)}" y2="${y(v)}" stroke="${c.rule}"${v ? ' stroke-dasharray="2 4"' : ""}/><text x="${L - 8}" y="${y(v) + 4}" text-anchor="end" class="axis">${v}</text>`).join("")
  const dayOf = (t: number) => {
    const d = new Date(t)
    return `${String(d.getMonth() + 1).padStart(2, "0")}-${String(d.getDate()).padStart(2, "0")}`
  }
  const ticks = pts.map((p, i) => (i === 0 || dayOf(p.t) !== dayOf((pts[i - 1] as { t: number }).t) ? `<line x1="${x(i) - gap / 2}" x2="${x(i) - gap / 2}" y1="${T}" y2="${H - B}" stroke="${c.rule}"${i ? "" : ' stroke-opacity="0"'}/><text x="${x(i)}" y="${H - 8}" text-anchor="start" class="axis">${dayOf(p.t)}</text>` : "")).join("")
  const dots = pts.map(({ r, v }, i) => {
    const partial = r.scores.some((s) => s.comparable === false)
    const tip = `${r.model}${r.quant ? ` · ${r.quant}` : ""}\n${day(r.started)} · mean ${v.toFixed(1)} · ${r.scores.filter((s) => s.unit === "%" && s.value !== null).length} suite(s)${partial ? " · partial" : ""}\n${r.id}`
    return `<circle cx="${x(i).toFixed(1)}" cy="${y(v).toFixed(1)}" r="5" fill="${partial ? c.card : c.accent}" stroke="${partial ? c.accent : c.card}" stroke-width="2" data-tip="${esc(tip)}" tabindex="0"/>`
  }).join("")
  return `<svg width="${W}" height="${H}" viewBox="0 0 ${W} ${H}" role="img" class="chart">${grid}${ticks}${dots}</svg>`
}

/** Three categorical slots (validated all-pairs on every theme's dark card surface) and a dash each. */
const SERIES = [
  { color: "#338ced", dash: "" },
  { color: "#e76624", dash: "6 4" },
  { color: "#00a888", dash: "2 3" },
]

/** The radar's axes: the pillars when there are 3 or more, else the suites; under 3, no radar. */
export function radarAxes(lb: Leaderboard): { kind: "pillar" | "suite"; axes: string[] } | undefined {
  const pillars = [...new Set(lb.rows.flatMap((r) => Object.keys(r.pillarMeans)))].sort()
  if (pillars.length >= 3) return { kind: "pillar", axes: pillars }
  if (lb.suites.length >= 3) return { kind: "suite", axes: lb.suites.slice(0, 12) }
  return undefined
}

function radar(rows: LeaderRow[], spec: { kind: "pillar" | "suite"; axes: string[] }, c: ReportColors, opts: { size: number; series?: typeof SERIES; labels?: boolean }): string {
  const { axes, kind } = spec
  const size = opts.size
  // Room for the axis labels: up to 16 characters (10 on a small radar), ~6.7px each.
  const maxChars = size < 200 ? 10 : 16
  const pad = opts.labels === false ? 14 : Math.ceil(maxChars * (size < 200 ? 6.1 : 6.7) + 14)
  const R = size / 2
  const n = axes.length
  const ang = (i: number) => -Math.PI / 2 + (2 * Math.PI * i) / n
  // As tall as the shape and its labels (a triangle leaves the bottom empty).
  const reach = opts.labels === false ? 1.04 : 1.16
  const sins = axes.map((_, i) => Math.sin(ang(i)))
  const top = R * reach * -Math.min(...sins) + 12
  const bottom = R * reach * Math.max(...sins) + 12
  const W = size + pad * 2
  const H = Math.ceil(top + bottom)
  const cx = W / 2
  const cy = top
  const pt = (i: number, v: number) => [cx + Math.cos(ang(i)) * R * (v / 100), cy + Math.sin(ang(i)) * R * (v / 100)] as const
  const valueOf = (r: LeaderRow, a: string) => (kind === "pillar" ? r.pillarMeans[a] : r.scores[a]?.value)
  const rings = [25, 50, 75, 100].map((v) => `<polygon points="${axes.map((_, i) => pt(i, v).map((z) => z.toFixed(1)).join(",")).join(" ")}" fill="none" stroke="${c.rule}"${v < 100 ? ' stroke-dasharray="2 4"' : ""}/>`).join("")
  const spokes = axes.map((_, i) => `<line x1="${cx}" y1="${cy}" x2="${pt(i, 100)[0].toFixed(1)}" y2="${pt(i, 100)[1].toFixed(1)}" stroke="${c.rule}"/>`).join("")
  const ticks = [50, 100].map((v) => `<text x="${cx + 4}" y="${(cy - (R * v) / 100 + 11).toFixed(1)}" class="axis">${v}</text>`).join("")
  const labels = opts.labels === false ? "" : axes.map((a, i) => {
    const [x, y] = pt(i, 116)
    const cos = Math.cos(ang(i))
    const anchor = Math.abs(cos) < 0.3 ? "middle" : cos > 0 ? "start" : "end"
    const name = kind === "pillar" ? a.toLowerCase() : a
    const short = name.length > maxChars ? `${name.slice(0, maxChars - 1)}…` : name
    return `<text x="${x.toFixed(1)}" y="${(y + 4).toFixed(1)}" text-anchor="${anchor}" class="lbl"><title>${esc(name)}</title>${esc(short)}</text>`
  }).join("")
  const series = opts.series ?? [{ color: c.accent, dash: "" }]
  const shapes = rows.map((r, k) => {
    const sv = series[k % series.length] as (typeof SERIES)[number]
    const pts = axes.map((a) => ({ a, v: valueOf(r, a) }))
    const poly = pts.map((p, i) => pt(i, p.v ?? 0).map((z) => z.toFixed(1)).join(",")).join(" ")
    const dots = pts.map((p, i) => {
      const [x, y] = pt(i, p.v ?? 0)
      const name = kind === "pillar" ? p.a.toLowerCase() : p.a
      const tip = `${r.model}${r.quant ? ` · ${r.quant}` : ""}\n${name}: ${p.v === undefined ? "not run (drawn at 0)" : p.v.toFixed(1)}`
      // A missing score is a hollow point at the centre, never a silent 0.
      return `<circle cx="${x.toFixed(1)}" cy="${y.toFixed(1)}" r="4" fill="${p.v === undefined ? c.card : sv.color}" stroke="${p.v === undefined ? sv.color : c.card}" stroke-width="2" data-tip="${esc(tip)}" tabindex="0"/>`
    }).join("")
    return `<polygon points="${poly}" fill="${sv.color}" fill-opacity="${rows.length > 1 ? 0.1 : 0.18}" stroke="${sv.color}" stroke-width="2" stroke-linejoin="round"${sv.dash ? ` stroke-dasharray="${sv.dash}"` : ""}/>${dots}`
  }).join("")
  return `<svg width="${W}" height="${H}" viewBox="0 0 ${W} ${H}" role="img" class="chart radar">${rings}${spokes}${ticks}${labels}${shapes}</svg>`
}

/** The top three on one radar (legend + dashes), then one small radar per model. */
function radars(lb: Leaderboard, c: ReportColors): string {
  const spec = radarAxes(lb)
  if (!spec || !lb.rows.length) return ""
  const top = lb.rows.slice(0, 3)
  const legend = top.map((r, k) => {
    const sv = SERIES[k] as (typeof SERIES)[number]
    return `<span class="key"><svg width="26" height="10"><line x1="1" y1="5" x2="25" y2="5" stroke="${sv.color}" stroke-width="2.5"${sv.dash ? ` stroke-dasharray="${sv.dash}"` : ""}/></svg>${k + 1}. ${esc(r.model)}${r.quant ? ` <span class="q">${esc(r.quant)}</span>` : ""} <b>${fmt(r.mean)}</b></span>`
  }).join("")
  const overlay = `<div class="radar-main">${radar(top, spec, c, { size: 300, series: SERIES })}<div class="legend col">${legend}</div></div>`
  const singles = lb.rows.length > 1 ? `<div class="radar-grid">${lb.rows.slice(0, 24).map((r, i) => `<div class="radar-cell"><div class="who"><span class="rank">${i + 1}</span> ${esc(r.model)}${r.quant ? ` <span class="q">${esc(r.quant)}</span>` : ""}</div>${radar([r], spec, c, { size: 150 })}<div class="dim">mean* ${fmt(r.mean)}</div></div>`).join("")}</div>` : ""
  return `<section><h2>Profiles</h2><p class="note">each model's score per ${spec.kind} on a radar · the top 3 together, then each model alone · hollow point = not run</p>${overlay}${singles}</section>`
}

function heatTable(lb: Leaderboard, c: ReportColors): string {
  const cell = (r: LeaderRow, s: string) => {
    const v = r.scores[s]
    if (!v) return `<td class="num dim">·</td>`
    const fill = heat(v.value, c)
    const partial = v.comparable === false
    const tip = `${r.model} · ${s}\n${v.value.toFixed(1)}${partial ? " · partial run, not leaderboard-comparable" : ""}\nrun ${v.runId}${v.scaffoldId ? ` · ${v.scaffoldId}` : ""}`
    return `<td class="num cell${partial ? " partial" : ""}" style="background-color:${fill};color:${inkOn(fill, c)}" data-tip="${esc(tip)}" tabindex="0">${v.value.toFixed(1)}${partial ? "°" : ""}</td>`
  }
  const rows = lb.rows.map((r, i) => `<tr><td class="rank">${i + 1}</td><td class="model">${esc(r.model)}${r.quant ? ` <span class="q">${esc(r.quant)}</span>` : ""}</td><td class="num meancell"><span class="mtrack"><span style="width:${Math.max(0, Math.min(100, r.mean ?? 0))}%"></span></span><b>${fmt(r.mean)}</b></td>${lb.suites.map((s) => cell(r, s)).join("")}</tr>`).join("\n")
  return `<table class="lb"><thead><tr><th>#</th><th>model</th><th class="num">mean*</th>${lb.suites.map((s) => `<th class="num suite"><span>${esc(s)}</span></th>`).join("")}</tr></thead><tbody>
${rows || `<tr><td colspan="3" class="dim">no scored runs</td></tr>`}
</tbody></table>`
}

export function renderReport(lb: Leaderboard, runs: RunSummary[], c: ReportColors, generated = new Date()): string {
  const scored = runs.filter((r) => r.scores.some((s) => s.unit === "%" && s.value !== null))
  const top = lb.rows[0]
  const statusTone = (s: string) => (/^(ok|done)$/i.test(s) ? c.good : /cancel/i.test(s) ? c.muted : /running|queued/i.test(s) ? c.accent : c.bad)
  const runRows = runs.slice(0, 200).map((r) => `<tr data-tip="${esc(`run ${r.id}${r.scaffoldIds.length ? `\nscaffold ${r.scaffoldIds.join(", ")}` : ""}`)}"><td class="dim">${esc(day(r.started))}</td><td>${esc(r.model)}${r.quant ? ` <span class="q">${esc(r.quant)}</span>` : ""}</td><td>${esc(r.kind)}</td><td><span class="dot" style="background:${statusTone(r.status)}"></span>${esc(r.status)}</td><td class="num">${fmt(r.meanPct)}</td><td class="scores">${r.scores.map((s) => `${esc(s.name)} <b>${s.value === null ? "-" : s.value.toFixed(1)}</b>`).join(" · ")}</td></tr>`).join("\n")
  const ranking = rankingChart(lb, c)
  const pillars = pillarMultiples(lb, c)
  const time = timeline(runs, c)
  const tiles = [
    ["models", String(lb.rows.length)],
    ["runs", String(runs.length)],
    ["scored runs", String(scored.length)],
    ["suites", String(lb.suites.length)],
  ].map(([k, v]) => `<div class="tile"><div class="k">${k}</div><div class="v">${v}</div></div>`).join("")
  const lead = top ? `<div class="tile lead"><div class="k">top mean*</div><div class="v">${fmt(top.mean)}</div><div class="who">${esc(top.model)}${top.quant ? ` · ${esc(top.quant)}` : ""}</div></div>` : ""
  return `<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>gbench results</title>
<style>
:root{--bg:${c.bg};--card:${c.card};--ink:${c.ink};--muted:${c.muted};--rule:${c.rule};--accent:${c.accent};--hatch:${mixHex(c.card, c.muted, 0.35)}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:13px/1.5 ui-monospace,SFMono-Regular,Menlo,monospace}
.wrap{max-width:1180px;margin:0 auto;padding:0 0 8px}
header{padding:32px 40px 4px}h1{margin:0;font-size:24px;letter-spacing:-.5px;background:linear-gradient(90deg,${c.gradient.join(",")});-webkit-background-clip:text;background-clip:text;color:transparent;display:inline-block}
.sub{color:var(--muted)}
.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(140px,1fr));gap:12px;margin:18px 40px}
.tile{background:var(--card);border:1px solid var(--rule);border-radius:12px;padding:12px 16px}.tile .k{color:var(--muted);font-size:12px;text-transform:uppercase;letter-spacing:.06em}
.tile .v{font-size:22px;font-weight:700;line-height:1.25}.tile.lead{grid-column:span 2;border-color:var(--accent)}.tile .who{color:var(--muted);overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
section{margin:16px 40px;background:var(--card);border:1px solid var(--rule);border-radius:12px;padding:18px 20px;overflow-x:auto}
h2{margin:0 0 4px;font-size:16px}h2+.note{color:var(--muted);font-size:12px;margin:0 0 14px}h3{margin:0 0 6px;font-size:13px;color:var(--muted);text-transform:uppercase;letter-spacing:.06em}
.chart{max-width:100%;height:auto;display:block}.chart text{font:12px ui-monospace,SFMono-Regular,Menlo,monospace;fill:var(--ink)}.chart .axis{fill:var(--muted);font-size:11px}.chart .sub{fill:var(--muted)}.chart .val{font-weight:700}
.chart [data-tip]{cursor:default;outline:none}.chart path[data-tip]:hover,.chart path[data-tip]:focus,.chart circle[data-tip]:hover,.chart circle[data-tip]:focus{filter:brightness(1.18)}
.radar-main{display:flex;gap:28px;align-items:center;flex-wrap:wrap}.legend.col{flex-direction:column;align-items:flex-start;gap:8px;font-size:13px;color:var(--ink)}.key svg{vertical-align:middle;margin-right:8px}
.radar-grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(210px,1fr));gap:14px;margin-top:18px;border-top:1px solid var(--rule);padding-top:16px}
.radar-cell{text-align:center}.radar-cell .who{font-size:12px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}.radar-cell .chart{margin:0 auto}.radar-cell .dim{font-size:12px}
.chart.radar .lbl{font-size:11px;fill:var(--muted)}.radar-cell .chart.radar .lbl{font-size:10px}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(420px,1fr));gap:20px}
table{border-collapse:separate;border-spacing:0;width:100%}th,td{padding:6px 10px;border-bottom:1px solid var(--rule);text-align:left;white-space:nowrap}
th{color:var(--muted);font-weight:600;text-transform:uppercase;font-size:11px;letter-spacing:.04em}.num{text-align:right}.dim{color:var(--muted)}.rank{color:var(--muted);width:2em}
.lb td.cell{border:2px solid var(--card);border-radius:7px;font-weight:600}.lb td.partial{background-image:repeating-linear-gradient(45deg,transparent 0 5px,var(--hatch) 5px 6px)}
.lb .mtrack{display:inline-block;width:64px;height:6px;margin-right:10px;border-radius:3px;background:var(--rule);vertical-align:middle;overflow:hidden}.lb .mtrack span{display:block;height:100%;background:var(--accent);border-radius:0 3px 3px 0}
.lb th.suite span{display:inline-block;max-width:12ch;overflow:hidden;text-overflow:ellipsis;vertical-align:bottom}.lb tbody tr:hover td{border-bottom-color:var(--accent)}
.q{color:var(--accent);font-size:12px}.dot{display:inline-block;width:8px;height:8px;border-radius:50%;margin-right:6px}.scores{white-space:normal;min-width:260px;color:var(--muted)}.scores b{color:var(--ink)}.id{font-size:12px}
.legend{display:flex;gap:18px;align-items:center;color:var(--muted);font-size:12px;margin-top:10px;flex-wrap:wrap}.ramp{display:inline-block;width:120px;height:10px;border-radius:3px;background:linear-gradient(90deg,${heat(0, c)},${heat(100, c)});vertical-align:middle;margin:0 6px}
.sw{display:inline-block;width:18px;height:12px;border-radius:3px;vertical-align:middle;margin-right:6px;background:${heat(60, c)} repeating-linear-gradient(45deg,transparent 0 5px,var(--hatch) 5px 6px)}
#tip{position:fixed;pointer-events:none;background:var(--bg);color:var(--ink);border:1px solid var(--rule);border-radius:8px;padding:8px 10px;font-size:12px;white-space:pre;box-shadow:0 6px 24px rgba(0,0,0,.35);opacity:0;transition:opacity .08s;z-index:9}
footer{margin:0 40px 40px;color:var(--muted);font-size:12px}
</style></head><body>
<div class="wrap"><header><h1>g·bench results</h1><div class="sub">${lb.rows.length} models · ${runs.length} runs · generated ${esc(day(generated.toISOString()))} by gbench tui${lb.comparableOnly ? " · full runs only" : ""}</div></header>
<div class="tiles">${lead}${tiles}</div>
${ranking ? `<section><h2>Ranking</h2><p class="note">mean* of each model's latest score per suite · hover a bar for details</p>${ranking}</section>` : ""}
<section><h2>Leaderboard</h2><p class="note">each model's latest score per suite, from gBench's results</p>${heatTable(lb, c)}
<div class="legend"><span>score 0<span class="ramp"></span>100</span><span><span class="sw"></span>° partial run (--eval-limit): not comparable with full runs</span></div></section>
${radars(lb, c)}
${pillars ? `<section><h2>By pillar</h2><p class="note">mean* of each model's suites within a pillar · top 8 per pillar</p>${pillars}</section>` : ""}
${time ? `<section><h2>Runs over time</h2><p class="note">each scored run's mean*, in the order they ran · hollow = partial run</p>${time}</section>` : ""}
<section><h2>Runs</h2><table><thead><tr><th>started</th><th>model</th><th>kind</th><th>status</th><th class="num">mean*</th><th>scores</th></tr></thead><tbody>
${runRows}
</tbody></table></section>
<footer>Scores are gBench's own numbers. mean* is gbench tui's average of them, not a gBench metric. ° = not leaderboard-comparable (hover for the run and scaffold).</footer>
</div><div id="tip" role="tooltip"></div>
<script>
(()=>{const t=document.getElementById("tip");const show=(e,el)=>{t.textContent=el.getAttribute("data-tip");t.style.opacity=1;const r=el.getBoundingClientRect();const x=e&&e.clientX!==undefined?e.clientX:r.left+r.width/2;const y=e&&e.clientY!==undefined?e.clientY:r.top;const w=t.offsetWidth,h=t.offsetHeight;t.style.left=Math.min(innerWidth-w-8,x+14)+"px";t.style.top=(y-h-12<0?y+18:y-h-12)+"px"};
document.addEventListener("pointermove",e=>{const el=e.target.closest&&e.target.closest("[data-tip]");el?show(e,el):t.style.opacity=0});
document.addEventListener("focusin",e=>{const el=e.target.closest("[data-tip]");if(el)show(null,el)});document.addEventListener("focusout",()=>t.style.opacity=0)})()
</script>
</body></html>
`
}
