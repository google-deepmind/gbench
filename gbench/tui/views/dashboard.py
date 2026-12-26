# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Compact lazygit/k9s-style master-detail Dashboard console."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

from rich.style import Style
from rich.text import Text
from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.widget import Widget
from textual.widgets import Button, DataTable, Static

from gbench.tui.data import EndpointEntry, RunRecord
from gbench.tui.fx import (
    metric_cell,
    mix_hex,
    render_compact_wordmark,
    status_badge,
)
from gbench.tui.theme import PALETTE_SPECS, PaletteSpec

_SHORT_PILLAR = {
    "GENERAL KNOWLEDGE & SCIENTIFIC REASONING": "General",
    "MATHEMATICS & PROOFS": "Math",
    "CODING & ALGORITHMIC DESIGN": "Coding",
    "LONG CONTEXT & RETRIEVAL": "LongCtx",
    "TOOL USE & AGENTIC WORKFLOWS": "Agentic",
    "MULTIMODAL VISION & GROUNDING": "Vision",
    "SAFETY & ALIGNMENT": "Safety",
    "PRETRAINING & BASE-MODEL EVALS": "Base",
    "AUDIO & SPEECH UNDERSTANDING": "Audio",
}


def _headline_metric(run: RunRecord) -> tuple[float | None, str]:
    pct_vals = [
        s.score
        for s in run.scores
        if s.score is not None and "%" in s.metric_label
    ]
    if pct_vals:
        return sum(pct_vals) / len(pct_vals), "accuracy %"
    for item in run.scores:
        if item.score is not None:
            return item.score, item.metric_label
    return None, "accuracy %"


def _clip(text: str, limit: int) -> str:
    clean = " ".join(text.split())
    if len(clean) <= limit:
        return clean
    return clean[: max(1, limit - 1)].rstrip() + "…"


class DashboardPane(Widget):
    """High-density master-detail Dashboard with live run preview."""

    def __init__(self, *, id: str | None = None) -> None:  # noqa: A002
        super().__init__(id=id)
        self._runs: List[RunRecord] = []
        self._runs_sig: tuple[tuple[str, str, int], ...] | None = None
        self._palette_key: str | None = None
        self._selected_run_id: Optional[str] = None
        self._last_catalog: Dict[str, Any] = {}
        self._last_hardware: Dict[str, Any] = {}
        self._last_endpoints: List[EndpointEntry] = []
        self._last_active_jobs: int = 0
        self._last_queued_jobs: int = 0
        self._last_palette: PaletteSpec = PALETTE_SPECS[0]

    def compose(self) -> ComposeResult:
        with Horizontal(id="dash-header"):
            yield Static("", id="dash-wordmark")
            yield Static("", id="dash-strip")
        with Horizontal(classes="dash-split"):
            with Vertical(id="dash-runs-panel", classes="panel dash-left"):
                yield DataTable(id="dash-runs-table", cursor_type="row")
                with Horizontal(classes="action-row"):
                    yield Button(
                        "New Run (2)", id="dash-new-run", variant="primary"
                    )
                    yield Button("Suites (5)", id="dash-suites")
                    yield Button("Compare Latest", id="dash-compare")
                    yield Button("Refresh (r)", id="dash-refresh")

            with Vertical(id="dash-right-col", classes="dash-right"):
                with VerticalScroll(id="dash-preview-panel", classes="panel"):
                    yield Static("", id="dash-run-preview")
                with VerticalScroll(id="dash-summary-panel", classes="panel"):
                    yield Static("", id="dash-models-endpoints")

    def on_mount(self) -> None:
        self.query_one("#dash-runs-panel", Vertical).border_title = (
            "[1] Recent Runs"
        )
        self.query_one("#dash-preview-panel", VerticalScroll).border_title = (
            "[2] Live Run Preview"
        )
        self.query_one("#dash-summary-panel", VerticalScroll).border_title = (
            "[3] Models · Endpoints · Catalog"
        )
        table = self.query_one("#dash-runs-table", DataTable)
        table.add_columns("Run ID", "Mode", "Models", "Headline", "Status")

    def _render_strip(self) -> None:
        p = self._last_palette
        t = p.theme
        muted = mix_hex(
            t.foreground or "#ffffff", t.background or "#000000", 0.48
        )
        good = t.success or "#3FB950"
        warn = t.warning or "#D29922"
        cat = self._last_catalog
        hw = self._last_hardware

        suites_n = int(
            cat.get("total_suites_count") or len(cat.get("suites") or [])
        )
        pillars_n = len(cat.get("pillars") or [])
        golden_n = len(cat.get("golden_tasks") or [])
        gpus = int(hw.get("gpus") or 0)
        host_txt = (
            f"{gpus} GPU"
            if gpus > 0
            else f"{hw.get('cpu_cores') or '?'} CPU"
        )
        ram = hw.get("ram_total_gb")
        if isinstance(ram, (int, float)):
            host_txt += f" · {ram:.0f} GB"
        ok_runs = sum(1 for r in self._runs if r.status == "success")
        active = self._last_active_jobs
        queued = self._last_queued_jobs

        self.query_one("#dash-wordmark", Static).update(
            render_compact_wordmark(p.brand_grad)
        )

        strip = Text()
        strip.append(
            "Google DeepMind · Canonical Evaluation Harness\n",
            style=Style(color=muted, italic=True),
        )
        strip.append("Suites ", style=Style(color=muted))
        strip.append(f"{suites_n}", style=Style(color=t.primary, bold=True))
        strip.append(
            f" ({pillars_n}p/{golden_n}g)", style=Style(color=muted)
        )
        strip.append("  │  Host ", style=Style(color=muted))
        strip.append(host_txt, style=Style(color=t.foreground, bold=True))
        strip.append("  │  Runs ", style=Style(color=muted))
        strip.append(
            f"{len(self._runs)}", style=Style(color=t.foreground, bold=True)
        )
        strip.append(f" ({ok_runs} ok)", style=Style(color=good))
        strip.append("  │  Queue ", style=Style(color=muted))
        if active > 0:
            strip.append(
                f"● {active} running",
                style=Style(color=t.primary, bold=True),
            )
            if queued:
                strip.append(f" · {queued} queued", style=Style(color=warn))
        elif queued > 0:
            strip.append(
                f"○ {queued} queued", style=Style(color=warn, bold=True)
            )
        else:
            strip.append("idle", style=Style(color=muted))

        self.query_one("#dash-strip", Static).update(strip)

    def _render_run_preview(self) -> None:
        p = self._last_palette
        t = p.theme
        muted = mix_hex(
            t.foreground or "#ffffff", t.background or "#000000", 0.48
        )
        good = t.success or "#3FB950"
        warn = t.warning or "#D29922"
        bad = t.error or "#F85149"
        accent = t.accent or t.primary

        run = next(
            (r for r in self._runs if r.run_id == self._selected_run_id),
            self._runs[0] if self._runs else None,
        )
        panel = self.query_one("#dash-preview-panel", VerticalScroll)
        out = Text()
        if run is None:
            panel.border_subtitle = "empty"
            out.append(
                "No recorded runs yet.\n",
                style=Style(color=t.foreground, bold=True),
            )
            out.append(
                "Press 2 to configure and launch a canonical gbench run,\n"
                "or press Ctrl+K to jump straight to any suite.",
                style=Style(color=muted),
            )
            self.query_one("#dash-run-preview", Static).update(out)
            return

        panel.border_subtitle = f"{run.run_id} · Enter to inspect"
        models = ", ".join(run.models[:2]) or run.run_id
        out.append(f"{models}  ", style=Style(color=t.foreground, bold=True))
        out.append_text(
            status_badge(
                run.status,
                good=good,
                warn=warn,
                bad=bad,
                info=t.primary,
                muted=muted,
            )
        )
        out.append(
            f"\n{run.mode} · {run.successful_configs} ok / "
            f"{run.failed_configs} fail  ({run.run_id})\n\n",
            style=Style(color=muted),
        )

        # Compute max non-% values for bar parity
        max_by_unit: Dict[tuple[str, str], float] = {}
        for r in self._runs:
            for sc in r.scores:
                if sc.score is not None and sc.score > 0:
                    k = (sc.suite.lower(), sc.metric_label)
                    max_by_unit[k] = max(max_by_unit.get(k, 0.0), sc.score)

        if not run.scores:
            out.append(
                "No scored entries recorded.\n", style=Style(color=muted)
            )
        else:
            for item in run.scores[:10]:
                out.append(
                    f" {item.suite[:18]:<18} ",
                    style=Style(color=t.foreground, bold=True),
                )
                if item.score is not None:
                    smax = max_by_unit.get(
                        (item.suite.lower(), item.metric_label)
                    )
                    out.append_text(
                        metric_cell(
                            item.score,
                            item.metric_label,
                            good=good,
                            warn=warn,
                            bad=bad,
                            accent=accent,
                            track=p.rule_dim,
                            muted=muted,
                            bar_width=8,
                            scale_max=smax,
                        )
                    )
                    if (
                        item.correct is not None
                        and item.questions is not None
                    ):
                        out.append(
                            f"  ({item.correct}/{item.questions})",
                            style=Style(color=muted),
                        )
                    out.append("\n")
                elif item.error:
                    out.append(
                        f"{_clip(item.error, 42)}\n",
                        style=Style(color=bad),
                    )
                else:
                    out.append(f"{item.status}\n", style=Style(color=muted))
            if len(run.scores) > 10:
                out.append(
                    f" … +{len(run.scores) - 10} more (Enter for full view)\n",
                    style=Style(color=muted),
                )

        self.query_one("#dash-run-preview", Static).update(out)

    def _render_models_and_endpoints(self) -> None:
        p = self._last_palette
        t = p.theme
        muted = mix_hex(
            t.foreground or "#ffffff", t.background or "#000000", 0.48
        )
        good = t.success or "#3FB950"
        warn = t.warning or "#D29922"
        bad = t.error or "#F85149"
        accent = t.accent or t.primary

        by_model: Dict[str, Dict[str, Any]] = {}
        for run in self._runs:
            for item in run.scores:
                model = item.model or (run.models[0] if run.models else "")
                if not model:
                    continue
                rec = by_model.setdefault(
                    model,
                    {"tok_s": None, "tpot": None, "evals": []},
                )
                if item.score is None:
                    continue
                if item.metric_label == "tok/s":
                    cur = rec["tok_s"]
                    if cur is None or item.score > cur:
                        rec["tok_s"] = item.score
                elif item.suite.endswith("tpot_p50"):
                    cur = rec["tpot"]
                    if cur is None or item.score < cur:
                        rec["tpot"] = item.score
                elif "%" in item.metric_label:
                    rec["evals"].append(item.score)

        out = Text()
        if by_model:
            for model, stats in list(by_model.items())[:4]:
                short_m = (
                    model if len(model) <= 16 else model[:15].rstrip() + "…"
                )
                out.append(
                    f" {short_m:<16} ",
                    style=Style(color=t.foreground, bold=True),
                )
                parts = 0
                if stats["tok_s"] is not None:
                    out.append(
                        f"{stats['tok_s']:5.1f} tok/s",
                        style=Style(color=good, bold=True),
                    )
                    parts += 1
                if stats["tpot"] is not None:
                    out.append(
                        f" · {stats['tpot']:.1f}ms",
                        style=Style(color=accent),
                    )
                    parts += 1
                if stats["evals"]:
                    best_pct = max(stats["evals"])
                    if parts:
                        out.append(" · ", style=Style(color=muted))
                    pct_col = (
                        good
                        if best_pct >= 75
                        else (warn if best_pct >= 45 else bad)
                    )
                    out.append(
                        f"{best_pct:5.1f}%",
                        style=Style(color=pct_col, bold=True),
                    )
                elif not parts:
                    out.append("-", style=Style(color=muted))
                out.append("\n")
        else:
            out.append(" No model metrics yet.\n", style=Style(color=muted))

        endpoints = self._last_endpoints
        if endpoints:
            out.append("\n", style=Style(color=muted))
            for ep in endpoints[:3]:
                ok = ep.last_status.lower().startswith("ok")
                dot_col = good if ok else (
                    warn if ep.last_status == "untested" else bad
                )
                ep_name = (
                    ep.name if len(ep.name) <= 15 else ep.name[:14] + "…"
                )
                ep_url = (
                    ep.url.replace("http://", "").replace("https://", "")
                )
                if len(ep_url) > 20:
                    ep_url = ep_url[:19] + "…"
                out.append(" ● ", style=Style(color=dot_col, bold=True))
                out.append(
                    f"{ep_name:<15} ",
                    style=Style(color=t.foreground, bold=True),
                )
                out.append(f"{ep_url}\n", style=Style(color=muted))

        pillars = self._last_catalog.get("pillars") or []
        if pillars:
            out.append("\n ", style=Style(color=muted))
            chunks = []
            for pil in pillars:
                raw = str(pil.get("label") or pil.get("title") or "")
                short = _SHORT_PILLAR.get(raw.upper(), raw.title())
                cnt = len(pil.get("suites") or [])
                chunks.append(f"{short}:{cnt}")
            out.append("  ".join(chunks), style=Style(color=muted))

        panel = self.query_one("#dash-summary-panel", VerticalScroll)
        panel.border_subtitle = (
            f"{len(by_model)} models · {len(endpoints)} endpoints"
        )
        self.query_one("#dash-models-endpoints", Static).update(out)

    def refresh_data(
        self,
        *,
        catalog: Dict[str, Any],
        hardware: Dict[str, Any],
        runs: Sequence[RunRecord],
        endpoints: Sequence[EndpointEntry] = (),
        active_jobs: int = 0,
        queued_jobs: int = 0,
        palette: PaletteSpec | None = None,
    ) -> None:
        p = palette or PALETTE_SPECS[0]
        t = p.theme
        muted = mix_hex(
            t.foreground or "#ffffff", t.background or "#000000", 0.48
        )
        good = t.success or "#3FB950"
        warn = t.warning or "#D29922"
        bad = t.error or "#F85149"

        self._runs = list(runs)
        self._last_catalog = catalog
        self._last_hardware = hardware
        self._last_endpoints = list(endpoints)
        self._last_active_jobs = active_jobs
        self._last_queued_jobs = queued_jobs
        self._last_palette = p

        valid_ids = {r.run_id for r in self._runs}
        if self._selected_run_id not in valid_ids:
            self._selected_run_id = (
                self._runs[0].run_id if self._runs else None
            )

        self._render_strip()

        runs_panel = self.query_one("#dash-runs-panel", Vertical)
        runs_panel.border_subtitle = (
            f"{len(self._runs)} recorded · ↑/↓ preview · Enter open"
        )
        new_sig = tuple(
            (r.run_id, r.status, len(r.scores)) for r in self._runs[:30]
        )
        if new_sig != self._runs_sig or p.key != self._palette_key:
            table = self.query_one("#dash-runs-table", DataTable)
            prev_row = table.cursor_row
            table.clear()
            for run in self._runs[:30]:
                models_str = ", ".join(run.models[:2]) or "-"
                if len(run.models) > 2:
                    models_str += f" (+{len(run.models) - 2})"
                if len(models_str) > 22:
                    models_str = models_str[:21] + "…"
                val, unit = _headline_metric(run)
                table.add_row(
                    run.run_id,
                    run.mode,
                    models_str,
                    metric_cell(
                        val,
                        unit,
                        good=good,
                        warn=warn,
                        bad=bad,
                        accent=t.accent or t.primary,
                        track=p.rule_dim,
                        muted=muted,
                        bar_width=6,
                    ),
                    status_badge(
                        run.status,
                        good=good,
                        warn=warn,
                        bad=bad,
                        info=t.primary,
                        muted=muted,
                    ),
                    key=run.run_id,
                )
            if table.row_count > 0 and prev_row >= 0:
                table.move_cursor(row=min(prev_row, table.row_count - 1))
            self._runs_sig = new_sig
            self._palette_key = p.key

        self._render_run_preview()
        self._render_models_and_endpoints()

    def update_queue_kpi(
        self,
        *,
        active_jobs: int,
        queued_jobs: int,
        palette: PaletteSpec,
    ) -> None:
        """Update only the top telemetry strip queue state without flicker."""
        self._last_active_jobs = active_jobs
        self._last_queued_jobs = queued_jobs
        self._last_palette = palette
        self._render_strip()

    def on_data_table_row_highlighted(
        self, event: DataTable.RowHighlighted
    ) -> None:
        if event.data_table.id == "dash-runs-table" and event.row_key:
            rid = str(event.row_key.value)
            if rid != self._selected_run_id:
                self._selected_run_id = rid
                self._render_run_preview()

    def on_data_table_row_selected(
        self, event: DataTable.RowSelected
    ) -> None:
        if event.data_table.id == "dash-runs-table" and event.row_key:
            self.app.open_run_in_results(str(event.row_key.value))  # type: ignore[attr-defined]

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id == "dash-new-run":
            self.app.action_switch_tab("tab-new-run")  # type: ignore[attr-defined]
        elif event.button.id == "dash-suites":
            self.app.action_switch_tab("tab-suites")  # type: ignore[attr-defined]
        elif event.button.id == "dash-compare":
            self.app.compare_latest_runs()  # type: ignore[attr-defined]
        elif event.button.id == "dash-refresh":
            self.app.action_refresh()  # type: ignore[attr-defined]
