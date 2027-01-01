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
"""Results browser and side-by-side comparison view with micro-bars."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

from rich.style import Style
from rich.text import Text
from textual import work
from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical
from textual.widget import Widget
from textual.widgets import Button, DataTable, Input, Static

from gbench.compare import A_HIGHER, B_HIGHER
from gbench.tui.data import (
    ComparisonRow,
    RunRecord,
    StatMap,
    SuiteScore,
    compare_runs,
    delete_run,
    format_compare_markdown,
    format_run_markdown,
    load_suite_traces,
    lookup_stat_entry,
    spec_dict_from_run,
    statistical_compare,
)
from gbench.tui.fx import delta_cell, metric_cell, mix_hex, status_badge
from gbench.tui.theme import PALETTE_SPECS, PaletteSpec
from gbench.tui.widgets import ConfirmModal, TraceModal


class ResultsPane(Widget):
    """Browse gbench run directories and compare runs side-by-side."""

    BINDINGS = [
        ("c", "toggle_compare", "Toggle Compare"),
        ("space", "toggle_compare", "Toggle Compare"),
        ("x", "clear_compare", "Clear Compare"),
        ("d", "delete_selected", "Delete Run"),
    ]

    def __init__(self, *, id: str | None = None) -> None:  # noqa: A002
        super().__init__(id=id)
        self._runs: List[RunRecord] = []
        self._filtered: List[RunRecord] = []
        self._selected_id: Optional[str] = None
        self._compare_ids: List[str] = []
        self._palette: PaletteSpec = PALETTE_SPECS[0]
        self._active_scores: List[SuiteScore] = []
        self._active_run: Optional[RunRecord] = None
        self._active_stat_map: StatMap = {}
        self._active_stat_pair: Optional[Tuple[str, str]] = None
        self._compare_gen: int = 0
        self._active_compare_rows: List[ComparisonRow] = []

    def compose(self) -> ComposeResult:
        with Horizontal(classes="split-horizontal"):
            with Vertical(
                id="res-runs-panel", classes="card pane-left-narrow"
            ):
                with Horizontal(classes="toolbar"):
                    yield Input(
                        placeholder="Filter runs by ID, model, mode...",
                        id="res-search",
                    )
                yield DataTable(id="res-runs-table", cursor_type="row")
                with Horizontal(classes="action-row"):
                    yield Button(
                        "Toggle Compare (c)",
                        id="btn-res-compare",
                        variant="primary",
                    )
                    yield Button("Clear (x)", id="btn-res-clear")
                    yield Button(
                        "Delete (d)", id="btn-res-delete", variant="error"
                    )

            with Vertical(classes="pane-right-wide"):
                with Vertical(id="res-meta-card", classes="card"):
                    yield Static(
                        "Run Detail",
                        id="res-detail-title",
                        classes="card-title",
                    )
                    yield Static(
                        "Select a run to inspect scores, or pin 2+ runs to "
                        "compare side-by-side.",
                        id="res-meta",
                        classes="muted",
                        markup=False,
                    )
                with Vertical(id="res-scores-card", classes="panel"):
                    yield DataTable(id="res-scores-table", cursor_type="row")
                    with Horizontal(classes="action-row"):
                        yield Button("Copy Markdown", id="btn-res-copy-md")
                        yield Button("Edit in New Run", id="btn-res-edit")

    def on_mount(self) -> None:
        self.query_one("#res-runs-panel", Vertical).border_title = (
            "Recorded Runs"
        )
        self.query_one("#res-scores-card", Vertical).border_title = (
            "Scores & Deltas"
        )
        table = self.query_one("#res-runs-table", DataTable)
        table.add_column("Cmp", key="cmp")
        table.add_column("Run ID", key="run_id")
        table.add_column("Mode", key="mode")
        table.add_column("Models", key="models")
        table.add_column("Status", key="status")
        self._render_detail()

    def set_palette(self, palette: PaletteSpec) -> None:
        self._palette = palette
        if self.is_mounted:
            self._apply_filter()

    def set_runs(self, runs: Sequence[RunRecord]) -> None:
        self._runs = list(runs)
        valid_ids = {r.run_id for r in self._runs}
        self._compare_ids = [
            rid for rid in self._compare_ids if rid in valid_ids
        ]
        if self._selected_id not in valid_ids:
            self._selected_id = (
                self._runs[0].run_id if self._runs else None
            )
        self._apply_filter()

    def compare_pair(self, run_id_a: str, run_id_b: str) -> None:
        """Pin two runs for immediate side-by-side comparison."""
        valid = {r.run_id for r in self._runs}
        if run_id_a not in valid or run_id_b not in valid:
            return
        table = self.query_one("#res-runs-table", DataTable)
        for rid in list(self._compare_ids):
            if rid in table.rows:
                table.update_cell(rid, "cmp", self._cmp_mark(False))
        self._compare_ids = [run_id_a, run_id_b]
        for rid in self._compare_ids:
            if rid in table.rows:
                table.update_cell(rid, "cmp", self._cmp_mark(True))
        self._selected_id = run_id_a
        self._render_detail()

    def select_run(self, run_id: str, *, clear_compare: bool = False) -> None:
        if not any(r.run_id == run_id for r in self._runs):
            return
        table = self.query_one("#res-runs-table", DataTable)
        if clear_compare and self._compare_ids:
            for rid in list(self._compare_ids):
                if rid in table.rows:
                    table.update_cell(rid, "cmp", self._cmp_mark(False))
            self._compare_ids.clear()
        self._selected_id = run_id
        for idx, run in enumerate(self._filtered):
            if run.run_id == run_id:
                table.move_cursor(row=idx)
                break
        self._render_detail()

    def action_toggle_compare(self) -> None:
        if not self._selected_id:
            return
        if isinstance(self.app.focused, Input):
            return
        table = self.query_one("#res-runs-table", DataTable)
        if self._selected_id in self._compare_ids:
            self._compare_ids.remove(self._selected_id)
            mark = self._cmp_mark(False)
        else:
            self._compare_ids.append(self._selected_id)
            mark = self._cmp_mark(True)
        if self._selected_id in table.rows:
            table.update_cell(self._selected_id, "cmp", mark)
        self._render_detail()

    def action_clear_compare(self) -> None:
        if isinstance(self.app.focused, Input):
            return
        table = self.query_one("#res-runs-table", DataTable)
        for rid in list(self._compare_ids):
            if rid in table.rows:
                table.update_cell(rid, "cmp", self._cmp_mark(False))
        self._compare_ids.clear()
        self._render_detail()

    def _cmp_mark(self, pinned: bool) -> Text:
        if pinned:
            return Text(
                "◆", style=Style(color=self._palette.theme.accent, bold=True)
            )
        return Text(" ")

    def _apply_filter(self) -> None:
        p = self._palette
        t = p.theme
        muted = mix_hex(
            t.foreground or "#ffffff", t.background or "#000000", 0.45
        )
        query = self.query_one("#res-search", Input).value.strip().lower()
        filtered: List[RunRecord] = []
        for r in self._runs:
            if query:
                hay = " ".join(
                    [r.run_id, r.mode, r.status, " ".join(r.models)]
                ).lower()
                if query not in hay:
                    continue
            filtered.append(r)
        self._filtered = filtered

        table = self.query_one("#res-runs-table", DataTable)
        table.clear()
        for r in filtered:
            models = ", ".join(r.models[:2]) or "-"
            if len(models) > 12:
                models = models[:11] + "…"
            table.add_row(
                self._cmp_mark(r.run_id in self._compare_ids),
                r.run_id,
                r.mode,
                models,
                status_badge(
                    r.status,
                    good=t.success or "#34d399",
                    warn=t.warning or "#fbbf24",
                    bad=t.error or "#f87171",
                    info=t.primary,
                    muted=muted,
                ),
                key=r.run_id,
            )
        if filtered and (
            self._selected_id is None
            or not any(r.run_id == self._selected_id for r in filtered)
        ):
            self._selected_id = filtered[0].run_id
        self._render_detail()

    def _render_detail(self) -> None:
        p = self._palette
        t = p.theme
        muted = mix_hex(
            t.foreground or "#ffffff", t.background or "#000000", 0.45
        )
        good = t.success or "#34d399"
        warn = t.warning or "#fbbf24"
        bad = t.error or "#f87171"

        title = self.query_one("#res-detail-title", Static)
        meta = self.query_one("#res-meta", Static)
        scores_table = self.query_one("#res-scores-table", DataTable)
        scores_table.clear(columns=True)

        if len(self._compare_ids) >= 2:
            chosen = [
                r for r in self._runs if r.run_id in self._compare_ids
            ]
            chosen.sort(key=lambda r: self._compare_ids.index(r.run_id))
            self._active_run = None
            self._active_scores = []
            pair_key = (
                (chosen[0].run_id, chosen[1].run_id)
                if len(chosen) == 2
                else None
            )
            if pair_key is None:
                self._active_stat_map = {}
                self._active_stat_pair = None
            elif self._active_stat_pair != pair_key:
                self._active_stat_map = {}
                self._active_stat_pair = pair_key
                self._compare_gen += 1
                self._compute_stat_compare(
                    chosen[0], chosen[1], pair_key, self._compare_gen
                )
            stat_map = self._active_stat_map
            title.update(f"Side-by-Side Comparison ({len(chosen)} runs)")
            meta.update(
                "Runs: " + "  vs  ".join(r.run_id for r in chosen)
            )
            comp_rows = compare_runs(chosen)
            self._active_compare_rows = list(comp_rows)
            has_models = any(r.model for r in comp_rows)
            cols = ["Suite"]
            if has_models:
                cols.append("Model")
            cols.extend(["Metric", *[r.run_id for r in chosen]])
            if len(chosen) == 2:
                cols.append("Delta")
                if stat_map:
                    cols.append("Verdict (Holm)")
            scores_table.add_columns(*cols)
            for row in comp_rows:
                row_vals = [
                    v for v in row.scores.values() if v is not None and v > 0
                ]
                row_max = max(row_vals) if row_vals else None
                vals = [
                    metric_cell(
                        row.scores.get(r.run_id),
                        row.metric_label,
                        good=good,
                        warn=warn,
                        bad=bad,
                        accent=t.accent or t.primary,
                        track=p.rule_dim,
                        muted=muted,
                        bar_width=6,
                        scale_max=row_max,
                        lower_is_better=row.lower_is_better,
                    )
                    for r in chosen
                ]
                cells: list[object] = [row.suite]
                if has_models:
                    m_txt = (
                        f"{row.model} ({row.format})"
                        if row.model and row.format
                        else (row.model or "-")
                    )
                    cells.append(m_txt)
                cells.extend([row.metric_label, *vals])
                if len(chosen) == 2:
                    cells.append(
                        delta_cell(
                            row.delta,
                            good=good,
                            bad=bad,
                            muted=muted,
                            lower_is_better=row.lower_is_better,
                        )
                    )
                    if stat_map:
                        cells.append(
                            self._verdict_cell(
                                lookup_stat_entry(stat_map, row),
                                good=good,
                                bad=bad,
                                warn=warn,
                                muted=muted,
                                lower_is_better=row.lower_is_better,
                            )
                        )
                scores_table.add_row(*cells)
            return

        run = next(
            (r for r in self._runs if r.run_id == self._selected_id), None
        )
        self._active_run = run
        self._active_scores = list(run.scores) if run is not None else []
        self._active_stat_map = {}
        self._active_stat_pair = None
        self._active_compare_rows = []
        title.update("Run Detail")
        if run is None:
            meta.update("No runs found in results directory.")
            scores_table.add_columns("Suite", "Score", "Status")
            return

        self._update_single_run_meta(run, focused_idx=0)
        # Scale non-% metrics across all recorded runs for visual parity
        max_by_suite: dict[tuple[str, str], float] = {}
        for r in self._runs:
            for sc in r.scores:
                if sc.score is not None and sc.score > 0:
                    k = (sc.suite.lower(), sc.metric_label)
                    max_by_suite[k] = max(max_by_suite.get(k, 0.0), sc.score)

        scores_table.add_columns(
            "Suite", "Model", "Score", "Correct/N", "Status", "Time (s)"
        )
        for idx, item in enumerate(run.scores):
            qn = (
                f"{item.correct}/{item.questions}"
                if item.questions is not None and item.correct is not None
                else "-"
            )
            dur = (
                f"{item.duration_s:.1f}"
                if item.duration_s is not None
                else "-"
            )
            scale_max = max_by_suite.get(
                (item.suite.lower(), item.metric_label)
            )
            scores_table.add_row(
                item.suite,
                item.model or "-",
                metric_cell(
                    item.score,
                    item.metric_label,
                    good=good,
                    warn=warn,
                    bad=bad,
                    accent=t.accent or t.primary,
                    track=p.rule_dim,
                    muted=muted,
                    bar_width=8,
                    scale_max=scale_max,
                    lower_is_better=item.lower_is_better,
                ),
                qn,
                status_badge(
                    item.status,
                    good=good,
                    warn=warn,
                    bad=bad,
                    info=t.primary,
                    muted=muted,
                ),
                dur,
                key=str(idx),
            )

    @staticmethod
    def _verdict_cell(
        entry: Optional[Dict[str, Any]],
        *,
        good: str,
        bad: str,
        warn: str,
        muted: str,
        lower_is_better: bool = False,
    ) -> Text:
        if not entry:
            return Text("-", style=Style(color=muted))
        if not entry.get("comparable", True):
            return Text("refused", style=Style(color=warn, bold=True))
        verdict = str(entry.get("verdict") or "no clear difference")
        p_val = entry.get("p_holm")
        p_txt = f"p={p_val:.3f}" if isinstance(p_val, (int, float)) else ""
        short = (
            "no clear diff" if verdict == "no clear difference" else verdict
        )
        label = f"{short} ({p_txt})" if p_txt else short
        if verdict == B_HIGHER:
            col = bad if lower_is_better else good
        elif verdict == A_HIGHER:
            col = good if lower_is_better else bad
        else:
            col = muted
        return Text(label, style=Style(color=col, bold=(col != muted)))

    def _update_single_run_meta(
        self, run: RunRecord, *, focused_idx: int
    ) -> None:
        models = ", ".join(run.models) or "-"
        meta_lines = [
            f"Run:     {run.run_id}  ({run.mode} · {run.status})",
            f"Models:  {models}",
            f"Configs: {run.successful_configs} ok / "
            f"{run.failed_configs} failed (total {run.total_configs})  "
            f"·  Enter on a score row to inspect traces",
            f"Path:    {run.path}",
        ]
        if 0 <= focused_idx < len(run.scores):
            item = run.scores[focused_idx]
            if item.error:
                meta_lines.append(f"{item.suite}: {item.error[:180]}")
        self.query_one("#res-meta", Static).update("\n".join(meta_lines))

    def _update_compare_meta(self, focused_idx: int) -> None:
        chosen = [r for r in self._runs if r.run_id in self._compare_ids]
        chosen.sort(key=lambda r: self._compare_ids.index(r.run_id))
        lines = ["Runs: " + "  vs  ".join(r.run_id for r in chosen)]
        if 0 <= focused_idx < len(self._active_compare_rows):
            row = self._active_compare_rows[focused_idx]
            entry = lookup_stat_entry(self._active_stat_map, row)
            if entry:
                if not entry.get("comparable", True):
                    reason = str(entry.get("reason") or "").strip()
                    if not reason:
                        reason = "; ".join(entry.get("problems") or [])
                    detail = reason[:140] if reason else "not comparable"
                    lines.append(f"{row.suite}: refused ({detail})")
                else:
                    ci = entry.get("ci95")
                    ci_s = (
                        f"[{ci[0]:+.2f}, {ci[1]:+.2f}]"
                        if isinstance(ci, list) and len(ci) == 2
                        else "-"
                    )
                    w = entry.get("b_wins")
                    lo = entry.get("b_losses")
                    ti = entry.get("ties")
                    n = entry.get("questions")
                    lines.append(
                        f"{row.suite}: N={n} · 95% CI {ci_s} · "
                        f"W/L/T={w}/{lo}/{ti} · "
                        f"verdict: {entry.get('verdict')}"
                    )
        self.query_one("#res-meta", Static).update("\n".join(lines))

    def on_input_changed(self, event: Input.Changed) -> None:
        if event.input.id == "res-search":
            self._apply_filter()

    def on_data_table_row_highlighted(
        self, event: DataTable.RowHighlighted
    ) -> None:
        if event.data_table.id == "res-runs-table" and event.row_key:
            self._selected_id = str(event.row_key.value)
            if len(self._compare_ids) < 2:
                self._render_detail()
        elif event.data_table.id == "res-scores-table":
            if self._active_run is not None:
                self._update_single_run_meta(
                    self._active_run, focused_idx=event.cursor_row
                )
            elif len(self._compare_ids) >= 2:
                self._update_compare_meta(event.cursor_row)

    @work(thread=True, exclusive=True, group="stat-compare")
    def _compute_stat_compare(
        self,
        run_a: RunRecord,
        run_b: RunRecord,
        pair_key: Tuple[str, str],
        gen: int,
    ) -> None:
        stat_map = statistical_compare(run_a, run_b)
        self.app.call_from_thread(
            self._apply_stat_compare, stat_map, pair_key, gen
        )

    def _apply_stat_compare(
        self,
        stat_map: StatMap,
        pair_key: Tuple[str, str],
        gen: int,
    ) -> None:
        if (
            not self.is_mounted
            or gen != self._compare_gen
            or self._active_stat_pair != pair_key
        ):
            return
        self._active_stat_map = stat_map
        self._render_detail()
        self._update_compare_meta(0)

    def on_data_table_row_selected(
        self, event: DataTable.RowSelected
    ) -> None:
        if (
            event.data_table.id != "res-scores-table"
            or self._active_run is None
        ):
            return
        idx = event.cursor_row
        if not (0 <= idx < len(self._active_scores)):
            return
        item = self._active_scores[idx]
        self._load_traces_worker(self._active_run, item)

    @work(thread=True, exclusive=True, group="load-traces")
    def _load_traces_worker(self, run: RunRecord, item: SuiteScore) -> None:
        traces = load_suite_traces(
            run.path,
            item.suite,
            model=item.model or None,
            format=item.format or None,
        )
        self.app.call_from_thread(self._open_trace_modal, run, item, traces)

    def _open_trace_modal(
        self,
        run: RunRecord,
        item: SuiteScore,
        traces: List[Dict[str, Any]],
    ) -> None:
        if not self.is_mounted:
            return
        model_desc = (
            f"{item.model} ({item.format})"
            if item.model and item.format
            else (item.model or "-")
        )
        summary_lines = [
            f"Run:    {run.run_id} ({run.mode})",
            f"Suite:  {item.suite} · Model: {model_desc}",
            f"Status: {item.status} · Score: {item.score} {item.metric_label}",
        ]
        if item.error:
            summary_lines.append(f"Error:  {item.error}")
        self.app.push_screen(
            TraceModal(
                title=f"◆ {item.suite}: Trace & Error Inspector",
                summary="\n".join(summary_lines),
                traces=traces,
            )
        )

    def action_delete_selected(self) -> None:
        if isinstance(self.app.focused, Input) or not self._selected_id:
            return
        run = next(
            (r for r in self._runs if r.run_id == self._selected_id), None
        )
        if run is None:
            return
        run_id = run.run_id
        self.app.push_screen(
            ConfirmModal(
                title=f"Delete run {run_id}?",
                message=(
                    f"This permanently removes:\n{run.path}\n\n"
                    "Confirm deletion?"
                ),
                confirm_label="Delete Run",
            ),
            callback=lambda confirmed: self._handle_delete_confirm(
                run_id, bool(confirmed)
            ),
        )

    def _handle_delete_confirm(self, run_id: str, confirmed: bool) -> None:
        if not confirmed:
            return
        try:
            delete_run(self.app.results_dir, run_id)  # type: ignore[attr-defined]
        except Exception as exc:  # noqa: BLE001
            self.app.notify(f"Delete failed: {exc}", severity="error")
            return
        if run_id in self._compare_ids:
            self._compare_ids.remove(run_id)
        if self._selected_id == run_id:
            self._selected_id = None
        self.app.action_refresh()  # type: ignore[attr-defined]
        self.app.notify(f"Deleted run {run_id}", timeout=2.2)

    def on_button_pressed(self, event: Button.Pressed) -> None:
        bid = event.button.id
        if bid == "btn-res-compare":
            self.action_toggle_compare()
        elif bid == "btn-res-clear":
            self.action_clear_compare()
        elif bid == "btn-res-delete":
            self.action_delete_selected()
        elif bid == "btn-res-copy-md":
            self._copy_markdown()
        elif bid == "btn-res-edit":
            self._edit_in_new_run()

    def _copy_markdown(self) -> None:
        if len(self._compare_ids) >= 2:
            chosen = [r for r in self._runs if r.run_id in self._compare_ids]
            chosen.sort(key=lambda r: self._compare_ids.index(r.run_id))
            md = format_compare_markdown(
                chosen, self._active_compare_rows, self._active_stat_map
            )
            self.app.copy_to_clipboard(md)
            self.app.notify(
                f"Copied comparison Markdown ({len(chosen)} runs)",
                timeout=2.2,
            )
            return
        if self._active_run is None:
            self.app.notify("No run selected to export.", severity="warning")
            return
        md = format_run_markdown(self._active_run)
        self.app.copy_to_clipboard(md)
        self.app.notify(
            f"Copied Markdown for run {self._active_run.run_id}",
            timeout=2.2,
        )

    def _edit_in_new_run(self) -> None:
        run = next(
            (r for r in self._runs if r.run_id == self._selected_id), None
        )
        if run is None:
            self.app.notify("No run selected.", severity="warning")
            return
        if hasattr(self.app, "edit_run_in_new_run"):
            self.app.edit_run_in_new_run(run)  # type: ignore[attr-defined]
            return
        spec_dict = spec_dict_from_run(run)
        self.app.load_spec_in_new_run(  # type: ignore[attr-defined]
            spec_dict, source_label=f"run {run.run_id}"
        )
