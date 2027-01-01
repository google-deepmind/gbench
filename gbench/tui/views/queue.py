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
"""Live job queue, progress bar, and redacted log viewer."""

from __future__ import annotations

import shlex
from pathlib import Path
from typing import Any, Dict, List, Optional

from textual import work
from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical
from textual.widget import Widget
from textual.widgets import (
    Button,
    DataTable,
    Input,
    ProgressBar,
    RichLog,
    Static,
)

from gbench.tui.data import load_run_failure_summaries
from gbench.tui.fx import mix_hex, status_badge
from gbench.tui.theme import PALETTE_SPECS, PaletteSpec
from gbench.web.db import JobDatabase
from gbench.web.queue_manager import QueueManager

_ERROR_KEYWORDS = (
    "error",
    "fail",
    "traceback",
    "infra required",
    "exception",
    "warning",
)
_TERMINAL_STATUSES = (
    "succeeded",
    "completed",
    "failed",
    "harness_error",
    "cancelled",
    "partial",
)


def _short_models(job: Dict[str, Any]) -> str:
    spec = job.get("spec")
    if isinstance(spec, dict):
        models = spec.get("models") or []
        if isinstance(models, list) and models:
            head = ", ".join(str(m).split("/")[-1] for m in models[:2])
            if len(models) > 2:
                head = f"{head} (+{len(models) - 2})"
            return head if len(head) <= 22 else head[:21] + "…"
    return "-"


class QueuePane(Widget):
    """Interactive view over `QueueManager` jobs, progress, and logs."""

    def __init__(
        self,
        *,
        db: JobDatabase,
        queue_manager: QueueManager,
        id: str | None = None,  # noqa: A002
    ) -> None:
        super().__init__(id=id)
        self._db = db
        self._qm = queue_manager
        self._jobs: List[Dict[str, Any]] = []
        self._selected_id: Optional[str] = None
        self._rendered_log_job: Optional[str] = None
        self._rendered_log_count: int = 0
        self._rendered_log_filter: str = ""
        self._errors_only: bool = False
        self._paused: bool = False
        self._palette: PaletteSpec = PALETTE_SPECS[0]
        self._table_sig: tuple[tuple[str, str, str, str], ...] | None = None
        self._palette_key: str | None = None
        self._read_only: bool = False
        self._read_only_reason: str = ""

    def compose(self) -> ComposeResult:
        with Horizontal(classes="split-horizontal"):
            with Vertical(id="q-queue-panel", classes="card pane-left"):
                yield DataTable(id="queue-table", cursor_type="row")
                with Horizontal(classes="action-row"):
                    yield Button("Pause Queue", id="btn-q-pause")
                    yield Button(
                        "Cancel",
                        id="btn-q-cancel",
                        variant="error",
                        disabled=True,
                    )
                    yield Button("Re-run", id="btn-q-clone")
                    yield Button(
                        "Edit in New Run",
                        id="btn-q-edit",
                        disabled=True,
                    )
                    yield Button(
                        "Open Results",
                        id="btn-q-results",
                        disabled=True,
                    )

            with Vertical(classes="pane-right"):
                with Vertical(id="q-status-card", classes="card"):
                    yield Static(
                        "No job selected. Submit a run from Tab 2.",
                        id="q-job-meta",
                        classes="muted",
                        markup=False,
                    )
                    yield ProgressBar(
                        total=100, show_eta=False, id="q-progress"
                    )
                with Vertical(id="q-logs-card", classes="card"):
                    with Horizontal(classes="toolbar"):
                        yield Input(
                            placeholder="Filter logs (e.g. ERROR, INFRA)...",
                            id="q-log-filter",
                        )
                        yield Button("Errors Only", id="btn-q-errors-only")
                        yield Button("Copy Logs", id="btn-q-copy-logs")
                    yield RichLog(
                        id="q-log-view",
                        highlight=False,
                        markup=False,
                        wrap=True,
                        classes="log-box",
                    )

    def on_mount(self) -> None:
        self.query_one("#q-queue-panel", Vertical).border_title = "Job Queue"
        self.query_one("#q-status-card", Vertical).border_title = (
            "Selected Job"
        )
        self.query_one("#q-logs-card", Vertical).border_title = (
            "Redacted Live Logs"
        )
        table = self.query_one("#queue-table", DataTable)
        table.add_columns("Job", "Mode", "Models", "Status", "Progress", "RC")
        self.refresh_queue()

    def set_palette(self, palette: PaletteSpec) -> None:
        self._palette = palette
        if self.is_mounted:
            self.refresh_queue()

    def set_read_only(self, read_only: bool, reason: str = "") -> None:
        """Disable queue mutations when another process owns the scheduler."""
        self._read_only = read_only
        self._read_only_reason = reason
        if self.is_mounted:
            self.query_one("#btn-q-pause", Button).disabled = read_only
            self.query_one("#btn-q-clone", Button).disabled = read_only
            if read_only:
                self.query_one("#btn-q-cancel", Button).disabled = True
            self.refresh_queue()

    def counts(self) -> tuple[int, int]:
        """Return `(active_count, queued_count)`."""
        active = sum(1 for j in self._jobs if j.get("status") == "running")
        queued = sum(1 for j in self._jobs if j.get("status") == "queued")
        return active, queued

    def terminal_signature(self) -> tuple[tuple[str, str], ...]:
        """Return a stable signature of finished jobs to detect completions."""
        return tuple(
            (str(j["id"]), str(j.get("status") or ""))
            for j in self._jobs
            if str(j.get("status") or "") in _TERMINAL_STATUSES
        )

    def select_job(self, job_id: str) -> None:
        self._selected_id = job_id
        self._rendered_log_job = None
        self._rendered_log_count = 0
        self._refresh_selected_detail()

    def refresh_queue(self) -> None:
        if not self.is_mounted:
            return
        self._jobs = self._db.list_jobs(limit=100)
        table = self.query_one("#queue-table", DataTable)
        t = self._palette.theme
        muted = mix_hex(
            t.foreground or "#ffffff", t.background or "#000000", 0.45
        )
        rows_data: list[tuple[str, str, str, str, str, str]] = []
        for job in self._jobs:
            jid = str(job["id"])
            prog = self._qm.job_progress(job)
            pct = prog.get("percent")
            status = str(job.get("status") or "unknown")
            if status in ("succeeded", "completed"):
                pct = 100.0
            pct_str = f"{pct:.0f}%" if isinstance(pct, (int, float)) else "-"
            rc = job.get("exit_code")
            rc_str = "-" if rc is None else str(rc)
            rows_data.append(
                (
                    jid,
                    str(job.get("mode") or "-"),
                    _short_models(job),
                    status,
                    pct_str,
                    rc_str,
                )
            )
        new_sig = tuple((r[0], r[3], r[4], r[5]) for r in rows_data)
        if (
            new_sig != self._table_sig
            or self._palette.key != self._palette_key
        ):
            prev_row = table.cursor_row
            table.clear()
            for jid, mode, models, status, pct_str, rc_str in rows_data:
                table.add_row(
                    jid[:8],
                    mode,
                    models,
                    status_badge(
                        status,
                        good=t.success or "#34d399",
                        warn=t.warning or "#fbbf24",
                        bad=t.error or "#f87171",
                        info=t.primary,
                        muted=muted,
                    ),
                    pct_str,
                    rc_str,
                    key=jid,
                )
            if table.row_count > 0 and prev_row >= 0:
                table.move_cursor(row=min(prev_row, table.row_count - 1))
            self._table_sig = new_sig
            self._palette_key = self._palette.key
        if self._jobs and self._selected_id is None:
            self._selected_id = str(self._jobs[0]["id"])
        active, queued = self.counts()
        if self._read_only:
            state = "READ-ONLY"
            self.query_one("#btn-q-pause", Button).disabled = True
            self.query_one("#btn-q-clone", Button).disabled = True
        else:
            state = "PAUSED" if self._paused else "ACTIVE"
        self.query_one("#q-queue-panel", Vertical).border_subtitle = (
            f"{state} · {active} running · {queued} queued"
        )
        self._refresh_selected_detail()

    def _filter_logs(self, logs: List[str]) -> List[str]:
        query = (
            self.query_one("#q-log-filter", Input).value.strip().lower()
            if self.is_mounted
            else ""
        )
        out: List[str] = []
        for line in logs:
            low = line.lower()
            if self._errors_only and not any(
                kw in low for kw in _ERROR_KEYWORDS
            ):
                continue
            if query and query not in low:
                continue
            out.append(line)
        return out

    def _refresh_selected_detail(self) -> None:
        meta = self.query_one("#q-job-meta", Static)
        pbar = self.query_one("#q-progress", ProgressBar)
        log_view = self.query_one("#q-log-view", RichLog)
        cancel_btn = self.query_one("#btn-q-cancel", Button)
        edit_btn = self.query_one("#btn-q-edit", Button)
        results_btn = self.query_one("#btn-q-results", Button)

        job = next(
            (j for j in self._jobs if str(j["id"]) == self._selected_id), None
        )
        if job is None:
            cancel_btn.disabled = True
            edit_btn.disabled = True
            results_btn.disabled = True
            if self._read_only:
                notice = (
                    "Read-only inspect mode: another instance owns this queue "
                    "(enqueue, pause, and cancel are disabled)."
                )
                if self._read_only_reason:
                    notice += f"\n{self._read_only_reason}"
                meta.update(notice)
            else:
                meta.update("No job selected. Submit a run from Tab 2.")
            pbar.update(progress=0)
            if self._rendered_log_job is not None:
                log_view.clear()
                self._rendered_log_job = None
                self._rendered_log_count = 0
            return

        status = str(job.get("status") or "unknown")
        cancel_btn.disabled = self._read_only or status not in (
            "running",
            "queued",
        )
        edit_btn.disabled = not isinstance(job.get("spec"), dict)
        results_btn.disabled = not bool(job.get("run_id"))

        jid = str(job["id"])
        prog = self._qm.job_progress(job)
        pct = float(prog.get("percent") or 0.0)
        if job.get("status") in ("succeeded", "completed"):
            pct = 100.0
        pbar.update(progress=max(0.0, min(100.0, pct)))

        argv = job.get("argv") or []
        cmd = shlex.join(["gbench", *[str(a) for a in argv]]) if argv else "-"
        phase = prog.get("current_label") or prog.get("phase") or "-"
        err = job.get("error")
        lines = [
            f"ID:      {jid}",
            f"Status:  {job.get('status')}  (exit: {job.get('exit_code')})",
            f"Phase:   {phase} ({pct:.0f}%)",
        ]
        if self._read_only:
            lines.insert(
                0,
                "Mode:    READ-ONLY (another instance owns this queue; "
                "queue controls disabled)",
            )
        if err:
            lines.append(f"Error:   {err}")
        run_id = job.get("run_id")
        res_dir = job.get("results_dir")
        if run_id and res_dir and (
            err or status in ("harness_error", "failed", "partial")
        ):
            causes = load_run_failure_summaries(
                Path(str(res_dir)), str(run_id)
            )
            for cause in causes:
                lines.append(f"Cause:   {cause}")
        lines.append(f"Cmd:     {cmd}")
        meta.update("\n".join(lines))

        logs = self._qm.get_logs(jid)
        filter_key = (
            f"{int(self._errors_only)}:"
            f"{self.query_one('#q-log-filter', Input).value.strip().lower()}"
        )
        if (
            self._rendered_log_job != jid
            or self._rendered_log_filter != filter_key
        ):
            log_view.clear()
            for line in self._filter_logs(logs):
                log_view.write(line)
            self._rendered_log_job = jid
            self._rendered_log_count = len(logs)
            self._rendered_log_filter = filter_key
        elif len(logs) > self._rendered_log_count:
            for line in self._filter_logs(logs[self._rendered_log_count :]):
                log_view.write(line)
            self._rendered_log_count = len(logs)

    def on_input_changed(self, event: Input.Changed) -> None:
        if event.input.id == "q-log-filter":
            self._refresh_selected_detail()

    def on_data_table_row_highlighted(
        self, event: DataTable.RowHighlighted
    ) -> None:
        if event.data_table.id != "queue-table" or not event.row_key:
            return
        jid = str(event.row_key.value)
        if jid != self._selected_id:
            self.select_job(jid)

    def on_button_pressed(self, event: Button.Pressed) -> None:
        bid = event.button.id
        if bid in ("btn-q-pause", "btn-q-cancel", "btn-q-clone") and (
            self._read_only
        ):
            self.app.notify(
                "Read-only inspect mode: another instance owns this queue.",
                severity="warning",
            )
            return
        if bid == "btn-q-pause":
            self._toggle_pause_worker(event.button)
        elif bid == "btn-q-cancel" and self._selected_id:
            self._cancel_worker(self._selected_id)
        elif bid == "btn-q-clone" and self._selected_id:
            self._clone_worker(self._selected_id)
        elif bid == "btn-q-edit" and self._selected_id:
            job = next(
                (j for j in self._jobs if str(j["id"]) == self._selected_id),
                None,
            )
            if job and isinstance(job.get("spec"), dict):
                self.app.load_spec_in_new_run(  # type: ignore[attr-defined]
                    dict(job["spec"]),
                    source_label=f"job {str(job['id'])[:8]}",
                )
        elif bid == "btn-q-errors-only":
            self._errors_only = not self._errors_only
            event.button.variant = (
                "warning" if self._errors_only else "default"
            )
            event.button.label = (
                "Errors Only ✓" if self._errors_only else "Errors Only"
            )
            self._refresh_selected_detail()
        elif bid == "btn-q-copy-logs" and self._selected_id:
            visible = self._filter_logs(self._qm.get_logs(self._selected_id))
            if not visible:
                self.app.notify("No matching log lines to copy.", timeout=1.8)
            else:
                self.app.copy_to_clipboard("\n".join(visible))
                self.app.notify(
                    f"Copied {len(visible)} log line(s)", timeout=2.0
                )
        elif bid == "btn-q-results" and self._selected_id:
            job = next(
                (j for j in self._jobs if str(j["id"]) == self._selected_id),
                None,
            )
            if job and job.get("run_id"):
                self.app.action_refresh()  # type: ignore[attr-defined]
                self.app.open_run_in_results(str(job["run_id"]))  # type: ignore[attr-defined]

    @work(exclusive=True)
    async def _toggle_pause_worker(self, button: Button) -> None:
        if self._read_only:
            return
        if self._paused:
            await self._qm.resume_queue()
            self._paused = False
            button.label = "Pause Queue"
            self.app.notify("Queue resumed", timeout=1.8)
        else:
            await self._qm.pause_queue()
            self._paused = True
            button.label = "Resume Queue"
            self.app.notify(
                "Queue paused (new queued jobs wait until resumed)",
                timeout=2.2,
            )
        self.refresh_queue()

    @work(exclusive=False)
    async def _cancel_worker(self, job_id: str) -> None:
        if self._read_only:
            return
        try:
            updated = await self._qm.cancel_job(job_id)
            if updated.get("status") == "cancelled":
                self.app.notify(f"Cancelled job {job_id[:8]}", timeout=2.0)
            else:
                self.app.notify(
                    f"Job {job_id[:8]} is already {updated.get('status')}",
                    severity="warning",
                    timeout=2.2,
                )
        except Exception as exc:  # noqa: BLE001
            self.app.notify(f"Cancel failed: {exc}", severity="error")
        self.refresh_queue()

    @work(exclusive=False)
    async def _clone_worker(self, job_id: str) -> None:
        if self._read_only:
            return
        try:
            cloned = await self._qm.clone_job(job_id, enqueue=True)
            self.select_job(str(cloned["id"]))
            self.app.notify(
                f"Re-running job -> {str(cloned['id'])[:8]}", timeout=2.0
            )
        except Exception as exc:  # noqa: BLE001
            self.app.notify(f"Re-run failed: {exc}", severity="error")
        self.refresh_queue()
