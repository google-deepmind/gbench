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
"""Preflight, dry-run, and streaming local Docker build panel."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

from rich.style import Style
from rich.text import Text
from textual import work
from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.widgets import Button, Static

from gbench.tui.preflight import (
    DockerBuildAction,
    PreflightSummary,
    default_repo_root,
    host_is_arm64,
    parse_preflight_output,
)
from gbench.tui.theme import PALETTE_SPECS, PaletteSpec
from gbench.web.cli_contract import run_dry_run, run_preflight
from gbench.web.schemas import JobSpec


class ProbePanel(Vertical):
    """Card with pinned action bar and scrollable Preflight/Docker output."""

    def __init__(
        self,
        *,
        results_dir: Path,
        on_building_change: Optional[Callable[[bool], None]] = None,
        id: str | None = None,  # noqa: A002
        classes: str | None = None,
    ) -> None:
        super().__init__(id=id, classes=classes)
        self._results_dir = results_dir
        self._on_building_change = on_building_change
        self._palette: PaletteSpec = PALETTE_SPECS[0]
        self._last_build_actions: List[DockerBuildAction] = []
        self._failed_build_actions: List[DockerBuildAction] = []
        self._last_probe_spec: Optional[JobSpec] = None
        self._last_selected_suites: List[Dict[str, Any]] = []
        self._build_proc: Optional[asyncio.subprocess.Process] = None
        self._build_cancelled: bool = False

    def compose(self) -> ComposeResult:
        with Horizontal(id="rb-probe-actions", classes="action-row"):
            yield Button(
                "Build Missing Images",
                id="btn-rb-build-images",
                variant="warning",
            )
            yield Button(
                "Retry (linux/amd64)",
                id="btn-rb-retry-amd64",
                variant="warning",
            )
            yield Button("Copy Build Cmds", id="btn-rb-copy-fixes")
            yield Button(
                "Cancel Build",
                id="btn-rb-cancel-build",
                variant="error",
            )
        with VerticalScroll(id="rb-probe-scroll"):
            yield Static(
                "Run Preflight or Dry Run to verify environment "
                "requirements before launching.",
                id="rb-probe-output",
                classes="muted",
                markup=False,
            )

    def on_mount(self) -> None:
        self.border_title = "Preflight / Dry-Run Output"
        self.query_one("#rb-probe-actions", Horizontal).display = False
        self.query_one("#btn-rb-retry-amd64", Button).display = False
        self.query_one("#btn-rb-cancel-build", Button).display = False

    def on_unmount(self) -> None:
        proc = self._build_proc
        if proc is not None and proc.returncode is None:
            self._build_cancelled = True
            try:
                proc.terminate()
            except ProcessLookupError:
                pass

    def set_palette(self, palette: PaletteSpec) -> None:
        self._palette = palette

    def start_probe(
        self,
        spec: JobSpec,
        *,
        kind: str,
        selected_suites: Sequence[Dict[str, Any]] = (),
    ) -> None:
        """Launch canonical `gbench --preflight` or `--dry-run` in worker."""
        self._last_selected_suites = list(selected_suites)
        self._run_probe(spec, kind=kind)

    def on_button_pressed(self, event: Button.Pressed) -> None:
        bid = event.button.id or ""
        if bid == "btn-rb-copy-fixes":
            if not self._last_build_actions:
                return
            cmds = "\n".join(a.display for a in self._last_build_actions)
            self.app.copy_to_clipboard(cmds)
            self.app.notify(
                f"Copied {len(self._last_build_actions)} docker build cmd(s)",
                timeout=2.5,
            )
            event.stop()
            return

        if bid == "btn-rb-build-images":
            runnable = [a for a in self._last_build_actions if a.runnable]
            if not runnable:
                self.app.notify(
                    "No auto-runnable build commands; use Copy Build Cmds.",
                    severity="warning",
                )
                event.stop()
                return
            self._run_docker_builds(runnable)
            event.stop()
            return

        if bid == "btn-rb-retry-amd64":
            if not self._failed_build_actions:
                return
            retried = [
                a.with_platform("linux/amd64")
                for a in self._failed_build_actions
            ]
            self._run_docker_builds(retried)
            event.stop()
            return

        if bid == "btn-rb-cancel-build":
            proc = self._build_proc
            if proc is not None and proc.returncode is None:
                self._build_cancelled = True
                try:
                    proc.terminate()
                except ProcessLookupError:
                    pass
                self.app.notify("Cancelling Docker build...", timeout=2.0)
            event.stop()

    def _update_action_bar(
        self,
        actions: List[DockerBuildAction],
        *,
        building: bool = False,
        can_retry_amd64: bool = False,
    ) -> None:
        bar = self.query_one("#rb-probe-actions", Horizontal)
        btn_build = self.query_one("#btn-rb-build-images", Button)
        btn_retry = self.query_one("#btn-rb-retry-amd64", Button)
        btn_copy = self.query_one("#btn-rb-copy-fixes", Button)
        btn_cancel = self.query_one("#btn-rb-cancel-build", Button)
        runnable = [a for a in actions if a.runnable]
        if not actions and not building and not can_retry_amd64:
            bar.display = False
        else:
            bar.display = True
            btn_build.display = bool(runnable) and not building
            if runnable:
                n = len(runnable)
                btn_build.label = (
                    f"Build Missing Image ({n})"
                    if n == 1
                    else f"Build Missing Images ({n})"
                )
            btn_retry.display = can_retry_amd64 and not building
            btn_copy.display = bool(actions)
            btn_cancel.display = building
        if self._on_building_change is not None:
            self._on_building_change(building)

    def _render_preflight(
        self,
        summary: PreflightSummary,
        *,
        ok: bool,
        rc: Any,
        timed: str,
    ) -> Text:
        t = self._palette.theme
        good = t.success or "#3FB950"
        warn = t.warning or "#D29922"
        err = t.error or "#F85149"
        accent = t.accent or t.primary
        fg = t.foreground or "#ffffff"

        out = Text()
        if ok:
            out.append(
                f"● OK · exit {rc}{timed}",
                style=Style(color=good, bold=True),
            )
        elif summary.bridge_only_non_docker:
            out.append(
                f"● READY (non-Docker) · preflight exit {rc}",
                style=Style(color=good, bold=True),
            )
        else:
            out.append(
                f"✗ FAILED · exit {rc}{timed}",
                style=Style(color=err, bold=True),
            )
        out.append(f"   {summary.summary_line}\n", style=Style(dim=True))

        if summary.guidance:
            out.append("\n")
            icon_map = {
                "ok": ("✓", good),
                "warn": ("⚠", warn),
                "info": ("ℹ", accent),
                "err": ("✗", err),
            }
            for level, msg in summary.guidance:
                icon, col = icon_map.get(level, ("ℹ", accent))
                out.append(f"{icon} ", style=Style(color=col, bold=True))
                out.append(f"{msg}\n", style=Style(color=col))

        out.append("\n")
        for row in summary.rows:
            if row.status == "note":
                out.append(f"    ↳ {row.reason}\n", style=Style(dim=True))
                continue
            is_pass = row.status == "PASS"
            badge = "● PASS" if is_pass else "✗ FAIL"
            badge_col = good if is_pass else err
            out.append(f"  {badge}  ", style=Style(color=badge_col, bold=True))
            out.append(f"{row.name}\n", style=Style(color=fg, bold=True))
            if row.reason:
                out.append("          ", style=Style(dim=True))
                idx = row.reason.find("docker build ")
                if idx >= 0 and not is_pass:
                    out.append(row.reason[:idx], style=Style(dim=True))
                    out.append(
                        row.reason[idx:],
                        style=Style(color=accent, bold=True),
                    )
                else:
                    out.append(row.reason, style=Style(dim=True))
                out.append("\n")

        if summary.build_actions:
            out.append(
                "\nCanonical Docker Build Commands:\n",
                style=Style(color=accent, bold=True),
            )
            for action in summary.build_actions:
                out.append("  $ ", style=Style(color=good, bold=True))
                out.append(
                    action.display,
                    style=Style(color=t.primary, bold=True),
                )
                if action.note:
                    note_col = accent if action.runnable else warn
                    out.append(
                        f"  ({action.note})",
                        style=Style(color=note_col),
                    )
                out.append("\n")

        return out

    @work(exclusive=True)
    async def _run_probe(self, spec: JobSpec, *, kind: str) -> None:
        self._last_probe_spec = spec
        self._last_build_actions = []
        self._update_action_bar([], building=False)
        out_widget = self.query_one("#rb-probe-output", Static)
        out_widget.update(f"Running gbench {kind}...")
        res_override = str(self._results_dir)
        if kind == "preflight":
            res = await run_preflight(spec, results_dir_override=res_override)
        else:
            res = await run_dry_run(spec, results_dir_override=res_override)
        ok = bool(res.get("ok"))
        rc = res.get("exit_code")
        if rc is None:
            rc = res.get("returncode")
        body = (
            str(res.get("output") or "").strip()
            or str(res.get("stdout") or "").strip()
            or str(res.get("stderr") or "").strip()
            or "(no output)"
        )
        timed = " · timed out" if res.get("timed_out") else ""
        if kind == "preflight":
            summary = parse_preflight_output(
                body,
                selected_suites=self._last_selected_suites,
                repo_root=default_repo_root(),
            )
            if summary is not None:
                self._last_build_actions = summary.build_actions
                self._update_action_bar(
                    summary.build_actions, building=False
                )
                out_widget.update(
                    self._render_preflight(
                        summary, ok=ok, rc=rc, timed=timed
                    )
                )
                return
        header = f"[{'OK' if ok else 'FAILED'} · exit {rc}{timed}]\n"
        out_widget.update(Text(header + body))

    @work(exclusive=True)
    async def _run_docker_builds(
        self, actions: List[DockerBuildAction]
    ) -> None:
        t = self._palette.theme
        good = t.success or "#3FB950"
        err = t.error or "#F85149"
        warn = t.warning or "#D29922"
        accent = t.accent or t.primary

        out_widget = self.query_one("#rb-probe-output", Static)
        repo_root = default_repo_root()
        self._build_cancelled = False
        self._failed_build_actions = []
        self._update_action_bar(self._last_build_actions, building=True)

        log_lines: List[str] = []
        failed_image: Optional[str] = None
        failed_idx = -1
        last_rc = 0

        def _render_progress(header: str, header_col: str) -> None:
            if not self.is_mounted:
                return
            txt = Text()
            txt.append(header + "\n", style=Style(color=header_col, bold=True))
            tail = log_lines[-120:]
            if tail:
                txt.append("\n" + "\n".join(tail), style=Style(dim=True))
            out_widget.update(txt)
            self.query_one("#rb-probe-scroll", VerticalScroll).scroll_end(
                animate=False
            )

        try:
            for idx, action in enumerate(actions, 1):
                if self._build_cancelled:
                    break
                banner = (
                    f"[{idx}/{len(actions)}] Building {action.image}..."
                )
                log_lines.append(f"$ {action.display}")
                _render_progress(banner, accent)
                try:
                    proc = await asyncio.create_subprocess_exec(
                        *action.argv,
                        cwd=str(repo_root),
                        stdout=asyncio.subprocess.PIPE,
                        stderr=asyncio.subprocess.STDOUT,
                    )
                except OSError as exc:
                    log_lines.append(f"Error starting docker build: {exc}")
                    failed_image = action.image
                    failed_idx = idx - 1
                    last_rc = 127
                    break
                self._build_proc = proc
                assert proc.stdout is not None
                line_count = 0
                while True:
                    raw = await proc.stdout.readline()
                    if not raw:
                        break
                    decoded = raw.decode("utf-8", errors="replace").rstrip()
                    if decoded:
                        log_lines.append(decoded)
                        line_count += 1
                        if line_count % 3 == 0:
                            _render_progress(banner, accent)
                rc = await proc.wait()
                self._build_proc = None
                last_rc = rc
                if self._build_cancelled:
                    log_lines.append("Build cancelled by user.")
                    break
                if rc != 0:
                    failed_image = action.image
                    failed_idx = idx - 1
                    log_lines.append(
                        f"docker build failed for {action.image} (exit {rc})"
                    )
                    break
                log_lines.append(f"Built {action.image} successfully.")
                _render_progress(f"✓ Built {action.image}", good)
        finally:
            self._build_proc = None
            can_retry_amd64 = False
            if failed_image is not None and host_is_arm64():
                remaining = actions[max(0, failed_idx) :]
                if any(a.platform != "linux/amd64" for a in remaining):
                    self._failed_build_actions = list(remaining)
                    can_retry_amd64 = True
            if self.is_mounted:
                self._update_action_bar(
                    self._last_build_actions,
                    building=False,
                    can_retry_amd64=can_retry_amd64,
                )

        if not self.is_mounted:
            return
        if self._build_cancelled:
            _render_progress("⚠ Docker build cancelled", warn)
            return
        if failed_image is not None:
            if self._failed_build_actions:
                log_lines.append(
                    "Tip: on ARM64 hosts, x86_64-only wheels/binaries fail "
                    "natively; click 'Retry (linux/amd64)' above to build "
                    "under Rosetta/QEMU."
                )
            _render_progress(
                f"✗ Build failed for {failed_image} (exit {last_rc})", err
            )
            self.app.notify(
                f"Docker build failed for {failed_image}",
                severity="error",
            )
            return

        _render_progress(
            f"✓ Built {len(actions)} image(s), re-running Preflight...",
            good,
        )
        self.app.notify(
            f"Built {len(actions)} Docker image(s), re-running Preflight",
            timeout=3.0,
        )
        if self._last_probe_spec is not None:
            self._run_probe(self._last_probe_spec, kind="preflight")
