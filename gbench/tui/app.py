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
"""Main Textual application for `gbench-tui`."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from textual import work
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.css.query import NoMatches
from textual.widgets import Input, TabbedContent, TabPane

from gbench.tui.data import (
    ConfigStore,
    EndpointEntry,
    EndpointStore,
    PreferencesStore,
    RunRecord,
    SavedConfig,
    default_config_dir,
    load_catalog,
    load_hardware,
    scan_runs,
    spec_dict_from_run,
)
from gbench.tui.theme import (
    ALL_THEMES,
    PaletteSpec,
    cycle_theme,
    palette_for,
    resolve_theme_name,
)
from gbench.tui.views.dashboard import DashboardPane
from gbench.tui.views.queue import QueuePane
from gbench.tui.views.results import ResultsPane
from gbench.tui.views.run_builder import RunBuilderPane
from gbench.tui.views.suites import SuitesEndpointsPane
from gbench.tui.widgets import (
    CommandPaletteModal,
    ConfirmModal,
    HelpModal,
    KeycapFooter,
    TopBar,
    format_hardware_summary,
    format_results_label,
)
from gbench.web.db import JobDatabase
from gbench.web.queue_manager import QueueManager, SchedulerLockError
from gbench.web.schemas import JobSpec


class GbenchTuiApp(App[int]):
    """Canonical lightweight terminal UI driving gBench."""

    CSS_PATH = Path(__file__).with_name("styles.tcss")
    TITLE = "gBench TUI"

    BINDINGS = [
        ("1", "switch_tab('tab-dashboard')", "Dashboard"),
        ("2", "switch_tab('tab-new-run')", "New Run"),
        ("3", "switch_tab('tab-queue')", "Queue"),
        ("4", "switch_tab('tab-results')", "Results"),
        ("5", "switch_tab('tab-suites')", "Suites"),
        ("/", "focus_search", "Search"),
        ("f", "toggle_zoom", "Zoom"),
        Binding("ctrl+k", "open_palette", "Palette", priority=True),
        (":", "open_palette", "Palette"),
        ("escape", "unzoom", "Unzoom"),
        ("t", "toggle_theme", "Dark/Light"),
        ("r", "refresh", "Refresh"),
        ("?", "show_help", "Help"),
        ("q", "quit_app", "Quit"),
    ]

    def __init__(
        self,
        *,
        results_dir: Path = Path("results"),
        config_dir: Optional[Path] = None,
        initial_theme: Optional[str] = None,
        catalog: Optional[Dict[str, Any]] = None,
        hardware: Optional[Dict[str, Any]] = None,
        db: Optional[JobDatabase] = None,
        queue_manager: Optional[QueueManager] = None,
    ) -> None:
        super().__init__()
        self.results_dir = results_dir.expanduser()
        self.config_dir = default_config_dir(config_dir)
        self.config_dir.mkdir(parents=True, exist_ok=True)
        self.prefs_store = PreferencesStore(self.config_dir / "prefs.json")
        chosen_theme = (
            initial_theme
            if initial_theme is not None
            else (self.prefs_store.get_theme() or "dark")
        )
        self._initial_theme = resolve_theme_name(chosen_theme)
        self._palette: PaletteSpec = palette_for(self._initial_theme)
        self.catalog: Dict[str, Any] = (
            catalog if catalog is not None else load_catalog()
        )
        self._owns_hardware = hardware is None
        self.hardware: Dict[str, Any] = (
            hardware if hardware is not None else {}
        )
        self.endpoint_store = EndpointStore(self.config_dir / "endpoints.json")
        self.config_store = ConfigStore(self.config_dir / "configs.json")
        self._owns_db = db is None
        if db is not None:
            self.db = db
        else:
            self.results_dir.mkdir(parents=True, exist_ok=True)
            self.db = JobDatabase(self.results_dir / ".gbench_web.sqlite3")
        self.queue_manager = (
            queue_manager
            if queue_manager is not None
            else QueueManager(db=self.db, results_dir=self.results_dir)
        )
        self.runs: List[RunRecord] = []
        self._last_terminal_sig: Optional[tuple[tuple[str, str], ...]] = None
        self._zoomed_tab: Optional[str] = None
        self.read_only: bool = False
        self.read_only_reason: str = ""

    def compose(self) -> ComposeResult:
        yield TopBar(
            hardware_text=format_hardware_summary(self.hardware),
            results_label=format_results_label(self.results_dir),
            palette=self._palette,
        )
        with TabbedContent(initial="tab-dashboard", id="main-tabs"):
            with TabPane("1 Dashboard", id="tab-dashboard"):
                yield DashboardPane(id="dashboard-pane")
            with TabPane("2 New Run", id="tab-new-run"):
                yield RunBuilderPane(
                    results_dir=self.results_dir,
                    catalog=self.catalog,
                    on_submit=self._on_submit_job,
                    id="run-builder-pane",
                )
            with TabPane("3 Queue", id="tab-queue"):
                yield QueuePane(
                    db=self.db,
                    queue_manager=self.queue_manager,
                    id="queue-pane",
                )
            with TabPane("4 Results", id="tab-results"):
                yield ResultsPane(id="results-pane")
            with TabPane("5 Suites", id="tab-suites"):
                yield SuitesEndpointsPane(
                    catalog=self.catalog,
                    endpoint_store=self.endpoint_store,
                    on_select_suite=self._on_suite_picked,
                    on_select_endpoint=self._on_endpoint_picked,
                    id="suites-pane",
                )
        yield KeycapFooter(hardware=self.hardware, palette=self._palette)

    async def on_mount(self) -> None:
        for theme in ALL_THEMES:
            self.register_theme(theme)
        self.theme = self._initial_theme
        try:
            await self.queue_manager.start()
        except SchedulerLockError as exc:
            self.read_only = True
            self.read_only_reason = str(exc)
        self._apply_palette_to_views()
        if self.read_only:
            self._apply_read_only_mode()
        self.action_refresh()
        last_draft = self.prefs_store.get_last_draft()
        if last_draft:
            self.query_one("#run-builder-pane", RunBuilderPane).load_from_spec(
                last_draft
            )
        self._poll_timer = self.set_interval(1.0, self._poll_live)
        if self._owns_hardware:
            self._hw_timer = self.set_interval(8.0, self._refresh_hardware)

    def _apply_read_only_mode(self) -> None:
        """Disable queue mutations and show a clear notice in read-only mode."""
        self.query_one(TopBar).update_status(read_only=True)
        self.query_one("#run-builder-pane", RunBuilderPane).set_read_only(
            True, self.read_only_reason
        )
        self.query_one("#queue-pane", QueuePane).set_read_only(
            True, self.read_only_reason
        )
        self.notify(
            "Read-only inspect mode: another gbench-web or gbt instance "
            "owns this results-dir queue. Enqueue and cancel are disabled.",
            severity="warning",
            timeout=8.0,
        )

    async def on_unmount(self) -> None:
        for attr in ("_poll_timer", "_hw_timer"):
            timer = getattr(self, attr, None)
            if timer is not None:
                timer.stop()
        if not self.read_only:
            await self.queue_manager.stop()
        if self._owns_db:
            self.db.close()

    @work(thread=True, exclusive=True, group="hardware-probe")
    def _refresh_hardware(self) -> None:
        fresh = load_hardware()
        self.call_from_thread(self._apply_hardware, fresh)

    def _apply_hardware(self, fresh: Dict[str, Any]) -> None:
        if not self.is_running:
            return
        self.hardware = fresh
        try:
            self.query_one(TopBar).update_status(
                hardware_text=format_hardware_summary(self.hardware)
            )
            self.query_one(KeycapFooter).set_hardware(self.hardware)
            qpane = self.query_one("#queue-pane", QueuePane)
            active, queued = qpane.counts()
            self.query_one("#dashboard-pane", DashboardPane).refresh_data(
                catalog=self.catalog,
                hardware=self.hardware,
                runs=self.runs,
                endpoints=self.endpoint_store.load(),
                active_jobs=active,
                queued_jobs=queued,
                palette=self._palette,
            )
        except NoMatches:
            return

    def _apply_palette_to_views(self) -> None:
        p = self._palette
        self.query_one(TopBar).update_status(palette=p)
        self.query_one(KeycapFooter).set_palette(p)
        self.query_one("#run-builder-pane", RunBuilderPane).set_palette(p)
        self.query_one("#queue-pane", QueuePane).set_palette(p)
        self.query_one("#results-pane", ResultsPane).set_palette(p)
        self.query_one("#suites-pane", SuitesEndpointsPane).set_palette(p)

    def _poll_live(self) -> None:
        if not self.is_running:
            return
        try:
            qpane = self.query_one("#queue-pane", QueuePane)
            if not qpane.is_mounted:
                return
            qpane.refresh_queue()
            active, queued = qpane.counts()
            term_sig = qpane.terminal_signature()
            if (
                self._last_terminal_sig is not None
                and term_sig != self._last_terminal_sig
            ):
                self._last_terminal_sig = term_sig
                self._refresh_runs_views(active=active, queued=queued)
            else:
                self._last_terminal_sig = term_sig
                self.query_one(
                    "#dashboard-pane", DashboardPane
                ).update_queue_kpi(
                    active_jobs=active,
                    queued_jobs=queued,
                    palette=self._palette,
                )
        except NoMatches:
            return

    def _refresh_runs_views(self, *, active: int, queued: int) -> None:
        """Re-scan disk runs off the UI thread and refresh views."""
        self._scan_runs_worker(
            active=active, queued=queued, include_stores=False
        )

    @work(thread=True, exclusive=True, group="scan-runs")
    def _scan_runs_worker(
        self,
        *,
        active: int,
        queued: int,
        include_stores: bool = True,
    ) -> None:
        runs = scan_runs(self.results_dir, catalog=self.catalog)
        self.call_from_thread(
            self._apply_scanned_runs,
            runs,
            active=active,
            queued=queued,
            include_stores=include_stores,
        )

    def _apply_scanned_runs(
        self,
        runs: List[RunRecord],
        *,
        active: int,
        queued: int,
        include_stores: bool = True,
    ) -> None:
        if not self.is_running:
            return
        self.runs = runs
        try:
            endpoints = self.endpoint_store.load()
            self.query_one("#dashboard-pane", DashboardPane).refresh_data(
                catalog=self.catalog,
                hardware=self.hardware,
                runs=self.runs,
                endpoints=endpoints,
                active_jobs=active,
                queued_jobs=queued,
                palette=self._palette,
            )
            self.query_one("#results-pane", ResultsPane).set_runs(self.runs)
            if include_stores:
                rb = self.query_one("#run-builder-pane", RunBuilderPane)
                rb.set_endpoints(endpoints)
                rb.set_configs(self.config_store.load())
                self.query_one(
                    "#suites-pane", SuitesEndpointsPane
                ).refresh_endpoints()
        except NoMatches:
            return

    def sync_endpoints(self) -> None:
        """Push saved endpoints to New Run selector and Dashboard KPI."""
        if not self.is_running:
            return
        try:
            endpoints = self.endpoint_store.load()
            self.query_one("#run-builder-pane", RunBuilderPane).set_endpoints(
                endpoints
            )
            qpane = self.query_one("#queue-pane", QueuePane)
            active, queued = qpane.counts()
            self.query_one("#dashboard-pane", DashboardPane).refresh_data(
                catalog=self.catalog,
                hardware=self.hardware,
                runs=self.runs,
                endpoints=endpoints,
                active_jobs=active,
                queued_jobs=queued,
                palette=self._palette,
            )
        except NoMatches:
            return

    def edit_run_in_new_run(self, run: RunRecord) -> None:
        """Load a run into New Run using exact queue JobSpec if available."""
        spec_data: Optional[Dict[str, Any]] = None
        for job in self.db.list_jobs(limit=200):
            if str(job.get("run_id") or "") == run.run_id and isinstance(
                job.get("spec"), dict
            ):
                spec_data = dict(job["spec"])
                break
        if spec_data is None:
            spec_data = spec_dict_from_run(run)
        self.load_spec_in_new_run(
            spec_data, source_label=f"run {run.run_id}"
        )

    def load_spec_in_new_run(
        self, spec_data: Dict[str, Any], *, source_label: str = ""
    ) -> None:
        """Populate New Run from a job spec or run metadata and switch tabs."""
        self.query_one("#run-builder-pane", RunBuilderPane).load_from_spec(
            spec_data
        )
        self.action_switch_tab("tab-new-run")
        suffix = f" from {source_label}" if source_label else ""
        self.notify(f"Loaded configuration{suffix} into New Run", timeout=2.2)

    def remember_draft(self, draft: Dict[str, Any]) -> None:
        """Persist the latest New Run form state across restarts."""
        self.prefs_store.set_last_draft(draft)

    def save_run_config(self, name: str, draft: Dict[str, Any]) -> None:
        """Save a named reusable run configuration and remember it."""
        configs = self.config_store.upsert(SavedConfig(name=name, spec=draft))
        self.prefs_store.set_last_draft(draft)
        self.query_one("#run-builder-pane", RunBuilderPane).set_configs(
            configs, selected_name=name
        )
        self.notify(f"Saved config '{name}'", timeout=2.0)

    def delete_run_config(self, name: str) -> None:
        """Delete a named saved run configuration."""
        configs = self.config_store.remove(name)
        self.query_one("#run-builder-pane", RunBuilderPane).set_configs(
            configs
        )
        self.notify(f"Deleted config '{name}'", timeout=2.0)

    def save_endpoint_quick(self, entry: EndpointEntry) -> None:
        """Save an endpoint directly from New Run and sync all views."""
        self.endpoint_store.upsert(entry)
        self.sync_endpoints()
        self.query_one(
            "#suites-pane", SuitesEndpointsPane
        ).refresh_endpoints()
        self.notify(f"Saved endpoint '{entry.name}'", timeout=2.0)

    def open_run_in_results(self, run_id: str) -> None:
        """Jump from Dashboard straight to a specific run in Results."""
        rpane = self.query_one("#results-pane", ResultsPane)
        rpane.select_run(run_id, clear_compare=True)
        self.action_switch_tab("tab-results")
        self.call_after_refresh(self._focus_results_table)

    def compare_latest_runs(self) -> None:
        """Compare the two most recent runs side-by-side in Results."""
        if len(self.runs) < 2:
            self.notify(
                "Need at least 2 recorded runs to compare.",
                severity="warning",
            )
            return
        rpane = self.query_one("#results-pane", ResultsPane)
        rpane.compare_pair(self.runs[0].run_id, self.runs[1].run_id)
        self.action_switch_tab("tab-results")

    def _focus_results_table(self) -> None:
        if not self.is_running:
            return
        try:
            self.query_one("#res-runs-table").focus()
        except NoMatches:
            return

    def _zoom_targets(self, tab_id: str) -> List[str]:
        mapping: Dict[str, List[str]] = {
            "tab-dashboard": ["#dash-right-col"],
            "tab-new-run": ["#rb-config-card", "#rb-preview-card"],
            "tab-queue": ["#q-queue-panel", "#q-status-card"],
            "tab-results": ["#res-runs-panel"],
            "tab-suites": ["#suites-right-col"],
        }
        return mapping.get(tab_id, [])

    def _clear_zoom(self) -> None:
        if self._zoomed_tab is None:
            return
        for sel in self._zoom_targets(self._zoomed_tab):
            try:
                self.query_one(sel).remove_class("zoom-hidden")
            except NoMatches:
                pass
        self._zoomed_tab = None

    def action_unzoom(self) -> None:
        if self._zoomed_tab is not None:
            self._clear_zoom()
            self.notify("Restored split layout", timeout=1.4)

    def action_toggle_zoom(self) -> None:
        if isinstance(self.focused, Input):
            return
        tabs = self.query_one("#main-tabs", TabbedContent)
        active = str(tabs.active or "")
        if self._zoomed_tab == active:
            self._clear_zoom()
            self.notify("Restored split layout", timeout=1.4)
            return
        self._clear_zoom()
        targets = self._zoom_targets(active)
        if not targets:
            return
        for sel in targets:
            try:
                self.query_one(sel).add_class("zoom-hidden")
            except NoMatches:
                pass
        self._zoomed_tab = active
        self.notify("Zoomed active panel (f / Esc to restore)", timeout=1.8)

    def action_focus_search(self) -> None:
        if isinstance(self.focused, Input):
            return
        tabs = self.query_one("#main-tabs", TabbedContent)
        active = str(tabs.active or "")
        search_map = {
            "tab-new-run": "#rb-suite-filter",
            "tab-queue": "#q-log-filter",
            "tab-results": "#res-search",
            "tab-suites": "#suite-search",
        }
        sel = search_map.get(active)
        if sel is None:
            self.action_open_palette()
            return
        try:
            self.query_one(sel, Input).focus()
        except NoMatches:
            return

    def action_open_palette(self) -> None:
        n_suites = int(
            self.catalog.get("total_suites_count")
            or len(self.catalog.get("suites") or [])
        )
        suites_label = (
            f"Suites: {n_suites} canonical evals & endpoints"
            if n_suites > 0
            else "Suites: canonical evals & endpoints"
        )
        items: List[Tuple[str, str, str]] = [
            ("action", "new_run", "New Run: configure canonical benchmark"),
            ("action", "queue", "Live Queue: jobs, progress & logs"),
            ("action", "results", "Results: scores & comparison"),
            ("action", "suites", suites_label),
            ("action", "dashboard", "Dashboard: live runs overview"),
            (
                "action",
                "compare_latest",
                "Compare Latest 2 Runs side-by-side",
            ),
            ("action", "toggle_theme", "Toggle Theme (Dark / Light)"),
            ("action", "toggle_zoom", "Toggle Panel Zoom (f)"),
            ("action", "refresh", "Refresh runs, queue & host/Docker"),
        ]
        for cfg in self.config_store.load():
            mode = str(cfg.spec.get("mode") or "evals")
            models = cfg.spec.get("models") or []
            m_txt = (
                f" · {models[0]}"
                if isinstance(models, list) and models
                else ""
            )
            items.append(("config", cfg.name, f"{cfg.name} ({mode}){m_txt}"))
        for ep in self.endpoint_store.load():
            items.append(
                (
                    "endpoint",
                    ep.name,
                    f"{ep.name} ({ep.url})"
                    + (f" · {ep.default_model}" if ep.default_model else ""),
                )
            )
        for run in self.runs[:20]:
            models = ", ".join(run.models[:2]) or "-"
            items.append(
                (
                    "run",
                    run.run_id,
                    f"{run.run_id} ({run.mode} · {run.status}) {models}",
                )
            )
        for suite in self.catalog.get("suites") or []:
            sname = str(suite.get("name") or "")
            if sname:
                pillar = str(suite.get("pillar") or "")
                items.append(("suite", sname, f"{sname}: {pillar}"))
        self.push_screen(
            CommandPaletteModal(items),
            callback=self._handle_palette_result,
        )

    def _handle_palette_result(
        self, result: Optional[Tuple[str, str]]
    ) -> None:
        if not result:
            return
        kind, value = result
        if kind == "action":
            if value == "new_run":
                self.action_switch_tab("tab-new-run")
            elif value == "queue":
                self.action_switch_tab("tab-queue")
            elif value == "results":
                self.action_switch_tab("tab-results")
            elif value == "suites":
                self.action_switch_tab("tab-suites")
            elif value == "dashboard":
                self.action_switch_tab("tab-dashboard")
            elif value == "compare_latest":
                self.compare_latest_runs()
            elif value == "toggle_theme":
                self.action_toggle_theme()
            elif value == "toggle_zoom":
                self.action_toggle_zoom()
            elif value == "refresh":
                self.action_refresh()
        elif kind == "suite":
            self._on_suite_picked(value)
        elif kind == "run":
            self.open_run_in_results(value)
        elif kind == "config":
            self.query_one(
                "#run-builder-pane", RunBuilderPane
            ).apply_saved_config(value)
            self.action_switch_tab("tab-new-run")
            self.notify(f"Loaded config '{value}'", timeout=1.8)
        elif kind == "endpoint":
            ep = next(
                (e for e in self.endpoint_store.load() if e.name == value),
                None,
            )
            if ep is not None:
                self._on_endpoint_picked(ep)

    def action_switch_tab(self, tab_id: str) -> None:
        self._clear_zoom()
        self.set_focus(None)
        tabs = self.query_one("#main-tabs", TabbedContent)
        tabs.active = tab_id
        self.call_after_refresh(self._activate_tab_safely, tab_id)

    def _activate_tab_safely(self, tab_id: str) -> None:
        if not self.is_running:
            return
        try:
            tabs = self.query_one("#main-tabs", TabbedContent)
            if tabs.active != tab_id:
                tabs.active = tab_id
        except NoMatches:
            return

    def action_toggle_theme(self) -> None:
        spec = cycle_theme(self.theme, step=1)
        self._palette = spec
        self.theme = spec.theme.name
        self.prefs_store.set_theme(spec.key)
        self._apply_palette_to_views()
        self.action_refresh()
        self.notify(f"Theme: {spec.label}", timeout=1.8)

    def action_refresh(self) -> None:
        if self._owns_hardware:
            self._refresh_hardware()
        qpane = self.query_one("#queue-pane", QueuePane)
        qpane.refresh_queue()
        self._last_terminal_sig = qpane.terminal_signature()
        active, queued = qpane.counts()
        self._scan_runs_worker(
            active=active, queued=queued, include_stores=True
        )

    def _on_suite_picked(self, suite_name: str) -> None:
        self.query_one("#run-builder-pane", RunBuilderPane).add_suite(
            suite_name
        )
        self.action_switch_tab("tab-new-run")
        self.notify(f"Added suite '{suite_name}' to New Run", timeout=2.0)

    def _on_endpoint_picked(self, endpoint: Any) -> None:
        self.query_one("#run-builder-pane", RunBuilderPane).apply_endpoint(
            endpoint
        )
        self.action_switch_tab("tab-new-run")
        self.notify(
            f"Applied endpoint '{endpoint.name}' to New Run", timeout=2.0
        )

    def _on_submit_job(self, spec: JobSpec) -> None:
        if self.read_only:
            self.notify(
                "Read-only inspect mode: another instance owns this queue.",
                severity="warning",
            )
            return
        self._enqueue_worker(spec)

    @work(exclusive=False)
    async def _enqueue_worker(self, spec: JobSpec) -> None:
        if self.read_only:
            return
        job = await self.queue_manager.enqueue(spec)
        qpane = self.query_one("#queue-pane", QueuePane)
        qpane.refresh_queue()
        qpane.select_job(str(job["id"]))
        self.action_switch_tab("tab-queue")
        self.notify(
            f"Queued {spec.mode} job {str(job['id'])[:8]}",
            timeout=2.5,
        )

    def action_show_help(self) -> None:
        self.push_screen(HelpModal())

    def action_quit_app(self) -> None:
        if self.read_only:
            self.exit(0)
            return
        active = 0
        try:
            active, _ = self.query_one("#queue-pane", QueuePane).counts()
        except NoMatches:
            active = 0
        if active > 0:
            noun = "job is" if active == 1 else "jobs are"
            self.push_screen(
                ConfirmModal(
                    title="Quit with active jobs?",
                    message=(
                        f"{active} benchmark {noun} currently running.\n"
                        "Quitting will stop and cancel active subprocesses."
                    ),
                    confirm_label="Quit & Cancel Jobs",
                ),
                callback=self._on_quit_confirmed,
            )
            return
        self.exit(0)

    def _on_quit_confirmed(self, confirmed: Optional[bool]) -> None:
        if confirmed:
            self.exit(0)


def run_tui(
    *,
    results_dir: Path = Path("results"),
    config_dir: Optional[Path] = None,
    theme: Optional[str] = None,
) -> int:
    """Start the interactive Textual application and return exit code."""
    app = GbenchTuiApp(
        results_dir=results_dir,
        config_dir=config_dir,
        initial_theme=theme,
    )
    result = app.run()
    return int(result) if isinstance(result, int) else 0
