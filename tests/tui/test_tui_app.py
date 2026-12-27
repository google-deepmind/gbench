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
"""Headless Textual pilot tests for `GbenchTuiApp` shell & Dashboard."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

pytest.importorskip("textual")

from textual.widgets import DataTable, TabbedContent  # noqa: E402

from gbench.tui.app import GbenchTuiApp  # noqa: E402
from gbench.tui.theme import GBENCH_DARK, GBENCH_LIGHT  # noqa: E402
from gbench.tui.widgets import (  # noqa: E402
    CommandPaletteModal,
    ConfirmModal,
    HelpModal,
)

FAKE_CATALOG = {
    "pillars": [
        {
            "id": "pillar_1",
            "title": "1. MATHEMATICS & PROOFS",
            "label": "MATHEMATICS & PROOFS",
            "suites": ["gsm8k", "aime"],
        }
    ],
    "suites": [
        {
            "name": "gsm8k",
            "pillar": "MATHEMATICS & PROOFS",
            "named_only": False,
            "tool_calling": False,
            "requires_image": False,
            "sandboxed": False,
            "per_task_network": False,
            "categories": [],
            "license_id": "mit",
            "license_tier": "permissive",
            "gated": False,
        },
        {
            "name": "aime",
            "pillar": "MATHEMATICS & PROOFS",
            "named_only": False,
            "tool_calling": False,
            "requires_image": True,
            "sandboxed": True,
            "per_task_network": False,
            "categories": [],
            "license_id": "apache-2.0",
            "license_tier": "permissive",
            "gated": False,
        },
    ],
    "total_suites_count": 2,
    "golden_tasks": [{"id": "t1", "title": "Task 1"}],
    "campaigns": {},
    "presets": ["quick", "default"],
    "datasets": ["random", "custom", "hf"],
}

FAKE_HARDWARE = {
    "gpus": 1,
    "gpu_model": "NVIDIA H100",
    "cpu_cores": 16,
    "ram_total_gb": 128.0,
    "docker": True,
}


def _seed_run(results_dir: Path, name: str = "12-20-120000") -> None:
    run_dir = results_dir / name
    run_dir.mkdir(parents=True)
    (run_dir / "summary.json").write_text(
        json.dumps(
            {
                "timestamp": name,
                "total_configurations": 1,
                "successful_configurations": 1,
                "failed_configurations": 0,
                "models": [
                    {
                        "benchmark_type": "eval",
                        "eval_name": "gsm8k",
                        "model_short": "gemma-3-27b",
                        "status": "success",
                        "accuracy": 88.2,
                    }
                ],
                "failures": [],
            }
        ),
        encoding="utf-8",
    )


@pytest.mark.asyncio
async def test_app_dashboard_navigation_theme_and_help(tmp_path):
    results_dir = tmp_path / "results"
    _seed_run(results_dir, "12-20-120000")
    _seed_run(results_dir, "12-20-130000")
    app = GbenchTuiApp(
        results_dir=results_dir,
        config_dir=tmp_path / "cfg",
        initial_theme="dark",
        catalog=FAKE_CATALOG,
        hardware=FAKE_HARDWARE,
    )
    async with app.run_test(size=(120, 36)) as pilot:
        await pilot.pause()
        assert app.theme == GBENCH_DARK.name

        table = app.query_one("#dash-runs-table", DataTable)
        assert table.row_count == 2

        # Cursor position survives live polling and Enter opens run in Results
        table.focus()
        await pilot.press("down")
        await pilot.pause()
        assert table.cursor_row == 1
        app._poll_live()
        await pilot.pause()
        assert table.cursor_row == 1

        await pilot.press("enter")
        await pilot.pause(0.3)
        assert app.query_one("#main-tabs", TabbedContent).active == (
            "tab-results"
        )
        await pilot.press("1")
        await pilot.pause()

        # Toggle theme (2 themes: dark <-> light)
        await pilot.press("t")
        assert app.theme == GBENCH_LIGHT.name
        await pilot.press("t")
        assert app.theme == GBENCH_DARK.name

        # Clicking Browse Suites switches cleanly and does not snap back
        await pilot.click("#dash-suites")
        await pilot.pause(0.3)
        assert app.query_one("#main-tabs", TabbedContent).active == (
            "tab-suites"
        )
        await pilot.press("1")
        assert app.query_one("#main-tabs", TabbedContent).active == (
            "tab-dashboard"
        )

        # Live hardware/Docker refresh updates TopBar & Dashboard
        updated_hw = dict(FAKE_HARDWARE, docker=False)
        app._apply_hardware(updated_hw)
        await pilot.pause()
        assert app.hardware["docker"] is False

        # Open and dismiss Help modal
        await pilot.press("?")
        assert isinstance(app.screen, HelpModal)
        await pilot.press("escape")
        assert not isinstance(app.screen, HelpModal)

        # Panel Zoom (`f`) hides secondary pane and `escape` restores it
        await pilot.press("3")
        await pilot.pause()
        await pilot.press("f")
        await pilot.pause()
        assert app.query_one("#q-queue-panel").has_class("zoom-hidden")
        await pilot.press("escape")
        await pilot.pause()
        assert not app.query_one("#q-queue-panel").has_class("zoom-hidden")

        # `/` focuses active view's search input
        await pilot.press("4")
        await pilot.pause()
        await pilot.press("/")
        await pilot.pause()
        assert app.focused is app.query_one("#res-search")

        # Command Palette (`ctrl+k`) opens even from a focused Input
        await pilot.press("ctrl+k")
        await pilot.pause()
        assert isinstance(app.screen, CommandPaletteModal)
        await pilot.press("escape")
        await pilot.pause()
        assert not isinstance(app.screen, CommandPaletteModal)

        # Persisted theme is restored on next startup when initial_theme=None
        app.set_focus(None)
        await pilot.press("1")
        await pilot.pause()
        await pilot.press("t")
        assert app.theme == GBENCH_LIGHT.name

    app2 = GbenchTuiApp(
        results_dir=results_dir,
        config_dir=tmp_path / "cfg",
        catalog=FAKE_CATALOG,
        hardware=FAKE_HARDWARE,
    )
    async with app2.run_test(size=(120, 36)) as pilot:
        await pilot.pause()
        assert app2.theme == GBENCH_LIGHT.name

        # Auto-refresh picks up new disk run when a job completes in poll
        _seed_run(results_dir, "12-20-140000")
        qpane = app2.query_one("#queue-pane")
        app2._last_terminal_sig = ()
        qpane.terminal_signature = lambda: (("job-new", "succeeded"),)
        app2._poll_live()
        await pilot.pause()
        assert len(app2.runs) == 3
        assert app2.query_one("#dash-runs-table", DataTable).row_count == 3


@pytest.mark.asyncio
async def test_quit_confirms_when_jobs_active_and_shares_web_db(tmp_path):
    results_dir = tmp_path / "results"
    app = GbenchTuiApp(
        results_dir=results_dir,
        config_dir=tmp_path / "cfg",
        catalog=FAKE_CATALOG,
        hardware=FAKE_HARDWARE,
    )
    assert app.db.db_path == results_dir / ".gbench_web.sqlite3"

    async with app.run_test(size=(120, 36)) as pilot:
        await pilot.pause()
        qpane = app.query_one("#queue-pane")
        qpane.counts = lambda: (1, 0)

        # Pressing `q` with an active job opens ConfirmModal instead of exiting
        await pilot.press("q")
        await pilot.pause()
        assert isinstance(app.screen, ConfirmModal)
        assert app.is_running is True

        # Cancel keeps app running
        await pilot.click("#confirm-no")
        await pilot.pause()
        assert not isinstance(app.screen, ConfirmModal)
        assert app.is_running is True

        # Confirming exits cleanly
        await pilot.press("q")
        await pilot.pause()
        assert isinstance(app.screen, ConfirmModal)
        await pilot.click("#confirm-yes")
        await pilot.pause()
