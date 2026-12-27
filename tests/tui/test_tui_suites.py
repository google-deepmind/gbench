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
"""Headless Textual pilot tests for Suites Explorer & Endpoints manager."""

from __future__ import annotations

import pytest

pytest.importorskip("textual")

from textual.widgets import DataTable, Input  # noqa: E402

from gbench.tui.app import GbenchTuiApp  # noqa: E402


@pytest.mark.asyncio
async def test_suites_filter_and_endpoint_crud(
    tmp_path, fake_catalog, fake_hardware
):
    app = GbenchTuiApp(
        results_dir=tmp_path / "results",
        config_dir=tmp_path / "cfg",
        catalog=fake_catalog,
        hardware=fake_hardware,
    )
    async with app.run_test(size=(130, 40)) as pilot:
        await pilot.press("5")
        await pilot.pause()

        suites_table = app.query_one("#suites-table", DataTable)
        assert suites_table.row_count == 2
        col_labels = [str(c.label) for c in suites_table.columns.values()]
        assert "Metric" in col_labels

        # Filter to only aime
        search = app.query_one("#suite-search", Input)
        search.value = "docker"
        await pilot.pause()
        assert suites_table.row_count == 1

        # Invalid endpoint URL is rejected before saving
        app.query_one("#ep-name", Input).value = "bad-ep"
        app.query_one("#ep-url", Input).value = "http://169.254.169.254/v1"
        app.query_one("#btn-ep-save").press()
        await pilot.pause()
        assert app.endpoint_store.load() == []

        # Save a valid endpoint
        app.query_one("#ep-name", Input).value = "local"
        app.query_one("#ep-url", Input).value = "http://127.0.0.1:8000/v1"
        app.query_one("#ep-key-env", Input).value = "VLLM_KEY"
        app.query_one("#btn-ep-save").press()
        await pilot.pause()

        ep_table = app.query_one("#endpoints-table", DataTable)
        ep_cols = [str(c.label) for c in ep_table.columns.values()]
        assert "Probe Key" in ep_cols
        assert ep_table.row_count == 1
        saved = app.endpoint_store.load()
        assert len(saved) == 1
        assert saved[0].name == "local"

        # Delete the endpoint
        app.query_one("#btn-ep-del").press()
        await pilot.pause()
        assert ep_table.row_count == 0
