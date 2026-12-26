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
"""Headless Textual pilot tests for Results browser and Compare view."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

pytest.importorskip("textual")

from textual.widgets import DataTable, Static  # noqa: E402

from gbench.tui.app import GbenchTuiApp  # noqa: E402
from gbench.tui.views.results import ResultsPane  # noqa: E402
from gbench.tui.widgets import TraceModal  # noqa: E402


def _seed(results_dir: Path, run_id: str, model: str, acc: float) -> None:
    d = results_dir / run_id
    d.mkdir(parents=True, exist_ok=True)
    (d / "summary.json").write_text(
        json.dumps(
            {
                "timestamp": run_id,
                "total_configurations": 1,
                "successful_configurations": 1,
                "failed_configurations": 0,
                "models": [
                    {
                        "benchmark_type": "eval",
                        "eval_name": "gsm8k",
                        "model_short": model,
                        "status": "success",
                        "accuracy": acc,
                        "total_questions": 100,
                        "correct_answers": int(acc),
                    }
                ],
                "failures": [],
            }
        ),
        encoding="utf-8",
    )


@pytest.mark.asyncio
async def test_results_inspect_and_side_by_side_compare(
    tmp_path, fake_catalog, fake_hardware
):
    results_dir = tmp_path / "results"
    _seed(results_dir, "run-1", "gemma-a", 80.0)
    _seed(results_dir, "run-2", "gemma-b", 86.5)

    app = GbenchTuiApp(
        results_dir=results_dir,
        config_dir=tmp_path / "cfg",
        catalog=fake_catalog,
        hardware=fake_hardware,
    )
    async with app.run_test(size=(130, 40)) as pilot:
        await pilot.press("4")
        await pilot.pause()

        runs_table = app.query_one("#res-runs-table", DataTable)
        scores_table = app.query_one("#res-scores-table", DataTable)
        assert runs_table.row_count == 2
        assert scores_table.row_count == 1

        # Pin both runs for comparison
        pane = app.query_one("#results-pane", ResultsPane)
        btn = app.query_one("#btn-res-compare")
        pane._selected_id = "run-1"
        btn.press()
        await pilot.pause()
        pane._selected_id = "run-2"
        btn.press()
        await pilot.pause()

        title = str(app.query_one("#res-detail-title", Static).render())
        assert "Comparison (2 runs)" in title
        assert len(scores_table.columns) == 5  # Suite, Metric, r1, r2, Delta

        # Clear compare returns to single-run detail
        await pilot.click("#btn-res-clear")
        await pilot.pause()
        title = str(app.query_one("#res-detail-title", Static).render())
        assert title == "Run Detail"

        # Keyboard shortcuts: `c` / `space` toggle compare, `x` clears
        runs_table.focus()
        await pilot.pause()
        await pilot.press("c")
        await pilot.press("down")
        await pilot.press("space")
        await pilot.pause()
        assert "Comparison (2 runs)" in str(
            app.query_one("#res-detail-title", Static).render()
        )
        await pilot.press("x")
        await pilot.pause()
        assert str(app.query_one("#res-detail-title", Static).render()) == (
            "Run Detail"
        )

        # Enter on score row opens TraceModal
        scores_table.focus()
        await pilot.press("enter")
        await pilot.pause()
        assert isinstance(app.screen, TraceModal)
        await pilot.press("escape")
        await pilot.pause()
        assert not isinstance(app.screen, TraceModal)

        # Copy Markdown & Edit in New Run work on single run
        copied: list[str] = []
        app.copy_to_clipboard = lambda text: copied.append(text)
        app.query_one("#btn-res-copy-md").press()
        await pilot.pause()
        assert copied and "### gBench Run" in copied[-1]

        app.query_one("#btn-res-edit").press()
        await pilot.pause(0.2)
        assert app.query_one("#rb-models").value in ("gemma-a", "gemma-b")
        await pilot.press("4")
        await pilot.pause()

        # Delete selected run via `d` + confirmation modal
        runs_table.focus()
        await pilot.pause()
        await pilot.press("d")
        await pilot.pause()
        await pilot.click("#confirm-yes")
        await pilot.pause()
        assert runs_table.row_count == 1
