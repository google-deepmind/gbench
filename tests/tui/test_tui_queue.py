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
"""Headless Textual pilot tests for the Live Queue & redacted logs view."""

from __future__ import annotations

import asyncio
import sys

import pytest

pytest.importorskip("textual")

from textual.widgets import DataTable, Input, RichLog  # noqa: E402

from gbench.tui.app import GbenchTuiApp  # noqa: E402
from gbench.web.db import JobDatabase  # noqa: E402
from gbench.web.queue_manager import QueueManager  # noqa: E402


@pytest.mark.asyncio
async def test_submit_job_runs_in_queue_and_streams_logs(
    tmp_path, monkeypatch, fake_catalog, fake_hardware
):
    secret = "sk-test-secret-value-99999"
    monkeypatch.setenv("OPENAI_API_KEY", secret)
    fake_runner = tmp_path / "fake_gbench.py"
    fake_runner.write_text(
        "import sys\n"
        "print('Running gsm8k eval stub', flush=True)\n"
        f"print('Authorization: Bearer {secret}', flush=True)\n",
        encoding="utf-8",
    )

    results_dir = tmp_path / "results"
    cfg_dir = tmp_path / "cfg"
    cfg_dir.mkdir(parents=True)
    db = JobDatabase(cfg_dir / "queue.sqlite3")
    qm = QueueManager(
        db=db,
        results_dir=results_dir,
        process_cmd_prefix=[sys.executable, str(fake_runner)],
    )

    app = GbenchTuiApp(
        results_dir=results_dir,
        config_dir=cfg_dir,
        catalog=fake_catalog,
        hardware=fake_hardware,
        db=db,
        queue_manager=qm,
    )
    try:
        async with app.run_test(size=(130, 40)) as pilot:
            await pilot.press("2")
            await pilot.pause()
            app.query_one("#rb-models", Input).value = "google/gemma-3-27b-it"
            app.query_one("#rb-endpoint", Input).value = (
                "http://127.0.0.1:8000/v1"
            )
            app.query_one("#rb-tokenizer", Input).value = (
                "google/gemma-3-27b-it"
            )
            await pilot.pause()

            await pilot.click("#btn-rb-submit")
            for _ in range(30):
                await asyncio.sleep(0.1)
                await pilot.pause()
                jobs = db.list_jobs()
                if jobs and jobs[0]["status"] == "succeeded":
                    break

            jobs = db.list_jobs()
            assert len(jobs) == 1
            assert jobs[0]["status"] == "succeeded"

            app.action_refresh()
            await pilot.pause()
            qtable = app.query_one("#queue-table", DataTable)
            assert qtable.row_count == 1

            logs = qm.get_logs(jobs[0]["id"])
            joined = "\n".join(logs)
            assert "Running gsm8k eval stub" in joined
            assert secret not in joined
            assert "[REDACTED]" in joined

            log_widget = app.query_one("#q-log-view", RichLog)
            assert len(log_widget.lines) >= 1

            # Finished job disables Cancel; Pause/Resume updates label cleanly
            await pilot.press("3")
            await pilot.pause()
            assert app.query_one("#btn-q-cancel").disabled is True
            pause_btn = app.query_one("#btn-q-pause")
            pause_btn.press()
            await pilot.pause(0.1)
            assert str(pause_btn.label) == "Resume Queue"
            pause_btn.press()
            await pilot.pause(0.1)
            assert str(pause_btn.label) == "Pause Queue"

            # Log filter + Errors Only toggle filter visible lines
            total_lines = len(log_widget.lines)
            expected_gsm8k = sum(1 for ln in logs if "gsm8k" in ln.lower())
            assert expected_gsm8k >= 1
            app.query_one("#q-log-filter", Input).value = "gsm8k"
            await pilot.pause()
            assert len(log_widget.lines) == expected_gsm8k
            assert len(log_widget.lines) < total_lines
            assert all(
                "gsm8k" in line.text.lower() for line in log_widget.lines
            )
            app.query_one("#btn-q-errors-only").press()
            await pilot.pause()
            assert len(log_widget.lines) == 0
            app.query_one("#btn-q-errors-only").press()
            app.query_one("#q-log-filter", Input).value = ""
            await pilot.pause()
            assert len(log_widget.lines) == total_lines

            # Edit in New Run loads job spec into Tab 2
            app.query_one("#btn-q-edit").press()
            await pilot.pause(0.2)
            assert app.query_one("#rb-models", Input).value == (
                "google/gemma-3-27b-it"
            )

            # Re-run (Clone) enqueues a fresh second job
            await pilot.press("3")
            await pilot.pause()
            app.query_one("#btn-q-clone").press()
            for _ in range(30):
                await asyncio.sleep(0.1)
                await pilot.pause()
                if len(db.list_jobs()) >= 2:
                    break
            assert len(db.list_jobs()) == 2
    finally:
        db.close()
