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


def _write_real_compare_run(
    run_dir: Path,
    *,
    model_short: str,
    suites: dict[str, tuple[int, int]],
) -> None:
    """Create real canonical eval_*.json + metadata.json + summary.json."""
    run_dir.mkdir(parents=True, exist_ok=True)
    summary_models = []
    conditions = []
    for suite_name, (n_total, n_correct) in suites.items():
        traces = [
            {
                "global_idx": i,
                "sample_key": f"{suite_name}:{i}",
                "attempt_idx": 0,
                "is_correct": i < n_correct,
                "scored": True,
            }
            for i in range(n_total)
        ]
        acc = round(100.0 * n_correct / n_total, 2) if n_total else 0.0
        eval_payload = {
            "eval_name": suite_name,
            "model_name": f"org/{model_short}",
            "model_short": model_short,
            "format": "remote",
            "status": "success",
            "accuracy": acc,
            "total_questions": n_total,
            "correct_answers": n_correct,
            "sample_traces": traces,
            "run_shape": {"limit": None, "thinking": False, "attempts": 1},
            "canonical_sync": {"synced": "2026-01-01"},
            "scaffold_id": f"scaf-{suite_name}",
            "gbench": {"commit": "abc1234"},
        }
        (run_dir / f"eval_{suite_name}_{model_short}_remote.json").write_text(
            json.dumps(eval_payload),
            encoding="utf-8",
        )
        summary_models.append(
            {
                "benchmark_type": "eval",
                "eval_name": suite_name,
                "model_short": model_short,
                "format": "remote",
                "status": "success",
                "accuracy": acc,
                "total_questions": n_total,
                "correct_answers": n_correct,
            }
        )
        conditions.append(
            {
                "pillar": "evals",
                "model": f"org/{model_short}",
                "model_short": model_short,
                "format": "remote",
                "scaffold_id": f"scaf-{suite_name}",
            }
        )
    (run_dir / "metadata.json").write_text(
        json.dumps({"benchmark_mode": "evals", "conditions": conditions}),
        encoding="utf-8",
    )
    (run_dir / "summary.json").write_text(
        json.dumps(
            {
                "total_configurations": len(summary_models),
                "successful_configurations": len(summary_models),
                "failed_configurations": 0,
                "models": summary_models,
            }
        ),
        encoding="utf-8",
    )


@pytest.mark.asyncio
async def test_real_gbench_compare_verdicts_colors_and_refused_reason(
    tmp_path, fake_catalog, fake_hardware
):
    from gbench.compare import A_HIGHER, B_HIGHER

    results_dir = tmp_path / "results"
    _write_real_compare_run(
        results_dir / "12-20-100000",
        model_short="model-a",
        suites={"gsm8k": (30, 10), "mmlu": (30, 28), "aime": (10, 8)},
    )
    _write_real_compare_run(
        results_dir / "12-20-110000",
        model_short="model-b",
        suites={"gsm8k": (30, 29), "mmlu": (30, 8), "aime": (8, 6)},
    )

    app = GbenchTuiApp(
        results_dir=results_dir,
        config_dir=tmp_path / "cfg",
        catalog=fake_catalog,
        hardware=fake_hardware,
    )
    async with app.run_test(size=(140, 40)) as pilot:
        await pilot.pause(0.2)
        await pilot.press("4")
        await pilot.pause()

        pane = app.query_one("#results-pane", ResultsPane)
        pane.compare_pair("12-20-100000", "12-20-110000")
        await pilot.pause(0.4)

        assert pane._active_stat_map
        gsm_entry = pane._active_stat_map[("gsm8k", "", "")]
        mmlu_entry = pane._active_stat_map[("mmlu", "", "")]
        aime_entry = pane._active_stat_map[("aime", "", "")]
        assert gsm_entry["verdict"] == B_HIGHER
        assert mmlu_entry["verdict"] == A_HIGHER
        assert aime_entry["comparable"] is False
        assert "reason" in aime_entry and aime_entry["reason"]

        # Verify colors: B higher -> good, A higher -> bad (regression)
        b_cell = ResultsPane._verdict_cell(
            gsm_entry, good="#00ff00", bad="#ff0000", warn="#ffff00",
            muted="#888888", lower_is_better=False,
        )
        a_cell = ResultsPane._verdict_cell(
            mmlu_entry, good="#00ff00", bad="#ff0000", warn="#ffff00",
            muted="#888888", lower_is_better=False,
        )
        assert b_cell.style.color.name == "#00ff00"
        assert a_cell.style.color.name == "#ff0000"

        # Lower-is-better inverts verdict colors
        b_lib = ResultsPane._verdict_cell(
            gsm_entry, good="#00ff00", bad="#ff0000", warn="#ffff00",
            muted="#888888", lower_is_better=True,
        )
        a_lib = ResultsPane._verdict_cell(
            mmlu_entry, good="#00ff00", bad="#ff0000", warn="#ffff00",
            muted="#888888", lower_is_better=True,
        )
        assert b_lib.style.color.name == "#ff0000"
        assert a_lib.style.color.name == "#00ff00"

        # Highlighting the refused suite row displays the real `reason`
        aime_idx = next(
            i for i, r in enumerate(pane._active_compare_rows)
            if r.suite == "aime"
        )
        pane._update_compare_meta(aime_idx)
        meta_txt = str(app.query_one("#res-meta", Static).render())
        assert "refused" in meta_txt
        assert "not in run B" in meta_txt


@pytest.mark.asyncio
async def test_multimodel_comparison_and_lower_is_better_metrics(
    tmp_path, fake_hardware
):
    from gbench.tui.data import compare_runs, scan_runs
    from gbench.tui.fx import delta_cell, score_color

    cat = {
        "pillars": [],
        "suites": [
            {
                "name": "librispeech_wer",
                "pillar": "AUDIO & SPEECH UNDERSTANDING",
                "canonical_sync": {"method": "Word Error Rate (WER)"},
            },
            {
                "name": "gsm8k",
                "pillar": "MATHEMATICS & PROOFS",
                "canonical_sync": {"method": "Exact match accuracy"},
            },
        ],
        "pt_suites": [],
        "safety_suites": [],
        "audio_suites": ["librispeech_wer"],
        "golden_tasks": [],
        "total_suites_count": 2,
    }
    results_dir = tmp_path / "results"
    for run_id, scores in (
        (
            "12-21-100000",
            [
                ("librispeech_wer", "model-x", 12.0),
                ("librispeech_wer", "model-y", 8.0),
                ("gsm8k", "model-x", 70.0),
                ("gsm8k", "model-y", 82.0),
            ],
        ),
        (
            "12-21-110000",
            [
                ("librispeech_wer", "model-x", 7.0),
                ("librispeech_wer", "model-y", 14.0),
                ("gsm8k", "model-x", 75.0),
                ("gsm8k", "model-y", 80.0),
            ],
        ),
    ):
        rdir = results_dir / run_id
        rdir.mkdir(parents=True)
        (rdir / "metadata.json").write_text(
            json.dumps({"benchmark_mode": "evals"}), encoding="utf-8"
        )
        (rdir / "summary.json").write_text(
            json.dumps(
                {
                    "total_configurations": len(scores),
                    "successful_configurations": len(scores),
                    "failed_configurations": 0,
                    "models": [
                        {
                            "benchmark_type": "eval",
                            "eval_name": suite,
                            "model_short": mdl,
                            "format": "remote",
                            "status": "success",
                            "accuracy": val,
                        }
                        for suite, mdl, val in scores
                    ],
                }
            ),
            encoding="utf-8",
        )

    runs = scan_runs(results_dir, catalog=cat)
    runs.sort(key=lambda r: r.run_id)
    comp = compare_runs(runs)
    # 2 suites x 2 models = 4 distinct rows (no clobbering)
    assert len(comp) == 4
    by_key = {(r.suite, r.model): r for r in comp}
    wer_x = by_key[("librispeech_wer", "model-x")]
    wer_y = by_key[("librispeech_wer", "model-y")]
    assert wer_x.lower_is_better is True
    assert wer_x.metric_label == "WER ↓"
    assert wer_x.delta == -5.0
    assert wer_y.delta == 6.0

    # Lower-is-better colors: negative delta is good, positive delta is bad
    d_good = delta_cell(
        wer_x.delta, good="#00ff00", bad="#ff0000", muted="#888888",
        lower_is_better=wer_x.lower_is_better,
    )
    d_bad = delta_cell(
        wer_y.delta, good="#00ff00", bad="#ff0000", muted="#888888",
        lower_is_better=wer_y.lower_is_better,
    )
    assert d_good.spans[0].style.color.name == "#00ff00"
    assert d_bad.spans[0].style.color.name == "#ff0000"
    assert score_color(
        5.0, "#00ff00", "#ffff00", "#ff0000", lower_is_better=True
    ) == "#00ff00"
    assert score_color(
        80.0, "#00ff00", "#ffff00", "#ff0000", lower_is_better=True
    ) == "#ff0000"

    # Also verify ResultsPane renders the Model column for multi-model compare
    app = GbenchTuiApp(
        results_dir=results_dir,
        config_dir=tmp_path / "cfg",
        catalog=cat,
        hardware=fake_hardware,
    )
    async with app.run_test(size=(140, 40)) as pilot:
        await pilot.pause(0.2)
        await pilot.press("4")
        await pilot.pause()
        pane = app.query_one("#results-pane", ResultsPane)
        pane.compare_pair("12-21-100000", "12-21-110000")
        await pilot.pause(0.2)
        scores_tbl = app.query_one("#res-scores-table", DataTable)
        cols = [str(c.label) for c in scores_tbl.columns.values()]
        assert "Model" in cols
        assert scores_tbl.row_count == 4


@pytest.mark.asyncio
async def test_multimodel_enter_opens_matching_model_and_format_traces(
    tmp_path, fake_catalog, fake_hardware
):
    results_dir = tmp_path / "results"
    run_dir = results_dir / "12-22-100000"
    run_dir.mkdir(parents=True)

    entries = [
        ("model-a", "remote", 70.0, "TRACE_MODEL_A_REMOTE"),
        ("model-b", "remote", 85.0, "TRACE_MODEL_B_REMOTE"),
        ("model-b", "hf", 88.0, "TRACE_MODEL_B_HF"),
    ]
    for model_short, fmt, acc, marker in entries:
        (run_dir / f"eval_gsm8k_{model_short}_{fmt}.json").write_text(
            json.dumps(
                {
                    "eval_name": "gsm8k",
                    "model_short": model_short,
                    "model_name": f"org/{model_short}",
                    "format": fmt,
                    "status": "success",
                    "accuracy": acc,
                    "sample_traces": [
                        {
                            "is_correct": True,
                            "gold_answer": marker,
                            "response_text": f"answer {marker}",
                        }
                    ],
                }
            ),
            encoding="utf-8",
        )
    (run_dir / "summary.json").write_text(
        json.dumps(
            {
                "timestamp": "12-22-100000",
                "total_configurations": len(entries),
                "successful_configurations": len(entries),
                "failed_configurations": 0,
                "models": [
                    {
                        "benchmark_type": "eval",
                        "eval_name": "gsm8k",
                        "model_short": model_short,
                        "format": fmt,
                        "status": "success",
                        "accuracy": acc,
                    }
                    for model_short, fmt, acc, _ in entries
                ],
                "failures": [],
            }
        ),
        encoding="utf-8",
    )

    app = GbenchTuiApp(
        results_dir=results_dir,
        config_dir=tmp_path / "cfg",
        catalog=fake_catalog,
        hardware=fake_hardware,
    )
    async with app.run_test(size=(130, 40)) as pilot:
        await pilot.pause(0.2)
        await pilot.press("4")
        await pilot.pause()

        scores_table = app.query_one("#res-scores-table", DataTable)
        assert scores_table.row_count == 3

        # Row 1: model-b (remote)
        scores_table.focus()
        scores_table.move_cursor(row=1)
        await pilot.pause()
        await pilot.press("enter")
        await pilot.pause(0.2)
        assert isinstance(app.screen, TraceModal)
        body = str(app.screen.query_one("#trace-body", Static).render())
        assert "TRACE_MODEL_B_REMOTE" in body
        assert "TRACE_MODEL_A_REMOTE" not in body
        await pilot.press("escape")
        await pilot.pause()

        # Row 2: model-b (hf)
        scores_table.move_cursor(row=2)
        await pilot.pause()
        await pilot.press("enter")
        await pilot.pause(0.2)
        assert isinstance(app.screen, TraceModal)
        body_hf = str(app.screen.query_one("#trace-body", Static).render())
        assert "TRACE_MODEL_B_HF" in body_hf
        assert "TRACE_MODEL_B_REMOTE" not in body_hf
        await pilot.press("escape")
        await pilot.pause()
