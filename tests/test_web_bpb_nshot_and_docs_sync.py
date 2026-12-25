# -*- coding: utf-8 -*-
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

"""Tests for lower-is-better BPB score formatting, --eval-n-shot cap (25), and docs sync."""

from __future__ import annotations

from pathlib import Path
import re

import pytest
from pydantic import ValidationError

from gbench.cli import _correct_cell, _score_cell, create_parser
from gbench.runners.evals import (
    BUILTIN_PILLARS,
    NAMED_ONLY_SUITES,
    _fmt_accuracy_pct,
    _fmt_eval_score,
    _is_bpb_result,
    builtin_all_suites,
)
from gbench.web.schemas import JobSpec

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_fmt_eval_score_handles_bpb_scalar_pct_and_none() -> None:
    bpb_res = {
        "higher_is_better": False,
        "headline_metrics": {"bpb": 0.7842, "word_perplexity": 6.12},
    }
    macro_bpb_res = {
        "higher_is_better": False,
        "headline_metrics": {"macro_bpb": 0.8123},
    }
    generic_low_res = {"higher_is_better": False, "metric": "ece"}
    pct_res = {"higher_is_better": True}

    assert _is_bpb_result(bpb_res) is True
    assert _is_bpb_result(macro_bpb_res) is True
    assert _is_bpb_result(generic_low_res) is False
    assert _is_bpb_result(pct_res) is False

    assert _fmt_eval_score(0.78421, bpb_res) == "0.7842 bpb"
    assert _fmt_eval_score(0.81234, macro_bpb_res) == "0.8123 bpb"
    assert _fmt_eval_score(0.05123, generic_low_res) == "0.0512"
    assert _fmt_eval_score(83.5, pct_res) == "83.50%"
    assert _fmt_eval_score(None, bpb_res) == "-"
    assert _fmt_eval_score(True, pct_res) == "-"
    # Existing helper remains backwards-compatible
    assert _fmt_accuracy_pct(66.666) == "66.67%"


def test_cli_score_and_correct_cells_for_bpb() -> None:
    bpb_res = {
        "accuracy": 0.7842,
        "correct_answers": 0,
        "total_questions": 62,
        "higher_is_better": False,
        "headline_metrics": {"bpb": 0.7842},
    }
    assert _correct_cell(bpb_res, 62) == "-"
    assert _score_cell(0.7842, bpb_res).strip() == "0.7842 bpb"

    # Even if accuracy == 0.0 and correct_answers == 0, lower-is-better must never show 0
    zero_bpb = {
        "accuracy": 0.0,
        "correct_answers": 0,
        "total_questions": 10,
        "higher_is_better": False,
        "headline_metrics": {"bpb": 0.0},
    }
    assert _correct_cell(zero_bpb, 10) == "-"

    pct_res = {"accuracy": 85.0, "correct_answers": 17, "total_questions": 20}
    assert _correct_cell(pct_res, 20) == 17
    assert _score_cell(85.0, pct_res).strip() == "85.00%"


def test_job_spec_eval_n_shot_accepts_up_to_25() -> None:
    for n_shot in (0, 5, 8, 10, 25):
        spec = JobSpec(
            mode="evals",
            remote_endpoint="http://127.0.0.1:8000/v1",
            tokenizer="google/gemma-4-26B-A4B-it",
            evals=["arc_challenge"],
            eval_n_shot=n_shot,
        )
        assert spec.eval_n_shot == n_shot

    with pytest.raises(ValidationError):
        JobSpec(
            mode="evals",
            remote_endpoint="http://127.0.0.1:8000/v1",
            tokenizer="google/gemma-4-26B-A4B-it",
            evals=["arc_challenge"],
            eval_n_shot=26,
        )

    with pytest.raises(ValidationError):
        JobSpec(
            mode="evals",
            remote_endpoint="http://127.0.0.1:8000/v1",
            tokenizer="google/gemma-4-26B-A4B-it",
            evals=["arc_challenge"],
            eval_n_shot=-1,
        )


def test_cli_eval_n_shot_help_mentions_pt_and_arc() -> None:
    parser = create_parser()
    action = next(a for a in parser._actions if "--eval-n-shot" in a.option_strings)
    help_text = action.help or ""
    for expected in ("0-5", "gsm8k 0-8", "hellaswag", "arc_challenge", "25-shot", "--evals pt"):
        assert expected in help_text, f"Expected {expected!r} in --eval-n-shot help"


def test_all_builtin_suites_listed_in_third_party_datasets_and_eval_suites_docs() -> None:
    all_suites = [s for _, suites in BUILTIN_PILLARS for s in suites]
    tpd = (REPO_ROOT / "docs/THIRD_PARTY_DATASETS.md").read_text(encoding="utf-8")
    eval_suites = (REPO_ROOT / "docs/eval-suites.md").read_text(encoding="utf-8")

    missing_tpd = [s for s in all_suites if not re.search(rf"\b{re.escape(s)}\b", tpd)]
    missing_es = [s for s in all_suites if not re.search(rf"\b{re.escape(s)}\b", eval_suites)]

    assert missing_tpd == [], f"Suites missing from docs/THIRD_PARTY_DATASETS.md: {missing_tpd}"
    assert missing_es == [], f"Suites missing from docs/eval-suites.md: {missing_es}"


def test_docs_pillar_and_suite_counts_match_registry() -> None:
    n_pillars = len(BUILTIN_PILLARS)
    n_all = len(builtin_all_suites())
    n_named = len(NAMED_ONLY_SUITES)
    n_total = sum(len(suites) for _, suites in BUILTIN_PILLARS)

    eval_suites = (REPO_ROOT / "docs/eval-suites.md").read_text(encoding="utf-8")
    assert f"Runs {n_all} canonical Python benchmarks under `--evals all`" in eval_suites
    assert f"plus {n_named} named-only suites:" in eval_suites
    assert f"{n_total} built-in suites total" in eval_suites
    assert f"in {n_pillars} pillars" in eval_suites

    # Secondary docs defer exact suite counts to docs/eval-suites.md.
    resources = (REPO_ROOT / "docs/RESOURCES.md").read_text(encoding="utf-8")
    assert "eval-suites.md" in resources
    assert f"{n_all} suites run in `--evals all`" not in resources
    assert f"{n_total} built-in suites" not in resources

    web_ui = (REPO_ROOT / "docs/web-ui.md").read_text(encoding="utf-8")
    assert f"{n_pillars}-pillar eval matrix" in web_ui
    assert f"all {n_total} built-in suites" not in web_ui

    smoke = (REPO_ROOT / "docs/smoke.md").read_text(encoding="utf-8")
    assert "all `--evals all` suites" in smoke

    readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    assert f"{n_pillars} pillars" in readme


def test_web_frontend_has_25_shot_cap_and_bpb_formatter() -> None:
    submit_tsx = (REPO_ROOT / "web/src/views/SubmitView.tsx").read_text(encoding="utf-8")
    assert "max={25}" in submit_tsx
    assert "arc_challenge" in submit_tsx

    score_fmt = (REPO_ROOT / "web/src/utils/scoreFormat.ts").read_text(encoding="utf-8")
    assert "higher_is_better === false" in score_fmt
    assert "bpb" in score_fmt
