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

# Evaluation Suite: hle_diamond
# Description: HLE-Diamond (verified subset of Humanity's Last Exam, cais/hle-diamond)

"""gbench native built-in runner for hle_diamond (General Knowledge & Scientific Reasoning).

Loads the gated `cais/hle-diamond` dataset at a pinned HuggingFace commit and evaluates it
with the exact HLE protocol from `humanitys_last_exam.py`:
- Official `SYSTEM_PROMPT` as the system turn and the question (+ optional image data-URI) as
  the user turn.
- Official `JUDGE_PROMPT` with structured output (`ExtractedAnswer`) over gbench's Gemini
  judge cascade (`leaderboard_comparable=False`).
- Accuracy (judge `correct: yes` / graded questions) with Wald 95% CI half-width and official
  RMS calibration error (`calib_err(beta=100)`).

`cais/hle-diamond` is a gated HuggingFace dataset: authentication or access failures raise
`infra_required` with clear `HF_TOKEN` setup instructions rather than a raw traceback.

Sampling: follows gbench's rule (1.0 with `--thinking`, 0.0 without; override globally with
`--temperature` or per suite with `GBENCH_HLE_DIAMOND_TEMPERATURE`), reusing
`humanitys_last_exam.official_sampling(enable_thinking)` (no `max_tokens` sent).
"""

import logging
import math
from collections import Counter
from typing import Any, Dict, List, Optional, Tuple

from .base import (apply_shard, finalize_shard_fields, gemini_required_skip, judge_cascade,
                   run_eval_suite)
from .humanitys_last_exam import (JUDGE_MAX_COMPLETION_TOKENS, SYSTEM_PROMPT, _CALIB_BETA,
                                  _async_judge_humanitys_last_exam, hle_calibration,
                                  judge_sampling_record, official_sampling)
from .limit_plan import base_attempts, eval_limit_plan
from .metrics import record_budget_cutoffs
from .sampling import presharded_for_base, stratified_sample
from .simpleqa import withhold_if_nothing_scored
from .swebench_common import infra_required

logger = logging.getLogger(__name__)

PILLAR = "STEM & Scientific Reasoning"
DOCS_URL = "docs/evals/hle_diamond.md"

#: Verified HLE-Diamond dataset on HuggingFace Hub (gated, MIT).
_DATASET = "cais/hle-diamond"
_REVISION = "04eeb7efa7e3e4f83a00cbd5ce436a38fd5dda23"


def _is_gated_auth_error(exc: Exception) -> bool:
    name = type(exc).__name__.lower()
    msg = str(exc).lower()
    return (
        "gated" in name
        or "gated" in msg
        or "401" in msg
        or "403" in msg
        or "unauthorized" in msg
        or "authenticated" in msg
        or "hf_token" in msg
    )


def _load_hle_diamond_samples(
    limit: Optional[int] = None,
) -> Tuple[List[Tuple[List[Dict[str, Any]], str, Dict[str, Any]]], int]:
    """Load `cais/hle-diamond` from HuggingFace Hub (pinned); fail closed on gated auth errors."""
    try:
        from datasets import load_dataset
        ds = load_dataset(_DATASET, split="test", revision=_REVISION)
        rows = list(ds)
    except Exception as e:  # noqa: BLE001
        if _is_gated_auth_error(e):
            raise infra_required(
                "hle_diamond",
                f"{_DATASET}@{_REVISION[:8]} is a gated HuggingFace dataset. Accept its terms "
                f"on https://huggingface.co/datasets/{_DATASET} and export HF_TOKEN (see "
                f"{DOCS_URL}). Underlying error: {type(e).__name__}: {e}",
                DOCS_URL,
            ) from e
        logger.error("Failed to load dataset for hle_diamond: %s", e)
        raise RuntimeError(f"Could not load dataset for hle_diamond: {e}") from e

    if not rows:
        raise RuntimeError("Dataset for hle_diamond returned empty rows")

    full_size = len(rows)
    rows, _ = apply_shard(rows, "hle_diamond")
    rows = stratified_sample(rows, limit, lambda r: (r or {}).get("category"), seed="hle_diamond")

    samples: List[Tuple[List[Dict[str, Any]], str, Dict[str, Any]]] = []
    for item in rows:
        prompt = item.get("question")
        gold = item.get("answer")
        if not prompt or gold is None:
            raise RuntimeError(
                "hle_diamond: unexpected dataset schema (missing 'question'/'answer'); "
                "refusing to fabricate sample data"
            )
        gold_str = str(gold)
        cat = item.get("category") or "uncategorized"
        image = item.get("image")
        if image:
            content: Any = [
                {"type": "text", "text": str(prompt)},
                {"type": "image_url", "image_url": {"url": image}},
            ]
        else:
            content = str(prompt)
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": content},
        ]
        samples.append((messages, gold_str, {"category": cat}))

    logger.info("Loaded %d hle_diamond samples (full dataset: %d).", len(samples), full_size)
    return samples, full_size


def run_hle_diamond(
    model_name: str,
    base_url: str,
    concurrency: int,
    enable_thinking: bool = False,
    **kwargs,
) -> Dict[str, Any]:
    """Execute hle_diamond native built-in evaluation suite."""
    skip = gemini_required_skip("hle_diamond", model_name)
    if skip is not None:
        return skip
    limit = kwargs.get("limit")
    samples, full_size = _load_hle_diamond_samples(limit=limit)
    eval_plan = eval_limit_plan(
        "hle_diamond", limit, len(samples), attempts=base_attempts(batch_scored=True))
    result = run_eval_suite(
        eval_name="hle_diamond",
        model_name=model_name,
        base_url=base_url,
        concurrency=concurrency,
        samples=presharded_for_base(samples),
        async_eval_fn=_async_judge_humanitys_last_exam,
        thinking=enable_thinking,
        extra_payload=kwargs.get("extra_payload"),
        limit=limit,
        max_output_tokens=kwargs.get("max_output_tokens"),
        official_sampling=official_sampling(enable_thinking),
    )
    result["eval_limit_plan"] = eval_plan
    result["dataset"] = f"{_DATASET}@{_REVISION} ({full_size:,} verified questions)"
    traces = result.get("sample_traces", []) or []
    n_scored = sum(
        1 for t in traces
        if str(t.get("judge_grade") or "") != "JUDGE_OUTAGE" and not t.get("scoring_excluded")
    )
    acc = result.get("accuracy")
    if n_scored and isinstance(acc, (int, float)):
        result["accuracy_ci95_half_width"] = round(
            1.96 * math.sqrt(acc * (100 - acc) / n_scored), 2)
    cerr, n_conf = hle_calibration(traces)
    result["calibration_error"] = cerr
    result["calibration_samples"] = n_conf
    if cerr is None:
        result["calibration_note"] = (
            f"not reported: {n_conf} judged sample(s); the official calib_err (beta="
            f"{_CALIB_BETA}) needs at least {2 * _CALIB_BETA}, since it skips its last bin"
        )
    result["metric"] = (
        "HLE-Diamond accuracy = judge 'correct: yes' / graded questions (headline) + "
        "calibration_error (official RMS calib_err, beta=100, judge-extracted confidence)"
    )
    result["judge"] = "gbench-gemini-cascade"
    result["judge_models"] = dict(Counter(
        t["judge_model"] for t in traces if t.get("judge_model")))
    result["judge_cascade"] = judge_cascade()
    result["judge_sampling"] = judge_sampling_record()
    incomplete = sum(
        1 for t in traces
        if t.get("judge_grade") == "JUDGE_FAILED" and t.get("judge_reply_complete_json") is False
    )
    result["judge_replies_incomplete_json"] = incomplete
    reasons = [
        "graded by gbench's standard Gemini cascade instead of the official "
        "o3-mini-2025-01-31 judge (a gbench convention)"
    ]
    if limit:
        reasons.append(f"--eval-limit subset ({len(samples)} of {full_size} questions)")
    if (result.get("official_sampling") or {}).get("temperature_matches_official") is False:
        if enable_thinking:
            reasons.append(f"temperature {result.get('temperature')} (HLE sends reasoning "
                           "models no temperature)")
        else:
            reasons.append(f"temperature {result.get('temperature')} (HLE evaluates at 0)")
    failed = sum(1 for t in traces if t.get("judge_grade") == "JUDGE_FAILED")
    if failed:
        reasons.append(
            f"{failed} judge repl(ies) without a yes/no verdict left out of the score as judge "
            f"failures ({incomplete} of them stopped before the ExtractedAnswer JSON closed: "
            f"max_output_tokens {JUDGE_MAX_COMPLETION_TOKENS}, which the judge's thinking counts "
            "against); upstream counts an unjudged question as wrong"
        )
    cut = record_budget_cutoffs(result, parts=[{
        "sample_traces": [t for t in traces if t.get("max_tokens_sent") is not None],
        "official_max_tokens_sent": result.get("official_max_tokens_sent"),
    }])
    if cut:
        reasons.append(cut)
    result["leaderboard_comparable"] = False
    result["leaderboard_comparable_reason"] = "; ".join(reasons)
    withhold_if_nothing_scored(result)
    return finalize_shard_fields(result)
