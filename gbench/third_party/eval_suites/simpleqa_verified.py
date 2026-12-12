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

# Evaluation Suite: simpleqa_verified
# Description: Google DeepMind SimpleQA Verified (1,000-question de-noised factuality benchmark)

"""gbench native built-in runner for simpleqa_verified (General Knowledge & Scientific Reasoning).

Loads `google/simpleqa-verified` (`config="simpleqa_verified"`, `split="eval"`, 1,000 rows,
MIT) at a pinned HuggingFace commit and grades replies with the exact SimpleQA grader protocol
from `simpleqa.py` (`GRADER_TEMPLATE`, `SIMPLE_EVALS_SAMPLING`, Gemini judge cascade ->
`CORRECT` / `INCORRECT` / `NOT_ATTEMPTED`).

Headline metric is `accuracy` (`is_correct` over all graded questions), with `f_score`,
`accuracy_given_attempted`, and the `correct` / `incorrect` / `not_attempted` split reported
alongside, stratified by `topic`.

Sampling: follows gbench's rule (1.0 with `--thinking`, 0.0 without; override globally with
`--temperature` or per suite with `GBENCH_SIMPLEQA_VERIFIED_TEMPERATURE`), reusing
`gpqa.SIMPLE_EVALS_SAMPLING` (2048 `max_tokens` without `--thinking`, run budget with
`--thinking`).
"""

import logging
from collections import Counter
from typing import Any, Dict, List, Optional, Tuple

from .base import (apply_shard, finalize_shard_fields, gemini_required_skip, judge_cascade,
                   run_eval_suite)
from .gpqa import SIMPLE_EVALS_SAMPLING
from .limit_plan import base_attempts, eval_limit_plan
from .metrics import record_budget_cutoffs
from .sampling import presharded_for_base, stratified_sample
from .simpleqa import (CHOICE_LETTERS, _async_judge_simpleqa, grader_cutoff_reason,
                       grader_sampling_record, merge_grader_shards, record_sampler_max_tokens,
                       simple_evals_samples, simpleqa_aggregate, withhold_if_nothing_scored)

logger = logging.getLogger(__name__)

PILLAR = "Factuality & Knowledge"
DOCS_URL = "docs/evals/simpleqa_verified.md"

#: Google DeepMind SimpleQA Verified (1,000 rows, MIT).
_DATASET = "google/simpleqa-verified"
_CONFIG = "simpleqa_verified"
_SPLIT = "eval"
_REVISION = "0dc97e0d28d8233463e005cdc4475cc2a13ba2dc"
_FULL_SIZE = 1000


def merge_shards(results: List[Dict[str, Any]]) -> Dict[str, Any]:
    """gbench --merge: merge_grader_shards('simpleqa_verified', ...)."""
    return merge_grader_shards("simpleqa_verified", results)


def _load_simpleqa_verified_samples(
    limit: Optional[int] = None,
) -> List[Tuple[List[Dict[str, Any]], str, Dict[str, Any]]]:
    """Load google/simpleqa-verified (pinned); raises on load/schema failure."""
    try:
        from datasets import load_dataset
        ds = load_dataset(_DATASET, _CONFIG, split=_SPLIT, revision=_REVISION)
        rows = list(ds)
    except Exception as e:  # noqa: BLE001
        logger.error("Failed to load dataset for simpleqa_verified: %s", e)
        raise RuntimeError(f"Could not load dataset for simpleqa_verified: {e}") from e

    if not rows:
        raise RuntimeError("Dataset for simpleqa_verified returned empty rows")

    rows, _ = apply_shard(rows, "simpleqa_verified")
    rows = stratified_sample(
        rows, limit, lambda r: (r or {}).get("topic"), seed="simpleqa_verified")

    samples: List[Tuple[List[Dict[str, Any]], str, Dict[str, Any]]] = []
    for item in rows:
        prompt = item.get("problem")
        gold = item.get("answer")
        if not prompt or gold is None:
            raise RuntimeError(
                "simpleqa_verified: unexpected dataset schema (missing 'problem'/'answer'); "
                "refusing to fabricate sample data"
            )
        gold_str = str(gold)
        topic = str(item.get("topic") or "uncategorized").strip() or "uncategorized"
        meta: Dict[str, Any] = {"category": topic}
        for key in ("answer_type", "multi_step", "requires_reasoning"):
            if key in item:
                meta[key] = item[key]
        messages = [{"role": "user", "content": str(prompt)}]
        samples.append((messages, gold_str, meta))

    logger.info("Loaded %d simpleqa_verified samples.", len(samples))
    return samples


def run_simpleqa_verified(
    model_name: str,
    base_url: str,
    concurrency: int,
    enable_thinking: bool = False,
    **kwargs,
) -> Dict[str, Any]:
    """Execute simpleqa_verified native built-in evaluation suite."""
    skip = gemini_required_skip("simpleqa_verified", model_name)
    if skip is not None:
        return skip
    limit = kwargs.get("limit")
    samples = simple_evals_samples(
        _load_simpleqa_verified_samples(limit=limit), enable_thinking)
    eval_plan = eval_limit_plan(
        "simpleqa_verified", limit, len(samples), attempts=base_attempts(batch_scored=True))
    result = run_eval_suite(
        eval_name="simpleqa_verified",
        model_name=model_name,
        base_url=base_url,
        concurrency=concurrency,
        samples=presharded_for_base(samples),
        async_eval_fn=_async_judge_simpleqa,
        thinking=enable_thinking,
        extra_payload=kwargs.get("extra_payload"),
        limit=limit,
        max_output_tokens=kwargs.get("max_output_tokens"),
        official_sampling=SIMPLE_EVALS_SAMPLING,
    )
    result["eval_limit_plan"] = eval_plan
    result["dataset"] = f"{_DATASET}@{_REVISION} ({_CONFIG}/{_SPLIT}, {_FULL_SIZE:,})"
    max_tokens_reasons = record_sampler_max_tokens(result, enable_thinking)
    traces = result.get("sample_traces", []) or []
    # simpleqa_aggregate filters traces through base.is_scored (leaving out scoring_excluded
    # harness errors and JUDGE_OUTAGE traces).
    agg = simpleqa_aggregate(traces)
    graded = bool(agg["n"])
    if graded:
        result["accuracy"] = round(agg["is_correct"] * 100.0, 2)
    for key, value in (("correct", agg["is_correct"]), ("incorrect", agg["is_incorrect"]),
                       ("not_attempted", agg["is_not_attempted"]),
                       ("accuracy_given_attempted", agg["accuracy_given_attempted"]),
                       ("f_score", agg["f1"])):
        result[key] = round(value * 100.0, 2) if graded else None
    result["metric"] = (
        "SimpleQA Verified score = is_correct over all graded questions (headline); "
        "f_score (harmonic mean of correct and accuracy_given_attempted), "
        "accuracy_given_attempted, and the correct / incorrect / not_attempted split "
        "are reported alongside"
    )
    result["judge"] = "gbench-gemini-cascade"
    result["judge_models"] = dict(Counter(
        t["judge_model"] for t in traces if t.get("judge_model")))
    result["judge_cascade"] = judge_cascade()
    result["judge_sampling"] = grader_sampling_record()
    result["grader_replies_not_bare_letter"] = sum(
        1 for t in traces if "judge_reply" in t and t["judge_reply"] not in CHOICE_LETTERS)
    result["judge_replies_at_max_output_tokens"] = sum(
        1 for t in traces if t.get("judge_finish_reason") == "MAX_TOKENS")
    result["judge_outages_after_max_output_tokens"] = sum(
        1 for t in traces if t.get("judge_max_tokens_without_text"))
    reasons = [
        "graded by gbench's standard Gemini cascade instead of simple-evals' "
        "gpt-4.1-2025-04-14 grader (a gbench convention)"
    ]
    if limit:
        reasons.append(f"--eval-limit subset ({len(samples)} of {_FULL_SIZE} questions)")
    if (result.get("official_sampling") or {}).get("temperature_matches_official") is False:
        reasons.append(f"temperature {result.get('temperature')} (simple-evals' chat sampler "
                       "samples at 0.5)")
    reasons.extend(max_tokens_reasons)
    grader_cut = grader_cutoff_reason(result)
    if grader_cut:
        reasons.append(grader_cut)
    cut = record_budget_cutoffs(result)
    if cut:
        reasons.append(cut)
    result["leaderboard_comparable"] = False
    result["leaderboard_comparable_reason"] = "; ".join(reasons)
    withhold_if_nothing_scored(result)
    return finalize_shard_fields(result)
