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

# Evaluation Suite: graphwalks
# Description: OpenAI GraphWalks (long-context multi-hop graph reasoning: BFS & parents)

"""gbench native built-in runner for graphwalks (Long Context & Retrieval).

Loads `openai/graphwalks` at a pinned HuggingFace commit (`split="train"`, 1,150 rows, MIT;
includes both `graphwalks_128k_and_shorter.parquet` and `graphwalks_256k_to_1mil.parquet`).
An optional `GBENCH_GRAPHWALKS_MAX_CHARS` env var filters rows to `prompt_chars <= N` (e.g.,
for servers whose context window cannot accommodate the 256k-1M split; filtered runs are
marked `leaderboard_comparable=False`).

Extraction and grading follow the verbatim OpenAI README protocol:
- Take the last line of the response, require `Final Answer:` and `[...]`, split on `,`.
- Score each example by set F1 (headline `accuracy` = mean F1 x 100), alongside precision,
  recall, exact-set match, parse-failure rate, and per-`problem_type` (`bfs`, `parents`)
  breakdown.

Sampling: follows gbench's rule (1.0 with `--thinking`, 0.0 without; override globally with
`--temperature` or per suite with `GBENCH_GRAPHWALKS_TEMPERATURE`); `OFFICIAL_SAMPLING` sends
no fixed upstream temperature or `max_tokens`.
"""

import logging
import os
import re
from typing import Any, Dict, List, Optional, Tuple

from .base import (OfficialSampling, apply_shard, finalize_shard_fields, is_scored,
                   run_eval_suite, strip_thinking_tags)
from .limit_plan import base_attempts, eval_limit_plan
from .metrics import record_budget_cutoffs
from .sampling import presharded_for_base, stratified_sample

logger = logging.getLogger(__name__)

PILLAR = "Long Context & Retrieval"
DOCS_URL = "docs/evals/graphwalks.md"

#: OpenAI GraphWalks dataset on HuggingFace Hub (1,150 rows, MIT).
_DATASET = "openai/graphwalks"
_REVISION = "be6cc6ecf9b4d495b07d1ff53d2a16598e90fed7"
_FULL_SIZE = 1150

#: Optional character-length cap for servers with smaller context windows.
MAX_CHARS_ENV = "GBENCH_GRAPHWALKS_MAX_CHARS"
#: Default character-length cap in `gbench --smoke` (GBENCH_SMOKE=1) when MAX_CHARS_ENV is unset,
#: so smoke runs pick a row from the 128k-and-shorter split instead of failing OVER_CONTEXT on
#: 256k-to-1M rows against <=256K models.
_SMOKE_MAX_CHARS = 50_000

OFFICIAL_SAMPLING = OfficialSampling(
    reference="openai/graphwalks README @be6cc6ec (user message prompt; no model temperature or "
              "max_tokens mandated)",
    send_temperature=False,
    send_max_tokens=False,
)


def max_chars_filter() -> Optional[int]:
    """Optional `GBENCH_GRAPHWALKS_MAX_CHARS` positive integer cap, or None."""
    raw = (os.environ.get(MAX_CHARS_ENV) or "").strip()
    if not raw:
        if (os.environ.get("GBENCH_SMOKE") or "").strip().lower() in ("1", "true", "yes", "on"):
            return _SMOKE_MAX_CHARS
        return None
    val = int(raw)
    return val if val > 0 else None


def get_list(response: str) -> Tuple[List[str], bool]:
    """Verbatim OpenAI GraphWalks README answer parser.

    Reads the last non-empty line (or last line) for `Final Answer:` followed by `[...]`.
    Returns `(nodes, failed_to_parse)`.
    """
    if not response:
        return [], True
    text = strip_thinking_tags(response).rstrip()
    line = text.split("\n")[-1] if text else ""
    if "Final Answer:" not in line:
        return [], True
    list_part = re.search(r"\[.*\]", line)
    if list_part:
        result_list = list_part.group(0).strip("[]").split(",")
        result_list = [item.strip() for item in result_list if item.strip()]
        return result_list, False
    return [], True


def score_graphwalks_response(response: str, answer_nodes: List[str]) -> Dict[str, Any]:
    """Verbatim OpenAI GraphWalks README set-F1 / precision / recall / exact-match scorer."""
    sampled_list, failed_to_parse = get_list(response)
    sampled_set = set(sampled_list)
    truth_set = set(str(n).strip() for n in (answer_nodes or []) if str(n).strip())
    n_golden = len(truth_set)
    n_sampled = len(sampled_set)

    if failed_to_parse:
        recall = 0.0
        precision = 0.0
        f1 = 0.0
        exact = False
    elif n_golden == n_sampled == 0:
        recall = 1.0
        precision = 1.0
        f1 = 1.0
        exact = True
    else:
        n_overlap = len(sampled_set & truth_set)
        recall = n_overlap / n_golden if n_golden > 0 else 0.0
        precision = n_overlap / n_sampled if n_sampled > 0 else 0.0
        f1 = (2.0 * recall * precision / (recall + precision)
              if (recall + precision) > 0 else 0.0)
        exact = sampled_set == truth_set

    return {
        "f1": f1,
        "precision": precision,
        "recall": recall,
        "exact_match": exact,
        "failed_to_parse": failed_to_parse,
        "predicted_nodes": sorted(sampled_set),
    }


def _eval_graphwalks(response_text: str, gold: Any) -> bool:
    """Boolean exact-set match for base trace pass/fail; mean F1 is computed as the headline."""
    return bool(score_graphwalks_response(response_text, gold or [])["exact_match"])


def _load_graphwalks_samples(
    limit: Optional[int] = None,
) -> Tuple[List[Tuple[List[Dict[str, Any]], List[str], Dict[str, Any]]], int, Optional[int]]:
    """Load `openai/graphwalks` from HF Hub (pinned); applies optional max-chars filter."""
    try:
        from datasets import load_dataset
        ds = load_dataset(_DATASET, split="train", revision=_REVISION)
        rows = list(ds)
    except Exception as e:  # noqa: BLE001
        logger.error("Failed to load dataset for graphwalks: %s", e)
        raise RuntimeError(f"Could not load dataset for graphwalks: {e}") from e

    if not rows:
        raise RuntimeError("Dataset for graphwalks returned empty rows")

    full_size = len(rows)
    cap = max_chars_filter()
    if cap is not None:
        rows = [r for r in rows if int(r.get("prompt_chars") or len(str(r.get("prompt") or ""))) <= cap]
        if not rows:
            raise RuntimeError(
                f"graphwalks: {MAX_CHARS_ENV}={cap} filtered out all {full_size} rows"
            )

    rows, _ = apply_shard(rows, "graphwalks")
    rows = stratified_sample(
        rows, limit, lambda r: (r or {}).get("problem_type"), seed="graphwalks")

    samples: List[Tuple[List[Dict[str, Any]], List[str], Dict[str, Any]]] = []
    for item in rows:
        prompt = item.get("prompt")
        gold = item.get("answer_nodes")
        if gold is None:
            gold = item.get("answer")
        if not prompt or gold is None:
            raise RuntimeError(
                "graphwalks: unexpected dataset schema (missing 'prompt'/'answer_nodes'); "
                "refusing to fabricate sample data"
            )
        gold_nodes = [str(n).strip() for n in gold] if isinstance(gold, list) else [str(gold).strip()]
        ptype = str(item.get("problem_type") or "unknown").strip() or "unknown"
        pchars = int(item.get("prompt_chars") or len(str(prompt)))
        messages = [{"role": "user", "content": str(prompt)}]
        samples.append((messages, gold_nodes, {"category": ptype, "problem_type": ptype,
                                               "prompt_chars": pchars}))

    logger.info("Loaded %d graphwalks samples (full=%d, max_chars=%s).",
                len(samples), full_size, cap)
    return samples, full_size, cap


def aggregate_graphwalks(traces: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Compute mean F1 (headline), precision, recall, exact-match, parse failures, and per-type."""
    scored: List[Tuple[str, Dict[str, Any]]] = []
    for t in traces:
        if not is_scored(t):
            continue
        metrics = score_graphwalks_response(t.get("response_text") or "", t.get("gold_answer") or [])
        t["graphwalks_metrics"] = metrics
        t["is_correct"] = bool(metrics["exact_match"])
        ptype = str(t.get("category") or (t.get("extra_payload") or {}).get("problem_type") or "unknown")
        scored.append((ptype, metrics))

    if not scored:
        return {
            "n": 0, "f1": None, "precision": None, "recall": None,
            "exact_match": None, "parse_failure_rate": None, "by_problem_type": {},
        }

    n = len(scored)
    mean_f1 = round(100.0 * sum(m["f1"] for _, m in scored) / n, 2)
    mean_p = round(100.0 * sum(m["precision"] for _, m in scored) / n, 2)
    mean_r = round(100.0 * sum(m["recall"] for _, m in scored) / n, 2)
    exact = round(100.0 * sum(1 for _, m in scored if m["exact_match"]) / n, 2)
    parse_fail = round(100.0 * sum(1 for _, m in scored if m["failed_to_parse"]) / n, 2)

    by_type: Dict[str, Dict[str, Any]] = {}
    for ptype in sorted({pt for pt, _ in scored}):
        sub = [m for pt, m in scored if pt == ptype]
        k = len(sub)
        by_type[ptype] = {
            "total": k,
            "f1": round(100.0 * sum(m["f1"] for m in sub) / k, 2),
            "precision": round(100.0 * sum(m["precision"] for m in sub) / k, 2),
            "recall": round(100.0 * sum(m["recall"] for m in sub) / k, 2),
            "exact_match": round(100.0 * sum(1 for m in sub if m["exact_match"]) / k, 2),
        }

    return {
        "n": n,
        "f1": mean_f1,
        "precision": mean_p,
        "recall": mean_r,
        "exact_match": exact,
        "parse_failure_rate": parse_fail,
        "by_problem_type": by_type,
    }


def run_graphwalks(
    model_name: str,
    base_url: str,
    concurrency: int,
    enable_thinking: bool = False,
    **kwargs,
) -> Dict[str, Any]:
    """Execute graphwalks native built-in evaluation suite."""
    limit = kwargs.get("limit")
    samples, full_size, cap = _load_graphwalks_samples(limit=limit)
    eval_plan = eval_limit_plan(
        "graphwalks", limit, len(samples), attempts=base_attempts())
    result = run_eval_suite(
        eval_name="graphwalks",
        model_name=model_name,
        base_url=base_url,
        concurrency=concurrency,
        samples=presharded_for_base(samples),
        eval_fn=_eval_graphwalks,
        thinking=enable_thinking,
        extra_payload=kwargs.get("extra_payload"),
        limit=None,
        max_output_tokens=kwargs.get("max_output_tokens"),
        official_sampling=OFFICIAL_SAMPLING,
    )
    result["eval_limit_plan"] = eval_plan
    result["dataset"] = f"{_DATASET}@{_REVISION} ({full_size:,} rows)"
    if cap is not None:
        result["max_chars_filter"] = cap
    return _finish(result)


def _finish(result: Dict[str, Any]) -> Dict[str, Any]:
    """The suite's result from base's, or from the merged shards' (merge_shards)."""
    traces = result.get("sample_traces") or []
    agg = aggregate_graphwalks(traces)
    if agg["n"]:
        result["accuracy"] = agg["f1"]
    result["graphwalks_metrics"] = agg
    result["exact_match"] = agg["exact_match"]
    result["precision"] = agg["precision"]
    result["recall"] = agg["recall"]
    result["parse_failure_rate"] = agg["parse_failure_rate"]
    result["by_problem_type"] = agg["by_problem_type"]
    result["metric"] = (
        "GraphWalks mean node-set F1 x 100 (headline, verbatim OpenAI README parser on last line "
        "'Final Answer: [...]'); precision, recall, exact_match, and per problem_type (bfs, "
        "parents) reported alongside"
    )

    reasons: List[str] = []
    plan, cap = result["eval_limit_plan"], result.get("max_chars_filter")
    if plan["limit"]:
        reasons.append(f"--eval-limit subset ({plan['samples']} of {_FULL_SIZE} rows)")
    if cap is not None:
        reasons.append(f"{MAX_CHARS_ENV}={cap} length-filtered subset")
    if (result.get("official_sampling") or {}).get("temperature_matches_official") is False:
        reasons.append(f"temperature {result.get('temperature')} (upstream specifies no fixed "
                       "temperature)")
    cut = record_budget_cutoffs(result)
    if cut:
        reasons.append(cut)
    result["leaderboard_comparable"] = not reasons
    if reasons:
        result["leaderboard_comparable_reason"] = "; ".join(reasons)
    else:
        result.pop("leaderboard_comparable_reason", None)
    return finalize_shard_fields(result)


def merge_shards(results: List[Dict[str, Any]]) -> Dict[str, Any]:
    """gbench --merge: the run's own figures and reasons, over the union."""
    from ...merge import merge_and_finish
    return merge_and_finish("graphwalks", results, _finish)
