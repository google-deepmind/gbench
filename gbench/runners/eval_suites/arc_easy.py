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

"""AI2 ARC-Easy completion log-likelihood suite.

Follows lm-evaluation-harness arc_easy on allenai/ai2_arc (ARC-Easy, test split, 2,376 questions):
scores answer-text continuations after 'Question: ...\\nAnswer:' and reports raw acc (%) as
headline alongside length-normalized acc_norm (%). Supports --eval-n-shot.


Sampling: follows gbench's temperature policy (override globally with --temperature or per suite with GBENCH_ARC_EASY_TEMPERATURE). Any LLM-judge grading is pinned at 0.0."""

import asyncio
import logging
import time
from typing import Any, Dict, Optional

from .arc_challenge import _load_arc_samples, _score_all
from .base import (
    finalize_shard_fields,
    get_run_knob,
    record_shard,
    resolve_temperature,
    sample_key,
)
from .limit_plan import eval_limit_plan
from .loglikelihood_common import (
    TokenEncoder,
    empty_shard_result,
    load_tokenizer,
    shard_label,
)

logger = logging.getLogger(__name__)

PILLAR = "Pretraining & Base-Model Evals"
DOCS_URL = "docs/evals/arc_easy.md"

DATASET_ID = "allenai/ai2_arc"
DATASET_CONFIG = "ARC-Easy"
DATASET_REVISION = "210d026faf9955653af8916fad021475a3f00453"
DEFAULT_N_SHOT = 0


def run_arc_easy(
    model_name: str,
    base_url: str,
    limit: Optional[int] = None,
    concurrency: int = 4,
    enable_thinking: bool = False,
    **kwargs,
) -> Dict[str, Any]:
    """Run AI2 ARC-Easy log-likelihood evaluation (acc headline)."""
    _ns = kwargs.get("eval_n_shot")
    if _ns is None:
        _ns = kwargs.get("n_shot")
    n_shot = DEFAULT_N_SHOT if _ns is None else int(_ns)

    tok_name = kwargs.get("tokenizer") or get_run_knob("tokenizer") or model_name
    enc = TokenEncoder(load_tokenizer(tok_name, "arc_easy", DOCS_URL))
    samples = _load_arc_samples(DATASET_CONFIG, "arc_easy", limit=limit, n_shot=n_shot)
    eval_plan = eval_limit_plan("arc_easy", limit, len(samples))
    if not samples and shard_label():
        return empty_shard_result("arc_easy", model_name, eval_plan)

    thinking_note = None
    if enable_thinking:
        thinking_note = (
            "--thinking was requested but not applied: arc_easy is scored by continuation "
            "log-likelihood over /v1/completions without generation"
        )
        logger.warning("[arc_easy] %s.", thinking_note)

    temperature, temperature_source = resolve_temperature("arc_easy", thinking=False)
    start = time.time()
    scored = asyncio.run(
        _score_all("arc_easy", DOCS_URL, base_url, model_name, enc, samples, concurrency, temperature)
    )

    from .vqa_common import mark_no_reply, own_loop_status

    traces = []
    correct_raw = 0
    correct_norm = 0
    failed = 0
    for idx, (sample, res) in enumerate(zip(samples, scored)):
        is_raw = res["status"] == "OK" and res["pred_acc"] == sample["gold"]
        is_norm = res["status"] == "OK" and res["pred_acc_norm"] == sample["gold"]
        trace = {
            "sample_idx": idx,
            "category": "ARC-Easy",
            "sample_key": sample_key({"id": sample["id"]}),
            "prompt": sample["context"],
            "gold_answer": sample["gold"],
            "predicted": res["pred_acc"],
            "predicted_norm": res["pred_acc_norm"],
            "choice_loglikelihoods": res["loglikelihoods"],
            "choice_loglikelihoods_norm": res["loglikelihoods_norm"],
            "is_correct": is_raw,
            "request": res.get("request"),
            "status": res["status"],
            "error": res["error"],
        }
        traces.append(trace)
        if res["status"] != "OK":
            failed += 1
            mark_no_reply(trace, "FAILED", res["error"])
            continue
        if is_raw:
            correct_raw += 1
        if is_norm:
            correct_norm += 1

    total = len(samples)
    n_scored = total - failed
    acc_raw = round(correct_raw / n_scored * 100.0, 2) if n_scored else None
    acc_norm = round(correct_norm / n_scored * 100.0, 2) if n_scored else None
    status, status_reason, harness_kinds = own_loop_status(traces)
    noncanon = []
    if limit:
        noncanon.append(f"--eval-limit subset ({total} of 2,376 questions)")
    if failed:
        noncanon.append(f"{failed} question(s) failed log-likelihood scoring")

    result: Dict[str, Any] = {
        "benchmark_type": "eval",
        "eval_name": "arc_easy",
        "eval_limit_plan": eval_plan,
        "model_name": model_name,
        "thinking": False,
        "thinking_requested": bool(enable_thinking),
        "thinking_applied": False,
        "total_questions": total,
        "correct_answers": correct_raw,
        "failed_requests": failed,
        "scoring_excluded": failed,
        **({"request_harness_errors": harness_kinds} if harness_kinds else {}),
        "accuracy": acc_raw,
        **({"accuracy_withheld_reason": status_reason} if not n_scored else {}),
        "effective_n": n_scored,
        "headline_metrics": {"acc": acc_raw, "acc_norm": acc_norm},
        "n_shot": n_shot,
        "scoring_mode": "loglikelihood",
        "metric": f"acc: {n_shot}-shot continuation log-likelihood (lm-eval arc_easy)",
        "temperature": temperature,
        "temperature_source": temperature_source,
        "tokenizer": tok_name,
        "bos_prepended": enc.bos_prepended,
        "leaderboard_comparable": not noncanon,
        "sample_traces": traces,
        "status": status,
        "status_reason": status_reason,
        "duration_s": round(time.time() - start, 2),
    }
    if thinking_note:
        result["thinking_not_applied_reason"] = thinking_note
    if noncanon:
        result["leaderboard_comparable_reason"] = "; ".join(noncanon)
    return finalize_shard_fields(record_shard(result, shard_label()))
