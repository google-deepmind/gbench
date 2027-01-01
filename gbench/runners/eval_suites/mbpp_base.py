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

"""MBPP Base 3-shot raw completion suite.

Evaluates evalplus/mbppplus (test split, 378 tasks) over /v1/completions without a chat template
using 3-shot Python docstring + assertion exemplars and sandboxed unit-test execution.


Sampling: follows gbench's temperature policy (override globally with --temperature or per suite with GBENCH_MBPP_BASE_TEMPERATURE). Any LLM-judge grading is pinned at 0.0."""

import asyncio
import logging
import time
from typing import Any, Dict, List, Optional

from .base import (
    apply_shard,
    finalize_shard_fields,
    record_shard,
    resolve_temperature,
    sample_key,
)
from .humaneval_base import compare_as_evalplus, run_unit_tests
from .limit_plan import eval_limit_plan
from .loglikelihood_common import (
    completion_timeout_s,
    empty_shard_result,
    generate_raw_completion,
    shard_label,
)
from .sampling import limit_dataset
from .sandbox import sandbox_skip_reason
from .swebench_common import infra_required

logger = logging.getLogger(__name__)

PILLAR = "Pretraining & Base-Model Evals"
DOCS_URL = "docs/evals/mbpp_base.md"

DATASET_ID = "evalplus/mbppplus"
DATASET_REVISION = "b2d74c91837c3f2a20c1299ae98133cbe7cfa077"
DEFAULT_MAX_TOKENS = 512
STOP_SEQUENCES = ("\n[DONE]", "\n# ", '\n"""', "\nassert ")

# In this revision the check of tasks 737, 787 and 794 ends with this line. It
# compares but asserts nothing, so any code that runs would pass. EvalPlus's
# evaluator asserts the result.
_UNASSERTED = "        exact_match = exp == (out is not None)\n"
_ASSERTED = _UNASSERTED + "    assert exact_match\n"

# MBPP's prompt split is tasks 1 to 10, and MBPP+ tests all of them but 1, 5
# and 10. So these three are the examples (code adapted from MBPP, CC BY 4.0).
_MBPP_3SHOT_PREFIX = (
    '"""Write a function to find the minimum cost path to reach (m, n) from '
    '(0, 0) for the given cost matrix cost[][] and a position (m, n) in '
    'cost[][].\n'
    'assert min_cost([[1, 2, 3], [4, 8, 2], [1, 5, 3]], 2, 2) == 8\n"""\n'
    'def min_cost(cost, m, n):\n'
    '    tc = [[0] * (n + 1) for _ in range(m + 1)]\n'
    '    tc[0][0] = cost[0][0]\n'
    '    for i in range(1, m + 1):\n'
    '        tc[i][0] = tc[i - 1][0] + cost[i][0]\n'
    '    for j in range(1, n + 1):\n'
    '        tc[0][j] = tc[0][j - 1] + cost[0][j]\n'
    '    for i in range(1, m + 1):\n'
    '        for j in range(1, n + 1):\n'
    '            tc[i][j] = cost[i][j] + min(\n'
    '                tc[i - 1][j - 1], tc[i - 1][j], tc[i][j - 1])\n'
    '    return tc[m][n]\n'
    '[DONE]\n\n'
    '"""Write a function to find the number of ways to fill it with 2 x 1 '
    'dominoes for the given 3 x n board.\n'
    'assert count_ways(2) == 3\n"""\n'
    'def count_ways(n):\n'
    '    A = [0] * (n + 1)\n'
    '    B = [0] * (n + 1)\n'
    '    A[0] = 1\n'
    '    B[1] = 1\n'
    '    for i in range(2, n + 1):\n'
    '        A[i] = A[i - 2] + 2 * B[i - 1]\n'
    '        B[i] = A[i - 1] + B[i - 2]\n'
    '    return A[n]\n'
    '[DONE]\n\n'
    '"""Write a function to get the n smallest items from a dataset.\n'
    'assert small_nnum([10, 20, 50, 70, 90, 20, 50, 40, 60, 80, 100], 2) == '
    '[10, 20]\n"""\n'
    'import heapq\n'
    'def small_nnum(list1, n):\n'
    '    return heapq.nsmallest(n, list1)\n'
    '[DONE]\n\n'
)


def _format_mbpp_prompt(prompt_text: str, test_list: List[str]) -> str:
    first_assert = test_list[0].strip() if test_list else ""
    body = f'"""{prompt_text.strip()}\n{first_assert}\n"""\n'
    return _MBPP_3SHOT_PREFIX + body


def _load_mbpp_samples(limit: Optional[int] = None) -> List[Dict[str, Any]]:
    try:
        from datasets import load_dataset
        ds = load_dataset(DATASET_ID, split="test", revision=DATASET_REVISION)
        rows = []
        for idx, item in enumerate(ds):
            test_list = list(item.get("test_list") or [])
            rows.append({
                "row_idx": idx,
                "task_id": str(item.get("task_id") or idx),
                "prompt": _format_mbpp_prompt(str(item.get("prompt") or ""), test_list),
                # MBPP+'s own tests; test_list has only MBPP's.
                "test": compare_as_evalplus(str(item["test"])).replace(
                    _UNASSERTED, _ASSERTED),
            })
    except Exception as e:
        raise RuntimeError(f"Could not load dataset for mbpp_base: {e}") from e

    if not rows:
        raise RuntimeError("Dataset for mbpp_base returned no valid tasks")

    rows, _ = apply_shard(rows, "mbpp_base")
    rows = list(limit_dataset(rows, limit, None, seed="mbpp_base"))
    return rows


async def _run_all(
    base_url: str,
    model_name: str,
    samples: List[Dict[str, Any]],
    concurrency: int,
    temperature: float,
    max_tokens: int,
) -> List[Dict[str, Any]]:
    import aiohttp

    url = f"{base_url.rstrip('/')}/completions"
    timeout = aiohttp.ClientTimeout(total=completion_timeout_s(max_tokens))
    sem = asyncio.Semaphore(max(1, concurrency))

    async with aiohttp.ClientSession(timeout=timeout) as session:
        async def _one(sample: Dict[str, Any]) -> Dict[str, Any]:
            return await generate_raw_completion(
                session, url, model_name, sample["prompt"], sem,
                max_tokens=max_tokens, temperature=temperature, stop=STOP_SEQUENCES,
            )

        first = await _one(samples[0])
        if first["status"] != "OK":
            raise infra_required(
                "mbpp_base",
                f"mbpp_base requires /v1/completions text generation. "
                f"The first task failed at {url}: {first['error']}",
                DOCS_URL,
            )
        rest = await asyncio.gather(*[_one(s) for s in samples[1:]])
    return [first, *rest]


def run_mbpp_base(
    model_name: str,
    base_url: str,
    limit: Optional[int] = None,
    concurrency: int = 8,
    enable_thinking: bool = False,
    **kwargs,
) -> Dict[str, Any]:
    """Run MBPP Base 3-shot raw completion pass@1 evaluation."""
    skip = sandbox_skip_reason()
    if skip:
        raise infra_required("mbpp_base", skip, DOCS_URL)

    max_tokens = int(kwargs.get("max_output_tokens") or DEFAULT_MAX_TOKENS)
    samples = _load_mbpp_samples(limit=limit)
    eval_plan = eval_limit_plan("mbpp_base", limit, len(samples))
    if not samples and shard_label():
        return empty_shard_result("mbpp_base", model_name, eval_plan)

    thinking_note = None
    if enable_thinking:
        thinking_note = (
            "--thinking was requested but not applied: mbpp_base evaluates raw "
            "code completions over /v1/completions without a chat template"
        )
        logger.warning("[mbpp_base] %s.", thinking_note)

    temperature, temperature_source = resolve_temperature("mbpp_base", thinking=False)
    start = time.time()
    outputs = asyncio.run(
        _run_all(base_url, model_name, samples, concurrency, temperature, max_tokens)
    )

    from .vqa_common import mark_no_reply, own_loop_status

    traces = []
    correct = 0
    failed = 0
    for idx, (sample, res) in enumerate(zip(samples, outputs)):
        if res["status"] != "OK":
            passed, exec_err = False, res["error"]
        else:
            passed, exec_err = run_unit_tests(
                f"{res['text'] or ''}\n", sample["test"])
        trace = {
            "sample_idx": idx,
            "category": "mbpp_base",
            "task_id": sample["task_id"],
            "sample_key": sample_key({"task_id": sample["task_id"]}),
            "prompt": sample["prompt"],
            "response_text": res["text"],
            "is_correct": passed,
            "exec_error": exec_err,
            "status": res["status"],
            "error": res["error"],
        }
        traces.append(trace)
        if res["status"] != "OK":
            failed += 1
            mark_no_reply(trace, "FAILED", res["error"])
            continue
        if passed:
            correct += 1

    total = len(samples)
    n_scored = total - failed
    acc = round(correct / n_scored * 100.0, 2) if n_scored else None
    status, status_reason, harness_kinds = own_loop_status(traces)
    noncanon = ["3-shot prompt (EvalPlus's leaderboard gives no examples)"]
    if limit:
        noncanon.append(f"--eval-limit subset ({total} of 378 tasks)")
    if failed:
        noncanon.append(f"{failed} task(s) failed generation")

    result: Dict[str, Any] = {
        "benchmark_type": "eval",
        "eval_name": "mbpp_base",
        "eval_limit_plan": eval_plan,
        "model_name": model_name,
        "thinking": False,
        "thinking_requested": bool(enable_thinking),
        "thinking_applied": False,
        "total_questions": total,
        "correct_answers": correct,
        "failed_requests": failed,
        "scoring_excluded": failed,
        **({"request_harness_errors": harness_kinds} if harness_kinds else {}),
        "accuracy": acc,
        **({"accuracy_withheld_reason": status_reason} if not n_scored else {}),
        "effective_n": n_scored,
        "max_output_tokens": max_tokens,
        "scoring_mode": "raw_completion",
        "metric": "pass@1: 3-shot sandboxed execution of raw /v1/completions on MBPP+",
        "temperature": temperature,
        "temperature_source": temperature_source,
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
