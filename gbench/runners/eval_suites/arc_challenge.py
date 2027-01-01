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

"""AI2 ARC-Challenge completion log-likelihood suite.

Follows lm-evaluation-harness arc_challenge on allenai/ai2_arc (ARC-Challenge, test split,
1,172 questions): scores answer-text continuations after 'Question: ...\\nAnswer:' and reports
length-normalized acc_norm (%) as headline alongside raw acc (%). Supports --eval-n-shot.


Sampling: follows gbench's temperature policy (override globally with --temperature or per suite with GBENCH_ARC_CHALLENGE_TEMPERATURE). Any LLM-judge grading is pinned at 0.0."""

import asyncio
import logging
import time
from typing import Any, Dict, List, Optional

from .base import (
    apply_shard,
    finalize_shard_fields,
    get_run_knob,
    record_shard,
    resolve_temperature,
    sample_key,
)
from .limit_plan import eval_limit_plan
from .loglikelihood_common import (
    DEFAULT_ECHO_CONCURRENCY,
    DEFAULT_REQUEST_TIMEOUT_S,
    TokenEncoder,
    empty_shard_result,
    load_tokenizer,
    score_multiple_choice,
    shard_label,
)
from .sampling import limit_dataset
from .swebench_common import infra_required

logger = logging.getLogger(__name__)

PILLAR = "Pretraining & Base-Model Evals"
DOCS_URL = "docs/evals/arc_challenge.md"

DATASET_ID = "allenai/ai2_arc"
DATASET_CONFIG = "ARC-Challenge"
DATASET_REVISION = "210d026faf9955653af8916fad021475a3f00453"
DEFAULT_N_SHOT = 0


def _gold_index(item: Dict[str, Any]) -> int:
    choices = item.get("choices") or {}
    labels = list(choices.get("label") or [])
    key = str(item.get("answerKey") or "").strip()
    if key in labels:
        return labels.index(key)
    raise ValueError(f"arc_challenge: answerKey {key!r} not in labels {labels!r}")


def _load_fewshot_prefix(config_name: str, n_shot: int) -> str:
    if n_shot <= 0:
        return ""
    from datasets import load_dataset
    train = load_dataset(DATASET_ID, config_name, split="train", revision=DATASET_REVISION)
    blocks = []
    for item in train:
        if len(blocks) >= n_shot:
            break
        texts = list((item.get("choices") or {}).get("text") or [])
        if not texts:
            continue
        gold_idx = _gold_index(item)
        blocks.append(f"Question: {item['question']}\nAnswer: {texts[gold_idx]}\n\n")
    return "".join(blocks)


def _load_arc_samples(
    config_name: str,
    suite_name: str,
    limit: Optional[int] = None,
    n_shot: int = DEFAULT_N_SHOT,
) -> List[Dict[str, Any]]:
    try:
        from datasets import load_dataset
        ds = load_dataset(DATASET_ID, config_name, split="test", revision=DATASET_REVISION)
        rows = []
        for idx, item in enumerate(ds):
            texts = list((item.get("choices") or {}).get("text") or [])
            if not texts:
                continue
            rows.append({
                "row_idx": idx,
                "id": str(item.get("id") or idx),
                "context": f"Question: {item['question']}\nAnswer:",
                "choices": [str(t) for t in texts],
                "gold": _gold_index(item),
            })
    except Exception as e:
        raise RuntimeError(f"Could not load dataset for {suite_name}: {e}") from e

    if not rows:
        raise RuntimeError(f"Dataset for {suite_name} returned no valid rows")

    prefix = _load_fewshot_prefix(config_name, n_shot)
    if prefix:
        for r in rows:
            r["context"] = prefix + r["context"]

    rows, _ = apply_shard(rows, suite_name)
    rows = list(limit_dataset(rows, limit, None, seed=suite_name))
    return rows


async def _score_all(
    suite_name: str,
    docs_url: str,
    base_url: str,
    model_name: str,
    enc: TokenEncoder,
    samples: List[Dict[str, Any]],
    concurrency: int,
    temperature: float,
) -> List[Dict[str, Any]]:
    import aiohttp

    url = f"{base_url.rstrip('/')}/completions"
    timeout = aiohttp.ClientTimeout(total=DEFAULT_REQUEST_TIMEOUT_S)
    sem = asyncio.Semaphore(max(1, concurrency))
    echo_sem = asyncio.Semaphore(max(1, min(concurrency, DEFAULT_ECHO_CONCURRENCY)))

    async with aiohttp.ClientSession(timeout=timeout) as session:
        async def _one(sample: Dict[str, Any]) -> Dict[str, Any]:
            return await score_multiple_choice(
                session, url, model_name, enc, sample["context"], sample["choices"],
                sem, delimiter=" ", temperature=temperature, echo_semaphore=echo_sem,
            )

        first = await _one(samples[0])
        if first["status"] != "OK":
            raise infra_required(
                suite_name,
                f"{suite_name} requires /v1/completions log-probabilities. "
                f"The first question failed at {url}: {first['error']}",
                docs_url,
            )
        rest = await asyncio.gather(*[_one(s) for s in samples[1:]])
    return [first, *rest]


def run_arc_challenge(
    model_name: str,
    base_url: str,
    limit: Optional[int] = None,
    concurrency: int = 4,
    enable_thinking: bool = False,
    **kwargs,
) -> Dict[str, Any]:
    """Run AI2 ARC-Challenge log-likelihood evaluation (acc_norm headline)."""
    _ns = kwargs.get("eval_n_shot")
    if _ns is None:
        _ns = kwargs.get("n_shot")
    n_shot = DEFAULT_N_SHOT if _ns is None else int(_ns)

    tok_name = kwargs.get("tokenizer") or get_run_knob("tokenizer") or model_name
    enc = TokenEncoder(load_tokenizer(tok_name, "arc_challenge", DOCS_URL))
    samples = _load_arc_samples(DATASET_CONFIG, "arc_challenge", limit=limit, n_shot=n_shot)
    eval_plan = eval_limit_plan("arc_challenge", limit, len(samples))
    if not samples and shard_label():
        return empty_shard_result("arc_challenge", model_name, eval_plan)

    thinking_note = None
    if enable_thinking:
        thinking_note = (
            "--thinking was requested but not applied: arc_challenge is scored by continuation "
            "log-likelihood over /v1/completions without generation"
        )
        logger.warning("[arc_challenge] %s.", thinking_note)

    temperature, temperature_source = resolve_temperature("arc_challenge", thinking=False)
    start = time.time()
    scored = asyncio.run(
        _score_all("arc_challenge", DOCS_URL, base_url, model_name, enc, samples, concurrency, temperature)
    )

    from .vqa_common import mark_no_reply, own_loop_status

    traces = []
    correct_norm = 0
    correct_raw = 0
    failed = 0
    for idx, (sample, res) in enumerate(zip(samples, scored)):
        is_norm = res["status"] == "OK" and res["pred_acc_norm"] == sample["gold"]
        is_raw = res["status"] == "OK" and res["pred_acc"] == sample["gold"]
        trace = {
            "sample_idx": idx,
            "category": "ARC-Challenge",
            "sample_key": sample_key({"id": sample["id"]}),
            "prompt": sample["context"],
            "gold_answer": sample["gold"],
            "predicted": res["pred_acc_norm"],
            "predicted_raw": res["pred_acc"],
            "choice_loglikelihoods": res["loglikelihoods"],
            "choice_loglikelihoods_norm": res["loglikelihoods_norm"],
            "is_correct": is_norm,
            "request": res.get("request"),
            "status": res["status"],
            "error": res["error"],
        }
        traces.append(trace)
        if res["status"] != "OK":
            failed += 1
            mark_no_reply(trace, "FAILED", res["error"])
            continue
        if is_norm:
            correct_norm += 1
        if is_raw:
            correct_raw += 1

    total = len(samples)
    n_scored = total - failed
    acc_norm = round(correct_norm / n_scored * 100.0, 2) if n_scored else None
    acc_raw = round(correct_raw / n_scored * 100.0, 2) if n_scored else None
    status, status_reason, harness_kinds = own_loop_status(traces)
    noncanon = []
    if limit:
        noncanon.append(f"--eval-limit subset ({total} of 1,172 questions)")
    if failed:
        noncanon.append(f"{failed} question(s) failed log-likelihood scoring")

    result: Dict[str, Any] = {
        "benchmark_type": "eval",
        "eval_name": "arc_challenge",
        "eval_limit_plan": eval_plan,
        "model_name": model_name,
        "thinking": False,
        "thinking_requested": bool(enable_thinking),
        "thinking_applied": False,
        "total_questions": total,
        "correct_answers": correct_norm,
        "failed_requests": failed,
        "scoring_excluded": failed,
        **({"request_harness_errors": harness_kinds} if harness_kinds else {}),
        "accuracy": acc_norm,
        **({"accuracy_withheld_reason": status_reason} if not n_scored else {}),
        "effective_n": n_scored,
        "headline_metrics": {"acc_norm": acc_norm, "acc": acc_raw},
        "n_shot": n_shot,
        "scoring_mode": "loglikelihood",
        "metric": f"acc_norm: {n_shot}-shot length-normalized continuation log-likelihood (lm-eval arc_challenge)",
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
