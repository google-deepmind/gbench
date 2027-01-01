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

"""LAMBADA (OpenAI) final-word prediction suite.

Follows the lm-evaluation-harness lambada_openai protocol on EleutherAI/lambada_openai (en/test):
splits each passage on its final space into context and target word, computes continuation
log-likelihood and exact greedy match over /v1/completions, and reports accuracy (%) and perplexity.


Sampling: follows gbench's temperature policy (override globally with --temperature or per suite with GBENCH_LAMBADA_OPENAI_TEMPERATURE). Any LLM-judge grading is pinned at 0.0."""

import asyncio
import logging
import math
import time
from typing import Any, Dict, List, Optional, Tuple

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
    RequestFailed,
    TokenEncoder,
    continuation_token_logprobs,
    echo_payload,
    empty_shard_result,
    load_tokenizer,
    post_one_choice,
    shard_label,
)
from .sampling import limit_dataset
from .swebench_common import infra_required

logger = logging.getLogger(__name__)

PILLAR = "Pretraining & Base-Model Evals"
DOCS_URL = "docs/evals/lambada_openai.md"

DATASET_ID = "EleutherAI/lambada_openai"
DATASET_CONFIG = "en"
DATASET_REVISION = "900124bf3b8235c6daf21033af9948b3f07346c4"


def split_lambada_text(text: str) -> Tuple[str, str]:
    """Split passage into context and space-prefixed final word (lm-eval lambada_openai)."""
    cleaned = text.strip()
    idx = cleaned.rfind(" ")
    if idx <= 0:
        return cleaned, ""
    return cleaned[:idx], cleaned[idx:]


def _is_greedy_continuation(
    choice: Dict[str, Any],
    ctxlen: int,
    cont_lps: List[float],
    tol: float = 1e-5,
) -> bool:
    """Return True iff every continuation token achieved the maximum log-prob at its position."""
    tops = (choice.get("logprobs") or {}).get("top_logprobs")
    if not isinstance(tops, list) or len(tops) < ctxlen + len(cont_lps):
        raise ValueError("echo response missing top_logprobs required for greedy-match check")
    for offset, lp in enumerate(cont_lps):
        top = tops[ctxlen + offset]
        if not isinstance(top, dict) or not top:
            raise ValueError("missing top_logprobs dict at continuation position")
        best = max(
            float(v) for v in top.values()
            if isinstance(v, (int, float)) and not isinstance(v, bool)
        )
        if lp + tol < best:
            return False
    return True


def _load_lambada_samples(limit: Optional[int] = None) -> List[Dict[str, Any]]:
    """Load EleutherAI/lambada_openai en/test passages."""
    try:
        from datasets import load_dataset
        ds = load_dataset(
            DATASET_ID, DATASET_CONFIG, split="test", revision=DATASET_REVISION
        )
        rows = []
        for idx, item in enumerate(ds):
            text = str(item.get("text") or "").strip()
            ctx, target = split_lambada_text(text)
            if ctx and target:
                rows.append({"row_idx": idx, "context": ctx, "target": target})
    except Exception as e:
        raise RuntimeError(f"Could not load dataset for lambada_openai: {e}") from e

    if not rows:
        raise RuntimeError("Dataset for lambada_openai returned no valid passages")

    rows, _ = apply_shard(rows, "lambada_openai")
    rows = list(limit_dataset(rows, limit, None, seed="lambada_openai"))
    return rows


async def _score_one(
    session: Any,
    url: str,
    model_name: str,
    enc: TokenEncoder,
    sample: Dict[str, Any],
    semaphore: Any,
    temperature: float,
) -> Dict[str, Any]:
    ctx_ids, cont_ids = enc.pair(sample["context"], sample["target"])
    if not cont_ids:
        return {"loglikelihood": 0.0, "is_correct": False, "status": "FAILED", "error": "empty target tokens"}
    try:
        choice = await post_one_choice(
            session,
            url,
            echo_payload(model_name, ctx_ids + cont_ids, temperature=temperature, logprobs=1),
            semaphore,
        )
        cont_lps = continuation_token_logprobs(choice, len(ctx_ids), len(cont_ids))
        greedy = _is_greedy_continuation(choice, len(ctx_ids), cont_lps)
    except (ValueError, RequestFailed) as e:
        return {"loglikelihood": None, "is_correct": False, "status": "FAILED", "error": str(e)}
    return {
        "loglikelihood": round(float(sum(cont_lps)), 6),
        "is_correct": greedy,
        "status": "OK",
        "error": None,
    }


async def _score_all(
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
    eff_conc = max(1, min(concurrency, DEFAULT_ECHO_CONCURRENCY))
    semaphore = asyncio.Semaphore(eff_conc)

    async with aiohttp.ClientSession(timeout=timeout) as session:
        first = await _score_one(session, url, model_name, enc, samples[0], semaphore, temperature)
        if first["status"] != "OK":
            raise infra_required(
                "lambada_openai",
                f"lambada_openai requires /v1/completions with echo=true, max_tokens=0, logprobs=1. "
                f"The first passage failed at {url}: {first['error']}",
                DOCS_URL,
            )
        rest = await asyncio.gather(*[
            _score_one(session, url, model_name, enc, s, semaphore, temperature)
            for s in samples[1:]
        ])
    return [first, *rest]


def run_lambada_openai(
    model_name: str,
    base_url: str,
    limit: Optional[int] = None,
    concurrency: int = 2,
    enable_thinking: bool = False,
    **kwargs,
) -> Dict[str, Any]:
    """Run LAMBADA OpenAI exact-match and perplexity evaluation."""
    tok_name = kwargs.get("tokenizer") or get_run_knob("tokenizer") or model_name
    enc = TokenEncoder(load_tokenizer(tok_name, "lambada_openai", DOCS_URL))
    samples = _load_lambada_samples(limit=limit)
    eval_plan = eval_limit_plan("lambada_openai", limit, len(samples))
    if not samples and shard_label():
        return empty_shard_result("lambada_openai", model_name, eval_plan)

    thinking_note = None
    if enable_thinking:
        thinking_note = (
            "--thinking was requested but not applied: lambada_openai is scored by continuation "
            "log-likelihood over /v1/completions without generation"
        )
        logger.warning("[lambada_openai] %s.", thinking_note)

    temperature, temperature_source = resolve_temperature("lambada_openai", thinking=False)
    start = time.time()
    scored = asyncio.run(
        _score_all(base_url, model_name, enc, samples, concurrency, temperature)
    )

    from .vqa_common import mark_no_reply, own_loop_status

    traces = []
    correct = 0
    failed = 0
    ll_sum = 0.0
    for idx, (sample, res) in enumerate(zip(samples, scored)):
        trace = {
            "sample_idx": idx,
            "category": "lambada_openai",
            "sample_key": sample_key({"row_idx": sample["row_idx"]}),
            "prompt": sample["context"],
            "gold_answer": sample["target"].strip(),
            "loglikelihood": res["loglikelihood"],
            "is_correct": res["is_correct"],
            "status": res["status"],
            "error": res["error"],
        }
        traces.append(trace)
        if res["status"] != "OK":
            failed += 1
            mark_no_reply(trace, "FAILED", res["error"])
            continue
        ll_sum += float(res["loglikelihood"])
        if res["is_correct"]:
            correct += 1

    total = len(samples)
    n_scored = total - failed
    ppl = round(math.exp(min(-ll_sum / n_scored, 700.0)), 4) if n_scored else None
    acc = round(correct / n_scored * 100.0, 2) if n_scored else None
    status, status_reason, harness_kinds = own_loop_status(traces)
    noncanon = []
    if limit:
        noncanon.append(f"--eval-limit subset ({total} of 5,153 passages)")
    if failed:
        noncanon.append(f"{failed} passage(s) failed log-likelihood scoring")

    result: Dict[str, Any] = {
        "benchmark_type": "eval",
        "eval_name": "lambada_openai",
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
        "headline_metrics": {
            "accuracy": acc,
            "perplexity": ppl,
        },
        "scoring_mode": "loglikelihood",
        "metric": "acc: exact greedy match on final word (%), with target perplexity in headline_metrics",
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
