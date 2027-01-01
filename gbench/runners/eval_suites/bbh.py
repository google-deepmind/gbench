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

"""BIG-Bench Hard (BBH) 27-subtask raw completion suite.

Asks all 6,511 questions of lukaemon/bbh over /v1/completions without a chat
template, each after the authors' own chain-of-thought prompt for its subtask
(suzgunmirac/BIG-Bench-Hard, cot-prompts/): a description and three worked
examples. The answer is what follows "the answer is", scored by exact match and
averaged across subtasks (macro accuracy) alongside pooled accuracy.


Sampling: follows gbench's temperature policy (override globally with --temperature or per suite with GBENCH_BBH_TEMPERATURE). Any LLM-judge grading is pinned at 0.0."""

import asyncio
import hashlib
import logging
import os
import re
import time
from typing import Any, Dict, List, Optional

from .base import (
    apply_shard,
    download,
    finalize_shard_fields,
    gbench_cache_dir,
    record_shard,
    resolve_temperature,
    sample_key,
)
from .limit_plan import eval_limit_plan
from .loglikelihood_common import (
    completion_timeout_s,
    empty_shard_result,
    generate_raw_completion,
    merge_own_loop_shards,
    shard_label,
)
from .sampling import stratified_sample
from .swebench_common import infra_required

logger = logging.getLogger(__name__)

PILLAR = "Pretraining & Base-Model Evals"
DOCS_URL = "docs/evals/bbh.md"

DATASET_ID = "lukaemon/bbh"
DATASET_REVISION = "982bb89fd79532a8ac676a61fc42eb1aeec63f99"
PROMPT_REPO = "suzgunmirac/BIG-Bench-Hard"
PROMPT_COMMIT = "9ee07bd481feebf959a6b59d61ea57bdcf30964d"
#: Subtask -> sha256 of its cot-prompts/<subtask>.txt at PROMPT_COMMIT.
PROMPT_SHA256 = {
    "boolean_expressions":
        "685affba97425cdf3549d5d313ba876caed2fa7c8a4cf1ea7549faf22179609d",
    "causal_judgement":
        "14377e36cccb084b7d0fe73988d08696f7675d712b02d3ae1f5f7f12c77028ea",
    "date_understanding":
        "a0a13c392f689a1828f5f6ffb9dee3d44483794490da5d92f0e2a723787b1cfb",
    "disambiguation_qa":
        "794fd259297972a4c963a5d13a84dc221edde460de27fa5d8fd64299a2001597",
    "dyck_languages":
        "b0836603007ec659ed685458647fb6d7543543304e7aca909b995d0c3aff22b2",
    "formal_fallacies":
        "10c06cc362520e9b8dddfc4861e263ff668d228a52d958dcc69f09f1d224935a",
    "geometric_shapes":
        "f36d9893507eb518d84f388fb677dc0226c74a98873700de0b556548d65d3f76",
    "hyperbaton":
        "19898af91c35cb26bbdf5fdb6f6fb17e138677250332e2994005625ffb50b261",
    "logical_deduction_five_objects":
        "4ed65246c0c1c4b0b4053d784181892b842bce19cf4358c976f34b1a434ef034",
    "logical_deduction_seven_objects":
        "4ed65246c0c1c4b0b4053d784181892b842bce19cf4358c976f34b1a434ef034",
    "logical_deduction_three_objects":
        "4ed65246c0c1c4b0b4053d784181892b842bce19cf4358c976f34b1a434ef034",
    "movie_recommendation":
        "cdf765634713b057091d541b4773dd2c998f81447b0bd8564ae70be4cdf3f5d0",
    "multistep_arithmetic_two":
        "a546e0b7cde09037bc144ae5c32c9cf78dafdfac929ae76e2051b2dd8f3671ce",
    "navigate":
        "dc2fd733f1867b8c79685f15b83746064534a94bf73468341c2a9dd335be22fc",
    "object_counting":
        "e51ffc03fd713a13a379a6c938a523dfc1c2f384f2a8447bd7a12d4458f18833",
    "penguins_in_a_table":
        "33be137e76c2a6af0bbacd17a8e7a92801886c0202a45e35ea9c2a88c1f26d51",
    "reasoning_about_colored_objects":
        "e4ea02d05b13e8ed9ccc3b0d878bc4df4c5a6fb76c65d39d48d6244f7ff0b9d5",
    "ruin_names":
        "731446c6c66bb5258677af1417b599a6a5539be6d74a5afc02cf7a716444ea54",
    "salient_translation_error_detection":
        "2c8367f75092202cc507fdbfaaf037b1c1eed38e91289084439738367f0785f7",
    "snarks":
        "35084a2a0b86bc4008ab206b838c0b97dd425897dd72198137c3cefc499c0960",
    "sports_understanding":
        "2058a9bed717a6edb8ca2f815e88851436a4ee14c8b0d504ccf464865c6d0295",
    "temporal_sequences":
        "3e7ebf1e20abe3e219dc6514dcb7474d82db1b2c66acc733cd30af2e9e0b64b0",
    "tracking_shuffled_objects_five_objects":
        "2ef54cb2a72052adc3484a76209cb6a6535f194d677e79bcec2e2e71cf3768af",
    "tracking_shuffled_objects_seven_objects":
        "2ef54cb2a72052adc3484a76209cb6a6535f194d677e79bcec2e2e71cf3768af",
    "tracking_shuffled_objects_three_objects":
        "2ef54cb2a72052adc3484a76209cb6a6535f194d677e79bcec2e2e71cf3768af",
    "web_of_lies":
        "c8025ca65ab7f0897c243504c863bda043d04b6e873777536743e94023c929d0",
    "word_sorting":
        "a2cdbcfe23abaa97b9787f7c03dbf49b1cfd0ff9e63197b7884bb5cd5a096ca6",
}
BBH_SUBTASKS = tuple(PROMPT_SHA256)
_DOWNLOAD_TIMEOUT_S = 60

DEFAULT_N_SHOT = 3
DEFAULT_MAX_TOKENS = 1024
STOP_SEQUENCES = ("\nQ:", "\n\nQ:")


def _prompt_file(subtask: str) -> str:
    """The authors' prompt file for `subtask`, from the cache or GitHub."""
    name = f"{subtask}.txt"
    cache_path = os.path.join(gbench_cache_dir(), "bbh", name)
    try:
        with open(cache_path, "rb") as fh:
            data = fh.read()
    except OSError:
        data = b""
    if hashlib.sha256(data).hexdigest() == PROMPT_SHA256[subtask]:
        return data.decode("utf-8")
    url = (f"https://raw.githubusercontent.com/{PROMPT_REPO}/{PROMPT_COMMIT}/"
           f"cot-prompts/{name}")
    try:
        data = download(url, timeout=_DOWNLOAD_TIMEOUT_S)
    except Exception as e:
        raise infra_required(
            "bbh",
            f"Could not download {url} ({e}). Allow access to "
            "raw.githubusercontent.com or place the verified file at "
            f"{cache_path}.",
            DOCS_URL) from e
    got = hashlib.sha256(data).hexdigest()
    if got != PROMPT_SHA256[subtask]:
        raise infra_required(
            "bbh",
            f"{url} sha256 mismatch: got {got}, expected "
            f"{PROMPT_SHA256[subtask]}.",
            DOCS_URL)
    try:
        os.makedirs(os.path.dirname(cache_path), exist_ok=True)
        with open(cache_path, "wb") as fh:
            fh.write(data)
    except OSError as e:
        logger.warning("[bbh] could not cache %s: %s", cache_path, e)
    return data.decode("utf-8")


def _prompt_prefix(subtask: str, n_shot: int) -> str:
    """The description and the first `n_shot` worked examples, up to the
    question. A prompt file starts with BIG-bench's canary line."""
    prompt = _prompt_file(subtask).split("\n-----\n", 1)[1]
    parts = prompt.split("\n\nQ: ")
    return "\n\nQ: ".join(parts[:n_shot + 1]) + "\n\nQ: "


def extract_bbh_answer(text: str) -> str:
    """Extract the final answer from a direct or CoT BBH completion."""
    s = str(text or "").strip()
    m = re.search(r"the answer is\s+([^\n.]+)", s, flags=re.IGNORECASE)
    if m:
        return m.group(1).strip().rstrip(".")
    first_line = s.splitlines()[0].strip() if s else ""
    return first_line.rstrip(".")


def _load_bbh_samples(
    limit: Optional[int] = None,
    n_shot: int = DEFAULT_N_SHOT,
) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    prefixes = {task: _prompt_prefix(task, n_shot) for task in BBH_SUBTASKS}
    try:
        from datasets import load_dataset
        for task in BBH_SUBTASKS:
            ds = load_dataset(
                DATASET_ID, task, split="test", revision=DATASET_REVISION
            )
            for idx, item in enumerate(ds):
                question = str(item["input"]).strip()
                rows.append({
                    "subtask": task,
                    "row_idx": idx,
                    "prompt": (f"{prefixes[task]}{question}\n"
                               "A: Let's think step by step."),
                    "gold": str(item["target"]).strip(),
                })
    except Exception as e:
        raise RuntimeError(f"Could not load dataset for bbh: {e}") from e

    if not rows:
        raise RuntimeError("Dataset for bbh returned no valid rows")

    rows, _ = apply_shard(rows, "bbh")
    rows = stratified_sample(rows, limit, lambda r: r["subtask"], seed="bbh")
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
                "bbh",
                f"BBH requires /v1/completions text generation. "
                f"The first question failed at {url}: {first['error']}",
                DOCS_URL,
            )
        rest = await asyncio.gather(*[_one(s) for s in samples[1:]])
    return [first, *rest]


def _macro_accuracy(category_accuracy: Dict[str, Dict[str, Any]]) -> Optional[float]:
    """The mean of the subtasks' (rounded) accuracies."""
    if not category_accuracy:
        return None
    return round(sum(v["accuracy"] for v in category_accuracy.values()) / len(category_accuracy), 2)


def _task_macro_accuracy(
    category_accuracy: Dict[str, Dict[str, Any]],
) -> Optional[float]:
    """The paper's "All Tasks (avg)": the mean over its 23 tasks, where the
    three sizes of logical_deduction and of tracking_shuffled_objects are
    averaged into one task each."""
    tasks: Dict[str, List[float]] = {}
    for subtask, stats in category_accuracy.items():
        task = re.sub(r"_(three|five|seven)_objects$", "", subtask)
        tasks.setdefault(task, []).append(stats["accuracy"])
    if not tasks:
        return None
    means = [sum(v) / len(v) for v in tasks.values()]
    return round(sum(means) / len(means), 2)


def _headline_metrics(
    category_accuracy: Dict[str, Dict[str, Any]], pooled: Optional[float],
) -> Dict[str, Optional[float]]:
    return {
        "macro_accuracy": _macro_accuracy(category_accuracy),
        "task_macro_accuracy": _task_macro_accuracy(category_accuracy),
        "pooled_accuracy": pooled,
    }


def _noncanon_reasons(limit: Optional[int], total: int, failed: int) -> List[str]:
    """Why a result over `total` items, `failed` of them unscored, is not comparable."""
    reasons = []
    if limit:
        reasons.append(f"--eval-limit subset ({total} questions)")
    if failed:
        reasons.append(f"{failed} question(s) failed generation")
    return reasons


def merge_shards(results: List[Dict[str, Any]]) -> Dict[str, Any]:
    """The merged result of a sharded run (`gbench --merge`): the macro mean over the subtasks as
    the generic merge re-counts them, whose own accuracy is the pooled one."""
    merged = merge_own_loop_shards("bbh", results, _noncanon_reasons)
    merged["headline_metrics"] = _headline_metrics(
        merged["category_accuracy"], merged["accuracy"])
    merged["accuracy"] = merged["headline_metrics"]["macro_accuracy"]
    return merged


def run_bbh(
    model_name: str,
    base_url: str,
    limit: Optional[int] = None,
    concurrency: int = 8,
    enable_thinking: bool = False,
    **kwargs,
) -> Dict[str, Any]:
    """Run BIG-Bench Hard 27-subtask raw completion evaluation."""
    _ns = kwargs.get("eval_n_shot")
    if _ns is None:
        _ns = kwargs.get("n_shot")
    n_shot = DEFAULT_N_SHOT if _ns is None else max(0, int(_ns))
    if n_shot > DEFAULT_N_SHOT:
        raise ValueError(f"bbh: --eval-n-shot {n_shot} exceeds the "
                         f"{DEFAULT_N_SHOT} examples of the authors' prompts")
    max_tokens = int(kwargs.get("max_output_tokens") or DEFAULT_MAX_TOKENS)

    samples = _load_bbh_samples(limit=limit, n_shot=n_shot)
    eval_plan = eval_limit_plan("bbh", limit, len(samples))
    if not samples and shard_label():
        return empty_shard_result("bbh", model_name, eval_plan)

    thinking_note = None
    if enable_thinking:
        thinking_note = (
            "--thinking was requested but not applied: bbh evaluates raw base-model "
            "completions over /v1/completions without a chat template"
        )
        logger.warning("[bbh] %s.", thinking_note)

    temperature, temperature_source = resolve_temperature("bbh", thinking=False)
    start = time.time()
    outputs = asyncio.run(
        _run_all(base_url, model_name, samples, concurrency, temperature, max_tokens)
    )

    from .vqa_common import mark_no_reply, own_loop_status

    traces = []
    cat_stats: Dict[str, Dict[str, int]] = {}
    correct = 0
    failed = 0
    for idx, (sample, res) in enumerate(zip(samples, outputs)):
        pred = extract_bbh_answer(res["text"] or "") if res["status"] == "OK" else None
        ok = res["status"] == "OK" and (pred or "").lower() == sample["gold"].lower()
        cat = sample["subtask"]
        trace = {
            "sample_idx": idx,
            "category": cat,
            "sample_key": sample_key({"subtask": cat, "row_idx": sample["row_idx"]}),
            "prompt": sample["prompt"],
            "gold_answer": sample["gold"],
            "response_text": res["text"],
            "finish_reason": res.get("finish_reason"),
            "predicted": pred,
            "is_correct": ok,
            "status": res["status"],
            "error": res["error"],
        }
        traces.append(trace)
        if res["status"] != "OK":
            failed += 1
            mark_no_reply(trace, "FAILED", res["error"])
            continue
        st = cat_stats.setdefault(cat, {"correct": 0, "total": 0})
        st["total"] += 1
        if ok:
            st["correct"] += 1
            correct += 1

    total = len(samples)
    n_scored = total - failed
    category_accuracy = {
        c: {**s, "accuracy": round(s["correct"] / s["total"] * 100.0, 2)}
        for c, s in sorted(cat_stats.items())
    }
    pooled_acc = round(correct / n_scored * 100.0, 2) if n_scored else None
    headline = _headline_metrics(category_accuracy, pooled_acc)
    status, status_reason, harness_kinds = own_loop_status(traces)
    noncanon = _noncanon_reasons(limit, total, failed)
    if n_shot != DEFAULT_N_SHOT:
        noncanon.append(f"{n_shot}-shot (the authors' prompts are "
                        f"{DEFAULT_N_SHOT}-shot)")
    if max_tokens < DEFAULT_MAX_TOKENS and any(
            t["finish_reason"] == "length" for t in traces):
        noncanon.append(f"--max-output-tokens {max_tokens} cut replies off "
                        f"(the suite's own cap is {DEFAULT_MAX_TOKENS})")

    result: Dict[str, Any] = {
        "benchmark_type": "eval",
        "eval_name": "bbh",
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
        "accuracy": headline["macro_accuracy"],
        **({"accuracy_withheld_reason": status_reason} if not n_scored else {}),
        "effective_n": n_scored,
        "category_accuracy": category_accuracy,
        "headline_metrics": headline,
        "n_shot": n_shot,
        "max_output_tokens": max_tokens,
        "max_tokens_sent": [max_tokens],
        "scoring_mode": "raw_completion",
        "metric": (f"macro_accuracy: {n_shot}-shot chain-of-thought exact "
                   "match averaged across 27 BBH subtasks"),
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
