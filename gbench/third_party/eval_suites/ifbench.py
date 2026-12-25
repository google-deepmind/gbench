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
#
# Evaluation Suite: ifbench
# Description: IFBench (300 prompts, 58 output constraints not in IFEval)

"""gbench native built-in runner for ifbench (Instruction Following).

IFBench (Ai2, arXiv:2507.02833): 300 user requests, each with one or two
constraints on the output, of 58 kinds that IFEval doesn't have.

- The prompt is sent as it is, in one message.
- The authors' code, vendored in _ifbench_vendor, checks each constraint on
  the reply without its thinking.
- `accuracy` is the share of prompts whose constraints are all followed under
  the loose check, the paper's score. `headline_metrics` adds the strict check
  and the share of constraints.

Sampling: greedy, as the authors do it, and the run's own token budget.
Override the temperature with --temperature or GBENCH_IFBENCH_TEMPERATURE.
"""

import csv
import functools
import logging
from typing import Any, Dict, List, Optional, Tuple

from .base import (
    OfficialSampling,
    finalize_shard_fields,
    is_scored,
    run_eval_suite,
)
from .ifeval import _raw_content
from .metrics import record_budget_cutoffs
from .swebench_common import infra_required

logger = logging.getLogger(__name__)

PILLAR = "Instruction Following"
DOCS_URL = "docs/evals/ifbench.md"

DATASET_ID = "allenai/IFBench_test"
DATASET_REVISION = "ed7c12452594b7028b15807b86d3938150b663ae"
_FULL_SIZE = 300

OFFICIAL_SAMPLING = OfficialSampling(
    reference=("README.md of github.com/allenai/IFBench at commit 36e538d6: "
               "temperature 0, a token limit by the type of model"),
    temperature=0.0)

#: What the checkers read of NLTK's data.
_NLTK_DATA = {
    "punkt_tab": "tokenizers/punkt_tab",
    "stopwords": "corpora/stopwords",
    "averaged_perceptron_tagger_eng":
        "taggers/averaged_perceptron_tagger_eng",
}


@functools.lru_cache(maxsize=1)
def _library() -> Any:
    """The authors' evaluation library, after a check of what it needs."""
    try:
        import nltk

        from ._ifbench_vendor import evaluation_lib
    except ImportError as e:
        raise infra_required(
            "ifbench", f"the checkers need the `{e.name}` package, which is "
            "not installed (`pip install -e \".[evals]\"`).",
            DOCS_URL) from None
    missing = []
    for name, path in _NLTK_DATA.items():
        try:
            nltk.data.find(path)
        except LookupError:
            missing.append(name)
    if missing:
        raise infra_required(
            "ifbench", "the checkers need NLTK data that is not installed. "
            f"Run `python -m nltk.downloader {' '.join(missing)}`.", DOCS_URL)
    return evaluation_lib


def _load_ifbench_samples() -> List[Tuple[List[Dict[str, Any]], Any,
                                          Dict[str, Any]]]:
    from datasets import load_dataset

    samples = []
    for row in load_dataset(DATASET_ID, split="train",
                            revision=DATASET_REVISION):
        constraints = row["instruction_id_list"]
        # The Hub's rows have every parameter of any constraint, most of them
        # null. A checker takes only its own.
        parameters = [{k: v for k, v in p.items() if v is not None}
                      for p in row["kwargs"]]
        samples.append((
            [{"role": "user", "content": row["prompt"]}],
            {"constraints": constraints, "parameters": parameters},
            {"category": constraints[0].split(":")[0],
             "sample_id": row["key"]}))
    return samples


def check_reply(reply: str, gold: Dict[str, Any]) -> Dict[str, List[bool]]:
    """Which of its constraints a reply follows, under the authors' strict
    and under their loose check."""
    library = _library()
    example = library.InputExample(
        key="", prompt="",  # no checker reads the prompt
        instruction_id_list=gold["constraints"],
        kwargs=[dict(p) for p in gold["parameters"]])
    follows = {}
    for name, check in (
            ("strict", library.test_instruction_following_strict),
            ("loose", library.test_instruction_following_loose)):
        try:
            follows[name] = check(example, {"": reply}).follow_instruction_list
        except (csv.Error, IndexError):
            # The three CSV checkers raise on a lone carriage return, and
            # csv_quotes on an empty cell without quotes. Each is the only
            # constraint of its prompt.
            follows[name] = [False] * len(gold["constraints"])
    return follows


async def _check_replies(traces: List[Dict[str, Any]]) -> None:
    for trace in traces:
        if not is_scored(trace):
            continue
        reply = _raw_content(trace["response_text"])
        if trace["reasoning"] or reply != trace["response_text"]:
            # The blank lines between the thinking and the answer.
            reply = reply.lstrip("\n")
        trace["follows"] = check_reply(reply, trace["gold_answer"])
        trace["is_correct"] = all(trace["follows"]["loose"])
        if trace["status"] == "PENDING_JUDGE":
            trace["status"] = ("TRUNCATED" if trace["health"] in
                               ("truncated", "looping") else "OK")


def _percent(verdicts: List[bool]) -> Optional[float]:
    if not verdicts:
        return None
    return round(sum(verdicts) / len(verdicts) * 100.0, 2)


def _finish(result: Dict[str, Any]) -> Dict[str, Any]:
    """The suite's result from base's, or from the merged shards' (see
    merge_shards)."""
    result["dataset"] = f"{DATASET_ID}@{DATASET_REVISION}"
    result["metric"] = ("prompts (%) whose constraints are all followed under "
                        "the loose check")
    scored = [t for t in result["sample_traces"] if is_scored(t)]
    result["headline_metrics"] = {
        "prompt_level_loose": _percent(
            [all(t["follows"]["loose"]) for t in scored]),
        "prompt_level_strict": _percent(
            [all(t["follows"]["strict"]) for t in scored]),
        "instruction_level_loose": _percent(
            [v for t in scored for v in t["follows"]["loose"]]),
        "instruction_level_strict": _percent(
            [v for t in scored for v in t["follows"]["strict"]]),
    }
    by_constraint: Dict[str, List[bool]] = {}
    for trace in scored:
        for name, followed in zip(trace["gold_answer"]["constraints"],
                                  trace["follows"]["loose"]):
            by_constraint.setdefault(name, []).append(followed)
    result["constraint_accuracy"] = {
        name: {"correct": sum(v), "total": len(v), "accuracy": _percent(v)}
        for name, v in sorted(by_constraint.items())}

    reasons = []
    plan = result["eval_limit_plan"]
    if plan["limit"] and plan["samples"] < _FULL_SIZE:
        reasons.append(f"--eval-limit subset ({plan['samples']} of "
                       f"{_FULL_SIZE} prompts)")
    if not result["official_sampling"]["temperature_matches_official"]:
        reasons.append(f"temperature {result['temperature']} (the authors' "
                       "runs are greedy)")
    if result.get("decoding_penalties"):
        reasons.append(f"decoding penalties {result['decoding_penalties']}")
    # A request without a reply is not scored, an empty reply follows nothing.
    lost = result.get("empty_responses", 0) + sum(
        bool(t.get("harness_error")) for t in result["sample_traces"])
    if lost:
        reasons.append(f"{lost} request(s) failed or came back empty")
    cut_off = record_budget_cutoffs(result)
    if cut_off:
        reasons.append(cut_off)
    result["leaderboard_comparable"] = not reasons
    result["leaderboard_comparable_reason"] = "; ".join(reasons) or None
    return finalize_shard_fields(result)


def merge_shards(results: List[Dict[str, Any]]) -> Dict[str, Any]:
    """gbench --merge: the scores and the reasons over the union."""
    from ...merge import merge_and_finish
    return merge_and_finish("ifbench", results, _finish)


def run_ifbench(
    model_name: str,
    base_url: str,
    concurrency: int,
    enable_thinking: bool = False,
    **kwargs,
) -> Dict[str, Any]:
    """Execute ifbench native built-in evaluation suite."""
    _library()  # stops before the first request when something is missing
    return _finish(run_eval_suite(
        eval_name="ifbench",
        model_name=model_name,
        base_url=base_url,
        concurrency=concurrency,
        samples=_load_ifbench_samples(),
        async_eval_fn=_check_replies,
        declared_scoring_mode="deterministic",
        supports_attempts=True,  # each reply is checked on its own
        thinking=enable_thinking,
        extra_payload=kwargs.get("extra_payload"),
        limit=kwargs.get("limit"),
        max_output_tokens=kwargs.get("max_output_tokens"),
        official_sampling=OFFICIAL_SAMPLING,
    ))
