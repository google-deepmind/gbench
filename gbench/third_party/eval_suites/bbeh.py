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
# Evaluation Suite: bbeh
# Description: BIG-Bench Extra Hard (4,520 questions, 23 reasoning tasks)

"""gbench native built-in runner for bbeh (General Knowledge & Scientific
Reasoning).

BIG-Bench Extra Hard (Google DeepMind, arXiv:2502.19187): 4,520 questions from
23 tasks, each a harder replacement for a task of BIG-Bench Hard.

- The prompt is the question and the instruction that the paper puts after it.
- A reply is scored by the authors' evaluate.py, copied below.
- `accuracy` is the micro average over all questions, as in table 5 of the
  Gemma 4 report. `headline_metrics` adds the paper's main score, a harmonic
  mean over the tasks, and the accuracy on the 460 questions of BBEH Mini.

Sampling: greedy with at most 8k output tokens, as the authors ran models
without thinking. With `--thinking`, temperature 1.0 and the run's own token
budget. Override the temperature with --temperature or
GBENCH_BBEH_TEMPERATURE.
"""

import logging
from typing import Any, Dict, List, Tuple

from .base import (
    OfficialSampling,
    finalize_shard_fields,
    is_scored,
    run_eval_suite,
)
from .metrics import record_budget_cutoffs

logger = logging.getLogger(__name__)

PILLAR = "General Knowledge & Scientific Reasoning"
DOCS_URL = "docs/evals/bbeh.md"

DATASET_ID = "BBEH/bbeh"
DATASET_REVISION = "08e07a803851822c04399782ece3c4a07ce419f9"
_FULL_SIZE = 4520

#: "a maximum of 8k output tokens"
_MAX_TOKENS = 8192

OFFICIAL_SAMPLING = OfficialSampling(
    reference=("Mehran Kazemi, first author of the paper, in "
               "github.com/google-deepmind/bbeh/issues/9 (May 15, 2025): "
               "temperature 0.0, at most 8k output tokens for models without "
               "thinking"),
    temperature=0.0,
    max_tokens=_MAX_TOKENS)

#: The instruction after every question (the paper's last appendix).
PROMPT_SUFFIX = (
    "Think step by step, and when you provide the final answer, please use "
    'the prefix "The answer is:" without any modification, and provide the '
    "answer directly, with no formatting, no bolding, and no markup. For "
    'instance: "The answer is: 42" or "The answer is: yes". If the question '
    "is multiple choice with a single correct answer, the final answer must "
    "only be the letter corresponding to the correct answer. For example, "
    '"The answer is: (a)".')


# --- bbeh/evaluate.py of google-deepmind/bbeh at commit 80d12ca9 ------------

def strip_latex(response: str) -> str:
    if response.startswith("$") and response.endswith("$"):
        response = response[1:-1]
    if "boxed{" in response and response.endswith("}"):
        response = response[0:-1].split("boxed{")[1]
    if "text{" in response and response.endswith("}"):
        response = response[0:-1].split("text{")[1]
    if "texttt{" in response and response.endswith("}"):
        response = response[0:-1].split("texttt{")[1]
    return response


def extract_answer(sample: str) -> str:
    """Extracts the final answer from the sample."""
    answer_prefixes = [
        "The answer is:",
        "The final answer is ",
        "The final answer is: ",
        "The answer is "
    ]
    answer = sample
    for answer_prefix in answer_prefixes:
        if answer_prefix in answer:
            answer = answer.split(answer_prefix)[-1].strip()
    if answer.endswith("."):
        answer = answer[:-1]
    return strip_latex(answer)


def fuzzy_match(prediction: str, reference: str) -> bool:
    """Fuzzy match function for BigBench Extra Hard."""
    if prediction == reference:
        return True

    # (a) vs a
    if len(prediction) == 3 and prediction[0] == "(" and prediction[-1] == ")":
        return prediction[1] == reference
    if len(reference) == 3 and reference[0] == "(" and reference[-1] == ")":
        return reference[1] == prediction

    # Numbers
    try:
        if float(prediction) == float(reference):
            return True
    except ValueError:
        pass

    # quote issues
    if prediction.replace("'", "") == reference.replace("'", ""):
        return True

    # Bracket issues
    if f"[{reference}]" == prediction or f"[{prediction}]" == reference:
        return True

    # Question mark issues
    if prediction.endswith("?") and prediction[:-1] == reference:
        return True

    return False


def preprocess_sample(sample: str) -> str:
    prediction = extract_answer(sample.strip()).lower()
    prediction = prediction.replace(", ", ",").replace("**", "")
    prediction = prediction.split("\n")[0]
    prediction = prediction[0:-1] if prediction.endswith(".") else prediction
    return prediction


def preprocess_reference(reference: str) -> str:
    reference = reference.strip().lower()
    reference = reference.replace(", ", ",")
    return reference


def evaluate_correctness(sample: str, reference: str) -> bool:
    prediction = preprocess_sample(sample)
    reference = preprocess_reference(reference)
    return fuzzy_match(prediction, reference)


# --- end of evaluate.py ------------------------------------------------------

def _load_bbeh_samples() -> List[Tuple[List[Dict[str, Any]], Any,
                                       Dict[str, Any]]]:
    from datasets import load_dataset

    samples = []
    seen: Dict[str, int] = {}
    for row in load_dataset(DATASET_ID, split="train",
                            revision=DATASET_REVISION):
        task = row["task"].replace(" ", "_")
        number = seen[task] = seen.get(task, -1) + 1
        samples.append((
            [{"role": "user",
              "content": f"{row['input']}\n\n{PROMPT_SUFFIX}"}],
            {"target": row["target"], "mini": bool(row["mini"])},
            {"category": task, "sample_id": f"{task}/{number}"}))
    return samples


def score_bbeh(reply: str, gold: Dict[str, Any]) -> bool:
    """Whether the authors' scorer accepts a reply. A reply without any text
    is wrong (for a target "[]" theirs would accept it)."""
    return bool((reply or "").strip()) and evaluate_correctness(
        reply, gold["target"])


def _headline_metrics(result: Dict[str, Any]) -> Dict[str, Any]:
    """The micro average, the paper's harmonic mean over the tasks and the
    accuracy on BBEH Mini."""
    scored = [t for t in result["sample_traces"] if is_scored(t)]
    if not scored:
        return {}
    by_task: Dict[str, List[bool]] = {}
    for trace in scored:
        by_task.setdefault(trace["category"], []).append(
            bool(trace.get("is_correct")))
    mini = [bool(t.get("is_correct")) for t in scored
            if t["gold_answer"]["mini"]]

    def percent(verdicts: List[bool]) -> float:
        return sum(verdicts) / len(verdicts) * 100.0

    return {
        "micro_accuracy": result["accuracy"],
        # The paper adds 1 to every task's accuracy, so none is 0.
        "harmonic_mean": round(len(by_task) / sum(
            1 / (percent(v) + 1) for v in by_task.values()), 2),
        "mini_accuracy": round(percent(mini), 2) if mini else None,
    }


def _finish(result: Dict[str, Any]) -> Dict[str, Any]:
    """The suite's result from base's, or from the merged shards' (see
    merge_shards)."""
    result["dataset"] = f"{DATASET_ID}@{DATASET_REVISION}"
    result["metric"] = "micro accuracy (%) over all questions"
    result["headline_metrics"] = _headline_metrics(result)
    reasons = []
    plan = result["eval_limit_plan"]
    if plan["limit"] and plan["samples"] < _FULL_SIZE:
        reasons.append(f"--eval-limit subset ({plan['samples']:,} of "
                       f"{_FULL_SIZE:,} questions)")
    if not result["official_sampling"]["temperature_matches_official"]:
        reasons.append(f"temperature {result['temperature']} (the authors' "
                       "runs are greedy)")
    if result.get("decoding_penalties"):
        reasons.append(f"decoding penalties {result['decoding_penalties']}")
    # A request without a reply is not scored, an empty reply is wrong.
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
    return merge_and_finish("bbeh", results, _finish)


def run_bbeh(
    model_name: str,
    base_url: str,
    concurrency: int,
    enable_thinking: bool = False,
    **kwargs,
) -> Dict[str, Any]:
    """Execute bbeh native built-in evaluation suite."""
    return _finish(run_eval_suite(
        eval_name="bbeh",
        model_name=model_name,
        base_url=base_url,
        concurrency=concurrency,
        samples=_load_bbeh_samples(),
        eval_fn=score_bbeh,
        thinking=enable_thinking,
        extra_payload=kwargs.get("extra_payload"),
        limit=kwargs.get("limit"),
        max_output_tokens=kwargs.get("max_output_tokens"),
        official_sampling=OFFICIAL_SAMPLING,
    ))
