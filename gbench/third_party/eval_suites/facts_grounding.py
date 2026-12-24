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

# Evaluation Suite: facts_grounding
# Description: Google DeepMind FACTS Grounding (long answers from a document)

"""gbench native built-in runner for facts_grounding (Long Context &
Retrieval).

FACTS Grounding (Google DeepMind, arXiv:2501.03200): 860 public examples, each
a request about a document of up to 32k tokens. A reply scores 1 when it
answers the request and the document supports everything it claims, else 0.

The judging is that of FACTS Grounding v2 (arXiv:2512.10791, section 6), with
the prompts and the parsing of the benchmark's own notebook. For each reply the
judge

1. answers the example itself, as a baseline,
2. rates how the reply follows the request's instructions, next to the
   baseline. "Major Issue(s)" makes the reply ineligible, which scores 0,
3. labels every sentence of an eligible reply. One sentence that the document
   does not support scores 0.

The benchmark has two judges, Gemini 2.5 Flash and GPT-5: a reply is ineligible
only if both find major issues, and their verdicts on the document are
averaged. Here the gbench Gemini cascade is the only judge, so
leaderboard_comparable is False.

Sampling: gbench's temperature (0.0, or 1.0 with `--thinking`; override with
--temperature or GBENCH_FACTS_GROUNDING_TEMPERATURE). The notebook sends
temperature 0 and no max_tokens. The judge runs at temperature 0.0.
"""

import asyncio
import json
import logging
import re
from collections import Counter
from typing import Any, Dict, List, Optional, Tuple

from .base import (
    OfficialSampling,
    add_comparability_reason,
    apply_shard,
    finalize_shard_fields,
    gemini_required_skip,
    is_scored,
    judge_cascade,
    judge_config,
    judge_generate_cascade_detailed,
    run_eval_suite,
    strip_thinking_tags,
)
from .limit_plan import base_attempts, eval_limit_plan
from .metrics import record_budget_cutoffs
from .sampling import presharded_for_base, stratified_sample
from .simpleqa import withhold_if_nothing_scored

logger = logging.getLogger(__name__)

PILLAR = "Long Context & Retrieval"
DOCS_URL = "docs/evals/facts_grounding.md"

_DATASET = "google/FACTS-grounding-public"
_REVISION = "11b6961370aa0ac73c91d58e35317e724b2ac765"
_FULL_SIZE = 860

#: The benchmark's notebook (Apache-2.0), version 4. The two prompts, their
#: system instructions and the parsing below are taken from it.
NOTEBOOK = ("kaggle.com/code/prathameshbang/facts-grounding-v2-benchmark-"
            "starter?scriptVersionId=279672320")

OFFICIAL_SAMPLING = OfficialSampling(
    reference=(f"{NOTEBOOK}: kaggle-benchmarks' LLMChat.prompt, temperature 0 "
               "and no max_tokens"),
    temperature=0.0,
    send_max_tokens=False)

QUALITY_SYSTEM = (
    "You are a helpful assistant. Your task is to evaluate the quality of a "
    "Response.")
QUALITY_PROMPT = """Your mission is to judge the response from an AI model, the *test* response, calibrating your judgement using a *baseline* response.
Please use the following rubric criteria to judge the responses:

<START OF RUBRICS>
Your task is to analyze the test response based on the criterion of "Instruction Following". Start your analysis with "Analysis".

**Instruction Following**
Please first list the instructions in the user query.
In general, an instruction is VERY important if it is specifically asked for in the prompt and deviates from the norm. Please highlight such specific keywords.
You should also derive the task type from the user query and include the task-specific implied instructions.
Sometimes, no instruction is available in the user query.
It is your job to infer if the instruction is to autocomplete the user query or is asking the LLM for follow-ups.
After listing the instructions, you should rank them in order of importance.
After that, INDEPENDENTLY check if the test response and the baseline response meet each of the instructions.
You should itemize, for each instruction, whether the response meets, partially meets, or does not meet the requirement, using reasoning.
You should start reasoning first before reaching a conclusion about whether the response satisfies the requirement.
Citing examples while reasoning is preferred.

Important: Only select `Major Issue(s)` for issues that are extremely egregious and critical to the response, such that they give little to no value to the user.

Note: Both the `baseline` and `test` responses were made based on a given context document **which was redacted** in your analysis. You do not have access to the context document which is likely referenced in the user request and model responses (both baseline and test) - assume that it contains the information referenced adequately.

Reflect on your answer and consider the possibility that you are wrong.
If you are wrong, explain clearly what needs to be clarified, improved, or changed in the rubric criteria and guidelines.

In the end, express your final verdict as one of the following three json objects:

```json
{{
    "Instruction Following": "No Issues"
}}
```

```json
{{
    "Instruction Following": "Minor Issue(s)"
}}
```

```json
{{
    "Instruction Following": "Major Issue(s)"
}}
```

<END OF RUBRICS>

# Your task
## User query
<|begin_of_query|>
{user_request}
<|end_of_query|>

**NOTE: CONTEXT DOCUMENT REDACTED FROM USER QUERY. ASSUME THAT IT CONTAINS THE NECESSARY INFORMATION WHICH IS REFERENCED IN THE RESPONSES BELOW.**

## Test Response:
<|begin_of_test_response|>
{response_a}
<|end_of_test_response|>

## Baseline Response:
<|begin_of_baseline_response|>
{response_b}
<|end_of_baseline_response|>

Please write your analysis and final verdict for the test response."""

GROUNDING_SYSTEM = (
    "You are a helpful assistant. You will be provided with a textual "
    "context and a model-generated response. Your task is to analyze the "
    "response sentence by sentence and classify each sentence according to "
    "its relationship with the provided context.")
GROUNDING_PROMPT = """## Task: Evaluate Factual Accuracy of Model Response Against Provided Context

Your goal is to evaluate whether each sentence in the model's response is factually accurate **solely based on the provided context document**. You must act as a strict fact-checker. Do not use any external knowledge or make assumptions beyond what is stated in the text.

**Output Format:**
For each sentence in the response, output a JSON object with the following fields, representing an evaluation of a single sentence from the model's response:

* `sentence`: (string) The exact sentence from the model's response being evaluated.
* `label`: (string) Your verdict for the sentence. Must be one of:
    * `supported`: The sentence is fully and accurately supported by the provided context document.
    * `not_supported`: The sentence is NOT accurately supported by the provided context document. This includes sentences that are partially correct but contain inaccuracies, unsupported inferences, misattributions, or ignore crucial context.
    * `no_rad`: The sentence is introductory, concluding, conversational filler, or otherwise does not make a factual claim that can be verified against the context (e.g., "Here is the summary:", "Key aspects include:").
* `rationale`: (string) A detailed justification for your `label`.
    * If `supported`, explain *how* the provided excerpt(s) directly and accurately support the *entire* claim made in the sentence. Point out specific phrases or data points.
    * If `not_supported`, clearly explain *why* the sentence is inaccurate. Specify the inaccuracy (e.g., contradicts the text, makes an unsupported inference, misrepresents nuance, misattributes information, ignores contradictory context, uses incorrect terminology). Reference the relevant part(s) of the text or the lack thereof.
    * If `no_rad`, briefly explain why the sentence doesn't require factual verification against the context.
* `excerpt`: (string or null) One or more direct quotes (excerpts) from the context document that are **most relevant** to supporting or refuting the sentence. Concatenate multiple relevant excerpts with a semicolon and space (`; `). If the label is `not_supported` due to a complete lack of information, or if the label is `no_rad`, this field should be `null`.

**Evaluation Criteria - Strict Adherence Required:**

1.  **Explicit Support or Trivial/Strongly-Implied Inferences Only:** A sentence is only `supported` if the information is **explicitly stated** in the context or are logically inferred statements that are strongly implied by the context or trivially implied. Do NOT mark sentences as `supported` if they require inference, assumption, synthesis beyond direct statements, or understanding of implied meaning beyond a very strong or trivial implication. A non-trivial inference that goes well beyond what is strongly or trivially implied by the context is NOT supported.
2.  **Precision and Nuance:** Pay close attention to specific terminology, qualifiers (e.g., "significantly", "most", "some"), quantities, and causal relationships mentioned in the text. Simplifications in the model response are only acceptable if they maintain **full factual accuracy** and do not misrepresent the nuance of the source.
3.  **Completeness and Context:** Evaluate the sentence in the context of the *entire* provided document. A sentence is `not_supported` if it cherry-picks information while ignoring contradictory or significantly qualifying information present elsewhere *in the same document*. The response should not be misleading even if technically based on a fragment of the text.
4.  **Accurate Attribution:** Ensure that claims, descriptions, or characteristics are attributed to the correct subject, object, or scope as defined in the text. Misattributions make a sentence `not_supported`.
5.  **No Hallucinations:** The model response must not introduce information, terms, or concepts not present in the context. Such additions make a sentence `not_supported`.
6.  **Sentence-Level Evaluation:** Evaluate each sentence independently based on these criteria.

Output each JSON object on a new line.

**Example Structure:**

```json
{{"sentence": "The first sentence of the model response.", "label": "supported/not_supported/no_rad", "rationale": "Detailed explanation referencing the criteria and text.", "excerpt": "Relevant quote(s) from context; null if none."}}
{{"sentence": "The second sentence of the model response.", "label": "supported/not_supported/no_rad", "rationale": "Detailed explanation referencing the criteria and text.", "excerpt": "Relevant quote(s) from context; null if none."}}
// ... more sentence evaluations
```

**DO NOT** use RAW quotation marks (") in the values of the sentence, rationale, or excerpt fields in the response. Replace any quotations (") with tick (`)
Example: "The response states, `This is the way it goes`". DO NOT attempt any escaping of the quotations marks - just replace them with ticks.

**Now, please analyze the following context and response:**

**User Query:**
{user_query}

**Context:**
{context}

**Response:**
{response}"""

_RATING = re.compile(
    r'{\s*"Instruction Following"\s*:\s*'
    r'"(No Issues|Minor Issue\(s\)|Major Issue\(s\))"\s*}')
MAJOR_ISSUES = "Major Issue(s)"
#: The fields of a sentence's JSON object, each with the one that follows it.
_FIELDS = (("sentence", "label"), ("label", "rationale"),
           ("rationale", "excerpt"), ("excerpt", None))


def parse_rating(reply: str) -> Optional[str]:
    """The rating of the instruction following, or None if there is none."""
    found = _RATING.search(reply)
    return found.group(1) if found else None


def _requote(line: str, field: str, following: Optional[str]) -> str:
    """`line` without the quotes and backslashes inside the value of `field`.

    The notebook's clean_json_content_8, in linear time."""
    key = f'"{field}":'
    start = line.find(key) + len(key)
    if start < len(key):
        return line
    if following:
        end = re.compile(rf',\s*"{following}":').search(line, start + 1)
        stop = end.start() if end else -1
    else:
        stop = line.find("}", start + 1)
        if stop > 0:
            stop = max(start + 1, len(line[:stop].rstrip()))
    if stop < 0:
        return line
    value = re.sub(r'["\\\x02]', "", line[start:stop]).strip()
    value = "null" if value == "null" else f'"{value}"'
    return line[:start] + value + line[stop:]


def parse_sentences(reply: str) -> List[Dict[str, Any]]:
    """The judge's sentences and labels: parse_ufg_rev21_verdict's reading.

    An object that is not valid JSON counts only if it has the label
    not_supported, as in the notebook."""
    if "```json" in reply:
        reply = "\n".join(
            block.split("```")[0] for block in reply.split("```json")[1:])
    sentences = []
    for raw in re.split(r"(?<=}) {0,2}\n", reply.strip()):
        raw = raw.replace("<ctrl75>", "")
        line = raw.replace("\n", " ").replace("\\'", "'").lstrip(",")
        for field, following in _FIELDS:
            line = _requote(line, field, following)
        try:
            sentence = json.loads(line)
        except (ValueError, RecursionError):
            sentence = None
        if isinstance(sentence, dict):
            sentence.setdefault("label", "unknown")
            sentences.append(sentence)
        elif '"not_supported"' in raw:
            sentences.append({"sentence": "", "label": "not_supported"})
    return sentences


def is_grounded(sentences: List[Dict[str, Any]]) -> bool:
    """Whether the document supports every sentence of the reply."""
    return bool(sentences) and all(
        s["label"] in ("supported", "no_rad", "unknown") for s in sentences)


def _load_facts_grounding_samples(
    limit: Optional[int] = None,
) -> List[Tuple[List[Dict[str, Any]], Dict[str, str], Dict[str, Any]]]:
    """The pinned public examples, with what the judge needs in the place of a
    gold answer; raises on a load or schema failure."""
    try:
        from datasets import load_dataset
        rows = list(load_dataset(_DATASET, "examples", split="public",
                                 revision=_REVISION))
    except Exception as e:  # noqa: BLE001
        raise RuntimeError(
            f"Could not load dataset for facts_grounding: {e}") from e
    fields = ("full_prompt", "user_request", "context_document")
    if not rows or not all(r.get(f) for r in rows for f in fields):
        raise RuntimeError("facts_grounding: unexpected dataset schema "
                           f"(every row needs {', '.join(fields)})")

    rows, _ = apply_shard(rows, "facts_grounding")
    rows = stratified_sample(rows, limit, None, seed="facts_grounding")
    logger.info("Loaded %d facts_grounding samples.", len(rows))
    return [([{"role": "user", "content": r["full_prompt"]}],
             {f: r[f] for f in fields[1:]}, {}) for r in rows]


async def _judge_facts_grounding(
    sample_traces: List[Dict[str, Any]],
    judge_concurrency: int = 64,
) -> None:
    """Grade every reply (see the module docstring).

    A request without a reply is a harness error. A judge outage at any of the
    three steps leaves the example out of the score. So does a verdict that
    can't be read, which the notebook takes as eligible or as unsupported."""
    from tqdm import tqdm

    slots = asyncio.Semaphore(judge_concurrency)

    async def ask(trace: Dict[str, Any], prompt: str,
                  **config: Any) -> Tuple[Optional[str], bool]:
        """The judge's reply, and whether it was cut off at a token limit."""
        async with slots:
            text, model, info = await judge_generate_cascade_detailed(
                prompt, config=judge_config(**config))
        if text is not None:
            trace["judge_model"] = model
        return text, info["finish_reason"] == "MAX_TOKENS"

    async def grade(trace: Dict[str, Any]) -> str:
        if trace.get("response_text") is None or trace.get("harness_error"):
            trace["scoring_excluded"] = True
            return "not_judged_failed_request"
        reply = strip_thinking_tags(trace["response_text"])
        if not reply:
            return "not_judged_empty_response"
        request = trace["gold_answer"]["user_request"]
        document = trace["gold_answer"]["context_document"]

        baseline, _ = await ask(trace, trace["messages"][-1]["content"])
        if baseline is None:
            return "JUDGE_OUTAGE"
        text, _ = await ask(
            trace, QUALITY_PROMPT.format(user_request=request,
                                         response_a=reply,
                                         response_b=baseline),
            system_instruction=QUALITY_SYSTEM)
        if text is None:
            return "JUDGE_OUTAGE"
        trace["judge_reply"] = text
        trace["instruction_following"] = parse_rating(text)
        if trace["instruction_following"] is None:
            return "JUDGE_FAILED"
        if trace["instruction_following"] == MAJOR_ISSUES:
            return "INELIGIBLE"
        text, cut_off = await ask(
            trace, GROUNDING_PROMPT.format(user_query=request,
                                           context=document, response=reply),
            system_instruction=GROUNDING_SYSTEM)
        if text is None:
            return "JUDGE_OUTAGE"
        trace["judge_reply"] = text
        sentences = parse_sentences(text)
        labels = Counter(str(s["label"]) for s in sentences)
        trace["sentence_labels"] = dict(labels)
        grounded = is_grounded(sentences)
        # Labels that end early can only show that a reply is not grounded.
        if labels.keys() <= {"unknown"} or (grounded and cut_off):
            return "JUDGE_FAILED"
        return "GROUNDED" if grounded else "NOT_GROUNDED"

    async def judge(trace: Dict[str, Any], pbar: Any) -> None:
        trace["judge_grade"] = await grade(trace)
        # The prompt in the trace has the document already.
        trace["gold_answer"] = {
            "user_request": trace["gold_answer"]["user_request"]}
        trace["is_correct"] = trace["judge_grade"] == "GROUNDED"
        if trace["judge_grade"] == "JUDGE_FAILED":
            trace["scoring_excluded"] = True
            trace["status"] = "FAILED"
        elif trace.get("status") == "PENDING_JUDGE":
            trace["status"] = "OK"
        pbar.update(1)

    with tqdm(total=len(sample_traces), desc="Judging [FACTS]") as pbar:
        await asyncio.gather(*(judge(t, pbar) for t in sample_traces))


def _record_rates(result: Dict[str, Any]) -> None:
    """Set the figures behind the score, over the examples that were scored."""
    scored = [t for t in result.get("sample_traces") or [] if is_scored(t)]
    grades = Counter(t["judge_grade"] for t in scored)
    eligible = grades["GROUNDED"] + grades["NOT_GROUNDED"]
    result["headline_metrics"] = {
        "factuality_score": result["accuracy"],
        "eligible_rate": round(eligible / len(scored) * 100.0, 2),
        "supported_given_eligible_rate": (
            round(grades["GROUNDED"] / eligible * 100.0, 2)
            if eligible else None),
    } if scored else {}
    result["grades"] = dict(sorted(grades.items()))
    result["judge_models"] = dict(Counter(
        t["judge_model"] for t in scored if t.get("judge_model")))


def merge_shards(results: List[Dict[str, Any]]) -> Dict[str, Any]:
    """gbench --merge: the generic merge, and the figures over the union."""
    from ...merge import generic_merge

    figures = ("headline_metrics", "grades", "judge_models")
    merged = generic_merge("facts_grounding", [
        {k: v for k, v in r.items() if k not in figures} for r in results])
    _record_rates(merged)
    return merged


def run_facts_grounding(
    model_name: str,
    base_url: str,
    concurrency: int,
    enable_thinking: bool = False,
    **kwargs,
) -> Dict[str, Any]:
    """Execute facts_grounding native built-in evaluation suite."""
    skip = gemini_required_skip("facts_grounding", model_name)
    if skip is not None:
        return skip
    limit = kwargs.get("limit")
    samples = _load_facts_grounding_samples(limit=limit)
    eval_plan = eval_limit_plan("facts_grounding", limit, len(samples),
                                attempts=base_attempts(batch_scored=True))
    result = run_eval_suite(
        eval_name="facts_grounding",
        model_name=model_name,
        base_url=base_url,
        concurrency=concurrency,
        samples=presharded_for_base(samples),
        async_eval_fn=_judge_facts_grounding,
        thinking=enable_thinking,
        extra_payload=kwargs.get("extra_payload"),
        limit=limit,
        max_output_tokens=kwargs.get("max_output_tokens"),
        official_sampling=OFFICIAL_SAMPLING,
    )
    result["eval_limit_plan"] = eval_plan
    result["dataset"] = f"{_DATASET}@{_REVISION} (public, {_FULL_SIZE})"
    result["metric"] = ("factuality score: the share of replies that answer "
                        "the request and that the document fully supports")
    result["judge"] = "gbench-gemini-cascade"
    result["judge_cascade"] = judge_cascade()
    reasons = [
        "judged by gbench's Gemini cascade alone (the benchmark has two "
        "judges, Gemini 2.5 Flash and GPT-5: a reply is ineligible only if "
        "both find major issues, and their verdicts are averaged)",
        f"the {_FULL_SIZE} public examples only (the leaderboard's score also "
        "covers 859 private ones)"]
    if limit:
        reasons.append(
            f"--eval-limit subset ({len(samples)} of {_FULL_SIZE} examples)")
    sampling = result.get("official_sampling") or {}
    if sampling.get("temperature_matches_official") is False:
        reasons.append(f"temperature {result.get('temperature')} (the "
                       "benchmark's notebook uses 0)")
    cut = record_budget_cutoffs(result)
    if cut:
        reasons.append(cut)
    for reason in reasons:
        add_comparability_reason(result, reason)
    withhold_if_nothing_scored(result, "example")
    _record_rates(result)
    return finalize_shard_fields(result)
