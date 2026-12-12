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

# Evaluation Suite: babyvision
# Description: BabyVision (388 early-visual-reasoning tasks, UnipatAI/BabyVision)

"""gbench native built-in runner for babyvision (Multimodal Vision & Grounding).

Loads `UnipatAI/BabyVision` (`split="train"`, 388 tasks, MIT) at a pinned HuggingFace commit
and follows the verbatim `UniPat-AI/BabyVision` (`babyvision_eval/`) evaluation protocol:
- Choice questions format options with `(A) ... (B) ...` (`format_choices`) and append
  `Think about the question and give your final answer in \\boxed{Answer} format.`
- Extracts the last `\\boxed{...}` (supporting nested braces via stdlib balanced-brace scan,
  or `<|begin_of_box|>...<|end_of_box|>`) after stripping thinking tags.
- Grades extracted answers with the verbatim `LLM_JUDGE_PROMPT` over gbench's Gemini judge
  cascade (`True`/`False`), reporting overall accuracy and per-`type` accuracy.

Sampling: follows gbench's rule (1.0 with `--thinking`, 0.0 without; override globally with
`--temperature` or per suite with `GBENCH_BABYVISION_TEMPERATURE`); `OFFICIAL_SAMPLING` sends
no fixed upstream temperature or `max_tokens`.
"""

import asyncio
import base64
import io
import logging
import re
from collections import Counter
from typing import Any, Dict, List, Optional, Tuple

from .base import (OfficialSampling, apply_shard, finalize_shard_fields, gemini_required_skip,
                   is_scored, judge_cascade, judge_config, judge_generate_cascade, run_eval_suite,
                   strip_thinking_tags)
from .limit_plan import base_attempts, eval_limit_plan
from .metrics import record_budget_cutoffs
from .sampling import presharded_for_base, stratified_sample
from .simpleqa import withhold_if_nothing_scored

logger = logging.getLogger(__name__)

PILLAR = "Multimodal Vision & Grounding"
DOCS_URL = "docs/evals/babyvision.md"

#: BabyVision dataset on HuggingFace Hub (388 tasks, MIT).
_DATASET = "UnipatAI/BabyVision"
_REVISION = "849cbeea2b1d00ad334e9e1e2b49a1960c9ff3f3"
_FULL_SIZE = 388

OFFICIAL_SAMPLING = OfficialSampling(
    reference="UniPat-AI/BabyVision babyvision_eval/evaluate_model.py (\\boxed{Answer} + LLM judge)",
    send_temperature=False,
    send_max_tokens=False,
)

# Copied verbatim from UniPat-AI/BabyVision babyvision_eval/utils.py.
LLM_JUDGE_PROMPT = """You are a careful and strict evaluator. You will be given:

1. **Question**
2. **Ground Truth Answer** (correct answer)
3. **Model Output** (answer from another model)

**Your goal:** Determine if the Model Output **accurately matches** the Ground Truth Answer in meaning.

* Matching means: the facts, entities, and key details are equivalent, even if phrasing differs.
* Not matching means: the Model Output is wrong, incomplete, contains extra incorrect facts, or changes the meaning.

**Process (internal reasoning):**

1. Read and understand the Question, Ground Truth Answer, and Model Output.
2. Ignore small wording differences, formatting, or synonyms.
3. If all factual content matches, conclude `1`. Otherwise, conclude `0`.

**Important:**

* Think through your decision step-by-step **internally** before responding.
* In your final output, return **only** True or False, with no extra text or explanation.

**Output format:**

True

or

False

**Input:**

Question: {question},
Ground Truth Answer: {groundtruth},
Model Output: {modeloutput}
"""

_BOXED_SUFFIX = "\nThink about the question and give your final answer in \\boxed{Answer} format."


def format_choices(choices: Optional[List[str]]) -> str:
    """Verbatim BabyVision `format_choices`: formats options as `(A) ...`."""
    if not choices:
        return ""
    return "\n".join(f"({chr(65 + idx)}) {choice}" for idx, choice in enumerate(choices)).strip()


def extract_boxed_answer(text: Optional[str]) -> Optional[str]:
    """Extract the content of the last `\\boxed{...}` (supporting nested braces) or box tag."""
    if text is None:
        return None
    cleaned = strip_thinking_tags(text)
    marker = "\\boxed{"
    results: List[str] = []
    pos = 0
    while True:
        idx = cleaned.find(marker, pos)
        if idx == -1:
            break
        start = idx + len(marker)
        depth = 1
        i = start
        while i < len(cleaned) and depth > 0:
            ch = cleaned[i]
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
            i += 1
        if depth == 0:
            results.append(cleaned[start:i - 1])
            pos = i
        else:
            break
    if results:
        return results[-1].strip()

    alt = re.findall(r"<\|begin_of_box\|>(.*?)<\|end_of_box\|>", cleaned, re.DOTALL)
    if alt:
        return alt[-1].strip()
    return None


def parse_judge_bool(text: Optional[str]) -> Optional[bool]:
    """Parse `True` or `False` from the BabyVision LLM judge reply."""
    if not text:
        return None
    cleaned = strip_thinking_tags(text).strip().lower()
    if cleaned == "true" or re.search(r"\btrue\b", cleaned) and not re.search(r"\bfalse\b", cleaned):
        return True
    if cleaned == "false" or re.search(r"\bfalse\b", cleaned) and not re.search(r"\btrue\b", cleaned):
        return False
    # Fall back to last occurrence of true/false if reasoning leaked
    matches = re.findall(r"\b(true|false)\b", cleaned)
    if matches:
        return matches[-1] == "true"
    return None


def _encode_image(img: Any) -> str:
    if isinstance(img, str) and img.startswith("data:"):
        return img
    if isinstance(img, dict) and img.get("bytes"):
        return f"data:image/png;base64,{base64.b64encode(img['bytes']).decode('utf-8')}"
    if isinstance(img, (bytes, bytearray)):
        return f"data:image/png;base64,{base64.b64encode(bytes(img)).decode('utf-8')}"
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return f"data:image/png;base64,{base64.b64encode(buf.getvalue()).decode('utf-8')}"


def _load_babyvision_samples(
    limit: Optional[int] = None,
) -> List[Tuple[List[Dict[str, Any]], str, Dict[str, Any]]]:
    """Load `UnipatAI/BabyVision` from HuggingFace Hub (pinned)."""
    try:
        from datasets import load_dataset
        ds = load_dataset(_DATASET, split="train", revision=_REVISION)
        rows = list(ds)
    except Exception as e:  # noqa: BLE001
        logger.error("Failed to load dataset for babyvision: %s", e)
        raise RuntimeError(f"Could not load dataset for babyvision: {e}") from e

    if not rows:
        raise RuntimeError("Dataset for babyvision returned empty rows")

    rows, _ = apply_shard(rows, "babyvision")
    rows = stratified_sample(rows, limit, lambda r: (r or {}).get("type"), seed="babyvision")

    samples: List[Tuple[List[Dict[str, Any]], str, Dict[str, Any]]] = []
    for idx, item in enumerate(rows):
        raw_q = item.get("question")
        ans_type = str(item.get("ansType") or "blank").strip().lower()
        img = item.get("image")
        if not raw_q or img is None:
            raise RuntimeError(
                "babyvision: unexpected dataset schema (missing 'question'/'image'); "
                "refusing to fabricate sample data"
            )
        if ans_type == "choice":
            options = item.get("options") or []
            choice_ans = item.get("choiceAns")
            if choice_ans is None:
                raise RuntimeError("babyvision: choice row missing 'choiceAns'")
            question = f"{raw_q}\nChoices:\n{format_choices(list(options))}"
            gold = chr(65 + int(choice_ans))
        else:
            blank_ans = item.get("blankAns")
            if blank_ans is None:
                raise RuntimeError("babyvision: blank row missing 'blankAns'")
            question = str(raw_q)
            gold = str(blank_ans)

        prompt_text = question + _BOXED_SUFFIX
        messages = [{
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": _encode_image(img)}},
                {"type": "text", "text": prompt_text},
            ],
        }]
        vtype = str(item.get("type") or "unknown").strip() or "unknown"
        subtype = str(item.get("subtype") or "unknown").strip() or "unknown"
        samples.append((
            messages,
            gold,
            {
                "category": vtype,
                "type": vtype,
                "subtype": subtype,
                "task_id": str(item.get("taskId") or f"bv_{idx}"),
                "ans_type": ans_type,
                "question_for_judge": question,
            },
        ))

    logger.info("Loaded %d babyvision samples.", len(samples))
    return samples


async def _async_judge_babyvision(
    sample_traces: List[Dict[str, Any]],
    judge_concurrency: int = 64,
) -> None:
    """Grade BabyVision extracted answers with verbatim `LLM_JUDGE_PROMPT` over Gemini cascade."""
    from tqdm import tqdm

    semaphore = asyncio.Semaphore(judge_concurrency)
    cfg = judge_config()

    async def _judge_single(trace: Dict[str, Any], pbar: tqdm) -> None:
        resp_text = trace.get("response_text")
        if resp_text is None or trace.get("harness_error"):
            trace["is_correct"] = False
            trace["judge_grade"] = "not_judged_failed_request"
            trace["scoring_excluded"] = True
            pbar.update(1)
            return
        if not resp_text:
            trace["is_correct"] = False
            trace["judge_grade"] = "not_judged_empty_response"
            pbar.update(1)
            return

        extracted = extract_boxed_answer(resp_text)
        trace["extracted_answer"] = extracted
        if not extracted:
            trace["is_correct"] = False
            trace["judge_grade"] = "no_boxed_answer"
            trace["status"] = "OK"
            pbar.update(1)
            return

        meta = trace.get("extra_payload") or {}
        question = meta.get("question_for_judge") or ""
        gold = str(trace.get("gold_answer") or "")
        prompt = LLM_JUDGE_PROMPT.format(
            question=question, groundtruth=gold, modeloutput=extracted)

        async with semaphore:
            text, judge_used = await judge_generate_cascade(prompt, config=cfg)
        if text is None:
            trace["judge_grade"] = "JUDGE_OUTAGE"
            trace["status"] = "OK"
            pbar.update(1)
            return

        verdict = parse_judge_bool(text)
        trace["judge_model"] = judge_used
        trace["judge_reply"] = text.strip()
        if verdict is None:
            trace["is_correct"] = False
            trace["judge_grade"] = "JUDGE_FAILED"
            trace["scoring_excluded"] = True
            trace["status"] = "FAILED"
            pbar.update(1)
            return

        trace["is_correct"] = verdict
        trace["judge_grade"] = "True" if verdict else "False"
        trace["status"] = "OK"
        pbar.update(1)

    with tqdm(total=len(sample_traces), desc="Judging [BABYVISION]") as pbar:
        await asyncio.gather(*[_judge_single(t, pbar) for t in sample_traces])


def type_accuracies(traces: List[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    """Per-`type` accuracy summary over scored BabyVision traces."""
    buckets: Dict[str, List[bool]] = {}
    for t in traces:
        if not is_scored(t):
            continue
        vtype = str(t.get("category") or (t.get("extra_payload") or {}).get("type") or "unknown")
        buckets.setdefault(vtype, []).append(bool(t.get("is_correct")))
    return {
        k: {
            "correct": sum(v),
            "total": len(v),
            "accuracy": round(100.0 * sum(v) / len(v), 2) if v else None,
        }
        for k, v in sorted(buckets.items())
    }


def run_babyvision(
    model_name: str,
    base_url: str,
    concurrency: int,
    enable_thinking: bool = False,
    **kwargs,
) -> Dict[str, Any]:
    """Execute babyvision native built-in evaluation suite."""
    skip = gemini_required_skip("babyvision", model_name)
    if skip is not None:
        return skip
    limit = kwargs.get("limit")
    samples = _load_babyvision_samples(limit=limit)
    eval_plan = eval_limit_plan(
        "babyvision", limit, len(samples), attempts=base_attempts(batch_scored=True))
    result = run_eval_suite(
        eval_name="babyvision",
        model_name=model_name,
        base_url=base_url,
        concurrency=concurrency,
        samples=presharded_for_base(samples),
        async_eval_fn=_async_judge_babyvision,
        thinking=enable_thinking,
        extra_payload=kwargs.get("extra_payload"),
        limit=limit,
        max_output_tokens=kwargs.get("max_output_tokens"),
        official_sampling=OFFICIAL_SAMPLING,
    )
    result["eval_limit_plan"] = eval_plan
    result["dataset"] = f"{_DATASET}@{_REVISION} ({_FULL_SIZE} tasks)"
    traces = result.get("sample_traces") or []
    result["by_type"] = type_accuracies(traces)
    result["judge"] = "gbench-gemini-cascade"
    result["judge_models"] = dict(Counter(
        t["judge_model"] for t in traces if t.get("judge_model")))
    result["judge_cascade"] = judge_cascade()
    result["metric"] = (
        "BabyVision LLM-judged accuracy over extracted \\boxed{Answer} responses (headline) + "
        "per-type breakdown in by_type"
    )

    reasons = [
        "graded by gbench's standard Gemini cascade instead of upstream's judge model "
        "(a gbench convention)"
    ]
    if limit:
        reasons.append(f"--eval-limit subset ({len(samples)} of {_FULL_SIZE} tasks)")
    if (result.get("official_sampling") or {}).get("temperature_matches_official") is False:
        reasons.append(f"temperature {result.get('temperature')} (upstream specifies no fixed "
                       "temperature)")
    cut = record_budget_cutoffs(result)
    if cut:
        reasons.append(cut)
    result["leaderboard_comparable"] = False
    result["leaderboard_comparable_reason"] = "; ".join(reasons)
    withhold_if_nothing_scored(result)
    return finalize_shard_fields(result)
