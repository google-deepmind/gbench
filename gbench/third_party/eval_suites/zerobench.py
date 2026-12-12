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

# Evaluation Suite: zerobench
# Description: ZeroBench (100 impossible-for-frontier multi-image visual reasoning questions)

"""gbench native built-in runner for zerobench (Multimodal Vision & Grounding).

Loads the gated `jonathan-roberts1/zerobench` dataset at a pinned HuggingFace commit
(`split="zerobench"`, 100 main questions; optional `GBENCH_ZEROBENCH_SPLIT=zerobench_subquestions`
for the 334-question subquestions split).

Protocol follows the verbatim ZeroBench README:
- Prompt appends: `Let's think step by step and give the final answer in curly braces, like this: {final answer}`
- Every image in `question_images_decoded` is encoded as a base64 data-URI before the text turn.
- Extraction reads the last `{...}` span from the response (after stripping thinking tags).
- Scoring is pass@1 case-insensitive exact string match against `question_answer`.

`jonathan-roberts1/zerobench` is gated on HuggingFace Hub: auth/permission failures raise
`infra_required` with clear `HF_TOKEN` setup instructions.

Sampling: follows gbench's rule (1.0 with `--thinking`, 0.0 without; override globally with
`--temperature` or per suite with `GBENCH_ZEROBENCH_TEMPERATURE`); `OFFICIAL_SAMPLING` sends
no fixed upstream temperature or `max_tokens`.
"""

import base64
import io
import logging
import os
import re
from typing import Any, Dict, List, Optional, Tuple

from .base import (OfficialSampling, apply_shard, finalize_shard_fields, run_eval_suite,
                   strip_thinking_tags)
from .limit_plan import base_attempts, eval_limit_plan
from .metrics import record_budget_cutoffs
from .sampling import presharded_for_base, stratified_sample
from .swebench_common import infra_required

logger = logging.getLogger(__name__)

PILLAR = "Multimodal Vision & Grounding"
DOCS_URL = "docs/evals/zerobench.md"

#: ZeroBench dataset on HuggingFace Hub (gated).
_DATASET = "jonathan-roberts1/zerobench"
_REVISION = "8fcdfd9138c802cac52b774b36946e70f738f500"
_VALID_SPLITS = ("zerobench", "zerobench_subquestions")
SPLIT_ENV = "GBENCH_ZEROBENCH_SPLIT"

#: Verbatim ZeroBench README instruction suffix.
ZEROBENCH_INSTRUCTION = (
    "Let's think step by step and give the final answer in curly braces, "
    "like this: {final answer}"
)

OFFICIAL_SAMPLING = OfficialSampling(
    reference="jonathan-roberts1/zerobench README @8fcdfd91 (pass@1 exact match inside {final answer})",
    send_temperature=False,
    send_max_tokens=False,
)


def resolve_split() -> str:
    """Active ZeroBench split (`zerobench` default, or `zerobench_subquestions`)."""
    raw = (os.environ.get(SPLIT_ENV) or "").strip() or "zerobench"
    if raw not in _VALID_SPLITS:
        raise RuntimeError(
            f"zerobench: invalid {SPLIT_ENV}={raw!r}; expected one of {_VALID_SPLITS}"
        )
    return raw


def _is_gated_auth_error(exc: Exception) -> bool:
    name = type(exc).__name__.lower()
    msg = str(exc).lower()
    return (
        "gated" in name
        or "gated" in msg
        or "401" in msg
        or "403" in msg
        or "unauthorized" in msg
        or "authenticated" in msg
        or "hf_token" in msg
    )


def _encode_image(img: Any) -> str:
    """Convert a PIL Image, raw bytes, or HF image dict into a data URI."""
    if isinstance(img, str) and img.startswith("data:"):
        return img
    if isinstance(img, dict) and img.get("bytes"):
        raw = img["bytes"]
        return f"data:image/png;base64,{base64.b64encode(raw).decode('utf-8')}"
    if isinstance(img, (bytes, bytearray)):
        return f"data:image/png;base64,{base64.b64encode(bytes(img)).decode('utf-8')}"
    buf = io.BytesIO()
    fmt = getattr(img, "format", None) or "PNG"
    if fmt.upper() not in ("PNG", "JPEG", "WEBP"):
        fmt = "PNG"
    if fmt.upper() == "JPEG" and getattr(img, "mode", None) not in ("RGB", "L", None):
        img = img.convert("RGB")
    img.save(buf, format=fmt)
    mime = "image/jpeg" if fmt.upper() == "JPEG" else f"image/{fmt.lower()}"
    return f"data:{mime};base64,{base64.b64encode(buf.getvalue()).decode('utf-8')}"


def extract_curly_answer(text: Optional[str]) -> Optional[str]:
    """Extract the last `{...}` answer span from a ZeroBench response."""
    if not text:
        return None
    cleaned = strip_thinking_tags(text)
    matches = re.findall(r"\{([^{}]+)\}", cleaned)
    if not matches:
        return None
    return matches[-1].strip()


def _eval_zerobench(response_text: str, gold: Any) -> bool:
    """ZeroBench pass@1 case-insensitive exact match on extracted `{final answer}`."""
    pred = extract_curly_answer(response_text)
    if pred is None or gold is None:
        return False
    return pred.strip().lower() == str(gold).strip().lower()


def _load_zerobench_samples(
    limit: Optional[int] = None,
    split: Optional[str] = None,
) -> Tuple[List[Tuple[List[Dict[str, Any]], str, Dict[str, Any]]], int, str]:
    """Load `jonathan-roberts1/zerobench` (pinned); fail closed on gated auth errors."""
    active_split = split or resolve_split()
    try:
        from datasets import load_dataset
        ds = load_dataset(_DATASET, split=active_split, revision=_REVISION)
        rows = list(ds)
    except Exception as e:  # noqa: BLE001
        if _is_gated_auth_error(e):
            raise infra_required(
                "zerobench",
                f"{_DATASET}@{_REVISION[:8]} is a gated HuggingFace dataset. Accept its terms "
                f"on https://huggingface.co/datasets/{_DATASET} and export HF_TOKEN (see "
                f"{DOCS_URL}). Underlying error: {type(e).__name__}: {e}",
                DOCS_URL,
            ) from e
        logger.error("Failed to load dataset for zerobench: %s", e)
        raise RuntimeError(f"Could not load dataset for zerobench: {e}") from e

    if not rows:
        raise RuntimeError(f"Dataset for zerobench (split={active_split}) returned empty rows")

    full_size = len(rows)
    rows, _ = apply_shard(rows, "zerobench")
    rows = stratified_sample(rows, limit, None, seed=f"zerobench:{active_split}")

    samples: List[Tuple[List[Dict[str, Any]], str, Dict[str, Any]]] = []
    for idx, item in enumerate(rows):
        qtext = item.get("question_text")
        gold = item.get("question_answer")
        if not qtext or gold is None:
            raise RuntimeError(
                "zerobench: unexpected dataset schema (missing 'question_text'/'question_answer'); "
                "refusing to fabricate sample data"
            )
        images = item.get("question_images_decoded") or []
        content: List[Dict[str, Any]] = []
        for img in images:
            if img is not None:
                content.append({"type": "image_url", "image_url": {"url": _encode_image(img)}})
        prompt_text = f"{str(qtext).rstrip()}\n\n{ZEROBENCH_INSTRUCTION}"
        content.append({"type": "text", "text": prompt_text})
        messages = [{"role": "user", "content": content}]
        qid = str(item.get("question_id") or f"zb_{idx}")
        samples.append((
            messages,
            str(gold),
            {"category": active_split, "question_id": qid, "num_images": len(images)},
        ))

    logger.info("Loaded %d zerobench samples (split=%s, full=%d).",
                len(samples), active_split, full_size)
    return samples, full_size, active_split


def run_zerobench(
    model_name: str,
    base_url: str,
    concurrency: int,
    enable_thinking: bool = False,
    **kwargs,
) -> Dict[str, Any]:
    """Execute zerobench native built-in evaluation suite."""
    limit = kwargs.get("limit")
    samples, full_size, active_split = _load_zerobench_samples(limit=limit)
    eval_plan = eval_limit_plan(
        "zerobench", limit, len(samples), attempts=base_attempts())
    result = run_eval_suite(
        eval_name="zerobench",
        model_name=model_name,
        base_url=base_url,
        concurrency=concurrency,
        samples=presharded_for_base(samples),
        eval_fn=_eval_zerobench,
        thinking=enable_thinking,
        extra_payload=kwargs.get("extra_payload"),
        limit=None,
        max_output_tokens=kwargs.get("max_output_tokens"),
        official_sampling=OFFICIAL_SAMPLING,
    )
    result["eval_limit_plan"] = eval_plan
    result["dataset"] = f"{_DATASET}@{_REVISION} ({active_split}, {full_size:,} questions)"
    result["zerobench_split"] = active_split
    result["metric"] = (
        "ZeroBench pass@1 exact match (case-insensitive) on the final answer extracted from "
        "{final answer}"
    )

    reasons: List[str] = []
    if active_split != "zerobench":
        reasons.append(f"{SPLIT_ENV}={active_split} (non-default subquestions split)")
    if limit:
        reasons.append(f"--eval-limit subset ({len(samples)} of {full_size} questions)")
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
