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

# Evaluation Suite: arc_agi_2
# Description: ARC-AGI-2 (120-task public evaluation set from arcprize/ARC-AGI-2, pass@2)

"""gbench native built-in runner for arc_agi_2 (General Knowledge & Scientific Reasoning).

Loads the canonical 120-task ARC-AGI-2 public evaluation set from `arcprize/ARC-AGI-2` at a
pinned commit (`data/evaluation/*.json`, Apache-2.0), verified against its git tree SHA and
cached under `$GBENCH_CACHE_DIR/arc_agi_2/<commit>/evaluation`.

Protocol and scoring reuse `arc_agi.py` verbatim:
- Official ARC-Prize prompt (`_PROMPT_TEMPLATE`)
- Verbatim `arcprize/arc-agi-benchmarking` grid parser (`_parse_grid`)
- Canonical pass@2 per test pair, pair-fraction mean per task (`_score_per_task`), up to 2
  tries per attempt (`_retry_failed_tries`), whole-task sharding (`--shard I/N`).

Sampling: follows gbench's rule (1.0 with `--thinking`, 0.0 without; override globally with
`--temperature` or per suite with `GBENCH_ARC_AGI_2_TEMPERATURE`), reusing
`arc_agi.OFFICIAL_SAMPLING`.
"""

import json
import logging
import os
from typing import Any, Dict, List, Optional, Tuple

from .arc_agi import (OFFICIAL_SAMPLING, _CANONICAL_ATTEMPTS, _DOWNLOAD_TIMEOUT_S, _PROMPT_TEMPLATE,
                      _RETRY_ATTEMPTS, _cut_off, _eval_arc_agi, _evaluation_files, _first_try,
                      _for_base, _git_tree_id, _grid_ok, _read_cache, _retry_failed_tries,
                      _retry_report, _score_per_task, _write_cache)
from .base import (answer_in_thinking_fields, apply_shard, download, gbench_cache_dir,
                   is_scored, run_eval_suite, strip_thinking_tags)
from .limit_plan import eval_limit_plan
from .metrics import source_item
from .sampling import stratified_sample
from .swebench_common import infra_required

logger = logging.getLogger(__name__)

PILLAR = "Language, Knowledge & Reasoning"
DOCS_URL = "docs/evals/arc_agi_2.md"

#: Official ARC-AGI-2 repository (Apache-2.0), pinned commit.
ARC2_REPO = "arcprize/ARC-AGI-2"
ARC2_COMMIT = "f3283f727488ad98fe575ea6a5ac981e4a188e49"
#: Git tree id of `data/evaluation` at ARC2_COMMIT (120 task JSON files).
ARC2_EVALUATION_TREE = "8d04288aac3146b7c47d0b799c18bc9c0217d838"
_FULL_TASKS = 120
_ARC2_TARBALL_URL = f"https://codeload.github.com/{ARC2_REPO}/tar.gz/{ARC2_COMMIT}"


def _cache_dir() -> str:
    return os.path.join(gbench_cache_dir(), "arc_agi_2", ARC2_COMMIT, "evaluation")


def _download_tarball() -> bytes:
    return download(_ARC2_TARBALL_URL, timeout=_DOWNLOAD_TIMEOUT_S)


def _official_evaluation_files() -> Dict[str, bytes]:
    """The 120 ARC-AGI-2 evaluation task files at ARC2_COMMIT, verified against its git tree."""
    cache = _cache_dir()
    if os.path.isdir(cache):
        cached = _read_cache(cache)
        if _git_tree_id(cached) == ARC2_EVALUATION_TREE:
            return cached
        logger.warning("[arc_agi_2] cached data in %s does not match %s@%s; re-downloading",
                       cache, ARC2_REPO, ARC2_COMMIT[:8])
    try:
        tarball = _download_tarball()
        files = _evaluation_files(tarball)
    except Exception as e:  # noqa: BLE001
        raise infra_required(
            "arc_agi_2",
            f"the ARC-AGI-2 evaluation data could not be downloaded from {_ARC2_TARBALL_URL} "
            f"({type(e).__name__}: {e}). Allow network access to codeload.github.com, or place "
            f"the {_FULL_TASKS} files of data/evaluation at {ARC2_REPO}@{ARC2_COMMIT[:8]} in "
            f"{cache}.",
            DOCS_URL,
        ) from e
    got = _git_tree_id(files)
    if got != ARC2_EVALUATION_TREE:
        raise infra_required(
            "arc_agi_2",
            f"the ARC-AGI-2 data downloaded from {_ARC2_TARBALL_URL} does not match the pinned "
            f"commit: data/evaluation has {len(files)} file(s) with git tree {got}, expected "
            f"{ARC2_EVALUATION_TREE}.",
            DOCS_URL,
        )
    try:
        _write_cache(cache, files)
    except OSError as e:
        logger.warning("[arc_agi_2] could not cache ARC-AGI-2 data in %s (%s)", cache, e)
    return files


def _load_arc_agi_2_tasks() -> List[Dict[str, Any]]:
    """The 120 evaluation tasks as {'id', 'train', 'test'}, in task-id order."""
    files = _official_evaluation_files()
    tasks = []
    for name in sorted(files):
        try:
            task = json.loads(files[name].decode("utf-8"))
        except ValueError as e:
            raise infra_required("arc_agi_2", f"{name} is not valid JSON ({e}).", DOCS_URL) from e
        tasks.append({
            "id": name[:-len(".json")],
            "train": task.get("train"),
            "test": task.get("test"),
        })
    return tasks


def _load_arc_agi_2_samples(
    enable_thinking: bool = False,
    limit: Optional[int] = None,
) -> List[Tuple[List[Dict[str, Any]], Any, Dict[str, Any]]]:
    """ARC-AGI-2 evaluation tasks as one sample per test pair (sharded and sampled by whole task)."""
    rows = _load_arc_agi_2_tasks()
    if not rows:
        raise RuntimeError("arc_agi_2: the evaluation data holds no tasks")
    rows, _ = apply_shard(rows, "arc_agi_2")
    rows = stratified_sample(rows, limit, None, seed="arc_agi_2")

    samples: List[Tuple[List[Dict[str, Any]], Any, Dict[str, Any]]] = []
    for idx, item in enumerate(rows):
        train_pairs = item.get("train")
        test_pairs = item.get("test")
        task_id = item.get("id") or f"task_{idx}"
        if (not isinstance(train_pairs, list) or not train_pairs
                or not isinstance(test_pairs, list) or not test_pairs):
            raise RuntimeError(
                "arc_agi_2: unexpected dataset schema (missing 'train'/'test'); "
                "refusing to fabricate sample data"
            )
        demos = ""
        for i, pair in enumerate(train_pairs):
            inp, out = pair.get("input"), pair.get("output")
            if not _grid_ok(inp) or not _grid_ok(out):
                raise RuntimeError(f"arc_agi_2: bad train grid in task {task_id}")
            demos += (
                f"--Example {i}-- \n\n INPUT: \n\n{json.dumps(inp)}"
                f"\n\nOUTPUT: \n\n{json.dumps(out)}\n\n"
            )
        for k, tpair in enumerate(test_pairs):
            t_in, t_out = tpair.get("input"), tpair.get("output")
            if not _grid_ok(t_in) or not _grid_ok(t_out):
                raise RuntimeError(f"arc_agi_2: bad/missing test grid in task {task_id}")
            prompt = _PROMPT_TEMPLATE.format(
                training_examples=demos, test_input=json.dumps(t_in))
            messages = [{"role": "user", "content": prompt}]
            samples.append((
                messages, t_out,
                {"category": "grid_transformation", "task_id": task_id, "pair_index": k},
            ))

    logger.info("Loaded %d arc_agi_2 test pairs from %d tasks (%s@%s).",
                len(samples), len(rows), ARC2_REPO, ARC2_COMMIT[:8])
    return samples


def run_arc_agi_2(
    model_name: str,
    base_url: str,
    concurrency: int = 1,
    enable_thinking: bool = False,
    **kwargs,
) -> Dict[str, Any]:
    """Run native ARC-AGI-2 grid-transformation evaluation suite (canonical pass@2 per task)."""
    limit = kwargs.get("limit")
    samples = _load_arc_agi_2_samples(enable_thinking=enable_thinking, limit=limit)
    attempts = max(_CANONICAL_ATTEMPTS, int(kwargs.get("attempt_count") or _CANONICAL_ATTEMPTS))
    n_tasks = len({meta.get("task_id") for _m, _g, meta in samples})
    limit_plan = eval_limit_plan("arc_agi_2", limit, n_tasks, attempts=attempts,
                                 unit="task attempts")
    limit_plan["test_pairs"] = len(samples)
    limit_plan["generations"] = len(samples) * attempts
    limit_plan["retry_generations_at_most"] = len(samples) * attempts * (_RETRY_ATTEMPTS - 1)
    run_kwargs = dict(
        eval_name="arc_agi_2",
        model_name=model_name,
        base_url=base_url,
        concurrency=concurrency,
        eval_fn=_eval_arc_agi,
        thinking=enable_thinking,
        extra_payload=kwargs.get("extra_payload"),
        max_output_tokens=kwargs.get("max_output_tokens"),
        official_sampling=OFFICIAL_SAMPLING,
    )
    result = run_eval_suite(
        samples=_for_base(samples),
        limit=None,
        attempt_count=attempts,
        **run_kwargs,
    )
    traces = result.get("sample_traces") or []
    limit_plan["retry_generations"] = _retry_failed_tries(
        traces, samples, run_kwargs)["retried_attempts"]
    result["sample_traces"] = traces
    result["eval_limit_plan"] = limit_plan
    result["dataset"] = f"{ARC2_REPO}@{ARC2_COMMIT} (data/evaluation, {_FULL_TASKS} tasks)"
    return _finish(result)


def _finish(result: Dict[str, Any]) -> Dict[str, Any]:
    """The suite's result from base's, or from the merged shards' (merge_shards)."""
    plan = result["eval_limit_plan"]
    rep = result.get("attempts") or {}
    k = rep.get("attempts_per_sample", plan["attempts_per_sample"])
    traces = result.get("sample_traces") or []
    per_task = _score_per_task(traces)
    harness = [t for t in traces if not is_scored(t)]
    empty = sum(1 for t in traces if is_scored(t) and t.get("status") == "EMPTY_RESPONSE"
                and t.get("health") != "empty_reasoned")
    result.update(answer_in_thinking_fields(
        sum(1 for t in traces if t.get("health") == "empty_reasoned"), len(traces)))
    no_reply = len(harness)
    cut_off = [t for t in traces if _cut_off(t)]
    result["failed_requests"] = no_reply + empty
    result["empty_responses"] = empty
    result["scoring_excluded"] = no_reply
    kinds: Dict[str, int] = {}
    for t in harness:
        kind = (t.get("harness_error") or {}).get("kind") or "left_out_of_the_score"
        kinds[kind] = kinds.get(kind, 0) + 1
    result.pop("request_harness_errors", None)
    if kinds:
        result["request_harness_errors"] = dict(sorted(kinds.items()))
    result["attempts_cut_off"] = len(cut_off)
    if traces:
        causes = []
        if no_reply:
            causes.append(f"harness errors left out of the score: {no_reply} attempt(s) whose "
                          f"last try got no reply from the served endpoint ("
                          + ", ".join(f"{kk} {vv}" for kk, vv in sorted(kinds.items())) + ")")
        if empty:
            causes.append(f"empty_responses {empty}")
        if len(cut_off) * 10 > len(traces):
            causes.append(f"attempts_cut_off {len(cut_off)} of {len(traces)} (over 10%)")
        result.pop("accuracy_withheld_reason", None)
        if not per_task["tasks"]:
            result["status"] = "failed"
            result["status_reason"] = "nothing was scored: " + ("; ".join(causes)
                                                                or "every attempt left out")
        else:
            result["status"] = "completed_with_errors" if causes else "success"
            result["status_reason"] = "; ".join(causes) or None
    result["avg_at_k_accuracy"] = rep.get("avg_at_k")
    result["pass_at_k_per_pair"] = rep.get("pass_at_k")
    result["arc_agi_2_report"] = {**per_task, **_retry_report(traces),
                                  "tries_per_attempt": _RETRY_ATTEMPTS}
    result["accuracy"] = per_task["score"]
    if traces and not per_task["tasks"]:
        result["accuracy_withheld_reason"] = result["status_reason"]
    result["total_questions"] = len({
        (t.get("extra_payload") or {}).get("task_id")
        or f"pair_{source_item(t)}"
        for t in traces
    }) or per_task["tasks"]
    result["effective_n"] = per_task["tasks"]
    result["correct_answers"] = round(per_task["task_score_sum"], 2)
    result["category_accuracy"] = {"grid_transformation": {
        "correct": round(per_task["task_score_sum"], 2),
        "total": per_task["tasks"],
        "accuracy": per_task["score"],
    }}
    result["metric"] = (
        f"pass@{k} averaged per task (canonical ARC-AGI-2: a test pair is solved if either "
        f"attempt reproduces the gold grid exactly; a task scores the fraction of its pairs "
        f"solved; the headline is the mean over tasks; each attempt gets up to "
        f"{_RETRY_ATTEMPTS} tries)"
    )
    noncanon = []
    if plan["limit"]:
        noncanon.append(f"--eval-limit subset ({per_task['tasks']} of {_FULL_TASKS} tasks)")
    if k != _CANONICAL_ATTEMPTS:
        noncanon.append(f"{k} attempts per test pair (ARC-AGI-2 allows 2)")
    if (result.get("official_sampling") or {}).get("temperature_matches_official") is False:
        noncanon.append(f"temperature {result.get('temperature')} "
                        f"({result.get('temperature_source')}; arc-agi-benchmarking sends none, "
                        "so the server default applies)")
    if no_reply:
        noncanon.append(
            f"{no_reply} attempt(s) got no reply from the served endpoint on their last try "
            "(request failed, timed out or did not fit the context window; harness errors, left "
            "out of the score)"
        )
    if empty:
        noncanon.append(f"{empty} attempt(s) came back empty on their last try and count as "
                        "null attempts (wrong)")
    if cut_off:
        no_text = sum(1 for t in cut_off
                      if not (strip_thinking_tags(t.get("response_text")) or "").strip())
        loops = sum(1 for t in cut_off if t.get("health") in ("looping", "non_convergent"))
        noncanon.append(
            f"{len(cut_off)} attempt(s) were cut off at the max_tokens budget (max_tokens_sent "
            f"{result.get('max_tokens_sent')}) on their last try and scored on what arrived"
            + (f"; {no_text} of them with no answer text" if no_text else "")
            + (f"; {loops} of them looping or non_convergent, which a larger budget may not "
               "have let finish" if loops else "")
        )
    result["leaderboard_comparable"] = not noncanon
    if noncanon:
        result["leaderboard_comparable_reason"] = "; ".join(noncanon)
    else:
        result.pop("leaderboard_comparable_reason", None)
    return result


def merge_shards(results: List[Dict[str, Any]]) -> Dict[str, Any]:
    """gbench --merge: the run's own figures and reasons, over the union."""
    from ...merge import merge_and_finish
    return merge_and_finish("arc_agi_2", results, _finish, as_counted=_first_try)
