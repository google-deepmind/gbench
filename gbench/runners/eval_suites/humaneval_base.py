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

"""HumanEval Base raw function-completion suite.

Evaluates evalplus/humanevalplus (test split, 164 tasks) over /v1/completions without a chat
template, appending the completion to the function signature/docstring and executing the
unit tests inside gbench's bubblewrap sandbox.


Sampling: follows gbench's temperature policy (override globally with --temperature or per suite with GBENCH_HUMANEVAL_BASE_TEMPERATURE). Any LLM-judge grading is pinned at 0.0."""

import asyncio
import logging
import os
import secrets
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .base import (
    apply_shard,
    finalize_shard_fields,
    record_shard,
    resolve_temperature,
    sample_key,
)
from .limit_plan import eval_limit_plan
from .loglikelihood_common import (
    completion_timeout_s,
    empty_shard_result,
    generate_raw_completion,
    shard_label,
)
from .sampling import limit_dataset
from .sandbox import run_sandboxed, sandbox_skip_reason
from .swebench_common import infra_required

logger = logging.getLogger(__name__)

PILLAR = "Pretraining & Base-Model Evals"
DOCS_URL = "docs/evals/humaneval_base.md"

DATASET_ID = "evalplus/humanevalplus"
DATASET_REVISION = "d32357cf319e50e9c8d8dab5ea876c72b0fd321b"
DEFAULT_MAX_TOKENS = 512
EXEC_TIMEOUT_S = 60  # EvalPlus's highest limit for the tests of a task.
STOP_SEQUENCES = ("\nclass ", "\ndef ", "\n#", "\nif __name__")
EXTRA_CLIENT_STOPS = ("\nprint(",)

# The check of HumanEval/32 in this revision unpacks the root instead of the
# input, so no solution passes. EvalPlus's own check is the second one.
_BROKEN_ROOT_CHECK = "assert _poly(*candidate(*inp), inp) <= 0.0001"
_ROOT_CHECK = "assert abs(_poly(*inp, candidate(*inp))) <= 0.0001"

# The tests compare floats with np.allclose alone, which takes [5.0] for 5.0
# and 5.0 for []. EvalPlus's evaluator compares the type and the length first.
_ALLCLOSE = "        assert np.allclose(out, exp, rtol=1e-07, atol=atol)\n"
_SAME_SHAPE = (
    "        assert type(out) == type(exp)\n"
    "        if isinstance(exp, (list, tuple)):\n"
    "            assert len(out) == len(exp)\n"
)
# Some tests have no list of results: a reference function gets the same input
# after the answer, so an answer that empties a list changes what is expected.
_SHARED_INPUT = "(*inp), ref_func(*inp), 0)"
_OWN_INPUT = "(*copy.deepcopy(inp)), ref_func(*inp), 0)"

# As in EvalPlus, the answer is not run as `__main__`, so a block that it has
# for that is skipped, it does not see the names of the tests, and they do not
# see a value that it gave to a builtin such as `list`. What it prints is
# dropped. The result is in a file, since the exit status is also 0 when the
# answer calls exit(). A token from stdin precedes it, so an answer that just
# writes "passed" fails (one that reaches into this process can still pass).
_RUNNER = """\
import builtins, os, sys, traceback, types

folder = os.path.dirname(__file__)
token = sys.stdin.read()
os.dup2(os.open(os.devnull, os.O_WRONLY), 2)
# The answer can write to the folder, so the tests are read before it runs.
files = []
for name in ("answer.py", "tests.py"):
    path = os.path.join(folder, name)
    with open(path, encoding="utf-8") as fh:
        files.append((path, fh.read()))
answer = sys.modules["answer"] = types.ModuleType("answer")
names = answer.__dict__
result = "passed"
try:
    for path, code in files:
        exec(compile(code, path, "exec", optimize=0), names)
        names = {k: v for k, v in names.copy().items()
                 if callable(v) or not hasattr(builtins, k)}
except BaseException:
    result = traceback.format_exc().strip()[-300:]
os.umask(0o077)
with open(os.path.join(folder, "result"), "w", encoding="utf-8",
          errors="replace") as fh:
    fh.write(token + result)
os._exit(0)
"""


def compare_as_evalplus(test_code: str) -> str:
    """The tests of an EvalPlus dataset with its evaluator's comparison."""
    test_code = test_code.replace(_ALLCLOSE, _SAME_SHAPE + _ALLCLOSE)
    if _SHARED_INPUT in test_code:
        test_code = "import copy\n" + test_code.replace(
            _SHARED_INPUT, _OWN_INPUT)
    return test_code


def run_unit_tests(answer: str, tests: str) -> Tuple[bool, Optional[str]]:
    """Run an answer and then its tests in the sandbox: (passed, error)."""
    token = secrets.token_hex(16)
    with tempfile.TemporaryDirectory(prefix="gbench_unit_tests_") as tmp:
        folder = Path(tmp)
        for name, code in (("answer.py", answer), ("tests.py", tests),
                           ("run.py", _RUNNER)):
            (folder / name).write_text(
                code, encoding="utf-8", errors="replace")
        try:
            proc = run_sandboxed(
                [sys.executable, str(folder / "run.py")],
                writable=[tmp],
                timeout=EXEC_TIMEOUT_S,
                input=token.encode(),
                stdout=subprocess.DEVNULL,
            )
        except subprocess.TimeoutExpired:
            return False, f"timed out after {EXEC_TIMEOUT_S} s"
        except Exception as e:
            return False, str(e)
        try:
            # The answer may have put a link or a pipe there.
            flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
            with open(folder / "result", encoding="utf-8",
                      opener=lambda path, _: os.open(path, flags)) as fh:
                written, result = fh.read(len(token)), fh.read(300)
        except (OSError, UnicodeError):
            written = None
    if written != token:
        return False, f"exit {proc.returncode} before the end of the tests"
    return (True, None) if result == "passed" else (False, result)


def _execute_humaneval_test(
    prompt: str,
    completion: str,
    test_code: str,
    entry_point: str,
) -> Tuple[bool, Optional[str]]:
    """Run candidate function + test harness inside the sandbox."""
    for marker in EXTRA_CLIENT_STOPS:
        if marker in completion:
            completion = completion.split(marker, 1)[0]
    return run_unit_tests(
        f"{prompt}{completion}\n", f"{test_code}\n\ncheck({entry_point})\n")


def _load_humaneval_samples(limit: Optional[int] = None) -> List[Dict[str, Any]]:
    try:
        from datasets import load_dataset
        ds = load_dataset(DATASET_ID, split="test", revision=DATASET_REVISION)
        rows = []
        for idx, item in enumerate(ds):
            rows.append({
                "row_idx": idx,
                "task_id": str(item.get("task_id") or idx),
                "prompt": str(item["prompt"]),
                "test": compare_as_evalplus(str(item["test"])).replace(
                    _BROKEN_ROOT_CHECK, _ROOT_CHECK),
                "entry_point": str(item["entry_point"]),
            })
    except Exception as e:
        raise RuntimeError(f"Could not load dataset for humaneval_base: {e}") from e

    if not rows:
        raise RuntimeError("Dataset for humaneval_base returned no valid tasks")

    rows, _ = apply_shard(rows, "humaneval_base")
    rows = list(limit_dataset(rows, limit, None, seed="humaneval_base"))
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
                "humaneval_base",
                f"humaneval_base requires /v1/completions text generation. "
                f"The first task failed at {url}: {first['error']}",
                DOCS_URL,
            )
        rest = await asyncio.gather(*[_one(s) for s in samples[1:]])
    return [first, *rest]


def run_humaneval_base(
    model_name: str,
    base_url: str,
    limit: Optional[int] = None,
    concurrency: int = 8,
    enable_thinking: bool = False,
    **kwargs,
) -> Dict[str, Any]:
    """Run HumanEval Base raw completion pass@1 evaluation."""
    skip = sandbox_skip_reason()
    if skip:
        raise infra_required("humaneval_base", skip, DOCS_URL)

    max_tokens = int(kwargs.get("max_output_tokens") or DEFAULT_MAX_TOKENS)
    samples = _load_humaneval_samples(limit=limit)
    eval_plan = eval_limit_plan("humaneval_base", limit, len(samples))
    if not samples and shard_label():
        return empty_shard_result("humaneval_base", model_name, eval_plan)

    thinking_note = None
    if enable_thinking:
        thinking_note = (
            "--thinking was requested but not applied: humaneval_base evaluates raw "
            "code completions over /v1/completions without a chat template"
        )
        logger.warning("[humaneval_base] %s.", thinking_note)

    temperature, temperature_source = resolve_temperature("humaneval_base", thinking=False)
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
            passed, exec_err = _execute_humaneval_test(
                sample["prompt"], res["text"] or "", sample["test"], sample["entry_point"]
            )
        trace = {
            "sample_idx": idx,
            "category": "humaneval_base",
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
    noncanon = []
    if limit:
        noncanon.append(f"--eval-limit subset ({total} of 164 tasks)")
    if failed:
        noncanon.append(f"{failed} task(s) failed generation")

    result: Dict[str, Any] = {
        "benchmark_type": "eval",
        "eval_name": "humaneval_base",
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
        "metric": "pass@1: sandboxed execution of raw /v1/completions on HumanEval+",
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
