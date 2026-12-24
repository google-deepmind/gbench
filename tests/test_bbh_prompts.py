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

"""BIG-Bench Hard (gbench/runners/eval_suites/bbh.py): the authors' prompts, and their averages."""

import hashlib
import io
import sys
import types

import pytest

from gbench.runners.eval_suites import bbh

STEPS = "A: Let's think step by step."


def _example(subtask, i):
    return f"Q: {subtask} example {i}\n{STEPS}\nSome steps.\n\nSo the answer is ({i})."


def _file(subtask):
    """A prompt file laid out as the authors' are."""
    examples = "\n\n".join(_example(subtask, i) for i in (1, 2, 3))
    return f"canary line\n-----\nAbout {subtask}.\n\n{examples}"


@pytest.fixture
def asked(monkeypatch):
    """The requests of a bbh with two questions per subtask, the authors' files, and a model that
    always says (a). Its replies to the first questions run into the cap, unless that is 512."""
    fake = types.ModuleType("datasets")
    fake.load_dataset = lambda name, subtask, split, revision: [
        {"input": f"{subtask} question {i}\nOptions:\n(A) x\n(B) y", "target": gold}
        for i, gold in enumerate(("(A)", "(B)"))]
    monkeypatch.setitem(sys.modules, "datasets", fake)
    monkeypatch.setattr(bbh, "_prompt_file", _file)

    requests = []

    async def reply(session, url, model, prompt, sem, *, max_tokens, temperature, stop):
        requests.append({"prompt": prompt, "max_tokens": max_tokens, "stop": tuple(stop)})
        cut = "question 0" in prompt and max_tokens != 512
        return {"text": "\nSteps.\nSo the answer is (a). More", "status": "OK", "error": None,
                "finish_reason": "length" if cut else "stop"}

    monkeypatch.setattr(bbh, "generate_raw_completion", reply)
    return requests


@pytest.mark.parametrize("n_shot", [0, 1, 2, 3])
def test_a_question_follows_the_authors_prompt_for_its_subtask(asked, n_shot):
    samples = bbh._load_bbh_samples(n_shot=n_shot)
    # every row is asked, the first ones too
    assert [(s["subtask"], s["row_idx"], s["gold"]) for s in samples] == [
        (t, i, gold) for t in bbh.BBH_SUBTASKS for i, gold in enumerate(("(A)", "(B)"))]
    for s in samples:
        t = s["subtask"]
        assert s["prompt"] == "\n\n".join([
            f"About {t}.", *(_example(t, i + 1) for i in range(n_shot)),
            f"Q: {t} question {s['row_idx']}\nOptions:\n(A) x\n(B) y\n{STEPS}"])


def test_only_the_authors_three_examples_are_comparable(asked):
    result = bbh.run_bbh("m", "http://stub/v1")
    assert (result["total_questions"], result["accuracy"], result["n_shot"]) == (54, 50.0, 3)
    assert result["leaderboard_comparable"] is True
    assert asked == [{"prompt": s["prompt"], "max_tokens": 1024, "stop": ("\nQ:", "\n\nQ:")}
                     for s in bbh._load_bbh_samples()]
    fewer = bbh.run_bbh("m", "http://stub/v1", eval_n_shot=2)
    assert fewer["leaderboard_comparable"] is False
    assert fewer["leaderboard_comparable_reason"] == "2-shot (the authors' prompts are 3-shot)"
    assert bbh.run_bbh("m", "http://stub/v1", eval_n_shot=-1)["n_shot"] == 0
    with pytest.raises(ValueError, match="--eval-n-shot 4 exceeds the 3 examples"):
        bbh.run_bbh("m", "http://stub/v1", eval_n_shot=4)


@pytest.mark.parametrize("cap, reason", [
    (64, "--max-output-tokens 64 cut replies off (the suite's own cap is 1024)"),
    (512, None),            # cuts nothing off
    (16384, None),
])
def test_replies_cut_off_by_a_smaller_cap_are_not_comparable(asked, cap, reason):
    result = bbh.run_bbh("m", "http://stub/v1", max_output_tokens=cap)
    assert {r["max_tokens"] for r in asked} == {cap}
    assert result["leaderboard_comparable"] is (reason is None)
    assert result.get("leaderboard_comparable_reason") == reason
    assert {t["finish_reason"] for t in result["sample_traces"]} == (
        {"stop"} if cap == 512 else {"length", "stop"})


@pytest.mark.parametrize("reply, answer", [
    ("\nSteps.\nSo the answer is (A).", "(A)"),
    ("\nSo The Answer Is No. But the answer is Yes.", "No"),
    ("\nSo the answer is ] ) }\nA new line", "] ) }"),
    (" Yes.\nWithout the phrase, the first line", "Yes"),
    ("", ""),
])
def test_the_answer_follows_the_first_the_answer_is(reply, answer):
    assert bbh.extract_bbh_answer(reply) == answer


def test_a_prompt_file_is_verified_and_cached(monkeypatch, tmp_path):
    right = _file("navigate").encode()
    monkeypatch.setenv("GBENCH_CACHE_DIR", str(tmp_path))
    monkeypatch.setitem(bbh.PROMPT_SHA256, "navigate", hashlib.sha256(right).hexdigest())
    asked = []

    def serve(url, timeout):
        asked.append(url)
        return io.BytesIO(right)

    monkeypatch.setattr(bbh.urllib.request, "urlopen", serve)
    cached = tmp_path / "bbh" / "navigate.txt"
    for _ in range(2):      # the second time from the cache
        assert bbh._prompt_file("navigate") == right.decode()
    cached.write_text("changed\n")
    assert bbh._prompt_file("navigate") == right.decode()
    assert cached.read_bytes() == right
    cached.unlink()
    cached.mkdir()          # neither readable nor writable as a file
    assert bbh._prompt_file("navigate") == right.decode()
    assert asked == ["https://raw.githubusercontent.com/suzgunmirac/BIG-Bench-Hard/"
                     f"{bbh.PROMPT_COMMIT}/cot-prompts/navigate.txt"] * 3


@pytest.mark.parametrize("reply, message", [
    (OSError("no network"), "Could not download .*navigate.txt"),
    (b"something else", "sha256 mismatch"),
])
def test_without_the_authors_prompt_nothing_is_asked(monkeypatch, tmp_path, reply, message):
    monkeypatch.setenv("GBENCH_CACHE_DIR", str(tmp_path))

    def serve(url, timeout):
        if isinstance(reply, Exception):
            raise reply
        return io.BytesIO(reply)

    monkeypatch.setattr(bbh.urllib.request, "urlopen", serve)
    with pytest.raises(RuntimeError, match=f"INFRA REQUIRED.*{message}"):
        bbh._prompt_file("navigate")
    assert not (tmp_path / "bbh").exists()


#: The authors' own accuracies for Codex with these prompts
#: (code-davinci-002-outputs/code-davinci-002-cot/*_eval_metrics.jsonl).
CODEX = {
    "boolean_expressions": 92.8, "causal_judgement": 54.01, "date_understanding": 87.2,
    "disambiguation_qa": 76.0, "dyck_languages": 56.8, "formal_fallacies": 50.4,
    "geometric_shapes": 54.4, "hyperbaton": 66.4, "logical_deduction_five_objects": 54.8,
    "logical_deduction_seven_objects": 38.8, "logical_deduction_three_objects": 87.6,
    "movie_recommendation": 90.4, "multistep_arithmetic_two": 47.6, "navigate": 96.4,
    "object_counting": 93.2, "penguins_in_a_table": 79.45,
    "reasoning_about_colored_objects": 91.6, "ruin_names": 68.4,
    "salient_translation_error_detection": 60.8, "snarks": 59.55, "sports_understanding": 97.6,
    "temporal_sequences": 96.8, "tracking_shuffled_objects_five_objects": 89.6,
    "tracking_shuffled_objects_seven_objects": 85.6,
    "tracking_shuffled_objects_three_objects": 78.4, "web_of_lies": 95.2, "word_sorting": 40.4,
}


def test_the_papers_average_is_over_its_23_tasks():
    assert set(CODEX) == set(bbh.BBH_SUBTASKS)
    headline = bbh._headline_metrics({t: {"accuracy": a} for t, a in CODEX.items()}, 73.97)
    # Table 3, "All Tasks (avg)", Codex CoT: 73.9
    assert headline == {"macro_accuracy": 73.71, "task_macro_accuracy": 73.93,
                        "pooled_accuracy": 73.97}
