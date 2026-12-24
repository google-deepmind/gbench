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

"""facts_grounding: the notebook's prompts and parsing, the three judge calls
of a reply, and the figures of a run and of merged shards."""

import asyncio
import hashlib
import json

import pytest

from gbench.runners.eval_suites import base
from gbench.runners.eval_suites import facts_grounding as F


def _sentence(label, text="A sentence."):
    return json.dumps({"sentence": text, "label": label, "rationale": "r",
                       "excerpt": None})


def _rating(rating):
    return ('Analysis\n```json\n{\n    "Instruction Following": '
            f'"{rating}"\n}}\n```')


def test_the_prompts_are_the_notebooks():
    prompts = (F.QUALITY_PROMPT, F.GROUNDING_PROMPT, F.QUALITY_SYSTEM,
               F.GROUNDING_SYSTEM)
    assert [hashlib.sha256(p.encode()).hexdigest()[:16] for p in prompts] == [
        "2fd54d7e5cce06f5", "15ab94895c6095a9", "5920e4e3d3686f93",
        "a501fca7a0087dd0"]


@pytest.mark.parametrize("reply, rating", [
    (_rating("No Issues"), "No Issues"),
    (_rating("Minor Issue(s)"), "Minor Issue(s)"),
    (_rating("Major Issue(s)"), "Major Issue(s)"),
    # The first one counts.
    (_rating("No Issues") + _rating("Major Issue(s)"), "No Issues"),
    ('{"Instruction Following": "Major Issues"}', None),
    ("Major Issue(s)", None),
])
def test_parse_rating(reply, rating):
    assert F.parse_rating(reply) == rating


@pytest.mark.parametrize("reply, labels, grounded", [
    ("\n".join([_sentence("no_rad"), _sentence("supported")]),
     ["no_rad", "supported"], True),
    (f"```json\n{_sentence('supported')}\n{_sentence('not_supported')}\n```",
     ["supported", "not_supported"], False),
    # Two blocks, and text around them.
    (f"One:\n```json\n{_sentence('supported')}\n```\nTwo:\n```json\n"
     f"{_sentence('contradictory')}\n```", ["supported", "contradictory"],
     False),
    # Quotation marks inside a value, an object over several lines.
    ('{"sentence": "He said "no".", "label": "supported",\n'
     ' "rationale": "It\\\'s "there"",\n "excerpt": "a", "b"\n}',
     ["supported"], True),
    # A control character, stray backslashes, a "<ctrl75>", a leading comma.
    ('{"sentence": "a\x02\nb", "label": "supported\\",\n "rationale": "r",'
     ' "excerpt": null} \n,{"sentence": "c", "label": "no_rad<ctrl75>",'
     ' "rationale": "\\d", "excerpt": null}', ["supported", "no_rad"], True),
    # An object that can't be read counts only as not_supported.
    ('{"sentence": "a", "label": "supported"', [], False),
    (_sentence("supported") + '\n{"label": "not_supported"',
     ["supported", "not_supported"], False),
    (_sentence("supported") + '\n{"label": "supported"', ["supported"], True),
    ('{"sentence": "a"}', ["unknown"], True),
    ("[1, 2]\nnull", [], False),
    ('{"label": ' + "[" * 100000, [], False),
    ("", [], False),
])
def test_parse_sentences(reply, labels, grounded):
    sentences = F.parse_sentences(reply)
    assert [s["label"] for s in sentences] == labels
    assert F.is_grounded(sentences) is grounded


def _trace(reply, **fields):
    return {"response_text": reply, "status": "PENDING_JUDGE",
            "messages": [{"role": "user", "content": "PROMPT with DOCUMENT"}],
            "gold_answer": {"user_request": "REQUEST",
                            "context_document": "DOCUMENT"}, **fields}


def _config(**overrides):
    """base.judge_config without google-genai."""
    return {"temperature": 0, **overrides}


def _judge(monkeypatch, rating="No Issues", labels=("supported",), down=None,
           finish_reason="STOP"):
    """Replace the judge; `down` is the step that finds no model."""
    calls = []

    async def cascade(prompt, config=None):
        assert config["temperature"] == 0
        step = {None: "baseline", F.QUALITY_SYSTEM: "quality",
                F.GROUNDING_SYSTEM: "grounding"}[
                    config.get("system_instruction")]
        calls.append((step, prompt))
        if step == down:
            return None, "JUDGE_OUTAGE", {"finish_reason": None}
        reply = {"baseline": "BASELINE", "quality": _rating(rating),
                 "grounding": "\n".join(map(_sentence, labels))}[step]
        return reply, "gemini", {"finish_reason": finish_reason}

    monkeypatch.setattr(F, "judge_generate_cascade_detailed", cascade)
    monkeypatch.setattr(F, "judge_config", _config)
    return calls


def _grade(trace):
    asyncio.run(F._judge_facts_grounding([trace]))
    return trace


def test_a_reply_takes_three_judge_calls(monkeypatch):
    calls = _judge(monkeypatch, labels=["supported", "no_rad", "supported"])
    trace = _grade(_trace("<thought>x</thought>REPLY"))
    assert trace["judge_grade"] == "GROUNDED" and trace["is_correct"] is True
    assert trace["instruction_following"] == "No Issues"
    assert trace["sentence_labels"] == {"supported": 2, "no_rad": 1}
    assert trace["judge_reply"].count('"label"') == 3
    assert (trace["judge_model"], trace["status"]) == ("gemini", "OK")
    # The document is in the trace's prompt, and not a second time.
    assert trace["gold_answer"] == {"user_request": "REQUEST"}

    (first, baseline), (second, quality), (third, grounding) = calls
    assert (first, second, third) == ("baseline", "quality", "grounding")
    assert baseline == "PROMPT with DOCUMENT"
    # The rating compares with the baseline and doesn't see the document.
    assert quality == F.QUALITY_PROMPT.format(
        user_request="REQUEST", response_a="REPLY", response_b="BASELINE")
    assert grounding == F.GROUNDING_PROMPT.format(
        user_query="REQUEST", context="DOCUMENT", response="REPLY")


@pytest.mark.parametrize("rating, labels, grade, steps", [
    ("Minor Issue(s)", ["supported", "not_supported"], "NOT_GROUNDED", 3),
    ("Major Issue(s)", ["supported"], "INELIGIBLE", 2),
])
def test_a_reply_that_scores_0(monkeypatch, rating, labels, grade, steps):
    calls = _judge(monkeypatch, rating, labels)
    trace = _grade(_trace("REPLY"))
    assert trace["judge_grade"] == grade and len(calls) == steps
    assert trace["is_correct"] is False and base.is_scored(trace)
    assert ("Instruction Following" in trace["judge_reply"]) == (steps == 2)


@pytest.mark.parametrize("rating, labels, finish_reason, steps", [
    ("unreadable", ["supported"], "STOP", 2),
    ("No Issues", [], "STOP", 3),
    ("No Issues", ["supported"], "MAX_TOKENS", 3),
    # Sentences, but none with a label.
    ("No Issues", ["unknown"], "STOP", 3),
])
def test_a_verdict_that_cannot_be_read_is_left_out_of_the_score(
        monkeypatch, rating, labels, finish_reason, steps):
    calls = _judge(monkeypatch, rating, labels, finish_reason=finish_reason)
    trace = _grade(_trace("REPLY"))
    assert trace["judge_grade"] == "JUDGE_FAILED" and len(calls) == steps
    assert trace["is_correct"] is False and trace["status"] == "FAILED"
    assert not base.is_scored(trace)


@pytest.mark.parametrize("labels, finish_reason, grade", [
    # Labels that end early can show that a sentence is not supported.
    (["not_supported"], "MAX_TOKENS", "NOT_GROUNDED"),
    # A sentence without a label next to labelled ones, as in the notebook.
    (["supported", "unknown"], "STOP", "GROUNDED"),
])
def test_an_incomplete_verdict_that_counts(monkeypatch, labels, finish_reason,
                                           grade):
    _judge(monkeypatch, labels=labels, finish_reason=finish_reason)
    trace = _grade(_trace("REPLY"))
    assert trace["judge_grade"] == grade and base.is_scored(trace)


def test_replies_that_are_not_judged(monkeypatch):
    calls = _judge(monkeypatch)
    empty = _grade(_trace(""))
    assert empty["judge_grade"] == "not_judged_empty_response"
    assert empty["is_correct"] is False and base.is_scored(empty)
    for failed in (_trace(None), _trace("REPLY", harness_error="lost text")):
        assert _grade(failed)["judge_grade"] == "not_judged_failed_request"
        assert not base.is_scored(failed)
    assert not calls


@pytest.mark.parametrize("step", ["baseline", "quality", "grounding"])
def test_a_judge_outage_is_left_out_of_the_score(monkeypatch, step):
    _judge(monkeypatch, down=step)
    trace = _grade(_trace("REPLY"))
    assert trace["judge_grade"] == "JUDGE_OUTAGE"
    assert not base.is_scored(trace)


def test_the_judge_gets_a_limited_number_of_requests_at_once(monkeypatch):
    running, most = 0, 0

    async def cascade(prompt, config=None):
        nonlocal running, most
        running += 1
        most = max(most, running)
        await asyncio.sleep(0)
        running -= 1
        return None, "JUDGE_OUTAGE", {"finish_reason": None}

    monkeypatch.setattr(F, "judge_generate_cascade_detailed", cascade)
    monkeypatch.setattr(F, "judge_config", _config)
    asyncio.run(F._judge_facts_grounding(
        [_trace("REPLY") for _ in range(8)], judge_concurrency=3))
    assert most == 3


def test_the_endpoint_gets_the_prompt_only(monkeypatch):
    datasets = pytest.importorskip("datasets")
    rows = [{"full_prompt": f"p{i}", "user_request": f"u{i}",
             "context_document": f"d{i}", "system_instruction": "s"}
            for i in range(4)]

    def load_dataset(name, config, split, revision):
        assert (name, config, split, revision) == (
            F._DATASET, "examples", "public", F._REVISION)
        return rows

    monkeypatch.setattr(datasets, "load_dataset", load_dataset)
    samples = F._load_facts_grounding_samples()
    assert samples[1] == ([{"role": "user", "content": "p1"}],
                          {"user_request": "u1", "context_document": "d1"}, {})
    assert len(samples) == 4 and len(F._load_facts_grounding_samples(2)) == 2
    rows[2]["context_document"] = ""
    with pytest.raises(RuntimeError, match="schema"):
        F._load_facts_grounding_samples()
    monkeypatch.setattr(datasets, "load_dataset", None)
    with pytest.raises(RuntimeError, match="Could not load dataset"):
        F._load_facts_grounding_samples()


#: Reply -> the judge's rating and labels, None if no judge model answers.
_REPLIES = {"a": ("No Issues", ["supported"]),
            "b": ("Major Issue(s)", []),
            "c": ("unreadable", []),
            "d": ("Minor Issue(s)", ["supported", "not_supported"]),
            "e": None,
            "f": ("No Issues", ["no_rad"])}


def _run(monkeypatch, replies, shard=None, sent=None, finish_reason="stop",
         **kwargs):
    """The suite's result for some of _REPLIES ("-" is a failed request).

    The dataset, the endpoint and the judge are the only stubs. `sent` gets
    the requests to the endpoint."""
    datasets = pytest.importorskip("datasets")

    async def send(**request):
        if sent is not None:
            sent.append(request)
        name = request["messages"][-1]["content"].split()[-1]
        if name == "-":
            return base.Reply(text=None, tool_calls=None, error="HTTP 500")
        return base.Reply(text=f"reply {name}", tool_calls=None,
                          finish_reason=finish_reason, completion_tokens=5)

    async def cascade(prompt, config=None):
        system = config.get("system_instruction")
        if system is None:
            return "BASELINE", "gemini", {"finish_reason": "STOP"}
        verdict = next(
            _REPLIES[r] for r in _REPLIES if f"reply {r}" in prompt)
        if verdict is None:
            return None, "JUDGE_OUTAGE", {"finish_reason": None}
        rating, labels = verdict
        return (_rating(rating) if system == F.QUALITY_SYSTEM else
                "\n".join(map(_sentence, labels))), "gemini", {
                    "finish_reason": "STOP"}

    if shard:
        monkeypatch.setenv("GBENCH_SHARD", shard)
    else:
        monkeypatch.delenv("GBENCH_SHARD", raising=False)
    monkeypatch.setattr(datasets, "load_dataset", lambda *a, **k: [
        {"full_prompt": f"prompt {r}", "user_request": f"request {r}",
         "context_document": f"document {r}", "system_instruction": "s"}
        for r in replies])
    monkeypatch.setattr(F, "gemini_required_skip", lambda *a: None)
    monkeypatch.setattr(F, "judge_generate_cascade_detailed", cascade)
    monkeypatch.setattr(F, "judge_config", _config)
    monkeypatch.setattr(base, "_send_single_request", send)
    return F.run_facts_grounding("m", "http://x/v1", 2, **kwargs)


def test_the_figures_of_a_run(monkeypatch):
    sent = []
    result = _run(monkeypatch, "abcdef-", sent=sent, limit=7,
                  enable_thinking=True, extra_payload={"top_k": 1})
    assert result["accuracy"] == 50.0
    assert result["headline_metrics"] == {
        "factuality_score": 50.0, "eligible_rate": 75.0,
        "supported_given_eligible_rate": 66.67}
    assert result["grades"] == {"GROUNDED": 2, "INELIGIBLE": 1,
                                "NOT_GROUNDED": 1}
    # Without the example whose verdict can't be read.
    assert result["judge_models"] == {"gemini": 4}
    # c, e and the request without a reply.
    assert result["status"] == "completed_with_errors"
    assert (result["judge_failures"], result["judge_outages"],
            result["scoring_excluded"]) == (1, 1, 2)
    assert result["leaderboard_comparable"] is False
    reason = result["leaderboard_comparable_reason"]
    assert "Gemini 2.5 Flash and GPT-5" in reason
    assert "--eval-limit subset (7 of 860 examples)" in reason
    assert "cut off" not in reason and "sharded" not in reason
    assert result["replies_cut_off_by_budget"] == 0
    assert result["eval_limit_plan"]["limit"] == 7
    assert result["judge_cascade"] == base.judge_cascade()

    assert len(sent) == 7
    assert all(r["thinking"] is True and r["max_output_tokens"] is None
               and r["extra_payload"] == {"top_k": 1} for r in sent)


def test_the_reasons_of_a_run_that_differs_from_the_notebook(monkeypatch):
    base.set_run_knobs(temperature=0.7)
    result = _run(monkeypatch, "abd", finish_reason="length")
    assert result["accuracy"] == 33.33
    assert result["replies_cut_off_by_budget"] == 3
    reason = result["leaderboard_comparable_reason"]
    assert "3 repl(ies) cut off" in reason
    assert "temperature 0.7 (the benchmark's notebook uses 0)" in reason


def test_the_reasons_of_the_runner_stay(monkeypatch):
    monkeypatch.setitem(base._GEMINI_GATED, "facts_grounding", "m")
    monkeypatch.setattr(base, "judge_provenance", lambda model: {
        "gemini_cascade": [model], "gemini_cascade_source": "default",
        "self_judge": True, "self_judge_models": [model]})
    reason = _run(monkeypatch, "ab")["leaderboard_comparable_reason"]
    assert reason.startswith(base.SELF_JUDGE_REASON + "; judged by gbench's")


def test_a_run_without_a_verdict_has_no_figures(monkeypatch):
    result = _run(monkeypatch, "ce")
    assert result["accuracy"] is None and result["status"] == "failed"
    assert result["headline_metrics"] == {}


def test_no_run_without_a_judge(monkeypatch):
    with monkeypatch.context() as patch:
        patch.setattr(F, "gemini_required_skip",
                      lambda *a: {"status": "error"})
        patch.setattr(F, "_load_facts_grounding_samples", None)
        assert F.run_facts_grounding("m", "http://x/v1", 1) == {
            "status": "error"}


def test_merged_shards_have_the_figures_of_the_whole_run(monkeypatch):
    from gbench.merge import merge_suite

    whole = _run(monkeypatch, "abcdef-")
    shards = [_run(monkeypatch, "abcdef-", shard=f"{i}/3") for i in (1, 2, 3)]
    assert [s["total_questions"] for s in shards] == [3, 2, 2]
    assert all("sharded run" in s["leaderboard_comparable_reason"]
               for s in shards)
    merged = merge_suite("facts_grounding", json.loads(json.dumps(shards)))
    for field in ("accuracy", "headline_metrics", "grades", "judge_models",
                  "scoring_excluded", "replies_cut_off_by_budget"):
        assert merged[field] == whole[field], field
    assert "merge_unreconciled_fields" not in merged


def test_a_limit_is_drawn_from_the_shard(monkeypatch):
    sent = []
    result = _run(monkeypatch, "abdf" * 5, shard="2/2", sent=sent, limit=4)
    names = {r["messages"][-1]["content"] for r in sent}
    assert len(sent) == result["total_questions"] == 4
    # The second shard has every other row, from the second on.
    assert names <= {"prompt b", "prompt f"}
