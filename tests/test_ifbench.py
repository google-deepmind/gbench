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

"""ifbench: the prompts, the authors' checks, and the scores of a run and of
merged shards."""

import csv
import json
import sys

import nltk
import pytest

from gbench.runners.eval_suites import base, ifbench


def _row(key, prompt, *constraints):
    """A row as the Hub has it: every constraint with every parameter."""
    names = ("N", "min_words", "max_words", "percentage")
    return {
        "key": key,
        "prompt": prompt,
        "instruction_id_list": [name for name, _ in constraints],
        "kwargs": [{n: p.get(n) for n in names} for _, p in constraints],
    }


#: The dataset in small.
_ROWS = [
    _row("0", "Two primes?", ("count:numbers", {"N": 2.0})),
    _row(
        "1",
        "A cat?",
        ("count:word_count_range", {"min_words": 3.0, "max_words": 4.0}),
    ),
    _row(
        "2",
        "One word and a number?",
        ("format:no_whitespace", {}),
        ("count:numbers", {"N": 1.0}),
    ),
    _row("3", "What now?", ("words:start_verb", {})),
    _row("4", "In a few words?", ("ratio:stop_words", {"percentage": 40.0})),
]

#: The endpoint's reply to each prompt.
_REPLIES = {
    "Two primes?": "2 and 3",
    # Right without the first line: under the loose check only.
    "A cat?": "Here it is:\nA *small* furry animal",
    # One of the two constraints.
    "One word and a number?": "Hello 1",
    "What now?": "Try again.",
    "In a few words?": "It is on the table",
}


@pytest.fixture(name="dataset", autouse=True)
def _dataset(monkeypatch):
    import datasets

    def load_dataset(name, split, revision):
        assert (name, split, revision) == (
            ifbench.DATASET_ID,
            "train",
            ifbench.DATASET_REVISION,
        )
        return _ROWS

    monkeypatch.setattr(datasets, "load_dataset", load_dataset)


def test_a_prompt_goes_out_as_it_is():
    samples = ifbench._load_ifbench_samples()
    assert samples[2] == (
        [{"role": "user", "content": "One word and a number?"}],
        {
            "constraints": ["format:no_whitespace", "count:numbers"],
            "parameters": [{}, {"N": 1.0}],
        },
        {"category": "format", "sample_id": "2"},
    )
    assert [s[2]["sample_id"] for s in samples] == ["0", "1", "2", "3", "4"]


def _check(reply, *constraints):
    row = _row("", "", *constraints)
    return ifbench.check_reply(
        reply,
        {
            "constraints": row["instruction_id_list"],
            "parameters": [p for _, p in constraints],
        },
    )


@pytest.mark.parametrize(
    "reply, strict, loose",
    [
        ("a1", [True, True], [True, True]),
        ("a 1", [False, True], [False, True]),
        ("Sure!\na1", [False, True], [True, True]),
        ("a1\n12 34", [False, False], [True, True]),
        ("", [False, False], [False, False]),
    ],
)
def test_the_strict_and_the_loose_check(reply, strict, loose):
    assert _check(
        reply, ("format:no_whitespace", {}), ("count:numbers", {"N": 1})
    ) == {"strict": strict, "loose": loose}


@pytest.mark.parametrize(
    "constraint, error, table",
    [
        ("custom:csv_city", csv.Error, "ID,Country,City,Year,Count\n1,a\rb"),
        (
            "custom:csv_special_character",
            csv.Error,
            "ProductID,Category,Brand,Price,Stock\n1,a\rb,c,d,e",
        ),
        (
            "custom:csv_quotes",
            IndexError,
            '"StudentID"\t"Subject"\t"Grade"\t"Semester"\t"Score"'
            + '\n"1"\t"Art"\t"A"\t\t"5"' * 3,
        ),
    ],
)
def test_a_table_on_which_the_authors_checker_raises(constraint, error, table):
    library = ifbench._library()
    checker = library.instructions_registry.INSTRUCTION_DICT[constraint]("")
    with pytest.raises(error):
        checker.check_following(table)
    assert _check(table, (constraint, {})) == {
        "strict": [False],
        "loose": [False],
    }


def test_the_constraints_are_not_those_of_ifeval():
    from gbench.runners.eval_suites._ifeval_vendor import (
        instructions_registry,
    )

    checkers = ifbench._library().instructions_registry.INSTRUCTION_DICT
    assert len(checkers) == 58
    assert not set(checkers) & set(instructions_registry.INSTRUCTION_DICT)


def _run(monkeypatch, shard=None, sent=None, finish_reason="stop", **kwargs):
    """The suite's result for _REPLIES, with a stub for the endpoint."""

    async def send(**request):
        if sent is not None:
            sent.append(request)
        reply = _REPLIES[request["messages"][0]["content"]]
        if isinstance(reply, base.Reply):
            return reply
        return base.Reply(
            text=reply,
            tool_calls=None,
            finish_reason=finish_reason,
            completion_tokens=5,
        )

    if shard:
        monkeypatch.setenv("GBENCH_SHARD", shard)
    else:
        monkeypatch.delenv("GBENCH_SHARD", raising=False)
    monkeypatch.setattr(base, "_send_single_request", send)
    return ifbench.run_ifbench("m", "http://x/v1", 2, **kwargs)


def test_the_scores_of_a_run(monkeypatch):
    sent = []
    result = _run(
        monkeypatch,
        sent=sent,
        max_output_tokens=20000,
        extra_payload={"top_k": 1},
    )
    assert result["accuracy"] == 60.0
    assert result["headline_metrics"] == {
        "prompt_level_loose": 60.0,
        "prompt_level_strict": 40.0,
        "instruction_level_loose": 66.67,
        "instruction_level_strict": 50.0,
    }
    assert result["constraint_accuracy"]["count:numbers"] == {
        "correct": 2,
        "total": 2,
        "accuracy": 100.0,
    }
    # Followed under the loose check only.
    by_constraint = result["constraint_accuracy"]
    assert by_constraint["count:word_count_range"]["accuracy"] == 100.0
    assert result["category_accuracy"]["count"]["accuracy"] == 100.0
    assert result["scoring_mode"] == "deterministic"
    assert result["leaderboard_comparable"] is True
    assert result["leaderboard_comparable_reason"] is None
    # Greedy, and nothing about a prompt goes to the endpoint but its text.
    assert {r["temperature"] for r in sent} == {0.0}
    assert {r["max_output_tokens"] for r in sent} == {20000}
    assert all(r["extra_payload"] == {"top_k": 1} for r in sent)


@pytest.mark.parametrize(
    "text, reasoning, no_whitespace",
    [
        ("\n\nHello1", "Say it.", True),
        ("<thought>Say it.</thought>\n\nHello1", "", True),
        # Without thinking the blank lines are the reply's own.
        ("\n\nHello1", "", False),
    ],
)
def test_the_thinking_is_not_part_of_the_reply(
    monkeypatch, text, reasoning, no_whitespace
):
    monkeypatch.setitem(
        _REPLIES,
        "One word and a number?",
        base.Reply(
            text=text,
            reasoning=reasoning,
            tool_calls=None,
            finish_reason="stop",
            completion_tokens=9,
        ),
    )
    result = _run(monkeypatch, enable_thinking=True)
    follows = {t["category"]: t["follows"] for t in result["sample_traces"]}
    assert follows["format"]["strict"] == [no_whitespace, True]


def test_what_makes_a_run_not_comparable(monkeypatch):
    monkeypatch.setitem(base._RUN_KNOBS, "attempt_count", 2)
    monkeypatch.setenv("GBENCH_REPETITION_PENALTY", "1.3")
    result = _run(
        monkeypatch, limit=3, enable_thinking=True, finish_reason="length"
    )
    reason = result["leaderboard_comparable_reason"]
    assert "--eval-limit subset (3 of 300 prompts)" in reason
    assert "temperature 1.0 (the authors' runs are greedy)" in reason
    assert "decoding penalties {'repetition_penalty': 1.3}" in reason
    assert "cut off" in reason
    assert {t["status"] for t in result["sample_traces"]} == {"TRUNCATED"}
    assert len(result["sample_traces"]) == 6


def test_a_limit_above_the_number_of_prompts_is_no_limit(monkeypatch):
    monkeypatch.setattr(ifbench, "_FULL_SIZE", 5)
    assert _run(monkeypatch, limit=6)["leaderboard_comparable"]


@pytest.mark.parametrize(
    "reply, accuracy, strict",
    [
        # No reply: not scored.
        (
            base.Reply(text=None, tool_calls=None, error="HTTP 500"),
            50.0,
            25.0,
        ),
        # An empty reply follows nothing.
        (
            base.Reply(
                text="",
                tool_calls=None,
                finish_reason="stop",
                completion_tokens=1,
            ),
            40.0,
            20.0,
        ),
    ],
)
def test_a_prompt_without_an_answer(monkeypatch, reply, accuracy, strict):
    monkeypatch.setitem(_REPLIES, "Two primes?", reply)
    result = _run(monkeypatch)
    assert result["accuracy"] == accuracy
    assert result["headline_metrics"]["prompt_level_strict"] == strict
    assert result["leaderboard_comparable"] is False
    assert result["leaderboard_comparable_reason"] == (
        "1 request(s) failed or came back empty"
    )


def test_a_run_without_any_reply_has_no_score(monkeypatch):
    for prompt in _REPLIES:
        monkeypatch.setitem(
            _REPLIES,
            prompt,
            base.Reply(text=None, tool_calls=None, error="HTTP 500"),
        )
    result = _run(monkeypatch)
    assert result["status"] == "failed" and result["accuracy"] is None
    assert set(result["headline_metrics"].values()) == {None}
    assert result["constraint_accuracy"] == {}
    assert not any("follows" in t for t in result["sample_traces"])
    assert result["leaderboard_comparable"] is False


@pytest.mark.parametrize(
    "nodes, finish_reason, options",
    [
        (2, "stop", {}),
        # There are 5 prompts, so the last node has none.
        (6, "stop", {}),
        (2, "length", {"enable_thinking": True, "limit": 2}),
    ],
)
def test_merged_shards_equal_the_whole_run(
    monkeypatch, nodes, finish_reason, options
):
    from gbench.merge import merge_suite

    shards = [
        _run(
            monkeypatch,
            shard=f"{i + 1}/{nodes}",
            finish_reason=finish_reason,
            **options,
        )
        for i in range(nodes)
    ]
    assert not any(s["leaderboard_comparable"] for s in shards)
    if options:
        # Each shard draws its own 2 prompts, which makes 4.
        options = {**options, "limit": 4}
    whole = _run(monkeypatch, finish_reason=finish_reason, **options)
    merged = merge_suite("ifbench", json.loads(json.dumps(shards)))
    fields = ["leaderboard_comparable", "leaderboard_comparable_reason"]
    if not options:
        fields += [
            "accuracy",
            "headline_metrics",
            "category_accuracy",
            "constraint_accuracy",
        ]
    for field in fields:
        assert merged[field] == whole[field], field
    assert "merge_unreconciled_fields" not in merged


@pytest.fixture(name="unchecked")
def _unchecked(monkeypatch):
    """The suite as if its library had not been loaded in this process."""
    ifbench._library.cache_clear()
    for name in [m for m in sys.modules if "_ifbench_vendor" in m]:
        monkeypatch.delitem(sys.modules, name)
    yield
    ifbench._library.cache_clear()


def test_missing_nltk_data(monkeypatch, unchecked):
    monkeypatch.setattr(nltk.data, "path", [])
    command = (
        "python -m nltk.downloader punkt_tab stopwords "
        "averaged_perceptron_tagger_eng"
    )
    sent = []
    with pytest.raises(RuntimeError, match=rf"INFRA REQUIRED.*{command}"):
        _run(monkeypatch, sent=sent)
    assert not sent  # It stops before the first request.


def test_a_missing_package(monkeypatch, unchecked):
    monkeypatch.setitem(sys.modules, "emoji", None)
    with pytest.raises(RuntimeError, match="INFRA REQUIRED.*`emoji` package"):
        _run(monkeypatch)
