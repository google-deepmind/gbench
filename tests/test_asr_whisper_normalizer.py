# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""librispeech_asr scores with Whisper's English text normalizer."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

import gbench
from gbench import smoke
from gbench.runners.eval_suites import audio_common, librispeech_asr
from gbench.runners.eval_suites.audio_common import (
    corpus_wer_pct,
    normalize_english_text,
)

VENDOR = Path(gbench.__file__).parent / "third_party" / "_whisper_vendor"
# Git blobs of LICENSE and whisper/normalizers at openai/whisper v20250625.
BLOBS = {
    "LICENSE": "d25552598bb9c5400612159ed4bab92ce12a5ce5",
    "__init__.py": "896d5e3364156efbcf74d8c6961448ef46f1ea1c",
    "basic.py": "8690ae71c5f24c96e1adce0ae26ce1f46fb769aa",
    "english.json": "74a1c3521d9af4a84a0aa65d95b0859138640799",
    "english.py": "4932042bc5b7e9c3fed75a03af66948e4225a2b0",
}
# A reference as LibriSpeech writes it, and the same words in usual spelling.
SAME = [
    ("MISTER AND MISSUS FOX MET DOCTOR LANE", "Mr. and Mrs. Fox met Dr. Lane."),
    ("SHE LEFT IN EIGHTEEN SIXTY TWO", "She left in 1862."),
    ("ON THE TWENTY FIRST OF MAY", "On the 21st of May"),
    ("I AM FOND OF THIS COLOUR", "I'm fond of this color."),
    ("IT'S HERE AND WE'LL SEE", "It’s here, and we’ll see!"),
]


def _wer(ref, hyp):
    return corpus_wer_pct([ref], [hyp], normalize_english_text)


def test_the_vendored_files_are_upstreams():
    for name, blob in BLOBS.items():
        data = (VENDOR / name).read_bytes()
        head = b"blob %d\0" % len(data)
        assert hashlib.sha1(head + data).hexdigest() == blob, name
    assert {p.name for p in VENDOR.iterdir() if p.is_file()} == set(BLOBS)


@pytest.mark.parametrize("ref, hyp", SAME)
def test_usual_spelling_is_no_error(ref, hyp):
    assert _wer(ref, hyp) == 0.0
    assert librispeech_asr._score_utterance(hyp, ref) is True


def test_wrong_words_are_errors():
    assert _wer("THE CAT SAT DOWN", "The dog sat down.") == 25.0
    assert _wer("SHE LEFT IN EIGHTEEN SIXTY TWO", "She left in 1863.") == 25.0
    assert _wer("ONE WORD", "") == 100.0
    assert librispeech_asr._score_utterance("The dog.", "THE CAT") is False


@pytest.mark.parametrize("reply", ["0" * 5000, "9" * 4300 + " million"])
def test_an_endless_number_is_a_wrong_answer(reply):
    # Whisper's normalizer raises on a number of more than 4,300 digits.
    assert _wer("HELLO THERE", reply) == 100.0
    assert librispeech_asr._score_utterance(reply, "HELLO") is False


def test_an_endless_reply_does_not_go_to_whispers_normalizer(monkeypatch):
    # These would take it about 20 seconds and a minute.
    def normalizer():
        return lambda text: calls.append(text) or text.lower()

    calls = []
    monkeypatch.setattr(audio_common, "_whisper_english_normalizer", normalizer)
    assert _wer("HELLO", "Hello" + "(" * 40_000) == 0.0
    assert _wer("HELLO", "Hello\n" + " " * 200_000) == 0.0
    assert calls == ["HELLO", "HELLO", "Hello"]


def test_a_missing_package_is_reported_before_any_request(monkeypatch):
    def normalizer():
        raise ModuleNotFoundError("No module named 'more_itertools'")

    monkeypatch.setattr(audio_common, "_whisper_english_normalizer", normalizer)
    monkeypatch.setattr(librispeech_asr, "probe_audio_capability", None)
    result = librispeech_asr.run_librispeech_asr("m", "http://127.0.0.1:9/v1")
    assert result["status"] == "infra_required"
    assert "No module named 'more_itertools'" in result["error"]
    check = smoke.check_suite("librispeech_asr", None)
    assert check.ok is False and "more_itertools" in check.reason


def test_the_suite_reports_wer_after_the_normalizer(monkeypatch):
    rows = [(ref, hyp, "clean") for ref, hyp in SAME]
    rows.append(("THE CAT SAT DOWN", "The dog sat down.", "other"))
    samples = [
        ([{"role": "user", "content": hyp}], ref, {"split": split})
        for ref, hyp, split in rows
    ]

    def run(**kwargs):
        traces = [
            {
                "meta": meta,
                "gold_answer": gold,
                "response_text": messages[0]["content"],
                "is_correct": kwargs["eval_fn"](messages[0]["content"], gold),
            }
            for messages, gold, meta in kwargs["samples"]
        ]
        return {"status": "success", "sample_traces": traces}

    monkeypatch.setattr(
        librispeech_asr, "probe_audio_capability", lambda *a: (True, "")
    )
    monkeypatch.setattr(
        librispeech_asr,
        "_load_librispeech_samples",
        lambda limit=None: (samples, {}),
    )
    monkeypatch.setattr(librispeech_asr, "run_eval_suite", run)
    result = librispeech_asr.run_librispeech_asr("m", "http://127.0.0.1:9/v1")
    assert result["headline_metrics"] == {
        "test_clean_wer_pct": 0.0,
        "test_other_wer_pct": 25.0,
        "avg_wer_pct": 12.5,
    }
    correct = [trace["is_correct"] for trace in result["sample_traces"]]
    assert correct == [True] * len(SAME) + [False]
    assert result["leaderboard_comparable"] is True
