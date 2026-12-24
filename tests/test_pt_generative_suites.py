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

"""Local HTTP stub tests for base generative few-shot completion suites."""

import json
from http.server import BaseHTTPRequestHandler, HTTPServer
import subprocess
import threading

from gbench.runners import evals as E
from gbench.runners.eval_suites import (
    bbh,
    gsm8k_base,
    humaneval_base,
    mbpp_base,
    nq_open,
    triviaqa,
)


def _start_gen_server(reply_text: str):
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            _ = json.loads(self.rfile.read(length).decode("utf-8"))
            raw = json.dumps({
                "choices": [{"text": reply_text, "finish_reason": "stop"}]
            }).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def log_message(self, format, *args):
            return

    server = HTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, f"http://127.0.0.1:{server.server_port}/v1"


def test_triviaqa_and_nq_open_runners(monkeypatch):
    assert triviaqa.is_triviaqa_match("The Paris!", ["paris"])
    monkeypatch.setattr(
        triviaqa, "_load_triviaqa_samples",
        lambda limit=None, n_shot=5: [{
            "row_idx": 0, "question_id": "t1", "prompt": "Question: Capital of France?\nAnswer:",
            "aliases": ["Paris"],
        }],
    )
    monkeypatch.setattr(
        nq_open, "_load_nq_samples",
        lambda limit=None, n_shot=5: [{
            "row_idx": 0, "prompt": "Q: Capital of France?\nA:", "answers": ["Paris"],
        }],
    )
    server, url = _start_gen_server(" Paris")
    try:
        r_t = triviaqa.run_triviaqa("m", url)
        r_n = nq_open.run_nq_open("m", url)
        assert r_t["status"] == "success" and r_t["accuracy"] == 100.0
        assert r_n["status"] == "success" and r_n["accuracy"] == 100.0
    finally:
        server.shutdown()


def test_bbh_and_gsm8k_base_runners(monkeypatch):
    assert bbh.extract_bbh_answer("Therefore, the answer is True.") == "True"
    assert gsm8k_base.extract_gsm8k_number("2 + 2 = 4\n#### 4") == "4"

    monkeypatch.setattr(
        bbh, "_load_bbh_samples",
        lambda limit=None, n_shot=3: [{
            "subtask": "boolean_expressions", "row_idx": 0,
            "prompt": "Q: not False\nA:", "gold": "True",
        }],
    )
    server_b, url_b = _start_gen_server(" True")
    try:
        r_b = bbh.run_bbh("m", url_b)
        assert r_b["status"] == "success" and r_b["accuracy"] == 100.0
    finally:
        server_b.shutdown()

    monkeypatch.setattr(
        gsm8k_base, "_load_gsm8k_base_samples",
        lambda limit=None, n_shot=8: [{
            "row_idx": 0, "prompt": "Question: 2+2?\nAnswer:", "gold": "4",
        }],
    )
    server_g, url_g = _start_gen_server(" 2 + 2 is 4.\n#### 4")
    try:
        r_g = gsm8k_base.run_gsm8k_base("m", url_g)
        assert r_g["status"] == "success" and r_g["accuracy"] == 100.0
    finally:
        server_g.shutdown()


def test_humaneval_base_and_mbpp_base_runners(monkeypatch):
    monkeypatch.setenv("GBENCH_SANDBOX", "none")
    monkeypatch.setattr(
        humaneval_base, "_load_humaneval_samples",
        lambda limit=None: [{
            "row_idx": 0, "task_id": "HumanEval/0",
            "prompt": "def add(a, b):\n",
            "test": "def check(candidate):\n    assert candidate(2, 3) == 5\n",
            "entry_point": "add",
        }],
    )
    server_he, url_he = _start_gen_server("    return a + b\n")
    try:
        r_he = humaneval_base.run_humaneval_base("m", url_he)
        assert r_he["status"] == "success" and r_he["accuracy"] == 100.0
    finally:
        server_he.shutdown()

    monkeypatch.setattr(
        mbpp_base, "_load_mbpp_samples",
        lambda limit=None: [{
            "row_idx": 0, "task_id": "1",
            "prompt": '"""Return double of x."""\n',
            "test": "assert dbl(4) == 8",
        }],
    )
    server_mb, url_mb = _start_gen_server("def dbl(x):\n    return x * 2\n")
    try:
        r_mb = mbpp_base.run_mbpp_base("m", url_mb)
        assert r_mb["status"] == "success" and r_mb["accuracy"] == 100.0
    finally:
        server_mb.shutdown()


def test_humaneval_base_checks_the_root_of_humaneval_32(monkeypatch):
    monkeypatch.setenv("GBENCH_SANDBOX", "none")
    row = {
        "task_id": "HumanEval/32", "prompt": "def find_zero(xs):\n",
        "entry_point": "find_zero",
        "test": ("def _poly(xs, x):\n    return xs[0] + xs[1] * x\n\n"
                 "def check(candidate):\n"
                 "    for inp in ([[6, -2]], [[8, -2]]):\n"
                 "        assert _poly(*candidate(*inp), inp) <= 0.0001\n"),
    }
    monkeypatch.setattr("datasets.load_dataset", lambda *a, **k: [row])
    # At 100 both polynomials are far below 0.
    for body, accuracy in (("-xs[0] / xs[1]", 100.0), ("100.0", 0.0)):
        server, url = _start_gen_server(f"    return {body}\n")
        try:
            result = humaneval_base.run_humaneval_base("m", url)
        finally:
            server.shutdown()
        assert result["accuracy"] == accuracy


def test_mbpp_base_runs_the_tests_of_mbpp_plus(monkeypatch):
    monkeypatch.setenv("GBENCH_SANDBOX", "none")
    row = {
        "task_id": 9, "prompt": "Double x.",
        "test_imports": [], "test_list": ["assert dbl(4) == 8"],
        "test": "for x in (4, 5):\n    assert dbl(x) == 2 * x\n",
    }
    monkeypatch.setattr("datasets.load_dataset", lambda *a, **k: [row])
    for body, accuracy in (("x * 2", 100.0), ("8", 0.0)):
        server, url = _start_gen_server(f"def dbl(x):\n    return {body}\n")
        try:
            result = mbpp_base.run_mbpp_base("m", url)
        finally:
            server.shutdown()
        assert result["accuracy"] == accuracy
    prompt = result["sample_traces"][0]["prompt"]
    assert prompt.endswith('[DONE]\n\n"""Double x.\nassert dbl(4) == 8\n"""\n')
    assert not result["leaderboard_comparable"]
    assert "3-shot prompt" in result["leaderboard_comparable_reason"]


def test_mbpp_base_asserts_a_check_that_only_compares(monkeypatch):
    monkeypatch.setenv("GBENCH_SANDBOX", "none")
    row = {
        "task_id": 794, "prompt": "Match a string that ends in b.",
        "test_list": ["assert ends_in_b('ab')"],
        "test": ("def assertion(out, exp, atol):\n"
                 "    if isinstance(out, bool):\n"
                 "        exact_match = out == exp\n"
                 "    else:\n"
                 "        exact_match = exp == (out is not None)\n\n\n"
                 "for text, exp in (('ab', True), ('ac', False)):\n"
                 "    assertion(ends_in_b(text), exp, 0)\n"),
    }
    monkeypatch.setattr("datasets.load_dataset", lambda *a, **k: [row])
    for body, accuracy in (("s[-1] == 'b'", 100.0), ("True", 0.0),
                           ("s if s[-1] == 'b' else None", 100.0), ("s", 0.0)):
        server, url = _start_gen_server(f"def ends_in_b(s):\n    return {body}\n")
        try:
            result = mbpp_base.run_mbpp_base("m", url)
        finally:
            server.shutdown()
        assert result["accuracy"] == accuracy, body


def test_base_code_suites_run_every_test(monkeypatch, capfd):
    monkeypatch.setenv("GBENCH_SANDBOX", "none")
    run, calls = humaneval_base.run_unit_tests, []

    def sandboxed(argv, **kwargs):
        calls.append(kwargs)
        return run_sandboxed(argv, **kwargs)

    run_sandboxed = humaneval_base.run_sandboxed
    monkeypatch.setattr(humaneval_base, "run_sandboxed", sandboxed)
    main = "\nif __name__ == '__main__':\n    "
    assert run(f"x = 1{main}x = 2", "assert x == 1") == (True, None)
    assert {k: calls[0][k] for k in ("timeout", "stdout")} == {
        "timeout": 60, "stdout": subprocess.DEVNULL}
    for answer, tests, error in (
            ("x = 1", "assert x == 2", "AssertionError"),
            ("x = 1; exit()", "assert x == 1", "SystemExit: None"),
            ("import os; os._exit(0)", "", "exit 0 before the end of the tests"),
            ("import sys; print('x' * 9999, file=sys.stderr); 1 / 0", "",
             "ZeroDivisionError: division by zero"),
            ("raise ValueError('\\ud83d')", "", "ValueError: ?"),
            ("input()", "", "EOFError: EOF when reading a line"),
            # A result that the answer writes itself does not count.
            ("import os, sys; open(sys.path[0] + '/result', 'w').write('passed')"
             "; os._exit(0)", "", "exit 0 before the end of the tests"),
            # Nor can it change the tests.
            ("import sys; x = 1; open(sys.path[0] + '/tests.py', 'w').close()",
             "assert x == 2", "AssertionError"),
            # The place of the result is taken, or not by a file.
            ("import os, sys; os.mkdir(sys.path[0] + '/result')", "",
             "exit 1 before the end of the tests"),
            ("import os, sys; os.symlink(os.__file__, sys.path[0] + '/result')"
             "; os._exit(0)", "", "exit 0 before the end of the tests"),
            ("import os, sys; os.mkfifo(sys.path[0] + '/result'); os._exit(0)",
             "", "exit 0 before the end of the tests"),
    ):
        passed, reason = run(answer, tests)
        assert not passed and reason.endswith(error) and len(reason) <= 300
    assert len({c["input"] for c in calls}) == len(calls)
    assert capfd.readouterr() == ("", "")  # nothing reaches the terminal
    monkeypatch.setattr(humaneval_base, "EXEC_TIMEOUT_S", 3)
    assert run("while True: pass", "") == (False, "timed out after 3 s")
    # What an answer leaves running or changes in the process does not matter.
    answer = ("import os, threading, time\nos.umask(0o777)\n"
              "threading.Thread(target=time.sleep, args=(9,)).start()")
    assert run(answer, "") == (True, None)
    # The tests assert even if Python is told not to.
    monkeypatch.setenv("PYTHONOPTIMIZE", "1")
    assert run("x = 1", "assert x == 2")[0] is False


def test_base_code_suites_keep_answer_and_tests_apart(monkeypatch):
    monkeypatch.setenv("GBENCH_SANDBOX", "none")
    run = humaneval_base.run_unit_tests
    answer = "names = ['a']\ndef first():\n    return names[0]\n"
    assert run(answer, "names = []\nassert first() == 'a'") == (True, None)
    # The answer has to import what it uses.
    answer = "def root(x):\n    return math.sqrt(x)\n"
    assert run(f"import math\n{answer}", "assert root(4) == 2") == (True, None)
    assert "'math' is not defined" in run(answer, "import math\nroot(4)")[1]
    # The tests have their own builtins, unless one is what they test.
    answer = "list = [3, 5]\ndef sum(a, b):\n    return a + b\n"
    assert run(answer, "assert list('a') == ['a'] and sum(1, 2) == 3") == (
        True, None)
    # It is a module of its own, and any text can be in it.
    answer = ("from __future__ import annotations\n"
              "import dataclasses, sys\nsys.argv = []  # \ud83d\n"
              "@dataclasses.dataclass\nclass Point:\n    x: int\n")
    assert run(answer, "assert Point(3).x == 3") == (True, None)


def test_base_code_suites_compare_floats_as_evalplus_does(monkeypatch):
    monkeypatch.setenv("GBENCH_SANDBOX", "none")
    test = ("import numpy as np\n\n"
            "def assertion(out, exp, atol):\n"
            "    if out != exp and atol != 0:\n"
            "        assert np.allclose(out, exp, rtol=1e-07, atol=atol)\n"
            "    else:\n"
            "        assert out == exp\n\n"
            "def check(candidate):\n"
            "    for exp in (0.3, [0.3], []):\n"
            "        assertion(candidate(exp), exp, 1e-6)\n")
    row = {"task_id": "0", "prompt": "def same(x):\n", "entry_point": "same",
           "test_list": [], "test": test}
    monkeypatch.setattr("datasets.load_dataset", lambda *a, **k: [row])
    test = humaneval_base._load_humaneval_samples()[0]["test"]
    assert mbpp_base._load_mbpp_samples()[0]["test"] == test
    for body, passed in (
            ("[v + 1e-9 for v in x] if isinstance(x, list) else x + 1e-9", True),
            ("x if isinstance(x, list) else [x]", False),
            ("x * 2 if isinstance(x, list) else x", False),
            ("x if x != [] else 0.0", False),
    ):
        answer = f"def same(x):\n    return {body}\n"
        tests = f"{test}check(same)"
        assert humaneval_base.run_unit_tests(answer, tests)[0] == passed, body


def test_an_answer_cannot_change_what_mbpp_plus_expects(monkeypatch):
    monkeypatch.setenv("GBENCH_SANDBOX", "none")
    row = {
        "task_id": 88, "prompt": "Count the items.", "test_list": [],
        "test": ("def assertion(out, exp, atol):\n    assert out == exp\n\n"
                 "def ref_func(items):\n    return len(items)\n\n"
                 "inputs = [[[7, 7]], [[]]]\n"
                 "for i, inp in enumerate(inputs):\n"
                 "    assertion(count(*inp), ref_func(*inp), 0)\n"),
    }
    monkeypatch.setattr("datasets.load_dataset", lambda *a, **k: [row])
    tests = mbpp_base._load_mbpp_samples()[0]["test"]
    for body, passed in (
            ("items.clear(); return 0", False),
            ("n = len(items); items.clear(); return n", True),
    ):
        answer = f"def count(items):\n    {body}\n"
        assert humaneval_base.run_unit_tests(answer, tests)[0] == passed


def test_the_examples_of_mbpp_base_solve_their_tasks(monkeypatch):
    monkeypatch.setenv("GBENCH_SANDBOX", "none")
    *examples, rest = mbpp_base._MBPP_3SHOT_PREFIX.split("[DONE]\n\n")
    assert (len(examples), rest) == (3, "")
    for example in examples:
        _, question, code = example.split('"""')
        assertion = question.splitlines()[-1]
        assert assertion.startswith("assert ")
        assert humaneval_base.run_unit_tests(code, assertion) == (True, None)


def test_pt_generative_suites_in_pillar_8():
    pt = E.builtin_pt_suites()
    for name in ("triviaqa", "nq_open", "bbh", "gsm8k_base", "humaneval_base", "mbpp_base"):
        assert name in pt
        assert name in E.NAMED_ONLY_SUITES
        assert name not in E.builtin_all_suites()


def test_completion_timeout_scales_with_max_tokens():
    from gbench.runners.eval_suites.loglikelihood_common import (
        DEFAULT_REQUEST_TIMEOUT_S,
        completion_timeout_s,
    )

    assert completion_timeout_s(None) >= DEFAULT_REQUEST_TIMEOUT_S
    assert completion_timeout_s(64) >= DEFAULT_REQUEST_TIMEOUT_S
    assert completion_timeout_s(16384) > DEFAULT_REQUEST_TIMEOUT_S
    assert completion_timeout_s(32768) > completion_timeout_s(16384)
