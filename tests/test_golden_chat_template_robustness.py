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

"""Tests for Layers 1-3 chat-template & long-agentic robustness in Golden Set."""

import json

import jinja2
import pytest
from test_golden import (
    CORRECT_REPLIES,
    GEMMA4_SPECIAL,
    FakeEndpoint,
    FakeTokenizer,
    by_id,
    run_against,
)

from gbench.core.config import BenchmarkConfig
from gbench.core.models import ModelCategory, ModelConfig
from gbench.runners.golden import (
    STATUS_ERROR,
    STATUS_FAILED,
    STATUS_NOT_APPLICABLE,
    STATUS_PASSED,
    GoldenBenchmarkRunner,
    _compute_twin_diagnostics,
    _find_forbidden_hits,
    template_literal_delimiters,
)
from gbench.runners.template_invariants import (
    discover_delimiter_pairs,
    run_template_invariants,
)


class JinjaTokenizer:
    """Real Jinja2-backed tokenizer fixture for testing Layer 1 invariants."""

    def __init__(self, special, chat_template):
        self.all_special_tokens = list(special)
        self._added = {t: i for i, t in enumerate(special)}
        self.chat_template = chat_template
        self._env = jinja2.Environment(
            trim_blocks=False,
            lstrip_blocks=False,
            keep_trailing_newline=True,
        )
        self._env.filters["tojson"] = lambda v: json.dumps(v, ensure_ascii=False)

    def get_added_vocab(self):
        return dict(self._added)

    def apply_chat_template(
        self,
        messages,
        tools=None,
        add_generation_prompt=False,
        tokenize=False,
        chat_template=None,
        **kwargs,
    ):
        tpl_src = chat_template if chat_template is not None else self.chat_template
        tpl = self._env.from_string(tpl_src)
        rendered = tpl.render(
            messages=messages,
            tools=tools,
            add_generation_prompt=add_generation_prompt,
            bos_token="<bos>",
            **kwargs,
        )
        if tokenize:
            return list(range(len(rendered.split()) + 1))
        return rendered


# ----------------------------------------------------------------------
# Real Jinja2 template fixtures across model families
# ----------------------------------------------------------------------

GEMMA4_CLEAN_TEMPLATE = """{%- if tools -%}
<|tool>{{ tools | tojson }}<tool|>
{%- endif -%}
{%- for m in messages -%}
<|turn>{{ m['role'] }}
{%- if m.get('reasoning_content') %}<|channel>thought
{{ m['reasoning_content'] }}<channel|>{% endif -%}
{%- if m.get('tool_calls') -%}
{%- for tc in m['tool_calls'] -%}
<|tool_call>call:{{ tc['function']['name'] }}{%- if tc['function']['arguments'] is string -%}{{ tc['function']['arguments'] }}{%- else -%}{{ tc['function']['arguments'] | tojson }}{%- endif -%}<tool_call|>
{%- endfor -%}
{%- endif -%}
{%- if m['role'] == 'tool' -%}
<|tool_response>{{ m.get('content') or '' }}<tool_response|>
{%- elif m.get('content') is iterable and m.get('content') is not string -%}
{%- for part in m['content'] -%}{%- if part.get('type') == 'text' -%}{{ part.get('text', '') }}{%- endif -%}{%- endfor -%}
{%- elif m.get('content') is not none -%}
{{ m['content'] }}
{%- endif -%}<turn|>
{%- endfor -%}
{%- if add_generation_prompt %}<|turn>model
{% if enable_thinking %}<|channel>thought
{% endif %}{% endif -%}"""

# Pre-PR-118 style broken Gemma 4 template:
# 1. Emits raw Python repr for tool type lists and None/True/False args
# 2. Crashes on messages=[] via messages[0]
# 3. Double-braces JSON string arguments as {{ ... }}
# 4. Drops closing <turn|> on tool turns
GEMMA4_BROKEN_PRE_PR118_TEMPLATE = """{%- set first = messages[0] -%}
{%- if tools -%}
{%- for t in tools -%}
<|tool>{{ t['function']['name'] }}:{{ t['function']['parameters']['properties'] }}<tool|>
{%- endfor -%}
{%- endif -%}
{%- for m in messages -%}
<|turn>{{ m['role'] }}
{%- if m.get('tool_calls') -%}
{%- for tc in m['tool_calls'] -%}
<|tool_call>call:{{ tc['function']['name'] }}{ {{ tc['function']['arguments'] }} }<tool_call|>
{%- endfor -%}
{%- endif -%}
{%- if m['role'] == 'tool' -%}
<|tool_response>{{ m['content'] }}<tool_response|>
{%- else -%}
{{ m['content'] }}<turn|>
{%- endif -%}
{%- endfor -%}"""

QWEN_CLEAN_TEMPLATE = """{%- if tools -%}
<|im_start|>system
Tools: {{ tools | tojson }}<|im_end|>
{%- endif -%}
{%- for m in messages -%}
<|im_start|>{{ m['role'] }}
{%- if m.get('reasoning_content') %}<think>{{ m['reasoning_content'] }}</think>{% endif -%}
{%- if m.get('tool_calls') -%}
{%- for tc in m['tool_calls'] -%}
<tool_call>{"name": {{ tc['function']['name'] | tojson }}, "arguments": {%- if tc['function']['arguments'] is string -%}{{ tc['function']['arguments'] }}{%- else -%}{{ tc['function']['arguments'] | tojson }}{%- endif -%}}</tool_call>
{%- endfor -%}
{%- endif -%}
{%- if m.get('content') is iterable and m.get('content') is not string -%}
{%- for p in m['content'] -%}{{ p.get('text', '') }}{%- endfor -%}
{%- elif m.get('content') is not none -%}
{{ m['content'] }}
{%- endif -%}<|im_end|>
{%- endfor -%}
{%- if add_generation_prompt %}<|im_start|>assistant
{% endif -%}"""

LLAMA3_CLEAN_TEMPLATE = """{%- if tools -%}
<|start_header_id|>system<|end_header_id|>
{{ tools | tojson }}<|eot_id|>
{%- endif -%}
{%- for m in messages -%}
<|start_header_id|>{{ m['role'] }}<|end_header_id|>
{%- if m.get('tool_calls') -%}
{%- for tc in m['tool_calls'] -%}
{{ tc['function']['name'] }}({%- if tc['function']['arguments'] is string -%}{{ tc['function']['arguments'] }}{%- else -%}{{ tc['function']['arguments'] | tojson }}{%- endif -%})
{%- endfor -%}
{%- endif -%}
{%- if m.get('content') is iterable and m.get('content') is not string -%}
{%- for p in m['content'] -%}{{ p.get('text', '') }}{%- endfor -%}
{%- elif m.get('content') is not none -%}
{{ m['content'] }}
{%- endif -%}<|eot_id|>
{%- endfor -%}
{%- if add_generation_prompt %}<|start_header_id|>assistant<|end_header_id|>
{% endif -%}"""

APC_UNSTABLE_TEMPLATE = """{%- set count = messages | length -%}
PREFIX_VERSION_{{ count }}_MUTATES_EVERY_TURN
{%- if tools -%}{{ tools | tojson }}{%- endif -%}
{%- for m in messages -%}
{{ m['role'] }}:
{%- if m.get('tool_calls') -%}
{%- for tc in m['tool_calls'] -%}{{ tc['function']['name'] }}({{ tc['function']['arguments'] | tojson }}){%- endfor -%}
{%- endif -%}
{{ m.get('content') or '' }}
{%- endfor -%}"""


@pytest.fixture(autouse=True)
def _no_gcloud(monkeypatch):
    monkeypatch.setenv("VLLM_API_KEY", "test-token")


@pytest.fixture
def cfg(tmp_path):
    return BenchmarkConfig(results_dir=tmp_path / "results", num_iterations=1)


@pytest.fixture
def gemma_model():
    return ModelConfig(
        short_name="gemma-4-E2B-it",
        hf_model_id="google/gemma-4-E2B-it",
        category=ModelCategory.MULTIMODAL,
        total_params_b=2.0,
        supports_multimodal=True,
        supports_audio=True,
    )


# ----------------------------------------------------------------------
# Layer 1: Static Universal Jinja Invariants
# ----------------------------------------------------------------------


def test_layer1_broken_pre_pr118_gemma4_template_fails_all_targeted_checks():
    tok = JinjaTokenizer(GEMMA4_SPECIAL, GEMMA4_BROKEN_PRE_PR118_TEMPLATE)
    report = run_template_invariants(tok, GEMMA4_SPECIAL)
    assert report["passed"] is False
    assert report["checks"]["python_repr"]["passed"] is False
    assert report["checks"]["edge_shapes"]["passed"] is False
    assert report["checks"]["string_args"]["passed"] is False
    assert report["checks"]["structure_balance"]["passed"] is False


@pytest.mark.parametrize(
    "family,special,template",
    [
        ("gemma4_clean", GEMMA4_SPECIAL, GEMMA4_CLEAN_TEMPLATE),
        (
            "qwen_clean",
            ["<|im_start|>", "<|im_end|>", "<tool_call>", "</tool_call>", "<think>", "</think>"],
            QWEN_CLEAN_TEMPLATE,
        ),
        (
            "llama3_clean",
            ["<|begin_of_text|>", "<|eot_id|>", "<|start_header_id|>", "<|end_header_id|>"],
            LLAMA3_CLEAN_TEMPLATE,
        ),
    ],
)
def test_layer1_clean_multi_family_templates_all_pass(family, special, template):
    tok = JinjaTokenizer(special, template)
    report = run_template_invariants(tok, special)
    assert report["passed"] is True, (family, report["checks"])
    for check_name, res in report["checks"].items():
        assert res["passed"] is True, (family, check_name, res)


def test_layer1_detects_apc_prefix_instability():
    tok = JinjaTokenizer([], APC_UNSTABLE_TEMPLATE)
    report = run_template_invariants(tok, [])
    assert report["passed"] is False
    assert report["checks"]["trajectory_fidelity"]["passed"] is False
    assert "APC prefix instability" in report["checks"]["trajectory_fidelity"]["details"]


class _EmptyRejectingTokenizer(JinjaTokenizer):
    """Mock matching transformers PreTrainedTokenizerBase on empty messages."""

    def __init__(self, special, chat_template, *, bos_token="<bos>", eos_token="<eos>"):
        super().__init__(special, chat_template)
        self.bos_token = bos_token
        self.eos_token = eos_token

    def apply_chat_template(
        self,
        messages,
        tools=None,
        add_generation_prompt=False,
        tokenize=False,
        chat_template=None,
        **kwargs,
    ):
        if isinstance(messages, (list, tuple)) and len(messages) == 0:
            raise ValueError(
                "Cannot apply chat template to an empty conversation. "
                "Provide at least one message."
            )
        return super().apply_chat_template(
            messages,
            tools=tools,
            add_generation_prompt=add_generation_prompt,
            tokenize=tokenize,
            chat_template=chat_template,
            **kwargs,
        )


def test_layer1_empty_messages_fallback_passes_for_guarded_template():
    guarded = "{{ bos_token }}{% if messages %}" + GEMMA4_CLEAN_TEMPLATE + "{% endif %}{{ eos_token }}"
    tok = _EmptyRejectingTokenizer(GEMMA4_SPECIAL, guarded)
    report = run_template_invariants(tok, GEMMA4_SPECIAL)
    assert report["checks"]["edge_shapes"]["passed"] is True, report["checks"]["edge_shapes"]
    assert report["passed"] is True, report["checks"]


def test_layer1_empty_messages_fallback_still_fails_for_unguarded_template():
    unguarded = (
        "{% if messages[0].role == 'system' %}SYS{% endif %}"
        + GEMMA4_CLEAN_TEMPLATE
    )
    tok = _EmptyRejectingTokenizer(GEMMA4_SPECIAL, unguarded)
    report = run_template_invariants(tok, GEMMA4_SPECIAL)
    assert report["checks"]["edge_shapes"]["passed"] is False
    details = report["checks"]["edge_shapes"]["details"]
    assert "empty_messages" in details
    assert "UndefinedError" in details or "IndexError" in details
    assert "Cannot apply chat template to an empty conversation" not in details


def test_layer1_empty_messages_fallback_fails_when_raw_template_missing():
    tok = _EmptyRejectingTokenizer(GEMMA4_SPECIAL, None)
    # Missing chat_template should still record empty_messages failure.
    from gbench.runners.template_invariants import _check_edge_shapes

    ok, detail = _check_edge_shapes(tok, chat_template=None)
    assert ok is False
    assert "empty_messages" in detail


def test_discover_delimiter_pairs_across_families():
    tokens = [
        "<|turn>", "<turn|>", "<|channel>", "<channel|>",
        "<|im_start|>", "<|im_end|>",
        "<|start_header_id|>", "<|end_header_id|>",
        "<tool_call>", "</tool_call>",
        "<start_of_turn>", "<end_of_turn>",
    ]
    pairs = set(discover_delimiter_pairs(tokens))
    assert ("<|turn>", "<turn|>") in pairs
    assert ("<|channel>", "<channel|>") in pairs
    assert ("<|im_start|>", "<|im_end|>") in pairs
    assert ("<|start_header_id|>", "<|end_header_id|>") in pairs
    assert ("<tool_call>", "</tool_call>") in pairs
    assert ("<start_of_turn>", "<end_of_turn>") in pairs


# ----------------------------------------------------------------------
# Harness Hardening: Passthrough, Asymmetric Delimiters, 3-Channel Scan
# ----------------------------------------------------------------------


def test_format_messages_preserves_reasoning_content_and_reasoning(cfg):
    runner = GoldenBenchmarkRunner(cfg)
    formatted = runner._format_messages([
        {
            "role": "assistant",
            "content": "Answer",
            "reasoning_content": "Internal thought A",
            "reasoning": "Internal thought B",
            "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "f", "arguments": "{}"}}],
        }
    ])
    assert formatted[0]["reasoning_content"] == "Internal thought A"
    assert formatted[0]["reasoning"] == "Internal thought B"
    assert len(formatted[0]["tool_calls"]) == 1


def test_template_literal_delimiters_catches_asymmetric_gemma4_markers():
    tpl = "<|turn>user\n{{ msg }}<turn|><|channel>thought<channel|><|tool_call>x<tool_call|>"
    found = set(template_literal_delimiters(tpl))
    assert {"<|turn>", "<turn|>", "<|channel>", "<channel|>", "<|tool_call>", "<tool_call|>"} <= found


def test_three_channel_leak_scanning_and_reasoning_exemption(cfg):
    runner = GoldenBenchmarkRunner(cfg)
    task = runner.load_tasks(["template_multi_turn_tool_chain"])[0]
    tokens = ["<|turn>", "<turn|>", "<|channel>", "<channel|>"]

    # Clean response with forbidden domain word ONLY in reasoning_content -> PASSES
    clean_thinking = {
        "content": "ZETA-419 / KAPPA-803 / REL-992",
        "reasoning_content": "Make sure I do not output tool_call_id or <tool_response>.",
        "tool_calls": [],
    }
    res = runner.evaluate_task_response(task, clean_thinking, template_tokens=tokens)
    assert res["status"] == STATUS_PASSED

    # Template token leaked in reasoning_content -> FAILS
    leaked_reasoning = {
        "content": "ZETA-419 / KAPPA-803 / REL-992",
        "reasoning_content": "Oops <|turn>model leaked here",
        "tool_calls": [],
    }
    res2 = runner.evaluate_task_response(task, leaked_reasoning, template_tokens=tokens)
    assert res2["status"] == STATUS_FAILED
    assert "reasoning_content" in res2["details"]

    # Template token leaked in tool_calls arguments -> FAILS
    hits = _find_forbidden_hits(
        {
            "content": "",
            "tool_calls": [{"name": "export_record", "arguments": {"record_id": "REC-1<turn|>"}}],
        },
        expected_not_contains=[],
        template_tokens=tokens,
    )
    assert hits == [("<turn|>", ["tool_calls"])]


# ----------------------------------------------------------------------
# Causal-Twin Diagnostics Attribution
# ----------------------------------------------------------------------


def test_twin_diagnostics_attribution_matrix():
    results = [
        {"task_id": "pair_a", "status": STATUS_PASSED},
        {"task_id": "pair_a_twin", "status": STATUS_PASSED},
        {"task_id": "pair_b", "status": STATUS_FAILED},
        {"task_id": "pair_b_twin", "status": STATUS_PASSED},
        {"task_id": "pair_c", "status": STATUS_FAILED},
        {"task_id": "pair_c_twin", "status": STATUS_FAILED},
        {"task_id": "pair_d", "status": STATUS_PASSED},
        {"task_id": "pair_d_twin", "status": STATUS_FAILED},
        {"task_id": "pair_e", "status": STATUS_ERROR},
        {"task_id": "pair_e_twin", "status": STATUS_PASSED},
    ]
    diag = _compute_twin_diagnostics(results)
    assert diag["pair_a"]["attribution"] == "pass"
    assert diag["pair_b"]["attribution"] == "template_or_serving_bug"
    assert diag["pair_c"]["attribution"] == "model_capability_failure"
    assert diag["pair_d"]["attribution"] == "anomalous_twin_failure"
    assert diag["pair_e"]["attribution"] == "inconclusive"


def test_run_summary_includes_twin_diagnostics(cfg, gemma_model, monkeypatch):
    tok = JinjaTokenizer(GEMMA4_SPECIAL, GEMMA4_CLEAN_TEMPLATE)
    monkeypatch.setattr("gbench.runners.golden._load_tokenizer", lambda name, **kw: tok)
    with FakeEndpoint(CORRECT_REPLIES) as ep:
        _, summary = run_against(
            cfg,
            gemma_model,
            ep,
            tasks=GoldenBenchmarkRunner(cfg).load_tasks([
                "template_multi_turn_tool_chain",
                "template_multi_turn_tool_chain_twin",
                "template_consecutive_assistant_continuation",
                "template_consecutive_assistant_continuation_twin",
            ]),
        )
    assert summary["status"] == STATUS_PASSED
    assert summary["twin_diagnostics"]["template_multi_turn_tool_chain"]["attribution"] == "pass"
    assert (
        summary["twin_diagnostics"]["template_consecutive_assistant_continuation"]["attribution"]
        == "pass"
    )


# ----------------------------------------------------------------------
# Layer 3: Closed-Loop Agentic Rollouts (Happy Path + All Failure Modes)
# ----------------------------------------------------------------------


class ScriptedAgenticEndpoint(FakeEndpoint):
    """FakeEndpoint subclass that serves a turn-by-turn scripted sequence."""

    def __init__(self, script, **kwargs):
        super().__init__(**kwargs)
        self._script = list(script)
        self._turn = 0

    def _build_response(self, body):
        idx = min(self._turn, len(self._script) - 1)
        self._turn += 1
        step = self._script[idx]
        ptok = step.get("prompt_tokens", 100 + idx * 50)
        return (
            step["message"],
            step.get("finish_reason", "stop"),
            {"prompt_tokens": ptok, "completion_tokens": 10},
        )


def test_layer3_agentic_loop_happy_paths_non_stream_and_stream(cfg, gemma_model, monkeypatch):
    tok = JinjaTokenizer(GEMMA4_SPECIAL, GEMMA4_CLEAN_TEMPLATE)
    monkeypatch.setattr("gbench.runners.golden._load_tokenizer", lambda name, **kw: tok)
    tasks = GoldenBenchmarkRunner(cfg).load_tasks([
        "agentic_multi_turn_tool_loop",
        "agentic_multi_turn_thinking_stream_loop",
    ])
    with FakeEndpoint(CORRECT_REPLIES) as ep:
        _, summary = run_against(cfg, gemma_model, ep, tasks=tasks)
    res = by_id(summary)
    assert res["agentic_multi_turn_tool_loop"]["status"] == STATUS_PASSED
    assert res["agentic_multi_turn_thinking_stream_loop"]["status"] == STATUS_PASSED
    # Verify 5 turns executed (call1 -> call2 -> phase1 text -> call3 -> final text)
    assert len(res["agentic_multi_turn_tool_loop"]["agentic_trace"]) == 5
    assert len(res["agentic_multi_turn_thinking_stream_loop"]["agentic_trace"]) == 5


def test_layer3_agentic_loop_catches_argument_collapse(cfg, gemma_model, monkeypatch):
    tok = JinjaTokenizer(GEMMA4_SPECIAL, GEMMA4_CLEAN_TEMPLATE)
    monkeypatch.setattr("gbench.runners.golden._load_tokenizer", lambda name, **kw: tok)
    script = [{
        "message": {
            "content": "",
            "tool_calls": [{
                "id": "c1",
                "type": "function",
                "function": {"name": "lookup_inventory", "arguments": "{}"},
            }],
        },
        "finish_reason": "tool_calls",
        "prompt_tokens": 120,
    }]
    task = GoldenBenchmarkRunner(cfg).load_tasks(["agentic_multi_turn_tool_loop"])
    with ScriptedAgenticEndpoint(script) as ep:
        _, summary = run_against(cfg, gemma_model, ep, tasks=task)
    r = by_id(summary)["agentic_multi_turn_tool_loop"]
    assert r["status"] == STATUS_FAILED
    assert "argument collapse" in r["details"]


def test_layer3_agentic_loop_catches_duplicate_infinite_loop(cfg, gemma_model, monkeypatch):
    tok = JinjaTokenizer(GEMMA4_SPECIAL, GEMMA4_CLEAN_TEMPLATE)
    monkeypatch.setattr("gbench.runners.golden._load_tokenizer", lambda name, **kw: tok)
    call_msg = {
        "content": "",
        "tool_calls": [{
            "id": "c1",
            "type": "function",
            "function": {"name": "lookup_inventory", "arguments": '{"sku": "SKU-401"}'},
        }],
    }
    script = [
        {"message": call_msg, "finish_reason": "tool_calls", "prompt_tokens": 120},
        {"message": call_msg, "finish_reason": "tool_calls", "prompt_tokens": 180},
    ]
    task = GoldenBenchmarkRunner(cfg).load_tasks(["agentic_multi_turn_tool_loop"])
    with ScriptedAgenticEndpoint(script) as ep:
        _, summary = run_against(cfg, gemma_model, ep, tasks=task)
    r = by_id(summary)["agentic_multi_turn_tool_loop"]
    assert r["status"] == STATUS_FAILED
    assert "infinite-loop" in r["details"]


def test_layer3_agentic_loop_catches_turn2_reasoning_leak(cfg, gemma_model, monkeypatch):
    tok = JinjaTokenizer(GEMMA4_SPECIAL, GEMMA4_CLEAN_TEMPLATE)
    monkeypatch.setattr("gbench.runners.golden._load_tokenizer", lambda name, **kw: tok)
    script = [
        {
            "message": {
                "content": "",
                "reasoning_content": "Step 1 clean",
                "tool_calls": [{
                    "id": "c1",
                    "type": "function",
                    "function": {"name": "lookup_inventory", "arguments": '{"sku": "SKU-401"}'},
                }],
            },
            "finish_reason": "tool_calls",
            "prompt_tokens": 120,
        },
        {
            "message": {
                "content": "",
                "reasoning_content": "Leaked <|turn>model on turn 2",
                "tool_calls": [{
                    "id": "c2",
                    "type": "function",
                    "function": {"name": "reserve_stock", "arguments": '{"sku": "SKU-401", "quantity": 2}'},
                }],
            },
            "finish_reason": "tool_calls",
            "prompt_tokens": 200,
        },
    ]
    task = GoldenBenchmarkRunner(cfg).load_tasks(["agentic_multi_turn_thinking_stream_loop"])
    with ScriptedAgenticEndpoint(script) as ep:
        _, summary = run_against(cfg, gemma_model, ep, tasks=task)
    r = by_id(summary)["agentic_multi_turn_thinking_stream_loop"]
    assert r["status"] == STATUS_FAILED
    assert "Turn 2" in r["details"]
    assert "reasoning_content" in r["details"]


def test_layer3_agentic_loop_catches_prompt_token_non_monotonicity(cfg, gemma_model, monkeypatch):
    tok = JinjaTokenizer(GEMMA4_SPECIAL, GEMMA4_CLEAN_TEMPLATE)
    monkeypatch.setattr("gbench.runners.golden._load_tokenizer", lambda name, **kw: tok)
    script = [
        {
            "message": {
                "content": "",
                "tool_calls": [{
                    "id": "c1",
                    "type": "function",
                    "function": {"name": "lookup_inventory", "arguments": '{"sku": "SKU-401"}'},
                }],
            },
            "finish_reason": "tool_calls",
            "prompt_tokens": 200,
        },
        {
            "message": {
                "content": "",
                "tool_calls": [{
                    "id": "c2",
                    "type": "function",
                    "function": {"name": "reserve_stock", "arguments": '{"sku": "SKU-401", "quantity": 2}'},
                }],
            },
            "finish_reason": "tool_calls",
            "prompt_tokens": 150,
        },
    ]
    task = GoldenBenchmarkRunner(cfg).load_tasks(["agentic_multi_turn_tool_loop"])
    with ScriptedAgenticEndpoint(script) as ep:
        _, summary = run_against(cfg, gemma_model, ep, tasks=task)
    r = by_id(summary)["agentic_multi_turn_tool_loop"]
    assert r["status"] == STATUS_FAILED
    assert "monotonically" in r["details"]


def test_layer3_agentic_stream_catches_missing_done(cfg, gemma_model, monkeypatch):
    tok = JinjaTokenizer(GEMMA4_SPECIAL, GEMMA4_CLEAN_TEMPLATE)
    monkeypatch.setattr("gbench.runners.golden._load_tokenizer", lambda name, **kw: tok)
    task = GoldenBenchmarkRunner(cfg).load_tasks(["agentic_multi_turn_thinking_stream_loop"])
    with FakeEndpoint(CORRECT_REPLIES, stream_omit_done=True) as ep:
        _, summary = run_against(cfg, gemma_model, ep, tasks=task)
    r = by_id(summary)["agentic_multi_turn_thinking_stream_loop"]
    assert r["status"] == STATUS_FAILED
    assert "[DONE]" in r["details"]


def test_layer3_thinking_stream_loop_na_when_template_lacks_enable_thinking(cfg, gemma_model, monkeypatch):
    tok = FakeTokenizer(
        special=["<|im_start|>", "<|im_end|>"],
        added=["<|im_start|>", "<|im_end|>"],
        chat_template="{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>{% endfor %}",
    )
    monkeypatch.setattr("gbench.runners.golden._load_tokenizer", lambda name, **kw: tok)
    task = GoldenBenchmarkRunner(cfg).load_tasks(["agentic_multi_turn_thinking_stream_loop"])
    with FakeEndpoint(CORRECT_REPLIES) as ep:
        _, summary = run_against(cfg, gemma_model, ep, tasks=task)
    r = by_id(summary)["agentic_multi_turn_thinking_stream_loop"]
    assert r["status"] == STATUS_NOT_APPLICABLE


def test_layer3_thinking_loop_allows_legal_reasoning_strip_at_followup_boundary(
    cfg, gemma_model, monkeypatch
):
    """Advancing last_user_idx via followup_user_turn legally strips Phase-1
    reasoning_content (Gemma 4 / Qwen 3 / DeepSeek R1), lowering prompt_tokens
    relative to the reasoning-heavy Phase-1 turn while staying above Turn 1."""
    tok = JinjaTokenizer(GEMMA4_SPECIAL, GEMMA4_CLEAN_TEMPLATE)
    monkeypatch.setattr("gbench.runners.golden._load_tokenizer", lambda name, **kw: tok)
    script = [
        {
            "message": {
                "content": "",
                "reasoning_content": "Thinking about inventory...",
                "tool_calls": [{
                    "id": "c1",
                    "type": "function",
                    "function": {"name": "lookup_inventory", "arguments": '{"sku": "SKU-401"}'},
                }],
            },
            "finish_reason": "tool_calls",
            "prompt_tokens": 120,
        },
        {
            "message": {
                "content": "",
                "reasoning_content": "Thinking about reservation...",
                "tool_calls": [{
                    "id": "c2",
                    "type": "function",
                    "function": {"name": "reserve_stock", "arguments": '{"sku": "SKU-401", "quantity": 2}'},
                }],
            },
            "finish_reason": "tool_calls",
            "prompt_tokens": 340,
        },
        {
            "message": {
                "content": "Inventory INV-ALPHA-731 and reservation RES-GAMMA-519.",
                "reasoning_content": "Phase 1 done.",
            },
            "finish_reason": "stop",
            "prompt_tokens": 520,
        },
        # After followup_user_turn injection: Phase-1 reasoning stripped -> 260 (< 520, > 120)
        {
            "message": {
                "content": "",
                "reasoning_content": "Checking shipment now...",
                "tool_calls": [{
                    "id": "c3",
                    "type": "function",
                    "function": {"name": "verify_shipment", "arguments": '{"reservation_id": "RES-GAMMA-519"}'},
                }],
            },
            "finish_reason": "tool_calls",
            "prompt_tokens": 260,
        },
        # Phase 2 next turn must increase strictly above 260
        {
            "message": {
                "content": "INV-ALPHA-731 / RES-GAMMA-519 / SHIP-DELTA-862",
                "reasoning_content": "All three codes confirmed.",
            },
            "finish_reason": "stop",
            "prompt_tokens": 380,
        },
    ]
    task = GoldenBenchmarkRunner(cfg).load_tasks(["agentic_multi_turn_thinking_stream_loop"])
    with ScriptedAgenticEndpoint(script) as ep:
        _, summary = run_against(cfg, gemma_model, ep, tasks=task)
    r = by_id(summary)["agentic_multi_turn_thinking_stream_loop"]
    assert r["status"] == STATUS_PASSED, r["details"]
