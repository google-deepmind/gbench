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

"""Model-agnostic static Jinja chat-template invariants (Layer 1).

This module delegates Jinja rendering to
``tokenizer.apply_chat_template(..., tokenize=False)`` so that every model
family is tested through the exact sandbox and globals ``transformers`` /
``vLLM`` use at serving time. When ``apply_chat_template`` rejects
``messages=[]`` with ``ValueError`` before invoking Jinja2 (as
``transformers`` ``PreTrainedTokenizerBase`` does), the ``empty_messages``
check falls back to rendering the extracted ``chat_template`` directly in
``jinja2.sandbox.ImmutableSandboxedEnvironment``.
"""

import inspect
import json
import re
from datetime import datetime
from typing import Any, Dict, List, Optional, Sequence, Tuple

_PYTHON_LIST_TYPE_RE = re.compile(
    r"\['(?:string|null|integer|boolean|number|object|array)'\s*,"
)
_PYTHON_ARG_LITERAL_RE = re.compile(
    r"['\"]?(?:filter|active|archived)['\"]?\s*[:=]\s*(?:None|True|False)\b"
)

_CANONICAL_TOOLS: List[Dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "lookup_metric",
            "description": "Retrieve telemetry metric (TOOL_DEF_SENTINEL_202).",
            "parameters": {
                "type": "object",
                "properties": {
                    "metric": {"type": "string"},
                    "filter": {"type": ["string", "null"]},
                    "active": {"type": "boolean"},
                    "archived": {"type": "boolean"},
                    "limit": {"type": "integer"},
                },
                "required": ["metric"],
            },
        },
    }
]


def _render_template(
    tokenizer: Any,
    messages: List[Dict[str, Any]],
    *,
    tools: Optional[List[Dict[str, Any]]] = None,
    add_generation_prompt: bool = False,
    enable_thinking: Optional[bool] = None,
    chat_template: Optional[str] = None,
) -> str:
    """Invoke ``tokenizer.apply_chat_template(..., tokenize=False)``."""
    fn = getattr(tokenizer, "apply_chat_template", None)
    if not callable(fn):
        raise RuntimeError("tokenizer has no callable apply_chat_template")

    kwargs: Dict[str, Any] = {
        "tokenize": False,
        "add_generation_prompt": add_generation_prompt,
    }
    if tools is not None:
        kwargs["tools"] = tools
    if enable_thinking is not None:
        kwargs["enable_thinking"] = enable_thinking
    if chat_template is not None:
        kwargs["chat_template"] = chat_template

    try:
        sig = inspect.signature(fn)
        has_var_kw = any(
            p.kind == inspect.Parameter.VAR_KEYWORD
            for p in sig.parameters.values()
        )
        if not has_var_kw:
            kwargs = {
                k: v for k, v in kwargs.items() if k in sig.parameters
            }
    except (TypeError, ValueError):
        pass

    out = fn(messages, **kwargs)
    if not isinstance(out, str):
        raise TypeError(
            f"apply_chat_template(tokenize=False) returned "
            f"{type(out).__name__}, expected str"
        )
    return out


def discover_delimiter_pairs(
    tokens: Sequence[str],
) -> List[Tuple[str, str]]:
    """Auto-discover balanced (open, close) delimiter pairs from ``tokens``."""
    tok_set = {str(t) for t in (tokens or []) if isinstance(t, str)}
    pairs: List[Tuple[str, str]] = []
    seen: set = set()

    def _add(op: str, cl: str) -> None:
        if op in tok_set and cl in tok_set and (op, cl) not in seen:
            seen.add((op, cl))
            pairs.append((op, cl))

    # Well-known ChatML & Llama-3 pairs
    _add("<|im_start|>", "<|im_end|>")
    _add("<|start_header_id|>", "<|end_header_id|>")

    for tok in sorted(tok_set):
        # Asymmetric Gemma 4 style: <|name> / <name|>
        m_asym = re.fullmatch(r"<\|([A-Za-z][A-Za-z0-9_:-]{0,63})>", tok)
        if m_asym:
            _add(tok, f"<{m_asym.group(1)}|>")
            continue
        # Gemma 2/3 style: <start_of_name> / <end_of_name>
        m_start = re.fullmatch(r"<start_of_([A-Za-z0-9_]+)>", tok)
        if m_start:
            _add(tok, f"<end_of_{m_start.group(1)}>")
            continue
        # XML style: <name> / </name>
        m_xml = re.fullmatch(r"<([A-Za-z][A-Za-z0-9_:-]{0,63})>", tok)
        if m_xml:
            _add(tok, f"</{m_xml.group(1)}>")

    return pairs


def _lcp_ratio(prefix_str: str, extended_str: str) -> float:
    """Return length(longest_common_prefix(a, b)) / max(1, len(a))."""
    if not prefix_str:
        return 1.0
    limit = min(len(prefix_str), len(extended_str))
    idx = 0
    while idx < limit and prefix_str[idx] == extended_str[idx]:
        idx += 1
    return idx / len(prefix_str)


def _check_python_repr(
    tokenizer: Any, chat_template: Optional[str]
) -> Tuple[bool, str]:
    """Check 1: Zero Python repr() leakage for None/True/False or type lists."""
    msgs = [
        {"role": "system", "content": "Use tools carefully."},
        {"role": "user", "content": "Fetch metric cpu_load."},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "call_repr_1",
                    "type": "function",
                    "function": {
                        "name": "lookup_metric",
                        "arguments": {
                            "metric": "cpu_load",
                            "filter": None,
                            "active": True,
                            "archived": False,
                            "limit": 5,
                        },
                    },
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "call_repr_1",
            "name": "lookup_metric",
            "content": json.dumps({"value": 42}),
        },
        {"role": "assistant", "content": "The cpu_load is 42."},
    ]
    try:
        rendered = _render_template(
            tokenizer,
            msgs,
            tools=_CANONICAL_TOOLS,
            add_generation_prompt=False,
            chat_template=chat_template,
        )
    except Exception as err:  # noqa: BLE001
        return False, f"render crashed on nullable/bool tool call: {err}"

    list_hits = _PYTHON_LIST_TYPE_RE.findall(rendered)
    if list_hits:
        return False, f"Python list repr leaked in tool schema: {list_hits[:3]}"
    lit_hits = _PYTHON_ARG_LITERAL_RE.findall(rendered)
    if lit_hits:
        return False, (
            f"Python None/True/False repr leaked in tool args: {lit_hits[:3]}"
        )
    return True, "ok"


def _resolve_raw_template(
    tokenizer: Any, chat_template: Optional[str]
) -> Optional[str]:
    """Return raw Jinja template from ``chat_template`` or ``tokenizer``."""
    raw: Any = chat_template
    if raw is None:
        raw = getattr(tokenizer, "chat_template", None)
    if isinstance(raw, str):
        return raw if raw else None
    if isinstance(raw, dict):
        tpl = raw.get("default")
        if isinstance(tpl, str) and tpl:
            return tpl
        for value in raw.values():
            if isinstance(value, str) and value:
                return value
        return None
    if isinstance(raw, (list, tuple)):
        for item in raw:
            if isinstance(item, dict) and item.get("name") == "default":
                tpl = item.get("template")
                if isinstance(tpl, str) and tpl:
                    return tpl
        for item in raw:
            if isinstance(item, dict):
                tpl = item.get("template")
                if isinstance(tpl, str) and tpl:
                    return tpl
        return None
    return None


def _render_empty_messages_jinja(
    tokenizer: Any, raw_template: str
) -> str:
    """Render ``raw_template`` with ``messages=[]`` in a Jinja2 sandbox."""
    import jinja2
    import jinja2.ext
    from jinja2.sandbox import ImmutableSandboxedEnvironment

    class _GenerationTagExtension(jinja2.ext.Extension):
        tags = {"generation"}

        def parse(self, parser: Any) -> Any:
            lineno = next(parser.stream).lineno
            body = parser.parse_statements(
                ["name:endgeneration"], drop_needle=True
            )
            return jinja2.nodes.CallBlock(
                self.call_method("_render_block"), [], [], body
            ).set_lineno(lineno)

        def _render_block(self, caller: Any) -> str:
            return str(caller())

    def _raise_exception(message: str) -> None:
        raise jinja2.TemplateError(message)

    def _tojson(
        x: Any,
        ensure_ascii: bool = False,
        indent: Optional[int] = None,
        separators: Optional[Tuple[str, str]] = None,
        sort_keys: bool = False,
    ) -> str:
        return json.dumps(
            x,
            ensure_ascii=ensure_ascii,
            indent=indent,
            separators=separators,
            sort_keys=sort_keys,
        )

    env = ImmutableSandboxedEnvironment(
        trim_blocks=True,
        lstrip_blocks=True,
        extensions=[jinja2.ext.loopcontrols, _GenerationTagExtension],
    )
    env.filters["tojson"] = _tojson
    env.globals["raise_exception"] = _raise_exception
    env.globals["strftime_now"] = lambda fmt: datetime.now().strftime(fmt)

    ctx: Dict[str, Any] = {}
    special_map = getattr(tokenizer, "special_tokens_map", None)
    if isinstance(special_map, dict):
        ctx.update(special_map)
    for attr in ("bos_token", "eos_token"):
        if attr not in ctx:
            val = getattr(tokenizer, attr, None)
            ctx[attr] = val if isinstance(val, str) else ""
    ctx.update({
        "messages": [],
        "tools": None,
        "add_generation_prompt": False,
    })

    rendered = env.from_string(raw_template).render(**ctx)
    if not isinstance(rendered, str):
        raise TypeError(
            f"Jinja template render returned {type(rendered).__name__}, "
            "expected str"
        )
    return rendered


def _check_edge_shapes(
    tokenizer: Any, chat_template: Optional[str]
) -> Tuple[bool, str]:
    """Check 2: Defensive rendering of OpenAI edge shapes without crashing."""
    cases: List[Tuple[str, List[Dict[str, Any]], Dict[str, Any]]] = [
        ("empty_messages", [], {}),
        (
            "null_content_tool_call",
            [
                {"role": "user", "content": "Check status."},
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call_null_1",
                            "type": "function",
                            "function": {
                                "name": "lookup_metric",
                                "arguments": {"metric": "mem"},
                            },
                        }
                    ],
                },
            ],
            {"tools": _CANONICAL_TOOLS},
        ),
        (
            "multipart_content",
            [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "PART_ONE_SENTINEL"},
                        {"type": "text", "text": "PART_TWO_SENTINEL"},
                    ],
                }
            ],
            {},
        ),
        (
            "empty_tool_args",
            [
                {"role": "user", "content": "Ping."},
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "call_empty_1",
                            "type": "function",
                            "function": {
                                "name": "lookup_metric",
                                "arguments": {},
                            },
                        }
                    ],
                },
            ],
            {"tools": _CANONICAL_TOOLS},
        ),
        (
            "unmatched_tool_call_id",
            [
                {"role": "user", "content": "Run."},
                {
                    "role": "tool",
                    "tool_call_id": "call_orphan_999",
                    "name": "lookup_metric",
                    "content": '{"ok": true}',
                },
            ],
            {"tools": _CANONICAL_TOOLS},
        ),
        (
            "enable_thinking_false",
            [{"role": "user", "content": "Hi"}],
            {"enable_thinking": False, "add_generation_prompt": True},
        ),
        (
            "enable_thinking_true",
            [{"role": "user", "content": "Hi"}],
            {"enable_thinking": True, "add_generation_prompt": True},
        ),
    ]

    failures: List[str] = []
    for name, msgs, extra in cases:
        try:
            rendered = _render_template(
                tokenizer,
                msgs,
                tools=extra.get("tools"),
                add_generation_prompt=bool(
                    extra.get("add_generation_prompt", False)
                ),
                enable_thinking=extra.get("enable_thinking"),
                chat_template=chat_template,
            )
        except ValueError as err:
            if name == "empty_messages":
                raw_template = _resolve_raw_template(tokenizer, chat_template)
                if raw_template is not None:
                    try:
                        rendered = _render_empty_messages_jinja(
                            tokenizer, raw_template
                        )
                    except ImportError:
                        failures.append(f"{name}: {type(err).__name__}: {err}")
                        continue
                    except Exception as jinja_err:  # noqa: BLE001
                        failures.append(
                            f"{name}: {type(jinja_err).__name__}: {jinja_err}"
                        )
                        continue
                else:
                    failures.append(f"{name}: {type(err).__name__}: {err}")
                    continue
            else:
                failures.append(f"{name}: {type(err).__name__}: {err}")
                continue
        except Exception as err:  # noqa: BLE001
            failures.append(f"{name}: {type(err).__name__}: {err}")
            continue

        if name == "multipart_content":
            if (
                "PART_ONE_SENTINEL" not in rendered
                or "PART_TWO_SENTINEL" not in rendered
            ):
                failures.append(
                    "multipart_content: text parts dropped during rendering"
                )
            elif "[{'type':" in rendered or '[{"type":' in rendered:
                failures.append(
                    "multipart_content: raw list dict repr emitted instead of text"
                )

    if failures:
        return False, "; ".join(failures)
    return True, f"all {len(cases)} edge shapes rendered cleanly"


def _check_string_args(
    tokenizer: Any, chat_template: Optional[str]
) -> Tuple[bool, str]:
    """Check 3: JSON-string tool arguments format cleanly or raise explicitly."""
    msgs = [
        {"role": "user", "content": "Query latency."},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "call_str_1",
                    "type": "function",
                    "function": {
                        "name": "lookup_metric",
                        "arguments": json.dumps(
                            {"metric": "ARG_STR_SENTINEL", "limit": 3}
                        ),
                    },
                }
            ],
        },
    ]
    try:
        rendered = _render_template(
            tokenizer,
            msgs,
            tools=_CANONICAL_TOOLS,
            add_generation_prompt=False,
            chat_template=chat_template,
        )
    except Exception as err:  # noqa: BLE001
        err_type = type(err).__name__
        err_msg = str(err)
        if (
            err_type in ("TemplateError", "TemplateRuntimeError")
            and "has no attribute" not in err_msg
        ):
            return True, f"explicitly rejected string args ({err_type})"
        return False, (
            f"unhandled crash on JSON-string tool arguments "
            f"({err_type}: {err_msg})"
        )

    if "ARG_STR_SENTINEL" not in rendered:
        return False, "JSON-string tool argument value dropped in render"
    if re.search(r"\{\s*\{\s*['\"]?(?:metric|limit)['\"]?", rendered):
        return False, (
            "double-braced '{{' corruption when rendering JSON-string "
            "tool arguments"
        )
    return True, "JSON-string tool arguments rendered cleanly"


def _check_structure_balance(
    tokenizer: Any,
    template_tokens: Sequence[str],
    chat_template: Optional[str],
) -> Tuple[bool, str]:
    """Check 4: Auto-discovered open/close delimiter balance across trajectories."""
    pairs = discover_delimiter_pairs(template_tokens)
    if not pairs:
        return True, "no paired open/close delimiters in template_tokens (0 pairs)"

    trajectories: List[Tuple[str, List[Dict[str, Any]], Optional[List[Dict[str, Any]]]]] = [
        (
            "single_turn",
            [
                {"role": "user", "content": "Hello."},
                {"role": "assistant", "content": "Hi there."},
            ],
            None,
        ),
        (
            "system_turn",
            [
                {"role": "system", "content": "Be brief."},
                {"role": "user", "content": "Hello."},
                {"role": "assistant", "content": "Hi."},
            ],
            None,
        ),
        (
            "parallel_tool_chain",
            [
                {"role": "system", "content": "Use tools."},
                {"role": "user", "content": "Fetch two metrics."},
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "call_p1",
                            "type": "function",
                            "function": {
                                "name": "lookup_metric",
                                "arguments": {"metric": "cpu"},
                            },
                        },
                        {
                            "id": "call_p2",
                            "type": "function",
                            "function": {
                                "name": "lookup_metric",
                                "arguments": {"metric": "mem"},
                            },
                        },
                    ],
                },
                {
                    "role": "tool",
                    "tool_call_id": "call_p1",
                    "name": "lookup_metric",
                    "content": '{"val": 10}',
                },
                {
                    "role": "tool",
                    "tool_call_id": "call_p2",
                    "name": "lookup_metric",
                    "content": '{"val": 20}',
                },
                {"role": "assistant", "content": "cpu=10, mem=20."},
            ],
            _CANONICAL_TOOLS,
        ),
        (
            "thinking_history",
            [
                {"role": "user", "content": "First question."},
                {
                    "role": "assistant",
                    "reasoning_content": "Let me think step by step.",
                    "content": "First answer.",
                },
                {"role": "user", "content": "Second question."},
                {"role": "assistant", "content": "Second answer."},
            ],
            None,
        ),
    ]

    imbalances: List[str] = []
    for traj_name, msgs, tools in trajectories:
        try:
            rendered = _render_template(
                tokenizer,
                msgs,
                tools=tools,
                add_generation_prompt=False,
                chat_template=chat_template,
            )
        except Exception as err:  # noqa: BLE001
            imbalances.append(f"{traj_name}: render error ({err})")
            continue
        for op, cl in pairs:
            c_op = rendered.count(op)
            c_cl = rendered.count(cl)
            if c_op != c_cl:
                imbalances.append(
                    f"{traj_name}: {op!r}={c_op} != {cl!r}={c_cl}"
                )

    if imbalances:
        return False, "; ".join(imbalances)
    return (
        True,
        f"{len(pairs)} delimiter pair(s) balanced across {len(trajectories)} "
        "trajectories",
    )


def _check_trajectory_fidelity(
    tokenizer: Any,
    chat_template: Optional[str],
    min_lcp_ratio: float = 0.85,
) -> Tuple[bool, str]:
    """Check 5: Chronological sentinel preservation and APC prefix stability."""
    m1 = [
        {"role": "system", "content": "System policy SYS_SENTINEL_101."},
        {"role": "user", "content": "Start task U1_SENTINEL_301."},
    ]
    m2 = m1 + [
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "call_f1",
                    "type": "function",
                    "function": {
                        "name": "lookup_metric",
                        "arguments": {"metric": "ARG1_SENTINEL_401"},
                    },
                },
                {
                    "id": "call_f2",
                    "type": "function",
                    "function": {
                        "name": "lookup_metric",
                        "arguments": {"metric": "ARG2_SENTINEL_402"},
                    },
                },
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "call_f1",
            "name": "lookup_metric",
            "content": '{"val": "TRESP1_SENTINEL_501"}',
        },
        {
            "role": "tool",
            "tool_call_id": "call_f2",
            "name": "lookup_metric",
            "content": '{"val": "TRESP2_SENTINEL_502"}',
        },
        {"role": "assistant", "content": "Intermediate A1_SENTINEL_601."},
        {"role": "user", "content": "Follow-up U2_SENTINEL_701."},
    ]
    m3 = m2 + [
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "call_f3",
                    "type": "function",
                    "function": {
                        "name": "lookup_metric",
                        "arguments": {"metric": "ARG3_SENTINEL_801"},
                    },
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "call_f3",
            "name": "lookup_metric",
            "content": '{"val": "TRESP3_SENTINEL_901"}',
        },
        {"role": "assistant", "content": "Final A2_SENTINEL_950."},
    ]

    try:
        r1 = _render_template(
            tokenizer,
            m1,
            tools=_CANONICAL_TOOLS,
            add_generation_prompt=False,
            chat_template=chat_template,
        )
        r2 = _render_template(
            tokenizer,
            m2,
            tools=_CANONICAL_TOOLS,
            add_generation_prompt=False,
            chat_template=chat_template,
        )
        r3 = _render_template(
            tokenizer,
            m3,
            tools=_CANONICAL_TOOLS,
            add_generation_prompt=False,
            chat_template=chat_template,
        )
    except Exception as err:  # noqa: BLE001
        return False, f"trajectory render crashed: {err}"

    required_present = [
        "SYS_SENTINEL_101",
        "TOOL_DEF_SENTINEL_202",
        "U1_SENTINEL_301",
        "ARG1_SENTINEL_401",
        "ARG2_SENTINEL_402",
        "TRESP1_SENTINEL_501",
        "TRESP2_SENTINEL_502",
        "A1_SENTINEL_601",
        "U2_SENTINEL_701",
        "ARG3_SENTINEL_801",
        "TRESP3_SENTINEL_901",
        "A2_SENTINEL_950",
    ]
    missing = [s for s in required_present if s not in r3]
    if missing:
        return False, f"sentinels dropped in multi-turn render: {missing}"

    ordered = required_present[2:]  # conversation turn order
    positions = [r3.index(s) for s in ordered]
    for prev_s, next_s, prev_p, next_p in zip(
        ordered, ordered[1:], positions, positions[1:]
    ):
        if prev_p >= next_p:
            return False, (
                f"chronological order violated: '{prev_s}' (pos {prev_p}) "
                f"appeared after '{next_s}' (pos {next_p})"
            )

    ratio_12 = _lcp_ratio(r1, r2)
    ratio_23 = _lcp_ratio(r2, r3)
    worst = min(ratio_12, ratio_23)
    if worst < min_lcp_ratio:
        return False, (
            f"APC prefix instability: lcp_ratio(M1,M2)={ratio_12:.3f}, "
            f"lcp_ratio(M2,M3)={ratio_23:.3f} < {min_lcp_ratio:.2f}"
        )
    return (
        True,
        f"12/12 sentinels preserved in order; APC lcp_ratio="
        f"({ratio_12:.3f}, {ratio_23:.3f})",
    )


def run_template_invariants(
    tokenizer: Any,
    template_tokens: Sequence[str],
    chat_template: Optional[str] = None,
    min_lcp_ratio: float = 0.85,
) -> Dict[str, Any]:
    """Run all 5 universal static Jinja chat-template invariants.

    Returns a dict with ``passed`` (bool), ``checks`` (per-check status
    and detail), and ``summary`` (human-readable summary string).
    """
    results: Dict[str, Dict[str, Any]] = {}
    check_specs = [
        ("python_repr", lambda: _check_python_repr(tokenizer, chat_template)),
        ("edge_shapes", lambda: _check_edge_shapes(tokenizer, chat_template)),
        ("string_args", lambda: _check_string_args(tokenizer, chat_template)),
        (
            "structure_balance",
            lambda: _check_structure_balance(
                tokenizer, template_tokens, chat_template
            ),
        ),
        (
            "trajectory_fidelity",
            lambda: _check_trajectory_fidelity(
                tokenizer, chat_template, min_lcp_ratio=min_lcp_ratio
            ),
        ),
    ]
    failed_msgs: List[str] = []
    for name, fn in check_specs:
        ok, detail = fn()
        results[name] = {"passed": ok, "details": detail}
        if not ok:
            failed_msgs.append(f"{name}: {detail}")

    all_passed = not failed_msgs
    if all_passed:
        summary = "All 5 static chat-template invariants passed"
    else:
        summary = (
            f"{len(failed_msgs)}/5 static chat-template invariants failed: "
            + " | ".join(failed_msgs)
        )
    return {
        "passed": all_passed,
        "checks": results,
        "summary": summary,
    }
