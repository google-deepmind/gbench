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

"""Unit tests for scripts/check_ai_attribution.py."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parent.parent / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import check_ai_attribution as mod  # noqa: E402


@pytest.mark.parametrize("name, email", [
    ("Claude", "noreply@anthropic.com"),
    ("Claude Opus 4.6", "claude@example.com"),
    ("GitHub Copilot", "copilot@github.com"),
    ("Cursor Agent", "cursoragent@cursor.com"),
    ("gemini-code-assist[bot]", "176961590+gemini-code-assist[bot]@users.noreply.github.com"),
    ("Aider", "aider@aider.chat"),
    ("Codex", "noreply@openai.com"),
])
def test_ai_identities_are_rejected(name, email):
    assert mod.is_ai_identity(name, email) is True


@pytest.mark.parametrize("name, email", [
    ("Luciano Martins", "lucianommartins@users.noreply.github.com"),
    ("Jean-Claude Dupont", "jcd@example.com"),
    ("Claude Shannon", "shannon@bell-labs.com"),
    ("Jane Doe", "jane@anthropic.com"),
    ("Alex Smith", "alex@openai.com"),
    ("GitHub", "noreply@github.com"),
])
def test_human_identities_are_allowed(name, email):
    assert mod.is_ai_identity(name, email) is False


@pytest.mark.parametrize("text", [
    "Fix bug\n\nCo-authored-by: Claude <noreply@anthropic.com>\n",
    "Fix bug\n\nsigned-off-by: Cursor Agent <cursoragent@cursor.com>\n",
    "Summary\n\nGenerated with [Claude Code](https://claude.com/claude-code)\n",
])
def test_disallowed_trailers_and_footers_fail(text):
    assert mod.check_text(text, "PR description")


@pytest.mark.parametrize("text", [
    "feat(evals): add facts_grounding with Gemini judge and GPT-5 reference",
    "Assisted-by: Claude for test reproduction",
    "AI assistance was used for reproduction and this write-up.",
    "Co-authored-by: Emi <edm@unex.es>",
    "Example inside a code fence:\n```text\nCo-authored-by: Claude <noreply@anthropic.com>\n```\n",
])
def test_benchmark_prose_assisted_by_and_fences_pass(text):
    assert mod.check_text(text, "PR description") == []
