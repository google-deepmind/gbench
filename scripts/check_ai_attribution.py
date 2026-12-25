#!/usr/bin/env python3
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
"""Reject AI tools listed as commit authors or Co-authored-by / Signed-off-by.

Stdlib-only so leak-gate.yml runs it without installing packages.
Plain mentions of model names (such as Gemini or GPT-5 in benchmark prose) and
optional `Assisted-by:` notes in PR descriptions are allowed.
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
from typing import Iterable, List

_TRAILER_RE = re.compile(r"^\s*(?:Co-authored-by|Signed-off-by)\s*:\s*(.+?)\s*$", re.IGNORECASE)
_IDENTITY_RE = re.compile(r"^\s*(.*?)\s*<([^>]+)>\s*$")
_FENCE_OPEN_RE = re.compile(r"^ {0,3}(?:(`{3,})[^`]*|(~{3,}).*)$")

_AI_EMAILS = frozenset({
    "noreply@anthropic.com",
    "noreply@openai.com",
    "copilot@github.com",
    "cursoragent@cursor.com",
    "aider@aider.chat",
    "coderabbitai[bot]@users.noreply.github.com",
    "gemini-code-assist[bot]@users.noreply.github.com",
    "devin-ai-integration[bot]@users.noreply.github.com",
})

_AI_EMAIL_SUFFIXES = (
    "+copilot[bot]@users.noreply.github.com",
    "+github-copilot[bot]@users.noreply.github.com",
    "+gemini-code-assist[bot]@users.noreply.github.com",
    "+devin-ai-integration[bot]@users.noreply.github.com",
    "+claude[bot]@users.noreply.github.com",
    "+cursoragent@cursor.com",
)

_AI_NAME_RE = re.compile(
    r"^(?:"
    r"claude(?:\s+(?:code|opus|sonnet|haiku|\d[\d.]*))*|"
    r"(?:github\s+)?copilot(?:\[bot\])?|"
    r"cursor(?:\s+agent)?|"
    r"gemini(?:\s+(?:code\s+assist|cli|pro|flash))?(?:\[bot\])?|"
    r"chatgpt|"
    r"(?:openai\s+)?codex|"
    r"devin(?:\[bot\])?|"
    r"aider|"
    r"windsurf|"
    r"cline|"
    r"amazon\s+q(?:\s+developer)?|"
    r"antigravity"
    r")$",
    re.IGNORECASE,
)

_BOILERPLATE_RE = re.compile(
    r"generated\s+with\s+\[?(?:claude\s+code|cursor|github\s+copilot|gemini\s+cli|"
    r"chatgpt|windsurf|aider|codex|devin|cline)\b",
    re.IGNORECASE,
)


def _strip_fences(text: str) -> Iterable[str]:
    """Yield lines outside CommonMark fenced code blocks."""
    fence = ""
    for line in text.splitlines():
        if not fence:
            m = _FENCE_OPEN_RE.match(line)
            if m:
                fence = m.group(1) or m.group(2)
                continue
            yield line
        else:
            char = re.escape(fence[0])
            if re.match(rf"^ {{0,3}}{char}{{{len(fence)},}}\s*$", line):
                fence = ""


def is_ai_identity(name: str, email: str) -> bool:
    """Return True if a git author/committer/trailer identity names an AI tool."""
    norm_email = email.strip().lower()
    if norm_email in _AI_EMAILS or norm_email.endswith(_AI_EMAIL_SUFFIXES):
        return True
    norm_name = " ".join(name.strip().split())
    return bool(norm_name and _AI_NAME_RE.match(norm_name))


def check_text(text: str, source: str) -> List[str]:
    """Check a commit message or PR body for AI authorship trailers or boilerplate."""
    findings: List[str] = []
    for line in _strip_fences(text or ""):
        m = _TRAILER_RE.match(line)
        if m:
            value = m.group(1)
            im = _IDENTITY_RE.match(value)
            name, email = (im.group(1), im.group(2)) if im else (value, "")
            if is_ai_identity(name, email):
                findings.append(f"{source}: disallowed AI attribution trailer: {line.strip()}")
            continue
        if _BOILERPLATE_RE.search(line):
            findings.append(f"{source}: disallowed AI generator footer: {line.strip()}")
    return findings


def check_commits(base_sha: str, head_sha: str = "HEAD") -> List[str]:
    """Check commit headers and messages in `base_sha..head_sha`."""
    if not base_sha or base_sha == "0" * 40:
        return []
    raw = subprocess.check_output(
        ["git", "log", "--format=%H%x1f%an%x1f%ae%x1f%cn%x1f%ce%x1f%B%x1e",
         f"{base_sha}..{head_sha}"],
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    findings: List[str] = []
    for record in raw.split("\x1e"):
        record = record.strip()
        if not record:
            continue
        parts = record.split("\x1f", 5)
        if len(parts) < 6:
            continue
        sha, an, ae, cn, ce, body = parts
        short = sha[:7]
        if is_ai_identity(an, ae):
            findings.append(f"commit {short}: AI tool listed as author ({an} <{ae}>)")
        if is_ai_identity(cn, ce):
            findings.append(f"commit {short}: AI tool listed as committer ({cn} <{ce}>)")
        findings.extend(check_text(body, f"commit {short}"))
    return findings


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", default="", help="Base commit SHA for git log range")
    parser.add_argument("--head", default="HEAD", help="Head commit SHA (default: HEAD)")
    parser.add_argument(
        "--pr-body-env",
        default="PR_BODY",
        help="Environment variable holding the pull request description",
    )
    args = parser.parse_args(argv)

    findings = check_commits(args.base, args.head)
    pr_body = os.environ.get(args.pr_body_env, "")
    if pr_body:
        findings.extend(check_text(pr_body, "PR description"))

    if findings:
        print("AI authorship check failed (see CONTRIBUTING.md):", file=sys.stderr)
        for item in findings:
            print(f"  - {item}", file=sys.stderr)
        print(
            "Do not list AI tools as commit author or in Co-authored-by / Signed-off-by "
            "trailers. Optional `Assisted-by:` notes in the PR description are allowed.",
            file=sys.stderr,
        )
        return 1
    print("AI authorship check passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
