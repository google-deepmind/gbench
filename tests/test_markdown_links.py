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

"""Stdlib-only Markdown hygiene checks (safe to run without installing gbench).

Covers relative links and heading anchors across repository Markdown files, plus the
requirement that documented `gbench --evals` commands pass `--max-output-tokens`.
"""

from __future__ import annotations

import glob
import os
import re
from pathlib import Path
from typing import Dict, List, Set, Tuple
from urllib.parse import unquote

import pytest

REPO = Path(__file__).resolve().parent.parent
_IGNORED_PARTS = frozenset({".git", "node_modules", ".venv", "__pycache__"})
_HEADING_RE = re.compile(r"^#{1,6}\s+(.*)$")
_FENCE_OPEN_RE = re.compile(r"^ {0,3}(?:(`{3,})[^`]*|(~{3,}).*)$")
_LINK_RE = re.compile(
    r"(?<!!)\[[^\[\]]*\]\(([^()\s\[\]]+)(?:\s+(?:\"[^\"]*\"|'[^']*'))?\)"
)
_INLINE_CODE_RE = re.compile(r"`[^`]*`")
_EXTERNAL_PREFIXES = ("http://", "https://", "mailto:", "tel:")


def _doc_commands(text: str) -> List[Tuple[int, str]]:
    """(line, command) for every command line in the fenced code blocks of `text`, backslash
    continuations joined. A fence opens on a line of three or more backticks whose info string
    holds no backtick and closes on a line of at least as many backticks and nothing else (the
    CommonMark rules), so prose such as "```<lang> hint line (`re.findall(...)`)" is not a fence."""
    out: List[Tuple[int, str]] = []
    fence, buf, start = "", "", 0
    for i, line in enumerate(text.splitlines(), 1):
        if not fence:
            m = re.match(r"^\s*(`{3,})[^`]*$", line)
            if m:
                fence, buf = m.group(1), ""
            continue
        m = re.match(r"^\s*(`{3,})\s*$", line)
        if m and len(m.group(1)) >= len(fence):
            fence, buf = "", ""
            continue
        part = line.rstrip().strip()
        if buf:
            buf += " " + part
        else:
            buf, start = part, i
        if buf.endswith("\\"):
            buf = buf[:-1]
            continue
        out.append((start, buf))
        buf = ""
    return out


def _strip_fences(text: str) -> List[str]:
    """Return lines with CommonMark fenced code blocks blanked out (preserving line numbers)."""
    out: List[str] = []
    fence = ""
    for line in text.splitlines():
        if not fence:
            m = _FENCE_OPEN_RE.match(line)
            if m:
                fence = m.group(1) or m.group(2)
                out.append("")
                continue
            out.append(line)
        else:
            char = re.escape(fence[0])
            m = re.match(rf"^ {{0,3}}{char}{{{len(fence)},}}\s*$", line)
            if m:
                fence = ""
            out.append("")
    return out


def _github_anchor(heading: str) -> str:
    """Match GitHub's heading slugger (keeps each space as a hyphen)."""
    slug = heading.strip().rstrip("#").strip().lower()
    slug = re.sub(r"`([^`]*)`", r"\1", slug)
    slug = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", slug)
    slug = re.sub(r"[^\w\s-]", "", slug)
    return slug.replace(" ", "-")


def _markdown_files() -> List[Path]:
    return sorted(
        p for p in REPO.rglob("*.md")
        if not (_IGNORED_PARTS & set(p.parts))
    )


def _heading_anchors(path: Path) -> Set[str]:
    seen: Dict[str, int] = {}
    anchors: Set[str] = set()
    for line in _strip_fences(path.read_text(encoding="utf-8", errors="ignore")):
        match = _HEADING_RE.match(line)
        if not match:
            continue
        base = _github_anchor(match.group(1))
        if base in seen:
            seen[base] += 1
            anchors.add(f"{base}-{seen[base]}")
        else:
            seen[base] = 0
            anchors.add(base)
    return anchors


@pytest.mark.parametrize("heading, expected", [
    ("Notes / caveats", "notes--caveats"),
    ("Container mode (Docker): client-only CLI image", "container-mode-docker-client-only-cli-image"),
    ("`facts_grounding`: FACTS Grounding", "facts_grounding-facts-grounding"),
    ("7. Packaging / operational (parked)", "7-packaging--operational-parked"),
])
def test_github_anchor_matches_common_headings(heading, expected):
    assert _github_anchor(heading) == expected


def test_strip_fences_and_link_regex_edges():
    assert _strip_fences("```sh ~/bin\n[bad](missing.md)\n```\nok") == ["", "", "", "ok"]
    assert _strip_fences("    ```not-a-fence") == ["    ```not-a-fence"]
    assert _LINK_RE.findall("[a](" * 5000) == []


def test_markdown_internal_links_and_anchors_resolve():
    repo_root = REPO.resolve()
    md_files = _markdown_files()
    assert md_files
    anchors_by_file = {p.resolve(): _heading_anchors(p) for p in md_files}
    broken: List[str] = []
    for path in md_files:
        rel = path.relative_to(REPO)
        for line_no, line in enumerate(
            _strip_fences(path.read_text(encoding="utf-8", errors="ignore")), 1
        ):
            without_code = _INLINE_CODE_RE.sub("", line)
            for match in _LINK_RE.finditer(without_code):
                target = match.group(1)
                if target.startswith(_EXTERNAL_PREFIXES):
                    continue
                path_part, _, fragment = target.partition("#")
                path_part = unquote(path_part.split("?", 1)[0])
                if not path_part:
                    dest = path.resolve()
                else:
                    base_dir = repo_root if path_part.startswith("/") else path.parent
                    dest = (base_dir / path_part.lstrip("/")).resolve()
                    if not dest.is_relative_to(repo_root):
                        broken.append(f"{rel}:{line_no}: escapes repo root {target}")
                        continue
                    if not dest.exists():
                        broken.append(f"{rel}:{line_no}: missing path {target}")
                        continue
                if fragment and dest.is_file() and dest.suffix == ".md":
                    if unquote(fragment) not in anchors_by_file.get(dest, set()):
                        broken.append(f"{rel}:{line_no}: missing anchor {target}")
    assert not broken, "\n".join(broken)


def test_every_documented_eval_command_passes_max_output_tokens():
    files = (sorted(glob.glob(str(REPO / "docs" / "**" / "*.md"), recursive=True))
             + [str(REPO / "README.md")]
             + sorted(glob.glob(str(REPO / "examples" / "**" / "*.md"), recursive=True)))
    missing = []
    for path in files:
        if ".bak" in path:
            continue
        for line, cmd in _doc_commands(Path(path).read_text(encoding="utf-8")):
            cmd = re.sub(r"\s#.*$", "", cmd)
            if not re.search(r"(?:^|[\s;&|(])gbench\s", " " + cmd):
                continue
            if not re.search(r"--evals(-only)?\b|--eval-custom-jsonl", cmd):
                continue
            if re.search(r"--help\b|--dry-run\b|--list\b|--merge\b|--doctor\b", cmd):
                continue
            if "--max-output-tokens" not in cmd:
                missing.append(f"{os.path.relpath(path, REPO)}:{line}: {cmd[:100]}")
    assert not missing, "\n".join(missing)
