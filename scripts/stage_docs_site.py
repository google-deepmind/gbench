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
"""Stage repository Markdown files into a self-contained MkDocs build tree.

Stdlib-only helper used by .github/workflows/docs.yml and tests/test_docs_site.py.
Keeps README.md, CONTRIBUTING.md, CHANGELOG.md, and docs/ as single sources of
truth while rewriting cross-boundary links so every page builds cleanly under
`mkdocs build --strict` without broken 404s on GitHub Pages.
"""

from __future__ import annotations

import argparse
import os
import posixpath
import re
import shutil
from pathlib import Path
from typing import Dict, List, Tuple

REPO_URL = "https://github.com/google-deepmind/gbench"
RAW_ASSETS_PREFIX = (
    "https://raw.githubusercontent.com/google-deepmind/gbench/main/docs/assets/"
)
GITHUB_BLOB_DOCS_PREFIX = f"{REPO_URL}/blob/main/docs/"
GITHUB_TREE_EVALS = f"{REPO_URL}/tree/main/docs/evals"
GITHUB_BLOB_CONTRIBUTING = f"{REPO_URL}/blob/main/CONTRIBUTING.md"
GITHUB_BLOB_CHANGELOG = f"{REPO_URL}/blob/main/CHANGELOG.md"

_TOPIC_GUIDES: Tuple[Tuple[str, str], ...] = (
    ("toolchains", "Optional toolchains and dependencies"),
    ("env-knobs", "Per-suite environment knobs"),
    ("docker-sandboxes", "Docker address pools and sandboxes"),
    ("large-sweep-setup", "Host limits for large sweeps"),
    ("answer_in_thinking", "Answer extraction in thinking mode"),
    ("plugins", "Custom eval suite plugins"),
)
_TOPIC_STEMS = frozenset(stem for stem, _ in _TOPIC_GUIDES)

_FENCE_OPEN_RE = re.compile(r"^ {0,3}(?:(`{3,})[^`]*|(~{3,}).*)$")
_PICTURE_LOGO_RE = re.compile(
    r'<p align="center">\s*<picture>\s*'
    r'<source media="\(prefers-color-scheme: dark\)" srcset="([^"]+)">\s*'
    r'<img src="([^"]+)" alt="([^"]+)" width="(\d+)">\s*'
    r"</picture>\s*</p>",
    re.DOTALL,
)
_TOKEN_RE = re.compile(
    r"(?P<link>(?P<label>!?\[(?:[^\[\]`]|`[^`]+`)*\])\((?P<target>[^()\s]+)\))"
    r"|(?P<code>(`+).+?\5)"
)


def _rel_link(from_page: str, to_page: str) -> str:
    """Compute a POSIX relative link from one staged page path to another."""
    from_dir = posixpath.dirname(from_page) or "."
    return posixpath.relpath(to_page, from_dir)


def _rewrite_target(
    target: str,
    *,
    source_repo_rel: str,
    staged_page: str,
    repo_root: Path,
    staged_map: Dict[str, str],
) -> str:
    """Rewrite a Markdown link target for the staged MkDocs tree."""
    if not target or target.startswith(("#", "mailto:", "tel:")):
        return target

    path_part, sep, frag = target.partition("#")
    suffix = f"#{frag}" if sep else ""

    if path_part.startswith(("http://", "https://")):
        if path_part.startswith(RAW_ASSETS_PREFIX):
            asset = "assets/" + path_part[len(RAW_ASSETS_PREFIX):]
            return _rel_link(staged_page, asset) + suffix
        if path_part.rstrip("/") == GITHUB_TREE_EVALS:
            return _rel_link(staged_page, "evals/index.md") + suffix
        if path_part == GITHUB_BLOB_CONTRIBUTING:
            return _rel_link(staged_page, "contributing.md") + suffix
        if path_part == GITHUB_BLOB_CHANGELOG:
            return _rel_link(staged_page, "changelog.md") + suffix
        if path_part.startswith(GITHUB_BLOB_DOCS_PREFIX):
            doc_rel = path_part[len(GITHUB_BLOB_DOCS_PREFIX):]
            if doc_rel in staged_map:
                return _rel_link(staged_page, staged_map[doc_rel]) + suffix
        return target

    # Relative path resolved against the original file's location in the repo.
    source_dir = posixpath.dirname(source_repo_rel)
    joined = posixpath.normpath(
        posixpath.join(source_dir, path_part) if source_dir else path_part
    )
    if joined.startswith(".."):
        return target

    if joined == "docs/evals":
        return _rel_link(staged_page, "evals/index.md") + suffix
    if joined in staged_map:
        return _rel_link(staged_page, staged_map[joined]) + suffix

    if joined.startswith("docs/"):
        rel_in_docs = joined[len("docs/"):]
        if rel_in_docs in staged_map:
            return _rel_link(staged_page, staged_map[rel_in_docs]) + suffix

    disk = repo_root / joined
    kind = "tree" if (disk.is_dir() or path_part.endswith("/")) else "blob"
    return f"{REPO_URL}/{kind}/main/{joined}{suffix}"


def _rewrite_line(
    line: str,
    *,
    source_repo_rel: str,
    staged_page: str,
    repo_root: Path,
    staged_map: Dict[str, str],
) -> str:
    """Rewrite Markdown links on a single non-fenced line outside inline code."""
    line = line.replace(RAW_ASSETS_PREFIX, _rel_link(staged_page, "assets/") + "/")
    line = line.replace("assets//", "assets/")

    def _repl(match: re.Match[str]) -> str:
        if match.group("code") is not None:
            return match.group(0)
        label, target = match.group("label"), match.group("target")
        new_target = _rewrite_target(
            target,
            source_repo_rel=source_repo_rel,
            staged_page=staged_page,
            repo_root=repo_root,
            staged_map=staged_map,
        )
        return f"{label}({new_target})"

    return _TOKEN_RE.sub(_repl, line)


def _rewrite_markdown(
    text: str,
    *,
    source_repo_rel: str,
    staged_page: str,
    repo_root: Path,
    staged_map: Dict[str, str],
) -> str:
    """Rewrite Markdown links outside CommonMark fenced code blocks."""
    out: List[str] = []
    fence = ""
    for line in text.splitlines():
        if not fence:
            m = _FENCE_OPEN_RE.match(line)
            if m:
                fence = m.group(1) or m.group(2)
                out.append(line)
                continue
            out.append(
                _rewrite_line(
                    line,
                    source_repo_rel=source_repo_rel,
                    staged_page=staged_page,
                    repo_root=repo_root,
                    staged_map=staged_map,
                )
            )
        else:
            out.append(line)
            char = re.escape(fence[0])
            if re.match(rf"^ {{0,3}}{char}{{{len(fence)},}}\s*$", line):
                fence = ""
    return "\n".join(out) + ("\n" if text.endswith("\n") else "")


def _first_heading(path: Path) -> str:
    """Return the first H1 heading in a Markdown file, or its filename stem."""
    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if stripped.startswith("# "):
            return stripped[2:].strip()
    return path.stem


def _generate_evals_index(evals_dir: Path) -> str:
    """Generate evals/index.md from the staged eval guide files."""
    lines = [
        "# Per-suite eval guides",
        "",
        "Setup, dataset provenance, and scoring details for each built-in evaluation suite.",
        "For the pillar table and CLI overview, see the [Eval Suites Catalog](../eval-suites.md).",
        "",
        "## Shared topics",
        "",
    ]
    for stem, desc in _TOPIC_GUIDES:
        if (evals_dir / f"{stem}.md").is_file():
            lines.append(f"- [{_first_heading(evals_dir / f'{stem}.md')}]({stem}.md): {desc}")

    lines.extend(["", "## Suite guides (A-Z)", ""])
    suite_files = sorted(
        p for p in evals_dir.glob("*.md")
        if p.stem not in _TOPIC_STEMS and p.name != "index.md"
    )
    for path in suite_files:
        lines.append(f"- [`{path.stem}`]({path.name}): {_first_heading(path)}")
    return "\n".join(lines) + "\n"


def stage_docs(repo_root: Path, out_dir: Path) -> Path:
    """Build a staged MkDocs workspace at `out_dir` and return its mkdocs.yml path."""
    repo_root = repo_root.resolve()
    out_dir = out_dir.resolve()
    docs_out = out_dir / "docs"
    if out_dir.exists():
        shutil.rmtree(out_dir)
    docs_out.mkdir(parents=True)

    # Copy assets.
    assets_src = repo_root / "docs" / "assets"
    if assets_src.is_dir():
        shutil.copytree(assets_src, docs_out / "assets")

    # Build map of original repo paths (and docs-relative paths) to staged paths.
    staged_map: Dict[str, str] = {
        "README.md": "index.md",
        "CONTRIBUTING.md": "contributing.md",
        "CHANGELOG.md": "changelog.md",
    }
    docs_src = repo_root / "docs"
    md_sources: List[Tuple[str, str]] = [
        ("README.md", "index.md"),
        ("CONTRIBUTING.md", "contributing.md"),
        ("CHANGELOG.md", "changelog.md"),
    ]
    for path in sorted(docs_src.rglob("*.md")):
        rel_in_docs = path.relative_to(docs_src).as_posix()
        repo_rel = f"docs/{rel_in_docs}"
        staged_map[repo_rel] = rel_in_docs
        staged_map[rel_in_docs] = rel_in_docs
        md_sources.append((repo_rel, rel_in_docs))

    for repo_rel, staged_rel in md_sources:
        src = repo_root / repo_rel
        dst = docs_out / staged_rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        rewritten = _rewrite_markdown(
            src.read_text(encoding="utf-8"),
            source_repo_rel=repo_rel,
            staged_page=staged_rel,
            repo_root=repo_root,
            staged_map=staged_map,
        )
        if staged_rel == "index.md":
            rewritten = _PICTURE_LOGO_RE.sub(
                r'<p align="center" markdown>\n'
                r'  ![\3](\1#only-dark){ width="\4" }\n'
                r'  ![\3](\2#only-light){ width="\4" }\n'
                r"</p>",
                rewritten,
                count=1,
            )
        dst.write_text(rewritten, encoding="utf-8", newline="\n")

    evals_dir = docs_out / "evals"
    if evals_dir.is_dir():
        (evals_dir / "index.md").write_text(
            _generate_evals_index(evals_dir), encoding="utf-8", newline="\n"
        )

    staged_cfg = out_dir / "mkdocs.yml"
    shutil.copyfile(repo_root / "mkdocs.yml", staged_cfg)
    return staged_cfg


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out",
        required=True,
        help="Destination directory for staged mkdocs.yml and docs/",
    )
    parser.add_argument(
        "--repo",
        default=str(Path(__file__).resolve().parents[1]),
        help="Path to the gbench repository root",
    )
    args = parser.parse_args(argv)
    cfg = stage_docs(Path(args.repo), Path(args.out))
    print(f"Staged MkDocs site at {os.fspath(cfg.parent)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
