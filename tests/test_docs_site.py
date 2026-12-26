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

"""Tests for MkDocs site staging (scripts/stage_docs_site.py) and mkdocs.yml."""

import importlib.util
import re
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[1]


def _load_stager():
    spec = importlib.util.spec_from_file_location(
        "stage_docs_site", REPO / "scripts" / "stage_docs_site.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _collect_nav_pages(nav):
    pages = []
    for item in nav:
        if isinstance(item, str):
            pages.append(item)
        elif isinstance(item, dict):
            for val in item.values():
                if isinstance(val, str):
                    pages.append(val)
                elif isinstance(val, list):
                    pages.extend(_collect_nav_pages(val))
    return pages


class _MkDocsLoader(yaml.SafeLoader):
    """SafeLoader that accepts MkDocs !!python/name:... tags without importing them."""


_MkDocsLoader.add_multi_constructor(
    "tag:yaml.org,2002:python/",
    lambda _loader, suffix, node: f"python:{suffix}:{node.value}",
)


def test_staged_docs_nav_and_links_are_self_contained(tmp_path):
    stager = _load_stager()
    cfg_path = stager.stage_docs(REPO, tmp_path / "stage")
    docs_dir = cfg_path.parent / "docs"
    cfg = yaml.load(cfg_path.read_text(encoding="utf-8"), Loader=_MkDocsLoader)

    # Every page referenced in mkdocs.yml nav exists in the staged docs tree.
    nav_pages = _collect_nav_pages(cfg["nav"])
    assert nav_pages, "mkdocs.yml nav must not be empty"
    missing_nav = [p for p in nav_pages if not (docs_dir / p).is_file()]
    assert not missing_nav, f"missing staged nav pages: {missing_nav}"
    assert (docs_dir / "assets" / "gbench-logo.png").is_file()
    assert (docs_dir / "assets" / "gbench-logo-light.png").is_file()

    # Home page uses Material #only-dark / #only-light hero logos so the theme toggle swaps them.
    index_md = (docs_dir / "index.md").read_text(encoding="utf-8")
    assert "assets/gbench-logo.png#only-dark" in index_md
    assert "assets/gbench-logo-light.png#only-light" in index_md
    assert "<picture>" not in index_md

    # mkdocs.yml enables attr_list, md_in_html, and Mermaid fences.
    exts = cfg["markdown_extensions"]
    assert "attr_list" in exts and "md_in_html" in exts
    sf = next(e["pymdownx.superfences"] for e in exts if isinstance(e, dict) and "pymdownx.superfences" in e)
    assert any(f.get("name") == "mermaid" for f in sf.get("custom_fences", []))

    # evals/index.md links to every suite guide.
    evals_index = (docs_dir / "evals" / "index.md").read_text(encoding="utf-8")
    for guide in sorted((REPO / "docs" / "evals").glob("*.md")):
        assert f"({guide.name})" in evals_index, guide.name

    # No relative link in any staged Markdown file escapes docs_dir or misses a target.
    token_re = re.compile(
        r"(?P<link>!?\[(?:[^\[\]`]|`[^`]+`)*\]\((?P<target>[^()\s]+)\))"
        r"|(?P<code>(`+).+?\4)"
    )
    fence_re = re.compile(r"^ {0,3}(?:(`{3,})[^`]*|(~{3,}).*)$")
    broken = []
    for md in sorted(docs_dir.rglob("*.md")):
        fence = ""
        for lineno, line in enumerate(md.read_text(encoding="utf-8").splitlines(), 1):
            if not fence:
                m = fence_re.match(line)
                if m:
                    fence = m.group(1) or m.group(2)
                    continue
            else:
                char = re.escape(fence[0])
                if re.match(rf"^ {{0,3}}{char}{{{len(fence)},}}\s*$", line):
                    fence = ""
                continue
            for match in token_re.finditer(line):
                if match.group("code") is not None:
                    continue
                target = match.group("target").partition("#")[0]
                if not target or target.startswith(("http://", "https://", "mailto:", "tel:")):
                    continue
                resolved = (md.parent / target).resolve()
                if not resolved.is_relative_to(docs_dir.resolve()) or not resolved.exists():
                    broken.append(f"{md.relative_to(docs_dir)}:{lineno}: {target}")
    assert not broken, f"broken staged links: {broken[:10]}"
