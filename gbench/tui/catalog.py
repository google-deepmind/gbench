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
"""What `gbench tui` reads about this gbench, as JSON on stdout.

    python -m gbench.tui.catalog

The flags the CLI accepts (from its argparse parser), the pillars, every
registered eval suite with its provenance and what it needs from the
machine, and the Golden Set tasks: the same data `gbench --help`,
`--list all` and `--eval-provenance` print, without parsing their text.
gbench is imported inside main() only: importing this module costs nothing.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

#: Bumped when a field changes meaning or goes away (adding one does not).
SCHEMA = 1

# What a suite needs from the machine, beyond an endpoint. A hint for the
# TUI's warnings before a run; `gbench --preflight` is the truth. Every name
# must be a registered suite (tests/test_tui_catalog.py checks it).

#: Linux kernel isolation for model code: bubblewrap + prctl
#: (GBENCH_SANDBOX=required).
LINUX = frozenset({
    "cruxeval", "lcb", "codeforces", "scicode", "nestful", "acebench",
})

#: A Docker daemon and locally built gbench-* images (several run
#: docker-out-of-docker).
DOCKER = frozenset({
    "swe_bench_live", "swe_bench_multilingual", "swe_bench_pro",
    "multi_swe_bench", "copilot_bench_swe", "terminal_bench", "bfcl",
    "bfcl_v4_agentic", "multipl_e", "bigcodebench", "aider_polyglot",
    "ojbench", "putnam_formal", "tau2", "tau3", "toolbench", "mcp_bench",
    "mcp_atlas", "skillsbench", "wildclawbench", "cyberseceval", "api_bank",
    "hmmt", "aime", "livebench", "omnidocbench", "spider2", "gaia2",
    # Images their own module names (gbench.smoke's convention: _image,
    # image, _scorer_image); tests/test_tui_catalog.py checks the list.
    "agents_last_exam", "biomysterybench", "cybergym", "mobilegym",
    "mobilegym_pp", "programbench",
    # Harbor (terminal-bench's harness) runs the task in a container.
    "deepswe", "terminal_bench_4", "terminal_bench_science",
    "swe_atlas_qna", "chartography", "complex_constraints",
})

#: More than Docker: /dev/kvm (osworld) or host iptables (swe_lancer).
SPECIAL = frozenset({"ui_control_osworld", "swe_lancer"})

#: Images for linux/amd64 only. Either the upstream task images are x86_64 and
#: gbench's Dockerfiles for them pin Ubuntu's archive/security mirrors (an
#: arm64 base uses ports.ubuntu.com, so the build stops at its mirror check),
#: or gbench's image downloads x86_64 binaries or wheels with no arm64 branch:
#: node linux-x64 (mobilegym.Dockerfile), Docker's x86_64 static binaries
#: (terminal_bench.Dockerfile, the Harbor image), x86_64 CPython builds
#: (mcp_bench.Dockerfile), nvidia *-cu12 wheels (bigcodebench.pins.txt,
#: ui_control_osworld.constraints.txt), torch "+cpu" wheels (toolbench),
#: ImageMagick's x86_64 AppImage (omnidocbench), the D compiler from d-apt
#: (multipl_e: MultiPL-E's own Dockerfile, fetched at build time), or a base
#: image pinned by the digest of an amd64-only manifest (putnam_formal).
#: tests/test_tui_catalog.py scans the Dockerfiles so a new one cannot be
#: missed.
AMD64 = frozenset({
    "swe_bench_live", "swe_bench_multilingual", "swe_bench_pro",
    "multi_swe_bench", "copilot_bench_swe", "programbench", "skillsbench",
    "wildclawbench", "cybergym", "agents_last_exam", "biomysterybench",
    "swe_lancer", "ui_control_osworld",
    "mobilegym", "mobilegym_pp", "mcp_bench", "bigcodebench",
    "terminal_bench", "terminal_bench_4", "terminal_bench_science", "deepswe",
    "swe_atlas_qna", "chartography", "complex_constraints", "multipl_e",
    "putnam_formal", "toolbench", "omnidocbench",
})


def suite_class(name: str) -> str:
    """http (only the endpoint), linux, docker or special."""
    if name in SPECIAL:
        return "special"
    if name in DOCKER:
        return "docker"
    if name in LINUX:
        return "linux"
    return "http"


def _nargs(action: argparse.Action) -> str:
    if action.nargs == 0:
        return "none"
    if action.nargs in ("+", "*") or (isinstance(action.nargs, int)
                                       and action.nargs > 1):
        return "many"
    if action.nargs == "?":
        return "optional"
    return "one"


def flags(parser: argparse.ArgumentParser) -> List[Dict[str, Any]]:
    """Every option the parser accepts, hidden ones included."""
    group_of = {id(a): g.title or "" for g in parser._action_groups
                for a in g._group_actions}
    out = []
    for a in parser._actions:
        if not a.option_strings:
            continue
        longs = [o for o in a.option_strings if o.startswith("--")]
        name = (longs or a.option_strings)[0]
        hidden = a.help == argparse.SUPPRESS
        out.append({
            "name": name,
            "aliases": [o for o in a.option_strings if o != name],
            "nargs": _nargs(a),
            "choices": [str(c) for c in a.choices] if a.choices else None,
            "group": group_of.get(id(a), ""),
            "help": "" if hidden or not a.help
                    else " ".join(str(a.help).split()),
            "hidden": hidden,
        })
    return out


def _golden_tasks() -> List[Dict[str, Any]]:
    import gbench
    tasks = []
    dataset = Path(gbench.__file__).parent / "golden_dataset"
    for fp in sorted(dataset.glob("*.json")):
        try:
            data = json.loads(fp.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        truth = data.get("golden_truth")
        match = truth.get("match_type") if isinstance(truth, dict) else None
        meta = data.get("meta") if isinstance(data.get("meta"), dict) else {}
        about = meta.get("description") or data.get("description", "")
        tasks.append({
            "id": str(data.get("id", fp.stem)),
            "title": str(data.get("title", "")),
            "category": str(data.get("category", "")),
            "description": " ".join(str(about).split()),
            # python_exec runs the model's code in gbench's code sandbox.
            "needs_linux": match == "python_exec",
        })
    return tasks


def catalog() -> Dict[str, Any]:
    import gbench
    from gbench.cli import create_parser, provenance_pinned
    from gbench.runners.eval_suites import SUITES, suite_requires_tool_calling
    from gbench.runners.eval_suites.canonical_sync import canonical_sync_for
    from gbench.runners.evals import (
        BUILTIN_PILLARS,
        NAMED_ONLY_SUITES,
        builtin_audio_suites,
        builtin_pt_suites,
    )
    from gbench.smoke import AGENT_SUITES, GEMINI_SUITES

    completions = set(builtin_pt_suites())
    audio = set(builtin_audio_suites())

    pillars = []
    pillar_of: Dict[str, str] = {}
    for index, (title, names) in enumerate(BUILTIN_PILLARS, start=1):
        label = title.split(". ", 1)[1] if ". " in title else title
        pillars.append({
            "index": index,
            "name": label,
            "suites": sorted(names),
            "named_only": sorted(n for n in names if n in NAMED_ONLY_SUITES),
        })
        for n in names:
            pillar_of.setdefault(n, label)

    suites = []
    for name in sorted(SUITES):
        cs = canonical_sync_for(name)
        reconciled = cs.get("status") == "reconciled"
        suites.append({
            "name": name,
            "pillar": pillar_of.get(name),
            "in_evals_all": (name in pillar_of
                             and name not in NAMED_ONLY_SUITES),
            "tools": bool(suite_requires_tool_calling(name)),
            "synced": cs.get("synced") if reconciled else None,
            "provenance": ("pinned" if provenance_pinned(cs) else "date-only")
                          if reconciled else "unverified",
            "upstream": (cs.get("checksum") or cs.get("revision")
                         or cs.get("dataset") or cs.get("upstream"))
                        if reconciled else None,
            "class": suite_class(name),
            "amd64_only": name in AMD64,
            # gbench's own lists: graded or simulated with its Gemini
            # cascade (needs GEMINI_API_KEY); base-model suites scored
            # through /v1/completions (log-probabilities or raw text,
            # `--evals pt`); audio input (`--evals audio`); an agent loop.
            "gemini": name in GEMINI_SUITES,
            "completions": name in completions,
            "audio": name in audio,
            "agent": name in AGENT_SUITES,
        })

    return {
        "schema": SCHEMA,
        "version": gbench.__version__,
        "flags": flags(create_parser()),
        "pillars": pillars,
        "suites": suites,
        "golden_tasks": _golden_tasks(),
        "presets": ["quick", "default"],
    }


def main() -> int:
    json.dump(catalog(), sys.stdout)
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
