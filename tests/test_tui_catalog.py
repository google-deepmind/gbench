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
"""`python -m gbench.tui.catalog`: what `gbench tui` reads about this gbench.

The TUI (tui/) reads this JSON instead of parsing `--help`, `--list all` and
`--eval-provenance`, so these tests pin what it relies on.
"""

import json
import re
import subprocess
import sys
from pathlib import Path

import gbench
from gbench.runners.eval_suites import SUITES as _ALL_SUITES
from gbench.tui import catalog as tui_catalog

REPO = Path(__file__).resolve().parents[1]


class _BuiltinSuites:
    """gBench's own suites, as a fresh `python -m gbench.tui.catalog` sees
    them: a test that registers custom plugins (test_custom_eval_loader) adds
    them to SUITES in this process only, so a worker that ran it first would
    otherwise see extra names."""

    def _names(self):
        def plugin(f):
            return getattr(f, "__module__", "").startswith("gbench_custom_")
        return {n: f for n, f in _ALL_SUITES.items() if not plugin(f)}

    def __iter__(self):
        return iter(self._names())

    def __contains__(self, name):
        return name in self._names()

    def __getitem__(self, name):
        return self._names()[name]


SUITES = _BuiltinSuites()


def _run() -> dict:
    out = subprocess.run([sys.executable, "-m", "gbench.tui.catalog"],
                         capture_output=True, text=True, check=True,
                         timeout=120).stdout
    return json.loads(out)


def test_the_module_prints_the_catalog_as_json():
    c = _run()
    assert c["schema"] == tui_catalog.SCHEMA == 1
    assert c["version"] == gbench.__version__
    assert {s["name"] for s in c["suites"]} == set(SUITES)
    assert c["pillars"] and all(p["index"] == i for i, p in
                                enumerate(c["pillars"], start=1))
    in_pillars = {n for p in c["pillars"] for n in p["suites"]}
    for s in c["suites"]:
        assert s["class"] in {"http", "linux", "docker", "special"}
        assert s["provenance"] in {"pinned", "date-only", "unverified"}
        assert (s["pillar"] is not None) == (s["name"] in in_pillars)
        if s["in_evals_all"]:
            assert s["pillar"], s["name"]


def test_importing_it_does_not_import_gbench():
    code = ("import sys, gbench.tui.catalog; "
            "print('gbench.cli' in sys.modules)")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True,
                         text=True, check=True).stdout.strip()
    assert out == "False"


def test_every_suite_the_tables_name_is_registered():
    for table in ("LINUX", "DOCKER", "SPECIAL", "AMD64"):
        unknown = sorted(getattr(tui_catalog, table) - set(SUITES))
        assert not unknown, f"{table}: {unknown}"


def test_every_flag_the_tui_passes_to_gbench_exists():
    # tui/src/gbench/argv.ts builds gbench's argv: every "--flag" it names.
    src = (REPO / "tui" / "src" / "gbench" / "argv.ts").read_text()
    used = set(re.findall(r'"(--[a-z][a-z0-9-]+)"', src))
    assert used, "argv.ts names no flags?"
    known = set()
    for f in tui_catalog.catalog()["flags"]:
        known.update([f["name"], *f["aliases"]])
    assert sorted(used - known) == []


def test_flag_arity_and_aliases():
    flags = {f["name"]: f for f in tui_catalog.catalog()["flags"]}
    assert flags["--models"]["nargs"] == "many"
    assert flags["--golden-only"]["nargs"] == "none"
    assert flags["--list-plugins"]["nargs"] == "optional"
    assert flags["--remote-endpoint"]["nargs"] == "one"
    assert "--golden-model-id" in flags["--served-model-id"]["aliases"]
    assert flags["--preset"]["choices"] == ["quick", "default"]


def test_golden_tasks_that_run_code_need_the_linux_sandbox():
    tasks = {t["id"]: t for t in tui_catalog.catalog()["golden_tasks"]}
    assert tasks["code_canonical"]["needs_linux"] is True
    assert tasks["math_canonical"]["needs_linux"] is False


def test_every_suite_has_its_notes_in_docs_evals():
    # The TUI shows each suite's opening paragraph from docs/evals/<suite>.md.
    missing = sorted(s for s in SUITES
                     if not (REPO / "docs" / "evals" / f"{s}.md").is_file())
    assert missing == []


def _named_image(suite: str):
    """The image a suite's module names, by gbench.smoke's own convention."""
    import importlib
    try:
        mod = importlib.import_module(f"gbench.runners.eval_suites.{suite}")
    except ImportError:
        mod = sys.modules.get(getattr(SUITES[suite], "__module__", ""))
    for attr in ("_image", "image", "_scorer_image"):
        fn = getattr(mod, attr, None)
        if callable(fn):
            try:
                img = fn()
            except TypeError:
                continue
            if isinstance(img, str) and img:
                return img
    return None


def test_suites_that_name_an_image_need_docker():
    from gbench.smoke import AGENT_SUITES
    for name in SUITES:
        if _named_image(name):
            assert tui_catalog.suite_class(name) in ("docker", "special"), name
    # Agent loops act in a container, but for these two (no container).
    assert {s for s in AGENT_SUITES
            if tui_catalog.suite_class(s) in ("http", "linux")} == {
                "agent_dojo", "officeqa_pro"}


def test_gemini_completions_audio_and_agent_flags_are_gbenchs_lists():
    from gbench.runners.evals import builtin_audio_suites, builtin_pt_suites
    from gbench.smoke import AGENT_SUITES, GEMINI_SUITES, LOGPROB_SUITES
    by = {s["name"]: s for s in _run()["suites"]}
    assert {n for n, s in by.items() if s["gemini"]} == set(GEMINI_SUITES)
    completions = {n for n, s in by.items() if s["completions"]}
    assert completions == set(builtin_pt_suites())
    assert set(LOGPROB_SUITES) <= completions
    assert {"hellaswag", "gsm8k_base", "wikitext"} <= completions
    assert {n for n, s in by.items() if s["audio"]} == set(
        builtin_audio_suites())
    assert {n for n, s in by.items() if s["agent"]} == set(AGENT_SUITES)



#: gbench's image files that fetch x86_64-only binaries or wheels, and the
#: suites that build from them (gbench --preflight names each Dockerfile).
X86_IMAGE_FILES = {
    "gbench/docker/mobilegym.Dockerfile": {"mobilegym", "mobilegym_pp"},
    "gbench/docker/terminal_bench.Dockerfile": {
        "terminal_bench", "terminal_bench_4", "terminal_bench_science",
        "deepswe", "swe_atlas_qna", "chartography", "complex_constraints"},
    "gbench/docker/mcp_bench.Dockerfile": {"mcp_bench"},
    "docker/bigcodebench.pins.txt": {"bigcodebench"},
    "docker/toolbench.Dockerfile": {"toolbench"},
    "docker/omnidocbench.Dockerfile": {"omnidocbench"},
    "docker/toolbench_constraints.txt": {"toolbench"},
    "gbench/docker/ui_control_osworld.constraints.txt": {
        "ui_control_osworld"},
}
#: An x86_64 download with no arch branch (uname -m, TARGETARCH, $ARCH)
#: beside it, a CUDA 12 wheel pin, a torch "+cpu" pin (PyTorch publishes
#: both for x86_64 only), or an x86_64 AppImage (omnidocbench's ImageMagick).
_X86_ONLY = re.compile(
    r"linux-x64|linux-x86_64|/x86_64/|linux-amd64|x86_64-gnu"
    r"|^nvidia-[\w-]*cu12==|torch==[\d.]+\+cpu|x86_64\.AppImage", re.M)
_ARCH_BRANCH = re.compile(r"uname -m|TARGETARCH|\$\{?ARCH\b")
_IMAGE_GLOBS = ("docker/*Dockerfile*", "docker/*.txt",
                "gbench/docker/*Dockerfile*", "gbench/docker/*.txt")


#: Images that are x86_64-only for a reason out of the scan's reach, found
#: when their builds failed on arm64: multipl_e's wraps MultiPL-E's own
#: evaluation/Dockerfile, fetched at build time, which installs the D
#: compiler from d-apt (amd64 packages only); putnam_formal's FROM pins
#: leanprovercommunity/lean4 by the digest of a single-platform amd64
#: manifest ("exec format error" on arm64; Docker Desktop emulates it
#: silently, and its Mathlib build then runs out of memory).
X86_UPSTREAM_IMAGES = {"multipl_e", "putnam_formal"}


def test_images_built_from_x86_64_only_upstream_files_are_amd64_only():
    assert X86_UPSTREAM_IMAGES <= tui_catalog.AMD64
    assert X86_UPSTREAM_IMAGES <= set(SUITES)


def test_images_that_fetch_x86_64_only_files_are_amd64_only():
    """Found in the sbx sweep: bigcodebench, mobilegym and the Harbor image
    failed to build on arm64 while the catalog called them portable, so
    plan gave no warning."""
    found = set()
    for pattern in _IMAGE_GLOBS:
        for path in REPO.glob(pattern):
            text = path.read_text(encoding="utf-8", errors="replace")
            if _X86_ONLY.search(text) and not _ARCH_BRANCH.search(text):
                found.add(path.relative_to(REPO).as_posix())
    assert found == set(X86_IMAGE_FILES), (
        "classify the suites of a new x86_64-only image file")
    for suites in X86_IMAGE_FILES.values():
        assert suites <= tui_catalog.AMD64
        assert suites <= set(SUITES)
