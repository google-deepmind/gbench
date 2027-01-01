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
"""Canonical `gbench --preflight` parser and safe Docker build extractor."""

from __future__ import annotations

import platform
import re
import shlex
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from gbench.web.security import safe_resolve_under

_PREFLIGHT_ROW_RE = re.compile(
    r"^\s{2}(?P<name>.+?)\s{2,}(?P<status>PASS|FAIL)\s*(?P<reason>.*)$"
)
_PREFLIGHT_NOTE_RE = re.compile(r"^\s+note\s{2,}(?P<reason>.*)$")
_DOCKER_BUILD_RE = re.compile(
    r"docker\s+build"
    r"(?:\s+--target\s+(?P<target>[A-Za-z0-9_.-]+))?"
    r"\s+-t\s+(?P<image>[A-Za-z0-9_./:@-]+)"
    r"\s+-f\s+(?P<dockerfile>[A-Za-z0-9_./-]+)"
    r"\s+(?P<context>[A-Za-z0-9_./-]+)"
)

_X86_WHEEL_PREFIXES = (
    "nvidia-cublas",
    "nvidia-cuda-",
    "nvidia-cudnn",
    "triton==",
)
_X86_URL_MARKERS = (
    "linux-x86_64",
    "linux-amd64",
    "-x86_64.appimage",
    "/x86_64/docker-",
)
_MULTIARCH_MARKERS = (
    "uname -m",
    "targetarch",
    "dpkg --print-architecture",
)
_PIN_FILE_RE = re.compile(r"([A-Za-z0-9_./-]+\.(?:pins|constraints)\.txt)")


@dataclass
class PreflightRow:
    """One parsed row from canonical `gbench --preflight` output."""

    name: str
    status: str  # "PASS", "FAIL", or "note"
    reason: str


@dataclass
class DockerBuildAction:
    """Canonical local `docker build` command extracted from preflight."""

    image: str
    argv: List[str]
    display: str
    runnable: bool
    note: str = ""
    platform: Optional[str] = None

    def with_platform(self, target_platform: str) -> "DockerBuildAction":
        """Return a copy of this build action pinned to `target_platform`."""
        if "--platform" in self.argv:
            return self
        new_argv = [
            *self.argv[:2],
            "--platform",
            target_platform,
            *self.argv[2:],
        ]
        return DockerBuildAction(
            image=self.image,
            argv=new_argv,
            display=shlex.join(new_argv),
            runnable=self.runnable,
            note=f"--platform {target_platform}",
            platform=target_platform,
        )


@dataclass
class PreflightSummary:
    """Structured view of canonical `gbench --preflight` output."""

    summary_line: str
    rows: List[PreflightRow] = field(default_factory=list)
    build_actions: List[DockerBuildAction] = field(default_factory=list)
    guidance: List[Tuple[str, str]] = field(default_factory=list)
    bridge_only_non_docker: bool = False


def _is_gbench_checkout(root: Path) -> bool:
    """Return True when `root` looks like a gbench repository checkout."""
    return (
        (root / "pyproject.toml").is_file()
        and (root / "gbench").is_dir()
        and (
            (root / "gbench" / "docker").is_dir()
            or (root / "docker").is_dir()
        )
    )


def default_repo_root(cwd: Optional[Path] = None) -> Path:
    """Return the gbench checkout root containing `docker/` or `gbench/docker`.

    Prefers `cwd` only when it carries gbench checkout markers
    (`pyproject.toml`, `gbench/`, and `docker/` or `gbench/docker/`) so an
    unrelated project directory with its own `docker/` folder is not treated
    as a gbench checkout; otherwise falls back to the package source root.
    """
    base = (cwd if cwd is not None else Path.cwd()).resolve()
    if _is_gbench_checkout(base):
        return base
    return Path(__file__).resolve().parents[2]


def host_is_arm64(arch: Optional[str] = None) -> bool:
    """Return True when running on an ARM64/Apple Silicon host."""
    machine = (arch if arch is not None else platform.machine()).lower()
    return machine in ("arm64", "aarch64")


def dockerfile_requires_amd64(df_path: Path, ctx_path: Path) -> bool:
    """Return True when a Dockerfile or its pinned wheels require amd64."""
    try:
        raw = df_path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return False

    code_lines = [
        line.strip()
        for line in raw.splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]
    code_lower = "\n".join(code_lines).lower()

    # Check COPY'd *.pins.txt / *.constraints.txt for x86_64-only wheels
    for line in code_lines:
        if not line.upper().startswith("COPY "):
            continue
        for fname in _PIN_FILE_RE.findall(line):
            try:
                pin_path = safe_resolve_under(ctx_path, fname)
            except ValueError:
                continue
            if not pin_path.is_file():
                continue
            try:
                pins = pin_path.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            for pline in pins.splitlines():
                ps = pline.strip().lower()
                if ps and not ps.startswith("#"):
                    if any(ps.startswith(pfx) for pfx in _X86_WHEEL_PREFIXES):
                        return True

    # Check Ubuntu x86_64-only mirror rewrites (arm64 uses ports.ubuntu.com)
    if "(archive|security)\\.ubuntu\\.com/ubuntu" in code_lower:
        return True

    # If Dockerfile handles multi-arch itself, do not force amd64
    if any(marker in code_lower for marker in _MULTIARCH_MARKERS):
        return False

    return any(marker in code_lower for marker in _X86_URL_MARKERS)


def _extract_docker_builds(
    rows: Sequence[PreflightRow],
    repo_root: Path,
    *,
    arch: Optional[str] = None,
) -> List[DockerBuildAction]:
    actions: List[DockerBuildAction] = []
    seen_images: set[str] = set()
    on_arm64 = host_is_arm64(arch)
    for row in rows:
        if row.status != "FAIL":
            continue
        is_piped = "| docker build" in row.reason
        for match in _DOCKER_BUILD_RE.finditer(row.reason):
            image = match.group("image").rstrip(".,;")
            if image in seen_images:
                continue
            seen_images.add(image)
            target = match.group("target")
            dockerfile = match.group("dockerfile").rstrip(".,;")
            context = match.group("context").rstrip(".,;")

            runnable = False
            note = ""
            target_platform: Optional[str] = None
            if is_piped:
                note = "multi-step piped build (run in terminal)"
            elif (
                dockerfile.startswith("/")
                or context.startswith("/")
                or ".." in Path(dockerfile).parts
                or ".." in Path(context).parts
            ):
                note = "requires custom local path (run in terminal)"
            else:
                try:
                    df_path = safe_resolve_under(repo_root, dockerfile)
                    ctx_path = safe_resolve_under(repo_root, context)
                except ValueError:
                    note = "path outside repository root"
                else:
                    if not df_path.is_file():
                        note = f"Dockerfile not found: {dockerfile}"
                    elif not ctx_path.is_dir():
                        note = f"build context not found: {context}"
                    else:
                        runnable = True
                        if on_arm64 and dockerfile_requires_amd64(
                            df_path, ctx_path
                        ):
                            target_platform = "linux/amd64"
                            note = "auto --platform linux/amd64 on arm64"

            argv = ["docker", "build"]
            if target_platform:
                argv += ["--platform", target_platform]
            if target:
                argv += ["--target", target]
            argv += ["-t", image, "-f", dockerfile, context]
            display = shlex.join(argv)

            actions.append(
                DockerBuildAction(
                    image=image,
                    argv=argv,
                    display=display,
                    runnable=runnable,
                    note=note,
                    platform=target_platform,
                )
            )
    return actions


def parse_preflight_output(
    output: str,
    selected_suites: Sequence[Dict[str, Any]] = (),
    repo_root: Optional[Path] = None,
    *,
    arch: Optional[str] = None,
) -> Optional[PreflightSummary]:
    """Parse canonical `gbench --preflight` output into structured guidance."""
    lines = output.splitlines()
    summary_line = ""
    rows: List[PreflightRow] = []
    for raw in lines:
        stripped = raw.strip()
        if stripped.startswith("PREFLIGHT:"):
            summary_line = stripped
            continue
        if not summary_line:
            continue
        if stripped.startswith("check") and "result" in stripped:
            continue
        if stripped.startswith("---") and "------" in stripped:
            continue
        m_note = _PREFLIGHT_NOTE_RE.match(raw)
        if m_note:
            rows.append(
                PreflightRow(
                    name="",
                    status="note",
                    reason=m_note.group("reason").strip(),
                )
            )
            continue
        m_row = _PREFLIGHT_ROW_RE.match(raw)
        if m_row:
            rows.append(
                PreflightRow(
                    name=m_row.group("name").strip(),
                    status=m_row.group("status"),
                    reason=m_row.group("reason").strip(),
                )
            )

    if not summary_line:
        return None

    root = repo_root if repo_root is not None else default_repo_root()
    build_actions = _extract_docker_builds(rows, root, arch=arch)
    failed_rows = [r for r in rows if r.status == "FAIL"]
    failed_names = {r.name for r in failed_rows}
    selected_docker = [
        str(s.get("name"))
        for s in selected_suites
        if s.get("requires_image")
    ]
    runnable_builds = [a for a in build_actions if a.runnable]
    manual_builds = [a for a in build_actions if not a.runnable]
    amd64_auto = [a for a in build_actions if a.platform == "linux/amd64"]

    guidance: List[Tuple[str, str]] = []
    bridge_only_non_docker = False

    if not failed_rows:
        guidance.append(
            ("ok", "All preflight checks passed; ready to click Queue Run.")
        )
    elif (
        failed_names == {"endpoint from a bridge container"}
        and not selected_docker
    ):
        bridge_only_non_docker = True
        guidance.append(
            (
                "ok",
                "Ready to run: selected suite(s) do not require Docker. "
                "Click Queue Run directly; the bridge-container check only "
                "applies to [docker] suites.",
            )
        )
    else:
        if "docker daemon" in failed_names:
            if selected_docker:
                guidance.append(
                    (
                        "err",
                        "Docker daemon is offline: start Docker Desktop / "
                        "dockerd before running [docker] suites.",
                    )
                )
            else:
                guidance.append(
                    (
                        "info",
                        "Docker daemon is offline, but none of your selected "
                        "suites require Docker.",
                    )
                )
        if "endpoint from this host" in failed_names:
            guidance.append(
                (
                    "err",
                    "Remote endpoint unreachable from this host: verify "
                    "the URL and that your server is running.",
                )
            )
        if runnable_builds:
            guidance.append(
                (
                    "warn",
                    f"{len(runnable_builds)} missing local Docker image(s). "
                    "gBench never auto-pulls images; click 'Build Missing "
                    "Images' above to execute the canonical docker build "
                    "command(s), then Preflight will re-run automatically.",
                )
            )
        if amd64_auto:
            guidance.append(
                (
                    "info",
                    f"ARM64 host detected: --platform linux/amd64 was added "
                    f"automatically for {len(amd64_auto)} x86_64-only "
                    "suite image(s).",
                )
            )
        if manual_builds:
            guidance.append(
                (
                    "warn",
                    f"{len(manual_builds)} image(s) require manual build "
                    "steps: use 'Copy Build Cmds' above and run in a shell.",
                )
            )
        if "endpoint from a bridge container" in failed_names:
            if build_actions:
                guidance.append(
                    (
                        "info",
                        "Bridge connectivity will re-verify automatically "
                        "once an image is built (ensure your endpoint accepts "
                        "Docker bridge traffic, e.g. listen on 0.0.0.0).",
                    )
                )
            elif selected_docker:
                guidance.append(
                    (
                        "warn",
                        "Docker bridge container could not reach your "
                        "endpoint: bind the server to 0.0.0.0 so [docker] "
                        "containers can connect.",
                    )
                )
        if any(
            "hf_token" in r.reason.lower() or "gated" in r.reason.lower()
            for r in failed_rows
        ):
            guidance.append(
                (
                    "warn",
                    "Gated dataset/model: export HF_TOKEN with access to "
                    "the required Hugging Face repository.",
                )
            )

    return PreflightSummary(
        summary_line=summary_line,
        rows=rows,
        build_actions=build_actions,
        guidance=guidance,
        bridge_only_non_docker=bridge_only_non_docker,
    )
