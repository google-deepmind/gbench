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
"""Canonical terminal UI for gBench (`pip install "gbench[tui]"`).

This module imports only the Python standard library at import time so
``import gbench`` never pays for or requires the optional ``[tui]`` extra.
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path
from typing import Optional, Sequence

INSTALL_HINT = 'pip install "gbench[tui]"'
THEMES = ("dark", "light")
_KNOWN_PROGS = ("gbt", "gbench-tui")


def _default_prog() -> str:
    argv0 = Path(sys.argv[0]).stem if sys.argv else ""
    if argv0 in _KNOWN_PROGS:
        return argv0
    return "gbench-tui"


def _package_version() -> str:
    try:
        from gbench import __version__

        return __version__
    except ImportError:  # pragma: no cover
        return "0.0.0"


def has_tui_dependency() -> bool:
    """Return True if the optional `textual` runtime is importable."""
    return importlib.util.find_spec("textual") is not None


def build_cli_parser(prog: Optional[str] = None) -> argparse.ArgumentParser:
    """Build the argument parser for the `gbench-tui` / `gbt` entry point."""
    parser = argparse.ArgumentParser(
        prog=prog or _default_prog(),
        description="Canonical terminal UI for gBench.",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {_package_version()}",
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=Path("results"),
        help="Directory where gbench stores run results (default: ./results).",
    )
    parser.add_argument(
        "--config-dir",
        type=Path,
        default=None,
        help=(
            "Directory for TUI preferences, saved configs, and endpoints "
            "(queue DB is shared with gbench-web under <results-dir>)."
        ),
    )
    parser.add_argument(
        "--theme",
        choices=THEMES,
        default=None,
        help="Initial color theme (default: saved preference, else dark).",
    )
    return parser


def _launch_app(
    *,
    results_dir: Path,
    config_dir: Optional[Path],
    theme: Optional[str],
) -> int:
    """Import and run the Textual application lazily."""
    from gbench.tui.app import run_tui

    return run_tui(
        results_dir=results_dir,
        config_dir=config_dir,
        theme=theme,
    )


def cli_main(argv: Optional[Sequence[str]] = None) -> int:
    """Entry point for the `gbench-tui` / `gbt` CLI commands."""
    parser = build_cli_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    if not has_tui_dependency():
        print(
            f"{parser.prog}: optional dependency 'textual' is not installed. "
            f"Install it with: {INSTALL_HINT}",
            file=sys.stderr,
        )
        return 2
    return _launch_app(
        results_dir=args.results_dir,
        config_dir=args.config_dir,
        theme=args.theme,
    )
