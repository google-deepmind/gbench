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
"""`gbench tui`: the terminal UI and agent CLI (pip install "gbench[tui]").

The TUI is a Node 24 program built from tui/ into one file that ships in
the wheel (dist/gbtui.mjs). This module only finds a Node to run it and
replaces the process with it, so the terminal, signals and the exit code
are the TUI's own. It imports nothing outside the standard library at
module level: `import gbench` never pays for it.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from importlib import resources
from pathlib import Path
from typing import Optional

#: The oldest Node.js major the bundle runs on (tui/package.json engines).
MIN_NODE_MAJOR = 24
INSTALL_HINT = 'pip install "gbench[tui]"'


def _wheel_node() -> Optional[str]:
    """Node from nodejs-wheel-binaries (the `tui` extra), if installed."""
    try:
        import nodejs_wheel  # type: ignore[import-not-found]
    except ImportError:
        return None
    node = Path(nodejs_wheel.__file__).resolve().parent / "bin" / "node"
    return str(node) if node.is_file() and os.access(node, os.X_OK) else None


def _node_major(node: str) -> Optional[int]:
    """The major version of a `node` executable, or None if it can't say."""
    try:
        out = subprocess.run(
            [node, "-p", "process.versions.node"],
            capture_output=True, text=True, timeout=30, check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if out.returncode != 0:
        return None
    try:
        return int(out.stdout.strip().split(".")[0])
    except ValueError:
        return None


def find_node() -> Optional[str]:
    """The extra's Node first, else a `node` >= 24 on PATH, else None."""
    node = _wheel_node()
    if node:
        return node
    on_path = shutil.which("node")
    if on_path and (_node_major(on_path) or 0) >= MIN_NODE_MAJOR:
        return on_path
    return None


def bundle_path() -> Optional[str]:
    """The prebuilt TUI shipped in the package, if it is there."""
    bundle = resources.files("gbench.tui") / "dist" / "gbtui.mjs"
    return str(bundle) if bundle.is_file() else None


def gbench_executable() -> Optional[str]:
    """This installation's `gbench` script: the TUI drives this gbench."""
    here = Path(sys.executable).parent / "gbench"
    if here.is_file() and os.access(here, os.X_OK):
        return str(here)
    return shutil.which("gbench")


def tui_env(base: Optional[dict] = None) -> dict:
    """The TUI's environment: ours plus where this installation's gbench and
    its Python are. A value the user already set wins."""
    env = dict(os.environ if base is None else base)
    gbench = gbench_executable()
    if gbench:
        env.setdefault("GBTUI_GBENCH", gbench)
    env.setdefault("GBTUI_PYTHON", sys.executable)
    return env


def _fail(message: str) -> int:
    print(f"gbench tui: {message}", file=sys.stderr)
    return 2


def launch(argv: list[str]) -> int:
    """Replace this process with the TUI, passing argv through. Returns only
    on an error (exit code 2)."""
    if os.name == "nt":
        return _fail("the terminal UI runs on macOS and Linux (on Windows, "
                     "use WSL).")
    node = find_node()
    if node is None:
        return _fail(f"needs Node.js {MIN_NODE_MAJOR} or later. Install it "
                     f"with gbench: {INSTALL_HINT}")
    bundle = bundle_path()
    if bundle is None:
        return _fail("the terminal UI is missing from this installation "
                     "(gbench/tui/dist/gbtui.mjs). Reinstall gbench, or "
                     "from a checkout build it: npm --prefix tui ci && "
                     "npm --prefix tui run bundle")
    sys.stdout.flush()
    sys.stderr.flush()
    os.execve(node, [node, bundle, *argv], tui_env())
    return 0  # not reached: execve replaces the process
