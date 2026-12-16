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

"""`gbench tui` / `gbench --tui`: the terminal UI's launcher (gbench[tui]).

None of this needs the extra installed: Node, nodejs_wheel and os.execve are
stood in for, so the tests run (and never skip) in the Unit Tests workflow.
"""

import os
import stat
import subprocess
import sys
import tomllib
import types
from pathlib import Path

import pytest

from gbench import cli, tui

REPO = Path(__file__).resolve().parents[1]


def _script(path: Path, body: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"#!/bin/sh\n{body}\n")
    exe = stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH
    path.chmod(path.stat().st_mode | exe)
    return path


@pytest.fixture
def no_wheel(monkeypatch):
    """nodejs_wheel is not installed (a None entry makes the import fail)."""
    monkeypatch.setitem(sys.modules, "nodejs_wheel", None)


@pytest.fixture
def wheel_node(monkeypatch, tmp_path):
    """A stand-in nodejs_wheel package with its bin/node."""
    pkg = tmp_path / "site" / "nodejs_wheel"
    node = _script(pkg / "bin" / "node", "echo 24.19.0")
    mod = types.ModuleType("nodejs_wheel")
    mod.__file__ = str(pkg / "__init__.py")
    monkeypatch.setitem(sys.modules, "nodejs_wheel", mod)
    return str(node)


@pytest.fixture
def execve(monkeypatch):
    calls = []
    monkeypatch.setattr(tui.os, "execve",
                        lambda path, args, env: calls.append(
                            (path, args, env)))
    return calls


def _path_node(monkeypatch, tmp_path, version):
    """A `node` on PATH that reports `version` (None: no node on PATH)."""
    if version is None:
        monkeypatch.setattr(tui.shutil, "which", lambda name: None)
        return None
    node = _script(tmp_path / "pathbin" / "node", f"echo {version}")
    monkeypatch.setattr(
        tui.shutil, "which",
        lambda name: str(node) if name == "node" else None)
    return str(node)


# -- the CLI hands `tui` / `--tui` to the launcher --------------------------

@pytest.mark.parametrize("argv, forwarded", [
    (["tui"], []),
    (["--tui"], []),
    (["tui", "context", "--json"], ["context", "--json"]),
    (["--tui", "plan", "--evals", "gsm8k", "--json"],
     ["plan", "--evals", "gsm8k", "--json"]),
    (["tui", "--help"], ["--help"]),
    (["tui", "--version"], ["--version"]),
])
def test_tui_first_token_forwards_the_rest(monkeypatch, argv, forwarded):
    seen = []
    monkeypatch.setattr(tui, "launch", lambda rest: seen.append(rest) or 7)
    assert cli.main(argv) == 7
    assert seen == [forwarded]


def test_tui_is_intercepted_from_sys_argv_too(monkeypatch):
    seen = []
    monkeypatch.setattr(tui, "launch", lambda rest: seen.append(rest) or 0)
    monkeypatch.setattr(sys, "argv", ["gbench", "tui", "runs", "--json"])
    assert cli.main() == 0
    assert seen == [["runs", "--json"]]


@pytest.mark.parametrize("argv", [["--tu"], ["--list", "all", "tui"],
                                  ["--dry-run", "--tui"], ["TUI"]])
def test_only_an_exact_first_token_reaches_the_tui(monkeypatch, argv):
    """--tui is not an argparse flag: no abbreviation, nowhere but first."""
    monkeypatch.setattr(tui, "launch",
                        lambda rest: pytest.fail("the TUI must not start"))
    with pytest.raises(SystemExit) as e:
        cli.main(argv)
    assert e.value.code == 2


def test_the_parser_knows_no_tui_flag():
    parser = cli.create_parser()
    assert "--tui" not in parser._option_string_actions
    assert "gbench tui" in parser.epilog


def test_importing_gbench_does_not_load_the_launcher():
    code = ("import sys, gbench, gbench.cli; "
            "print('gbench.tui' in sys.modules, "
            "'nodejs_wheel' in sys.modules)")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True,
                         text=True, check=True, cwd=REPO)
    assert out.stdout.split() == ["False", "False"]


# -- finding Node -----------------------------------------------------------

def test_the_extras_node_is_preferred(monkeypatch, tmp_path, wheel_node):
    _path_node(monkeypatch, tmp_path, "v26.0.0")
    assert tui.find_node() == wheel_node


def test_a_node_24_on_path_is_the_fallback(monkeypatch, tmp_path, no_wheel):
    node = _path_node(monkeypatch, tmp_path, "24.1.0")
    assert tui.find_node() == node


def test_a_newer_node_on_path_is_fine(monkeypatch, tmp_path, no_wheel):
    node = _path_node(monkeypatch, tmp_path, "25.0.0")
    assert tui.find_node() == node


@pytest.mark.parametrize("version", ["22.11.0", "not-a-version", None])
def test_an_old_or_missing_node_exits_2_with_the_install_hint(
        monkeypatch, tmp_path, capsys, no_wheel, execve, version):
    _path_node(monkeypatch, tmp_path, version)
    assert tui.launch(["context"]) == 2
    assert execve == []
    err = capsys.readouterr().err
    assert 'pip install "gbench[tui]"' in err
    assert "Node.js 24" in err


def test_a_node_that_fails_to_run_does_not_count(monkeypatch, tmp_path,
                                                 no_wheel):
    node = _script(tmp_path / "pathbin" / "node", "exit 3")
    monkeypatch.setattr(tui.shutil, "which", lambda name: str(node))
    assert tui.find_node() is None


# -- launching --------------------------------------------------------------

def test_launch_execs_node_with_the_bundle_and_the_args(monkeypatch,
                                                        wheel_node, execve):
    tui.launch(["plan", "--evals", "gsm8k", "--json"])
    [(path, args, env)] = execve
    assert path == wheel_node
    assert args == [wheel_node, tui.bundle_path(), "plan", "--evals", "gsm8k",
                    "--json"]
    assert env["GBTUI_PYTHON"] == tui.sys.executable


def test_the_env_points_at_this_installations_gbench(monkeypatch, tmp_path):
    gbench = _script(tmp_path / "venv" / "bin" / "gbench", "exit 0")
    monkeypatch.setattr(tui.sys, "executable",
                        str(tmp_path / "venv" / "bin" / "python"))
    env = tui.tui_env({"PATH": "/usr/bin", "HOME": "/home/u"})
    assert env == {"PATH": "/usr/bin", "HOME": "/home/u",
                   "GBTUI_GBENCH": str(gbench),
                   "GBTUI_PYTHON": str(tmp_path / "venv" / "bin" / "python")}


def test_the_users_values_win(monkeypatch, tmp_path):
    _script(tmp_path / "venv" / "bin" / "gbench", "exit 0")
    monkeypatch.setattr(tui.sys, "executable",
                        str(tmp_path / "venv" / "bin" / "python"))
    mine = {"GBTUI_GBENCH": "/opt/gbench", "GBTUI_PYTHON": "/opt/python"}
    assert tui.tui_env(dict(mine)) == mine


def test_without_a_gbench_next_to_python_path_is_used(monkeypatch, tmp_path):
    monkeypatch.setattr(tui.sys, "executable", str(tmp_path / "python"))
    monkeypatch.setattr(tui.shutil, "which",
                        lambda name: "/usr/local/bin/gbench"
                        if name == "gbench" else None)
    assert tui.tui_env({})["GBTUI_GBENCH"] == "/usr/local/bin/gbench"
    monkeypatch.setattr(tui.shutil, "which", lambda name: None)
    assert "GBTUI_GBENCH" not in tui.tui_env({})


def test_launch_passes_the_process_environment(monkeypatch, wheel_node,
                                               execve):
    monkeypatch.setenv("GBTUI_AGENT", "ci-agent")
    monkeypatch.setenv("GBTUI_PYTHON", "/custom/python")
    tui.launch([])
    [(_, args, env)] = execve
    assert args[2:] == []
    assert env["GBTUI_AGENT"] == "ci-agent"
    assert env["GBTUI_PYTHON"] == "/custom/python"


def test_a_missing_bundle_exits_2_with_a_hint(monkeypatch, capsys,
                                              wheel_node, execve):
    monkeypatch.setattr(tui, "bundle_path", lambda: None)
    assert tui.launch(["context"]) == 2
    assert execve == []
    assert "npm --prefix tui run bundle" in capsys.readouterr().err


def test_windows_gets_a_clear_error(monkeypatch, capsys, execve):
    monkeypatch.setattr(tui, "find_node",
                        lambda: pytest.fail("no Node lookup on Windows"))
    monkeypatch.setattr(tui.os, "name", "nt")
    code = tui.launch([])
    monkeypatch.undo()
    assert code == 2
    assert execve == []
    assert "WSL" in capsys.readouterr().err


# -- packaging --------------------------------------------------------------

def test_the_bundle_ships_in_the_package():
    with open(REPO / "pyproject.toml", "rb") as f:
        project = tomllib.load(f)
    package_data = project["tool"]["setuptools"]["package-data"]["gbench"]
    assert "tui/dist/*" in package_data
    assert project["project"]["optional-dependencies"]["tui"] == [
        "nodejs-wheel-binaries>=24,<25"]
    bundle = REPO / "gbench" / "tui" / "dist" / "gbtui.mjs"
    assert bundle.is_file()
    assert tui.bundle_path() == os.fspath(bundle)
    head = bundle.read_text(encoding="utf-8")[:400]
    assert head.startswith("#!/usr/bin/env node\n")
    assert "Generated from tui/" in head


def test_no_new_console_script():
    with open(REPO / "pyproject.toml", "rb") as f:
        scripts = tomllib.load(f)["project"]["scripts"]
    assert scripts == {"gbench": "gbench.cli:main",
                       "gbench-web": "gbench.web.app:cli_main"}
