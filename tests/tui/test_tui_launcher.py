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
"""Tests for the optional `gbench-tui` launcher and lazy import boundary."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from gbench import tui


def test_importing_gbench_tui_does_not_import_textual():
    code = (
        "import sys, gbench.tui; "
        "assert 'textual' not in sys.modules, 'textual imported eagerly'"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


def test_cli_main_returns_exit_2_when_textual_missing(monkeypatch, capsys):
    monkeypatch.setattr(tui, "has_tui_dependency", lambda: False)
    rc = tui.cli_main([])
    assert rc == 2
    err = capsys.readouterr().err
    assert tui.INSTALL_HINT in err
    assert "textual" in err


def test_cli_main_version_works_without_textual(monkeypatch, capsys):
    monkeypatch.setattr(tui, "has_tui_dependency", lambda: False)
    with pytest.raises(SystemExit) as exc:
        tui.cli_main(["--version"])
    assert exc.value.code == 0
    out = capsys.readouterr().out
    assert "gbench-tui" in out


def test_gbt_alias_uses_gbt_prog_name(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["/usr/local/bin/gbt", "--version"])
    monkeypatch.setattr(tui, "has_tui_dependency", lambda: False)
    with pytest.raises(SystemExit) as exc:
        tui.cli_main(["--version"])
    assert exc.value.code == 0
    assert capsys.readouterr().out.startswith("gbt ")

    rc = tui.cli_main([])
    assert rc == 2
    assert capsys.readouterr().err.startswith("gbt: ")


def test_pyproject_registers_gbench_tui_and_gbt_scripts():
    import tomllib

    repo_root = Path(__file__).resolve().parents[2]
    with open(repo_root / "pyproject.toml", "rb") as f:
        scripts = tomllib.load(f)["project"]["scripts"]
    assert scripts["gbench-tui"] == "gbench.tui:cli_main"
    assert scripts["gbt"] == "gbench.tui:cli_main"


def test_cli_main_passes_parsed_options_to_launcher(monkeypatch, tmp_path):
    captured = {}

    def fake_launch(*, results_dir, config_dir, theme):
        captured["results_dir"] = results_dir
        captured["config_dir"] = config_dir
        captured["theme"] = theme
        return 0

    monkeypatch.setattr(tui, "has_tui_dependency", lambda: True)
    monkeypatch.setattr(tui, "_launch_app", fake_launch)

    cfg = tmp_path / "cfg"
    res = tmp_path / "res"
    rc = tui.cli_main(
        [
            "--results-dir",
            str(res),
            "--config-dir",
            str(cfg),
            "--theme",
            "light",
        ]
    )
    assert rc == 0
    assert captured == {
        "results_dir": Path(res),
        "config_dir": Path(cfg),
        "theme": "light",
    }
