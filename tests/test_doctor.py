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
"""Tests for read-only gbench doctor diagnostics."""

from gbench import doctor


def test_parse_project_metadata():
    metadata = doctor._project_metadata()

    assert metadata["name"] == "gbench"
    assert metadata["version"]


def test_distribution_name():
    assert doctor._distribution_name("pandas>=2.0") == "pandas"
    assert doctor._distribution_name("huggingface-hub") == "huggingface-hub"


def test_missing_optional_serving_components_are_informational(
    monkeypatch, capsys
):
    monkeypatch.setattr(doctor, "_version", lambda name: None)

    doctor._check_serving_components()

    output = capsys.readouterr().out
    assert "optional" in output.lower()
    assert "[FAIL]" not in output


def test_docker_check_reports_cli_availability(monkeypatch, capsys):
    monkeypatch.setattr(doctor.shutil, "which", lambda name: "docker")

    doctor._check_docker()

    assert "Docker CLI is available" in capsys.readouterr().out


def test_disk_check_does_not_print_absolute_path(tmp_path, capsys):
    doctor._check_disk(tmp_path)

    output = capsys.readouterr().out
    assert "free" in output.lower()
    assert str(tmp_path) not in output


def test_parse_evals_and_suite_selection(monkeypatch, capsys):
    from gbench import cli
    from gbench.runners.eval_suites import SUITES

    suites = cli._expand_selected_suites(["safety"])

    assert suites
    assert all(name in SUITES for name in suites)


def test_cli_parser_accepts_doctor_options(tmp_path):
    from gbench.cli import create_parser

    args = create_parser().parse_args(
        ["--doctor", "--evals", "safety", "--results-dir", str(tmp_path)]
    )

    assert args.doctor is True
    assert args.evals == ["safety"]
    assert args.results_dir == tmp_path


def test_cli_dispatches_doctor_arguments(monkeypatch, tmp_path):
    from gbench import cli

    received = {}

    def fake_doctor(**kwargs):
        received.update(kwargs)
        return 0

    monkeypatch.setattr(doctor, "run_doctor", fake_doctor)

    result = cli.main(
        ["--doctor", "--evals", "audio", "--results-dir", str(tmp_path)]
    )

    assert result == 0
    assert received["evals"] == ["audio"]
    assert received["results_dir"] == tmp_path


def test_run_doctor_reports_environment(monkeypatch, capsys, tmp_path):
    monkeypatch.setattr(doctor, "_check_core_dependencies", lambda: True)
    monkeypatch.setattr(doctor, "_check_serving_components", lambda: None)
    monkeypatch.setattr(doctor, "_check_accelerators", lambda: None)
    monkeypatch.setattr(doctor, "_check_docker", lambda: None)
    monkeypatch.setattr(doctor, "_check_disk", lambda path: None)
    monkeypatch.setattr(doctor, "_resolve_suites", lambda evals: True)

    result = doctor.run_doctor(results_dir=tmp_path)

    output = capsys.readouterr().out
    assert result == 0
    assert "Operating system:" in output
    assert "Python" in output
    assert "gbench version:" in output
    assert "Doctor result: PASS" in output

def test_doctor_resolves_safety_alias(capsys):
    assert doctor._resolve_suites(["safety"]) is True

    output = capsys.readouterr().out
    assert "Evaluation suite selection:" in output

    from gbench import cli
    from gbench.runners.eval_suites import SUITES

    expected_suites = cli._expand_selected_suites(["safety"])
    assert expected_suites
    assert all(name in SUITES for name in expected_suites)
    assert all(name in output for name in expected_suites)

def test_doctor_rejects_unknown_suite(capsys):
    assert doctor._resolve_suites(["not-a-real-suite"]) is False

    output = capsys.readouterr().out
    assert "[FAIL]" in output
    assert "Unknown" in output


def test_doctor_rejects_planned_suite(capsys):
    from gbench.runners.eval_suites import ROADMAP_SUITES, SUITES

    planned_suites = [
        name for name in ROADMAP_SUITES if name not in SUITES
    ]
    assert planned_suites, "Expected at least one planned evaluation suite"

    assert doctor._resolve_suites([planned_suites[0]]) is False

    output = capsys.readouterr().out
    assert "[FAIL]" in output
    assert "roadmap" in output.lower()


def test_missing_core_dependency_fails(monkeypatch, capsys):
    monkeypatch.setattr(
        doctor,
        "_project_metadata",
        lambda: {"dependencies": ["pandas"]},
    )
    monkeypatch.setattr(doctor, "_version", lambda name: None)

    assert doctor._check_core_dependencies() is False
    assert "pandas is not installed" in capsys.readouterr().out


def test_unavailable_dependency_metadata_fails(monkeypatch, capsys):
    def missing_distribution(name):
        raise doctor.importlib.metadata.PackageNotFoundError(name)

    monkeypatch.setattr(
        doctor.importlib.metadata,
        "requires",
        missing_distribution,
    )
    monkeypatch.setattr(doctor, "_project_metadata", lambda: {})

    assert doctor._check_core_dependencies() is False
    assert "Could not determine declared project dependencies" in (
        capsys.readouterr().out
    )


def test_disk_check_handles_invalid_path(capsys):
    doctor._check_disk("\0invalid")

    output = capsys.readouterr().out
    assert "Could not determine free disk space" in output


def test_core_dependencies_excludes_extra_marker_after_platform_marker(
    monkeypatch,
):
    requirements = [
        "core-package>=1.0",
        'tree-sitter-python==0.21.0; '
        '(platform_machine != "ARM64" and '
        'platform_machine != "aarch64" and '
        'platform_machine != "arm64") and extra == "evals"',
    ]

    monkeypatch.setattr(
        doctor.importlib.metadata,
        "requires",
        lambda name: requirements,
    )

    assert doctor._core_dependencies() == ["core-package>=1.0"]
