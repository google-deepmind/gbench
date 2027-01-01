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

"""Descriptor-relative local eval loading and aggregate-only MCP reports."""

from __future__ import annotations

import json
import math
import os
import re
import stat
from contextlib import ExitStack
from pathlib import Path
from typing import Any

from gbench.compare import Entry, compare_entries
from gbench.mcp_server.results import public_run_id
from gbench.merge import _RESULT_RE
from gbench.runners.eval_suites.base import is_scored, secret_values
from gbench.web.security import validate_run_id

_MAX_FILE = 64 * 1024 * 1024
_MAX_BYTES = 128 * 1024 * 1024
_MAX_ENTRIES = 8192
_MAX_RESULTS = 512
_MAX_DEPTH = 16
_Items = dict[str, os.stat_result]


class _Error(ValueError):
    """A fixed message safe for the MCP client."""


def _supported() -> bool:
    return (
        os.name == "posix"
        and os.open in os.supports_dir_fd
        and os.scandir in os.supports_fd
        and hasattr(os, "O_NOFOLLOW")
        and hasattr(os, "O_DIRECTORY")
    )


def _verify(fd: int, expected: os.stat_result) -> None:
    actual = os.fstat(fd)
    if (
        not expected.st_ino or not os.path.samestat(expected, actual)
        or expected.st_size != actual.st_size
        or expected.st_mtime_ns != actual.st_mtime_ns
    ):
        raise _Error("An eval artifact changed during comparison.")


def _directory(
    stack: ExitStack, parent: int | None, name: str,
    expected: os.stat_result | None = None,
) -> int:
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    fd = os.open(name, flags, dir_fd=parent)
    stack.callback(os.close, fd)
    if expected is not None:
        _verify(fd, expected)
    return fd


def _identity(fd: int) -> tuple[int, int]:
    info = os.fstat(fd)
    if not info.st_ino:
        raise _Error("Cannot verify local file identity.")
    return info.st_dev, info.st_ino


def _eval_file(name: str) -> bool:
    return bool(_RESULT_RE.fullmatch(name)) and ".bak" not in name


def _is_run(items: _Items) -> bool:
    """Recognize the same run markers as the local Web index."""
    return any(
        name in ("metadata.json", "summary.json") or _eval_file(name)
        for name in items
    )


def _pool_paths(manifest: dict[str, Any]) -> set[Path]:
    """Match enumerated names only. Never open a path supplied by pool.json."""
    paths: set[Path] = set()
    for suite, record in manifest["suites"].items():
        files = record["result_files"]
        if not isinstance(files, list) or len(files) > _MAX_RESULTS:
            raise _Error("Invalid pool result list.")
        for name in files:
            if not isinstance(name, str) or len(name) > 4096:
                raise _Error("Invalid pool result path.")
            path = Path(name.replace("\\", "/"))
            if (
                len(path.parts) < 2 or path.parts[0] != suite
                or ".." in path.parts or not _eval_file(path.name)
                or not path.name.startswith(f"eval_{suite}_")
                or path in paths or len(paths) >= _MAX_RESULTS
                or len(path.parts) > _MAX_DEPTH + 1
            ):
                raise _Error("Invalid pool result path.")
            paths.add(path)
    return paths


class _Reader:
    """Limits apply across both runs, including their metadata."""

    def __init__(self) -> None:
        self.remaining = _MAX_BYTES
        self.entries = _MAX_ENTRIES
        self.results = _MAX_RESULTS
        self.private_names: set[str] = set()

    def scan(self, fd: int) -> _Items:
        entries = {}
        with os.scandir(fd) as items:
            for item in items:
                self.entries -= 1
                if self.entries < 0:
                    raise _Error("Too many directory entries for comparison.")
                entries[item.name] = item.stat(follow_symlinks=False)
        return entries

    def runs(
        self, stack: ExitStack, root: Path, ids: tuple[str, str]
    ) -> list[tuple[int, bool]]:
        # Results resolves the configured path once. Walk even its ancestors
        # without following a link substituted since server construction.
        fd = _directory(stack, None, root.anchor)
        for part in root.parts[1:]:
            fd = _directory(stack, fd, part)
        items = self.scan(fd)
        found = {}
        if _is_run(items):
            key = public_run_id(root.name)
            found[key] = (fd, True)
            if key != root.name and key in ids:
                self.private_names.add(root.name)
        for name, info in items.items():
            if name.startswith(".") or not stat.S_ISDIR(info.st_mode):
                continue
            key = public_run_id(name)
            if key in ids:
                if key in found:
                    raise _Error("Ambiguous run ID.")
                if key != name:
                    self.private_names.add(name)
                found[key] = (_directory(stack, fd, name, info), False)
        if any(key not in found for key in ids):
            raise _Error("Unknown run ID. Use the IDs from list_runs.")
        runs = [found[key] for key in ids]
        if _identity(runs[0][0]) == _identity(runs[1][0]):
            raise _Error("Choose two different runs.")
        return runs

    def read(self, fd: int, before: os.stat_result) -> dict[str, Any]:
        size = before.st_size
        if size > _MAX_FILE:
            raise _Error("Eval artifact exceeds the per-file limit.")
        if size > self.remaining:
            raise _Error("Comparison exceeds the total read budget.")
        with open(fd, "rb", closefd=False) as stream:
            data = stream.read(size + 1)
        _verify(fd, before)
        self.remaining -= len(data)
        if len(data) != size:
            raise _Error("An eval artifact changed during comparison.")
        obj = json.loads(data.decode("utf-8"))
        if not isinstance(obj, dict):
            raise _Error("Expected a JSON object in an eval artifact.")
        return obj

    def load(self, run: int, is_root: bool) -> list[Entry]:
        items = self.scan(run)
        if not _is_run(items):
            raise _Error("Unknown run ID. Use the IDs from list_runs.")
        # A nested timestamp can be an independent run. Only a pool manifest
        # establishes ownership, and the configured root never owns siblings.
        pool: set[Path] = set()
        pooled = not is_root and "pool.json" in items
        if pooled:
            with ExitStack() as opened:
                fd = _regular(opened, run, "pool.json", items)
                pool = _pool_paths(self.read(fd, items["pool.json"]))
        parents = {p for file in pool for p in file.parents}
        files: list[tuple[Path, int, _Items]] = []

        def collect(fd: int, path: Path, children: _Items) -> None:
            parent = None
            for name, info in children.items():
                mode = info.st_mode
                if stat.S_ISLNK(mode):
                    raise _Error(
                        "Symbolic links in eval runs are unsupported."
                    )
                rel = path / name
                if name == "metadata.json" or (
                    name.startswith("eval_") and name.endswith(".json")
                ):
                    if not stat.S_ISREG(mode):
                        raise _Error("Expected a regular eval artifact.")
                    if not _eval_file(name):
                        continue
                    if path.parts and rel not in pool:
                        raise _Error("Unlisted pool result.")
                    pool.discard(rel)
                    self.results -= 1
                    if self.results < 0:
                        raise _Error("Too many eval files for comparison.")
                    if parent is None:
                        parent = os.dup(fd)
                        stack.callback(os.close, parent)
                    files.append((rel, parent, children))
                elif stat.S_ISDIR(mode) and rel in parents:
                    with ExitStack() as child:
                        sub = _directory(child, fd, name, info)
                        collect(sub, rel, self.scan(sub))

        with ExitStack() as stack:
            collect(run, Path(), items)
            if pool:
                raise _Error("Missing pool result.")
            # Deepest first so a hardlink keeps the child's own metadata.
            seen: dict[tuple[int, int], Path] = {}
            metadata: dict[int, dict[str, Any]] = {}
            entries = []
            for path, parent, children in sorted(
                files, key=lambda item: (-len(item[0].parts), str(item[0]))
            ):
                with ExitStack() as opened:
                    fd = _regular(opened, parent, path.name, children)
                    key = _identity(fd)
                    if key in seen:
                        if pooled and (
                            path.parent.parts or seen[key].name != path.name
                        ):
                            raise _Error("Ambiguous pool result.")
                        continue
                    if pooled and not path.parent.parts:
                        raise _Error("Unlisted pool result.")
                    seen[key] = path
                    result = self.read(fd, children[path.name])
                    _check_result(result, path)
                    if parent not in metadata:
                        metadata[parent] = {}
                        name = "metadata.json"
                        if name in children:
                            meta = _regular(opened, parent, name, children)
                            metadata[parent] = self.read(meta, children[name])
                    entries.append((result, metadata[parent], path))
        if not entries:
            raise _Error("Both runs need saved eval result files.")
        return entries


def _regular(stack: ExitStack, parent: int, name: str, items: _Items) -> int:
    if not stat.S_ISREG(items[name].st_mode):
        raise _Error("Expected a regular eval artifact.")
    flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
    fd = os.open(name, flags, dir_fd=parent)
    stack.callback(os.close, fd)
    if not stat.S_ISREG(os.fstat(fd).st_mode):
        raise _Error("Expected a regular eval artifact.")
    _verify(fd, items[name])
    return fd


def _check_result(result: dict[str, Any], path: Path) -> None:
    suite = result.get("eval_name")
    if (
        result.get("benchmark_type", "eval") != "eval"
        or not isinstance(suite, str) or not suite.strip()
        or (path.parent.parts and suite != path.parts[0])
    ):
        raise _Error("Invalid eval result.")
    traces = result.get("sample_traces")
    if not isinstance(traces, list):
        return  # The CLI reports a suite refusal for absent traces.
    for trace in traces:
        if not isinstance(trace, dict) or not is_scored(trace):
            continue
        value = trace.get("is_correct")
        if value is not None and not (
            isinstance(value, (int, float)) and 0 <= value <= 1
        ):
            raise _Error("Invalid scored eval trace.")


_LABEL = re.compile(
    r"[\w-][\w.-]*(?:/[\w-][\w.-]*)?(?::[\w-][\w.-]*)?", re.ASCII
)
_PRIVATE = re.compile(
    r"sk-[a-z0-9_-]{10,}|mcp-id-|\.\.|(?:token|password|secret|key|bearer):"
    r"|\.(?:ckpt|pt|pth|bin|gguf|onnx|safetensors)(?:$|:)", re.I,
)


class _Labels:
    """Keep unsafe identities distinct within one response."""

    def __init__(self, names: set[str]) -> None:
        self.private = names.union(secret_values())
        self.aliases: dict[str, str] = {}

    def __call__(self, value: Any) -> str | None:
        if value is None:
            return None
        if not isinstance(value, str):
            raise _Error("Invalid eval label.")
        if (
            len(value) <= 256 and _LABEL.fullmatch(value)
            and not _PRIVATE.search(value)
            and not any(name in value for name in self.private)
        ):
            return value
        alias = f"[REDACTED:{len(self.aliases) + 1}]"
        return self.aliases.setdefault(value, alias)


def _reason(row: dict[str, Any]) -> str:
    # Unmatched configurations start with the artifact's arbitrary model_short.
    if "file_a" not in row or "file_b" not in row:
        return "No unique comparable pair for this suite and configuration."
    reason = row["reason"]
    # CLI reasons can quote question text, file paths, arbitrary status values
    # and scaffold field names. Never forward an unrecognized suffix.
    loss = re.match(
        r"run ([AB]) counts ([0-9]+) additional sample\(s\) that neither run",
        reason,
    )
    if loss:
        side, count = loss.groups()
        return f"Run {side} counts {count} samples neither run can identify."
    if reason.startswith("different question sets:"):
        return "Different question sets."
    if reason.startswith(
        ("different scaffold", "a result records no scaffold")
    ):
        return "Missing or incompatible scaffold provenance."
    if reason.startswith(
        ("different run_shape", "a result records no run_shape")
    ):
        return "Missing or incompatible run shape."
    if reason.startswith("different canonical_sync"):
        return "Different canonical evaluation revisions."
    if reason.startswith(("run A has no trace", "run B has no trace")):
        return "Different attempt sets."
    if reason.startswith(("run A:", "run B:")):
        return "A result or its traces are ineligible for pairing."
    return "The results cannot be paired."


_NOTES = {
    "Inference groups ": "Inference groups questions by video.",
    "compares the mean of ": "The paired score uses a different metric.",
    "unscored or missing": "Missing and unscored samples count as zero.",
    "the runs used different": "Commits differ, canonical sync matches.",
    "p Holm rises": "The scored-only Holm adjustment changes the verdict.",
    "A higher only": "The scored-only check does not confirm A higher.",
    "B higher only": "The scored-only check does not confirm B higher.",
}


def _bounded(value: Any, low: float, high: float) -> float:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if low <= value <= high:
            return value
    raise _Error("Invalid paired statistic.")


def _statistics(row: dict[str, Any]) -> dict[str, Any]:
    out = {"test": row["test"]}
    for key in ("questions", "videos", "b_wins", "b_losses", "ties"):
        if key in row:
            out[key] = _count(row[key])
    for key in ("score_a", "score_b"):
        out[key] = _bounded(row[key], 0, 100)
    out["difference"] = _bounded(row["difference"], -100, 100)
    out["p_value"] = _bounded(row["p_value"], 0, 1)
    ci = row["ci95"]
    if ci is not None:
        lo, hi = ci
        ci = [_bounded(lo, -100, 100), _bounded(hi, lo, 100)]
    out["ci95"] = ci
    return out


def _count(value: Any) -> int:
    if type(value) is not int or value < 0:
        raise _Error("Invalid paired count.")
    return value


def _suite(row: dict[str, Any], label: _Labels) -> dict[str, Any]:
    out: dict[str, Any] = {
        key: label(row[key])
        for key in ("suite", "model_a", "model_b", "model_short", "format")
        if key in row
    }
    out.update(comparable=row["comparable"], verdict=row["verdict"], notes=[])
    for key in ("headline_a", "headline_b"):
        if key in row:
            value = row[key]
            out[key] = (
                value
                if type(value) in (int, float) and math.isfinite(value)
                else None
            )
    if not row["comparable"]:
        out["reason"] = _reason(row)
        return out
    out.update(_statistics(row))
    out["score"] = row["score"]
    out["score_is_headline"] = row["score_is_headline"]
    out["p_holm"] = _bounded(row["p_holm"], 0, 1)
    for key in (
        "unscored_a",
        "unscored_b",
        "missing_a",
        "missing_b",
        "questions_not_fully_scored",
    ):
        out[key] = _count(row[key])
    scored = row["scored_only"]
    out["scored_only"] = _statistics(scored) if scored is not None else None
    for note in row["notes"]:
        for prefix, message in _NOTES.items():
            if note.startswith(prefix):
                out["notes"].append(message)
                break
        else:
            if re.match(r"[0-9]+ samples ask ", note):
                out["notes"].append("Language copies count as one question.")
    return out


def compare_eval_runs(root: Path, run_a: str, run_b: str) -> dict[str, Any]:
    """Load both runs under one pinned root, then project the CLI report."""
    if not _supported():
        raise _Error(
            "Paired comparison requires safe descriptor-relative reads."
        )
    try:
        ids = validate_run_id(run_a), validate_run_id(run_b)
    except ValueError:
        raise _Error("Invalid run ID. Use the IDs from list_runs.") from None
    if ids[0] == ids[1]:
        raise _Error("Choose two different runs.")
    try:
        reader = _Reader()
        with ExitStack() as stack:
            a, b = reader.runs(stack, root, ids)
            left, right = reader.load(*a), reader.load(*b)
        report = compare_entries(left, right)
        label = _Labels(reader.private_names)
        return {
            "run_a": ids[0],
            "run_b": ids[1],
            "alpha": _bounded(report["alpha"], 0, 1),
            "p_adjustment": report["p_adjustment"],
            "suites": [_suite(row, label) for row in report["suites"]],
        }
    except _Error:
        raise
    except (
        OSError,
        ValueError,
        TypeError,
        KeyError,
        IndexError,
        ArithmeticError,
        AttributeError,
        RecursionError,
    ):
        raise _Error(
            "Cannot read or compare the saved eval artifacts."
        ) from None
