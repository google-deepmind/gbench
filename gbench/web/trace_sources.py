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

"""Bounded reads of Web trace artifacts and pool result references."""

from __future__ import annotations

import json
import os
import stat
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from gbench.web.security import PathSecurityError, validate_artifact_rel_path

MAX_MANIFEST_BYTES = 1024 * 1024
MAX_TRACE_READ_BYTES = 128 * 1024 * 1024
_MAX_SUITE_FILES = 256


class AmbiguousTracesError(ValueError):
    """The suite and model do not identify one pooled result."""


class TraceTooLargeError(ValueError):
    """A candidate exceeded its read limit."""


class TraceBudgetExceededError(ValueError):
    """The lookup could not finish within its total read budget."""


@dataclass(frozen=True)
class TraceArtifact:
    data: bytes
    inode: tuple[int, int] | None = None

    def same_content(self, other: TraceArtifact) -> bool:
        return (
            self.inode is not None
            and self.inode == other.inode
            or self.data == other.data
        )


# Per lookup, retain a matching artifact or just the identity of a rejection.
LocalTraces = dict[tuple[int, int], TraceArtifact | None]


class TraceReadBudget:
    def __init__(self) -> None:
        self.remaining = MAX_TRACE_READ_BYTES

    def read(
        self,
        name: str,
        size: int | None,
        limit: int,
        fetch: Callable[[int], bytes],
    ) -> bytes:
        if size is not None and size > limit:
            raise TraceTooLargeError(f"{name} exceeds {limit} bytes")
        cap = min(self.remaining, limit + 1)
        if cap <= 0 or (size is not None and size > cap):
            raise TraceBudgetExceededError("trace lookup read budget exceeded")
        data = fetch(cap)
        self.remaining -= len(data)
        if len(data) > cap or (len(data) == cap and cap <= limit):
            # Without a spare byte we cannot distinguish an exact fit from
            # a truncated response if the file grew or its size was unknown.
            raise TraceBudgetExceededError("trace lookup read budget exceeded")
        if len(data) > limit:
            raise TraceTooLargeError(f"{name} exceeds {limit} bytes")
        return data


def json_object(raw: bytes | None) -> dict[str, Any] | None:
    if not raw:
        return None
    try:
        data = json.loads(raw.decode("utf-8"))
    except (ValueError, RecursionError):
        return None
    return data if isinstance(data, dict) else None


def pool_paths(raw: bytes | None, suite: str) -> list[str]:
    """Accept only literal, run-relative eval paths from pool._child_record."""
    suites = (json_object(raw) or {}).get("suites")
    record = suites.get(suite) if isinstance(suites, dict) else None
    paths = record.get("result_files") if isinstance(record, dict) else None
    if not isinstance(paths, list):
        return []
    if len(paths) > _MAX_SUITE_FILES:
        raise TraceTooLargeError("too many result files for this pool suite")
    valid = []
    for path in paths:
        if not isinstance(path, str) or not path.startswith(suite + "/"):
            continue
        try:
            path.encode("utf-8")  # Reject unpaired surrogates in JSON escapes.
            if ":" in path or validate_artifact_rel_path(path) != path:
                continue
        except (PathSecurityError, UnicodeError):
            continue
        parts = path.split("/")
        if any(part.endswith((" ", ".")) for part in parts):
            continue
        name = parts[-1]
        if (
            name.startswith(f"eval_{suite}_")
            and name.endswith(".json")
            and ".bak" not in name
        ):
            valid.append(path)
    return list(dict.fromkeys(valid))


def read_local(
    root: Path,
    relative: str,
    limit: int,
    budget: TraceReadBudget,
    seen: LocalTraces | None = None,
) -> TraceArtifact | None:
    """Open a validated path without following links at any level."""
    parts = relative.split("/")
    try:
        with ExitStack() as stack:
            if os.open in os.supports_dir_fd and hasattr(os, "O_NOFOLLOW"):
                flags = os.O_RDONLY | os.O_NOFOLLOW
                parent = os.open(root, flags | os.O_DIRECTORY)
                stack.callback(os.close, parent)
                for part in parts[:-1]:
                    parent = os.open(
                        part, flags | os.O_DIRECTORY, dir_fd=parent
                    )
                    stack.callback(os.close, parent)
                fd = os.open(parts[-1], flags | os.O_NONBLOCK, dir_fd=parent)
                stack.callback(os.close, fd)
                file = stack.enter_context(open(fd, "rb", closefd=False))
            else:
                # Windows has no openat. Reject junctions and other reparse
                # points as well as ordinary symbolic links at every level.
                path = root
                for part in ["", *parts]:
                    path = path / part
                    info = path.lstat()
                    if stat.S_ISLNK(info.st_mode) or (
                        getattr(info, "st_file_attributes", 0)
                        & stat.FILE_ATTRIBUTE_REPARSE_POINT
                    ):
                        return None
                if not stat.S_ISREG(info.st_mode):
                    return None
                file = stack.enter_context(path.open("rb"))
            info = os.fstat(file.fileno())
            if not stat.S_ISREG(info.st_mode):
                return None
            inode = (
                (info.st_dev, info.st_ino)
                if info.st_ino and info.st_nlink > 1
                else None
            )
            if seen is not None and inode is not None and inode in seen:
                return seen[inode]
            data = budget.read(parts[-1], info.st_size, limit, file.read)
            return TraceArtifact(data, inode)
    except OSError:
        return None


def read_blob(
    blob: Any,
    limit: int,
    budget: TraceReadBudget,
) -> TraceArtifact | None:
    """Read a bounded range of the stored object."""
    if blob is None:
        return None
    size = getattr(blob, "size", None)
    if size == 0:
        return None
    name = blob.name.rsplit("/", 1)[-1]
    data = budget.read(
        name,
        size if isinstance(size, int) else None,
        limit,
        lambda cap: blob.download_as_bytes(
            start=0, end=cap - 1, raw_download=True
        ),
    )
    return TraceArtifact(data)
