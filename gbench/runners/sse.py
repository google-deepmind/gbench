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

"""One reader for the Server-Sent Events an OpenAI-compatible endpoint streams.

All perf measurement paths read the same wire format, and a disagreement between
them is a benchmark that reports a different number for the same server. The space
after the colon is optional in the SSE grammar, so `data: [DONE]` and `data:[DONE]`
are the same event; servers differ on which they send. Everything that reads a
stream goes through here so the paths cannot drift apart.
"""
import re
from typing import AsyncIterable, AsyncIterator, Optional

#: The end-of-stream marker. Only a payload that is exactly this ends the stream: a
#: content chunk whose text happens to be "[DONE]" is a token, not the terminator.
DONE = "[DONE]"


def data_payload(line: str) -> Optional[str]:
    """The payload of one SSE line, or None when the line carries no event payload.

    Accepts `data:` with or without the space after the colon, and returns None for
    blank payloads, comment lines and every other field, so callers only ever see
    something worth parsing as JSON.
    """
    line = line.strip()
    if not line.startswith("data:"):
        return None
    payload = line[5:].strip()
    return payload or None


def is_done(payload: Optional[str]) -> bool:
    """True only for the end-of-stream marker."""
    return payload == DONE


_LINE_END = re.compile(rb"\r\n?|\n")


async def _iter_lines(chunks: AsyncIterable[bytes]) -> AsyncIterator[str]:
    pending = bytearray()
    after_cr = False
    encoding = "utf-8-sig"  # Ignore one leading BOM.
    async for chunk in chunks:
        if not chunk:
            continue
        # The previous chunk's CR already ended the line.
        start = 1 if after_cr and chunk.startswith(b"\n") else 0
        after_cr = chunk.endswith(b"\r")
        for end in _LINE_END.finditer(chunk, start):
            pending.extend(chunk[start:end.start()])
            line = pending.decode(encoding, errors="replace")
            pending.clear()
            encoding = "utf-8"
            start = end.end()
            yield line
        pending.extend(chunk[start:])


async def iter_payloads(chunks: AsyncIterable[bytes]) -> AsyncIterator[str]:
    """Yield data payloads at blank lines, discarding an unfinished event at EOF.

    Read byte chunks because HTTP line iterators may only split on LF. Event
    metadata and comments do not affect the payload.
    """
    data: list[str] = []
    async for line in _iter_lines(chunks):
        if not line:
            if data:
                payload = "\n".join(data)
                data.clear()
                yield payload
        else:
            field, _, value = line.partition(":")
            if field == "data":
                data.append(value.removeprefix(" "))


#: Finish reasons a server gives a generation that failed, as opposed to one that stopped
#: (`stop`) or ran out of tokens (`length`).
FAILED_FINISH_REASONS = ("abort", "error")


def stream_failure(event: object) -> Optional[str]:
    """Why one parsed stream event reports a failed generation, or None when it does not.

    A server can answer HTTP 200, stream partial text, then report that generation failed:
    with a top-level `error` object (vLLM sends one, then `[DONE]`, when generation raises)
    or with a choice whose `finish_reason` is `abort` or `error`. The text before it is not
    a completed reply, so every perf path counts the request as failed. The reason is short
    enough for a run's error tally: `stream_error`, `finish_abort` or `finish_error`.
    """
    if not isinstance(event, dict):
        return None
    if event.get("error"):
        return "stream_error"
    for choice in event.get("choices") or []:
        if isinstance(choice, dict) and choice.get("finish_reason") in FAILED_FINISH_REASONS:
            return f"finish_{choice['finish_reason']}"
    return None
