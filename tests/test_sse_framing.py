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


"""Byte-level SSE framing without an HTTP client."""

import asyncio
import json

import pytest

from gbench.runners import sse


def _payloads(*chunks):
    async def stream():
        for chunk in chunks:
            yield chunk

    async def collect():
        return [payload async for payload in sse.iter_payloads(stream())]

    return asyncio.run(collect())


@pytest.mark.parametrize("ending", [b"\n", b"\r\n", b"\r"])
def test_multiline_and_compact_events(ending):
    wire = ending.join([
        b': heartbeat', b'event: message', b'id: 42', b'retry: 100',
        b'data: {"choices":', b': between data lines',
        b'data:[{"delta":{"content":"[DONE]"}}]}', b'', b'',
        b'data:{"usage":{"completion_tokens":1}}', b'',
        b'data: [DONE]', b'', b'',
    ])
    # Splits CRLF and fields across transport chunks.
    payloads = _payloads(*(bytes([byte]) for byte in wire))
    assert payloads == [
        '{"choices":\n[{"delta":{"content":"[DONE]"}}]}',
        '{"usage":{"completion_tokens":1}}',
        sse.DONE,
    ]
    assert not sse.is_done(payloads[0])
    assert sse.is_done(payloads[-1])


def test_empty_data_is_distinct_from_a_field_only_event():
    assert _payloads(
        b"\n: ping\nevent: ignored\nid: 12\n\n",
        b"data:\n\ndata\n\ndata:\ndata:  x \ndata: \t\n\n",
        b" data: ignored\ndata-extra: ignored\n \n\n",
    ) == ["", "", "\n x \n\t"]
    assert sse.data_payload("data:  x \n") == "x"
    assert sse.data_payload("data:") is None


def test_utf8_and_initial_bom_can_span_chunks():
    assert _payloads(b"\xef", b"\xbb\xbfdata: \xc3", b"\xa9\r", b"", b"\n\r\n") == ["\xe9"]


@pytest.mark.parametrize("incomplete", [
    b"data: lost", b"data: lost\r\n", b"data:\ndata: lost\n",
    b"data: [DONE]\n",
])
def test_eof_discards_unterminated_events(incomplete):
    assert _payloads(b"data: kept\n\n", incomplete) == ["kept"]


def test_multiline_error_is_dispatched_at_its_boundary():
    [payload] = _payloads(
        b'data: {"error":\ndata: {"message": "failed"}}\n\n',
        b'data: [DONE]\n',  # No blank line before EOF.
    )
    assert sse.stream_failure(json.loads(payload)) == "stream_error"
