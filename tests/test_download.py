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
"""base.download, with which the suites get their pinned upstream files."""

import re
import socket
import socketserver
import ssl
import threading
from pathlib import Path
from urllib.error import HTTPError, URLError

import pytest

from gbench.runners.eval_suites import base

FILE = b"HTTP/1.1 200 OK\r\nContent-Length: 8\r\n\r\nthe file"


def _error(code):
    return b"HTTP/1.1 %d x\r\nContent-Length: 0\r\n\r\n" % code


@pytest.fixture
def server(monkeypatch):
    """(its URL, what it answers to the next requests, the seconds waited)"""
    replies, waits = [], []

    class Handler(socketserver.BaseRequestHandler):
        def handle(self):
            request = self.request.recv(65536)
            reply = replies.pop(0)
            self.request.sendall(reply(request) if callable(reply) else reply)

    monkeypatch.setenv("no_proxy", "127.0.0.1")
    monkeypatch.setattr(base.time, "sleep", waits.append)
    with socketserver.ThreadingTCPServer(("127.0.0.1", 0), Handler) as tcp:
        thread = threading.Thread(target=tcp.serve_forever, args=(0.01,))
        thread.start()
        yield f"http://127.0.0.1:{tcp.server_address[1]}/f", replies, waits
        tcp.shutdown()
        thread.join()


@pytest.mark.parametrize("to_disk", [False, True])
@pytest.mark.parametrize("failure", [
    _error(429), _error(500), _error(503), b"", FILE[:-3],
], ids=["429", "500", "503", "dropped", "cut short"])
def test_a_failure_that_can_pass_is_tried_again(
        server, tmp_path, failure, to_disk):
    url, replies, waits = server
    replies += [failure, failure, FILE]
    path = str(tmp_path / "f") if to_disk else None
    data = base.download(url, timeout=10, path=path)
    assert (Path(path).read_bytes() if to_disk else data) == b"the file"
    assert waits == [1, 2] and not replies


def _part(request):
    """The bytes of the file that the request asks for."""
    first, last = map(int, re.search(
        rb"\r\nRange: bytes=(\d+)-(\d+)\r\n", request).groups())
    data = b"the file"[first:last + 1]
    return (b"HTTP/1.1 206 x\r\nContent-Length: %d\r\n\r\n" % len(data)
            + data)


def test_a_part_of_a_file(server):
    url, replies, waits = server
    replies += [_error(503), _part]
    assert base.download(url, timeout=10, part=(4, 3)) == b"fil"
    assert waits == [1] and not replies
    # A server that ignores the range would send a large file whole.
    replies += [FILE, _part]
    with pytest.raises(ValueError, match="the whole file"):
        base.download(url, timeout=10, part=(4, 3))
    assert waits == [1] and replies == [_part]


def test_a_part_behind_a_proxy(server, monkeypatch):
    # urlopen changes the request there: used again, it goes to port 80.
    url, replies, waits = server
    targets = []
    replies += [lambda sent: targets.append(sent.split()[1]) or b""] * 4
    monkeypatch.setenv("https_proxy", url)
    monkeypatch.setenv("no_proxy", "")
    monkeypatch.setattr(base.urllib.request, "_opener", None)
    with pytest.raises(URLError):
        base.download("https://a.test/f", timeout=10, part=(4, 3))
    assert targets == [b"a.test:443"] * 4 and waits == [1, 2, 4]


def test_the_last_failure_is_raised(server):
    url, replies, waits = server
    replies += [_error(503), _error(500), b"", _error(502), FILE]
    with pytest.raises(HTTPError) as raised:
        base.download(url, timeout=10)
    assert raised.value.code == 502
    assert waits == [1, 2, 4] and replies == [FILE]


def test_a_missing_file_is_not_asked_for_again(server):
    url, replies, waits = server
    replies += [_error(404), FILE]
    with pytest.raises(HTTPError, match="404"):
        base.download(url, timeout=10)
    assert waits == [] and replies == [FILE]


@pytest.mark.parametrize("error, tries", [
    (TimeoutError(), 4),            # the server stopped sending
    (URLError(ConnectionResetError()), 4),
    (URLError(ssl.SSLEOFError()), 4),
    (URLError(ssl.SSLCertVerificationError()), 1),
    (URLError(socket.gaierror("unknown host")), 1),
    # Blocked packets: every try would take the whole timeout.
    (URLError(TimeoutError()), 1),
], ids=repr)
def test_which_errors_are_tried_again(monkeypatch, error, tries):
    asked = []

    def urlopen(url, timeout):
        asked.append(url)
        raise error

    monkeypatch.setattr("urllib.request.urlopen", urlopen)
    monkeypatch.setattr(base.time, "sleep", lambda seconds: None)
    with pytest.raises(type(error)):
        base.download("https://example.com/f", timeout=60)
    assert len(asked) == tries


def test_the_suites_use_it():
    # These ask a model server, a search API or a proxy.
    others = {"base", "bfcl_v4_agentic", "lab_bench", "livebench", "mcp_bench",
              "mrcr", "search_tool", "swebench_common", "tau_common",
              "toolbench"}
    runners = Path(base.__file__).parent
    suites = [*runners.glob("*.py"), *(
        runners.parents[1] / "third_party" / "eval_suites").glob("*.py")]
    direct = {path.stem for path in suites if re.search(
        r"\burl(open|retrieve)\(", path.read_text(encoding="utf-8"))}
    assert direct == others, "get a pinned file with base.download"
