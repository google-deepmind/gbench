// Copyright 2026 Google LLC
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { streamJobLogs } from './client';

function sseResponse(chunks: string[]): Response {
  const encoder = new TextEncoder();
  let idx = 0;
  const body = new ReadableStream<Uint8Array>({
    pull(controller) {
      if (idx < chunks.length) {
        controller.enqueue(encoder.encode(chunks[idx++]));
      } else {
        controller.close();
      }
    },
  });
  return new Response(body, { status: 200 });
}

describe('streamJobLogs auto-reconnect on EOF', () => {
  beforeEach(() => {
    vi.useFakeTimers();
  });

  afterEach(() => {
    vi.useRealTimers();
    vi.unstubAllGlobals();
  });

  it('reconnects on event: end while shouldReconnectOnEnd() is true and stops when false', async () => {
    const fetchMock = vi
      .fn()
      .mockResolvedValueOnce(
        sseResponse(['id: 1\nevent: message\ndata: line one\n\nevent: end\ndata: eof\n\n']),
      )
      .mockResolvedValueOnce(
        sseResponse(['id: 2\nevent: message\ndata: line two\n\nevent: end\ndata: done\n\n']),
      );
    vi.stubGlobal('fetch', fetchMock);

    let active = true;
    const lines: string[] = [];
    const onEnd = vi.fn();
    const controller = new AbortController();

    const promise = streamJobLogs(
      'job-1',
      {
        onLine: (line) => lines.push(line),
        onEnd,
        shouldReconnectOnEnd: () => active,
      },
      controller.signal,
    );

    await vi.advanceTimersByTimeAsync(100);
    expect(lines).toEqual(['line one']);
    expect(onEnd).not.toHaveBeenCalled();

    active = false;
    await vi.advanceTimersByTimeAsync(2500);
    await promise;

    expect(fetchMock).toHaveBeenCalledTimes(2);
    const secondHeaders = fetchMock.mock.calls[1][1]?.headers as Headers;
    expect(secondHeaders.get('Last-Event-ID')).toBe('1');
    expect(lines).toEqual(['line one', 'line two']);
    expect(onEnd).toHaveBeenCalledTimes(1);
  });

  it('reconnects when stream closes without event: end and lastEventId is null if active', async () => {
    const fetchMock = vi
      .fn()
      .mockResolvedValueOnce(sseResponse([]))
      .mockResolvedValueOnce(sseResponse(['event: end\ndata: done\n\n']));
    vi.stubGlobal('fetch', fetchMock);

    let active = true;
    const onEnd = vi.fn();
    const controller = new AbortController();

    const promise = streamJobLogs(
      'job-2',
      {
        onLine: () => {},
        onEnd,
        shouldReconnectOnEnd: () => active,
      },
      controller.signal,
    );

    await vi.advanceTimersByTimeAsync(100);
    expect(onEnd).not.toHaveBeenCalled();

    active = false;
    await vi.advanceTimersByTimeAsync(1200);
    await promise;

    expect(fetchMock).toHaveBeenCalledTimes(2);
    expect(onEnd).toHaveBeenCalledTimes(1);
  });

  it('exits cleanly on abort during reconnect backoff', async () => {
    const fetchMock = vi
      .fn()
      .mockResolvedValueOnce(sseResponse(['event: end\ndata: eof\n\n']));
    vi.stubGlobal('fetch', fetchMock);

    const onEnd = vi.fn();
    const onError = vi.fn();
    const controller = new AbortController();

    const promise = streamJobLogs(
      'job-3',
      {
        onLine: () => {},
        onEnd,
        onError,
        shouldReconnectOnEnd: () => true,
      },
      controller.signal,
    );

    await vi.advanceTimersByTimeAsync(100);
    controller.abort();
    await promise;

    expect(fetchMock).toHaveBeenCalledTimes(1);
    expect(onEnd).not.toHaveBeenCalled();
    expect(onError).not.toHaveBeenCalled();
  });

  it('parses CRLF and bare CR SSE frames including CR/LF split across chunk boundaries', async () => {
    const fetchMock = vi.fn().mockResolvedValueOnce(
      sseResponse([
        'id: 10\r',
        '\ndata: alpha\r\n',
        'data: beta\r',
        '\n\r',
        '\nid: 11\rdata: gamma\r',
        '\revent: end\r\ndata: eof\r\n\r',
        '\n',
      ]),
    );
    vi.stubGlobal('fetch', fetchMock);

    const lines: string[] = [];
    const onEnd = vi.fn();
    const onError = vi.fn();
    const controller = new AbortController();

    await streamJobLogs(
      'job-crlf',
      {
        onLine: (line) => lines.push(line),
        onEnd,
        onError,
      },
      controller.signal,
    );

    expect(lines).toEqual(['alpha\nbeta', 'gamma']);
    expect(onEnd).toHaveBeenCalledTimes(1);
    expect(onError).not.toHaveBeenCalled();
  });

  it('flushes a trailing bare CR block delimiter at stream EOF', async () => {
    const fetchMock = vi.fn().mockResolvedValueOnce(
      sseResponse(['data: trailing line\r\r']),
    );
    vi.stubGlobal('fetch', fetchMock);

    const lines: string[] = [];
    const onEnd = vi.fn();
    const controller = new AbortController();

    await streamJobLogs(
      'job-eof-cr',
      {
        onLine: (line) => lines.push(line),
        onEnd,
        shouldReconnectOnEnd: () => false,
      },
      controller.signal,
    );

    expect(lines).toEqual(['trailing line']);
    expect(onEnd).toHaveBeenCalledTimes(1);
  });

  it('flushes an event: end block terminated by bare CR at EOF without reconnecting', async () => {
    const fetchMock = vi.fn().mockResolvedValueOnce(
      sseResponse(['id: 1\rdata: final line\r\revent: end\rdata: eof\r\r']),
    );
    vi.stubGlobal('fetch', fetchMock);

    const lines: string[] = [];
    const onEnd = vi.fn();
    const controller = new AbortController();

    await streamJobLogs(
      'job-eof-end-cr',
      {
        onLine: (line) => lines.push(line),
        onEnd,
      },
      controller.signal,
    );

    expect(fetchMock).toHaveBeenCalledTimes(1);
    expect(lines).toEqual(['final line']);
    expect(onEnd).toHaveBeenCalledTimes(1);
  });

  it('emits bare-CR SSE events immediately without waiting for the next chunk', async () => {
    const encoder = new TextEncoder();
    let streamController: ReadableStreamDefaultController<Uint8Array> | null = null;
    const body = new ReadableStream<Uint8Array>({
      start(controller) {
        streamController = controller;
      },
    });
    const fetchMock = vi.fn().mockResolvedValueOnce(new Response(body, { status: 200 }));
    vi.stubGlobal('fetch', fetchMock);

    const lines: string[] = [];
    const onEnd = vi.fn();
    const abortCtrl = new AbortController();

    const donePromise = streamJobLogs(
      'job-live-cr',
      {
        onLine: (line) => lines.push(line),
        onEnd,
      },
      abortCtrl.signal,
    );

    await vi.advanceTimersByTimeAsync(10);
    streamController!.enqueue(encoder.encode('data: immediate\r\r'));
    await vi.advanceTimersByTimeAsync(10);
    // Must be delivered immediately while the stream is still open.
    expect(lines).toEqual(['immediate']);

    // A leading LF after a trailing CR is part of the split CRLF and must be dropped.
    streamController!.enqueue(encoder.encode('\ndata: second\r\n\r\nevent: end\r\ndata: eof\r\n\r\n'));
    streamController!.close();
    await donePromise;

    expect(lines).toEqual(['immediate', 'second']);
    expect(onEnd).toHaveBeenCalledTimes(1);
  });
});
