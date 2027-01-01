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

import { cleanup, render, screen } from '@testing-library/react';
import { afterEach, describe, expect, it, vi } from 'vitest';
import * as client from '../api/client';
import type { RunDetail } from '../types/gbench';
import { RunDetailView } from './RunDetailView';

vi.mock('../api/client', async () => {
  const actual = await vi.importActual<typeof import('../api/client')>('../api/client');
  return {
    ...actual,
    fetchRunDetail: vi.fn(),
    fetchRunArtifactText: vi.fn(),
    syncRunToGcs: vi.fn(),
  };
});

afterEach(() => {
  cleanup();
  vi.resetAllMocks();
});

function baseDetail(overrides: Partial<RunDetail> = {}): RunDetail {
  return {
    run_id: 'run-test-1',
    source: 'gcs',
    local_path: null,
    gcs_prefix: 'gbench-runs/run-test-1',
    host: 'cloud-worker',
    started_at: '2026-10-15T12:00:00Z',
    gbench_commit: 'deadbeef',
    models: ['google/gemma-4-E4B-it'],
    tags: [],
    benchmark_mode: 'evals only',
    summary: { timestamp: '2026-10-15T12:00:00Z', models: [], failures: [] },
    metadata: null,
    files: ['summary.json', 'metadata.json'],
    results: [],
    ...overrides,
  };
}

describe('RunDetailView artifact download controls', () => {
  it('shows View and Save for plugin-backed runs without local_path', async () => {
    vi.mocked(client.fetchRunDetail).mockResolvedValue(
      baseDetail({ local_path: null, artifacts_downloadable: true }),
    );
    render(
      <RunDetailView runId="run-test-1" gcs={null} onBack={() => {}} onCompare={() => {}} />,
    );

    const viewButtons = await screen.findAllByRole('button', { name: /View/i });
    expect(viewButtons).toHaveLength(2);
    const saveLinks = screen.getAllByRole('link', { name: /Save/i });
    expect(saveLinks).toHaveLength(2);
    expect(screen.queryByRole('button', { name: /Sync to GCS/i })).toBeNull();
  });

  it('keeps GCS badge and hides View/Save for GCS-only runs without ArtifactStore', async () => {
    vi.mocked(client.fetchRunDetail).mockResolvedValue(
      baseDetail({ local_path: null, artifacts_downloadable: false }),
    );
    render(
      <RunDetailView runId="run-test-1" gcs={null} onBack={() => {}} onCompare={() => {}} />,
    );

    await screen.findByText('summary.json');
    expect(screen.queryByRole('button', { name: /View/i })).toBeNull();
    expect(screen.queryByRole('link', { name: /Save/i })).toBeNull();
    expect(screen.getAllByText('GCS').length).toBeGreaterThanOrEqual(2);
  });

  it('shows View, Save, and Sync to GCS for local runs', async () => {
    vi.mocked(client.fetchRunDetail).mockResolvedValue(
      baseDetail({
        source: 'local',
        local_path: '/tmp/results/run-test-1',
        artifacts_downloadable: true,
      }),
    );
    render(
      <RunDetailView runId="run-test-1" gcs={null} onBack={() => {}} onCompare={() => {}} />,
    );

    expect(await screen.findAllByRole('button', { name: /View/i })).toHaveLength(2);
    expect(screen.getAllByRole('link', { name: /Save/i })).toHaveLength(2);
    expect(screen.getByRole('button', { name: /Sync to GCS/i })).toBeTruthy();
  });

  it('falls back to local_path when legacy API omits artifacts_downloadable', async () => {
    vi.mocked(client.fetchRunDetail).mockResolvedValue(
      baseDetail({ local_path: null, artifacts_downloadable: undefined }),
    );
    render(
      <RunDetailView runId="run-test-1" gcs={null} onBack={() => {}} onCompare={() => {}} />,
    );

    await screen.findByText('summary.json');
    expect(screen.queryByRole('button', { name: /View/i })).toBeNull();
    expect(screen.queryByRole('link', { name: /Save/i })).toBeNull();

    cleanup();
    vi.mocked(client.fetchRunDetail).mockResolvedValue(
      baseDetail({
        source: 'local',
        local_path: '/tmp/results/run-test-1',
        artifacts_downloadable: undefined,
      }),
    );
    render(
      <RunDetailView runId="run-test-1" gcs={null} onBack={() => {}} onCompare={() => {}} />,
    );

    expect(await screen.findAllByRole('button', { name: /View/i })).toHaveLength(2);
    expect(screen.getAllByRole('link', { name: /Save/i })).toHaveLength(2);
  });
});
