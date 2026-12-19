import { afterEach, describe, expect, it, vi } from 'vitest';
import { cleanup, fireEvent, render, screen } from '@testing-library/react';
import { useState } from 'react';
import { SubmitView } from './SubmitView';
import * as client from '../api/client';
import { createDefaultJobSpec } from '../utils/cliPreview';
import type { JobSpec, JobSummary } from '../types/gbench';

vi.mock('../api/client', () => ({
  ApiError: class extends Error {},
  createJob: vi.fn(),
  dryRunJob: vi.fn(),
  preflightJob: vi.fn(),
}));

afterEach(() => {
  cleanup();
  vi.clearAllMocks();
});

function Harness({ initial }: { initial: JobSpec }) {
  const [spec, setSpec] = useState<JobSpec>(initial);
  return (
    <>
      <SubmitView
        spec={spec}
        onChange={setSpec}
        catalog={null}
        capabilities={null}
        hardwareData={null}
        onEnqueued={vi.fn()}
        onOpenRun={vi.fn()}
        onOpenQueue={vi.fn()}
      />
      <pre data-testid="spec-json">{JSON.stringify(spec)}</pre>
    </>
  );
}

describe('SubmitView SpecDec submission controls', () => {
  it('renders backend-aligned defaults, boundary TP/EP inputs, and submits serialized SpecDec JobSpec', async () => {
    const createdJob = { id: 'j-1' } as JobSummary;
    vi.mocked(client.createJob).mockResolvedValue(createdJob);

    render(<Harness initial={createDefaultJobSpec('specdec')} />);

    const tpInput = screen.getByLabelText('--tp-size') as HTMLInputElement;
    const epInput = screen.getByLabelText('--ep-size') as HTMLInputElement;
    expect(tpInput.min).toBe('1');
    expect(tpInput.max).toBe('64');

    // Changing algorithm preserves unrelated TP/EP/dataset fields
    const algSelect = screen.getByDisplayValue('Baseline (no specdec)') as HTMLSelectElement;
    fireEvent.change(tpInput, { target: { value: '4' } });
    fireEvent.change(epInput, { target: { value: '2' } });
    fireEvent.change(algSelect, { target: { value: 'ngram' } });

    const mid = JSON.parse(screen.getByTestId('spec-json').textContent || '{}') as JobSpec;
    expect(mid.tp_size).toBe(4);
    expect(mid.ep_size).toBe(2);
    expect(mid.draft_length).toBe(3);

    // Enqueue Job sends sanitized SpecDec JobSpec (not quality_only) with TP/EP
    fireEvent.click(screen.getByRole('button', { name: /Enqueue Job/i }));
    expect(client.createJob).toHaveBeenCalledTimes(1);
    const submittedSpec = vi.mocked(client.createJob).mock.calls[0][0];
    expect(submittedSpec.mode).toBe('specdec');
    expect(submittedSpec.quality_only).toBe(false);
    expect(submittedSpec.specdec_algorithm).toBe('ngram');
    expect(submittedSpec.tp_size).toBe(4);
    expect(submittedSpec.ep_size).toBe(2);
    expect(submittedSpec.specdec_speed_split).toBeNull();

    // Switching to Remote Endpoint clears local TP/EP and hides controls
    fireEvent.click(screen.getByRole('button', { name: /Remote Endpoint/i }));
    expect(screen.queryByLabelText('--tp-size')).toBeNull();
    expect(screen.queryByLabelText('--ep-size')).toBeNull();
  });

  it('shows validation warnings on out-of-range TP/EP or missing draft model without crashing', () => {
    render(
      <Harness
        initial={{
          ...createDefaultJobSpec('specdec'),
          specdec_algorithm: 'eagle3',
          draft_model: null,
          tp_size: 65,
        }}
      />,
    );
    expect(
      screen.getByText(/--draft-model is required when --specdec-algorithm=eagle3\./),
    ).toBeTruthy();
    expect(
      screen.getByText(/--tp-size must be an integer between 1 and 64\./),
    ).toBeTruthy();
  });

  it('populates SpecDec defaults on mode switch and preserves valid state across re-render', () => {
    const onChange = vi.fn();
    const spec = {
      ...createDefaultJobSpec('specdec'),
      specdec_algorithm: 'mtp' as const,
      tp_size: 2,
    };
    const { rerender } = render(
      <SubmitView
        spec={spec}
        onChange={onChange}
        catalog={null}
        capabilities={null}
        hardwareData={null}
        onEnqueued={vi.fn()}
        onOpenRun={vi.fn()}
        onOpenQueue={vi.fn()}
      />,
    );
    expect((screen.getByLabelText('--tp-size') as HTMLInputElement).value).toBe('2');

    rerender(
      <SubmitView
        spec={spec}
        onChange={onChange}
        catalog={null}
        capabilities={null}
        hardwareData={null}
        onEnqueued={vi.fn()}
        onOpenRun={vi.fn()}
        onOpenQueue={vi.fn()}
      />,
    );
    expect((screen.getByLabelText('--tp-size') as HTMLInputElement).value).toBe('2');

    // Mode switch from Performance -> SpecDec
    cleanup();
    render(<Harness initial={createDefaultJobSpec('performance')} />);
    expect(screen.queryByLabelText('--tp-size')).toBeNull();
    fireEvent.click(screen.getByRole('button', { name: /SpecDec & MTP/i }));
    expect(screen.getByLabelText('--tp-size')).toBeTruthy();
    const switched = JSON.parse(screen.getByTestId('spec-json').textContent || '{}') as JobSpec;
    expect(switched.mode).toBe('specdec');
    expect(switched.quality_only).toBe(false);
    expect(switched.draft_length).toBe(3);
  });
});
