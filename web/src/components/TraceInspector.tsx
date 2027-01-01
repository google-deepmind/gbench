import { useEffect, useState } from 'react';
import { ChevronLeft, ChevronRight, FileText, X } from 'lucide-react';
import { fetchRunTraces } from '../api/client';
import type { TracesResponse } from '../types/gbench';

interface TraceInspectorProps {
  runId: string;
  suite: string;
  model?: string | null;
  onClose: () => void;
}

const PAGE_SIZE = 20;

// These suites score the whole corpus (WER/CER, BLEU, chrF, T-Eval, i18n_translate) or report a
// continuous/composite metric where per-sample is_correct does not reflect the headline score
// (spoken_squad strict exact-match vs token F1, mrcr verbatim EM vs SequenceMatcher grade,
// omnidocbench interim edit-distance vs Docker evaluator composite).
const CORPUS_SCORED_SUITES = new Set([
  'covost2',
  'fleurs_asr',
  'i18n_translate',
  'librispeech_asr',
  'mrcr',
  'mtob',
  'omnidocbench',
  'spoken_squad',
  't_eval',
]);

const VERDICT_STYLES = {
  PASS: 'bg-[var(--emerald-soft)] text-[var(--emerald)]',
  FAIL: 'bg-[var(--rose-soft)] text-[var(--rose)]',
  'NOT SCORED': 'bg-[var(--amber-soft)] text-[var(--amber)]',
};

function traceVerdict(
  suite: string,
  trace: Record<string, unknown>,
): keyof typeof VERDICT_STYLES | null {
  // Same rule as is_scored in eval_suites/base.py: these samples are left out of the accuracy,
  // and their is_correct is a placeholder false.
  if (trace.scoring_excluded || trace.judge_grade === 'JUDGE_OUTAGE') return 'NOT SCORED';
  if (CORPUS_SCORED_SUITES.has(suite.trim().toLowerCase())) return null;
  const ok = trace.is_correct ?? trace.ok ?? trace.correct ?? trace.passed;
  if (typeof ok !== 'boolean') return null;
  return ok ? 'PASS' : 'FAIL';
}

export function TraceInspector({ runId, suite, model, onClose }: TraceInspectorProps) {
  const traceKey = `${runId}:${suite}:${model ?? ''}`;
  const [pageState, setPageState] = useState<{ key: string; offset: number }>({
    key: traceKey,
    offset: 0,
  });
  const offset = pageState.key === traceKey ? pageState.offset : 0;

  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [data, setData] = useState<TracesResponse | null>(null);

  useEffect(() => {
    let cancelled = false;
    setLoading(true);
    setError(null);
    fetchRunTraces(runId, suite, offset, PAGE_SIZE, model)
      .then((res) => {
        if (!cancelled) setData(res);
      })
      .catch((err) => {
        if (!cancelled) {
          setError(err instanceof Error ? err.message : 'Failed to load traces');
        }
      })
      .finally(() => {
        if (!cancelled) setLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, [runId, suite, model, offset]);

  const total = data?.total ?? 0;
  const pageEnd = Math.min(offset + PAGE_SIZE, total);

  return (
    <div className="panel-surface rounded-md p-4 space-y-3 min-w-0">
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[var(--border-hairline)] pb-2.5">
        <div className="flex items-center gap-2 min-w-0">
          <FileText className="w-4 h-4 text-[var(--accent)] shrink-0" />
          <h3 className="text-xs font-semibold uppercase tracking-wider min-w-0 [overflow-wrap:anywhere]">
            Sample Traces · <span className="font-mono text-[var(--accent)]">{suite}</span>
            {model && (
              <span className="font-mono text-[var(--ink-secondary)]"> · {model}</span>
            )}
          </h3>
          {data && (
            <span className="text-[11px] font-mono text-[var(--ink-secondary)] shrink-0">
              {total === 0 ? '0 traces' : `${offset + 1}–${pageEnd} of ${total}`}
            </span>
          )}
        </div>

        <div className="flex items-center gap-2">
          <button
            type="button"
            disabled={offset === 0 || loading}
            onClick={() =>
              setPageState({ key: traceKey, offset: Math.max(0, offset - PAGE_SIZE) })
            }
            className="px-2 py-1 rounded text-[11px] font-mono panel-elevated disabled:opacity-40 flex items-center gap-1 cursor-pointer"
          >
            <ChevronLeft className="w-3 h-3" />
            Prev
          </button>
          <button
            type="button"
            disabled={offset + PAGE_SIZE >= total || loading}
            onClick={() => setPageState({ key: traceKey, offset: offset + PAGE_SIZE })}
            className="px-2 py-1 rounded text-[11px] font-mono panel-elevated disabled:opacity-40 flex items-center gap-1 cursor-pointer"
          >
            Next
            <ChevronRight className="w-3 h-3" />
          </button>
          <button
            type="button"
            onClick={onClose}
            className="p-1 rounded panel-elevated text-[var(--ink-secondary)] hover:text-[var(--ink-primary)] cursor-pointer"
            aria-label="Close trace inspector"
          >
            <X className="w-3.5 h-3.5" />
          </button>
        </div>
      </div>

      {loading && (
        <div className="text-xs font-mono text-[var(--ink-secondary)] py-6 text-center">
          Loading redacted sample traces…
        </div>
      )}

      {error && (
        <div className="p-3 rounded bg-[var(--crimson-soft)] text-[var(--crimson)] text-xs font-mono">
          {error}
        </div>
      )}

      {!loading && !error && data && data.traces.length === 0 && (
        <div className="text-xs font-mono text-[var(--ink-secondary)] py-6 text-center">
          No sample traces recorded for {suite}.
        </div>
      )}

      {!loading && !error && data && data.traces.length > 0 && (
        <div className="space-y-2.5 max-h-[540px] overflow-y-auto pr-1">
          {data.traces.map((trace, idx) => {
            const verdict = traceVerdict(suite, trace);
            return (
              <div key={offset + idx} className="panel-inset rounded p-3 space-y-2 min-w-0">
                <div className="flex items-center justify-between gap-2 text-[11px] font-mono">
                  <span className="text-[var(--ink-secondary)] min-w-0 truncate">
                    Sample #{String(trace.sample_idx ?? offset + idx)}
                    {trace.category ? ` · ${String(trace.category)}` : ''}
                  </span>
                  {verdict && (
                    <span
                      className={`px-1.5 py-0.5 rounded text-[10px] font-semibold shrink-0 ${VERDICT_STYLES[verdict]}`}
                    >
                      {verdict}
                    </span>
                  )}
                </div>
                {/* Plain text rendering only via <pre> JSX child; never dangerouslySetInnerHTML */}
                <pre className="text-[11px] font-mono whitespace-pre-wrap [overflow-wrap:anywhere] text-[var(--ink-primary)] overflow-x-auto max-h-64 overflow-y-auto">
                  {JSON.stringify(trace, null, 2)}
                </pre>
              </div>
            );
          })}
        </div>
      )}
    </div>
  );
}
