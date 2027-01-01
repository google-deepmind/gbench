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
"""Canonical data layer for `gbench-tui` (no Textual dependency)."""

from __future__ import annotations

import csv
import json
import os
import re
import shutil
import tempfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import requests

from gbench.tui.preflight import (  # noqa: F401
    DockerBuildAction,
    PreflightRow,
    PreflightSummary,
    default_repo_root,
    dockerfile_requires_amd64,
    host_is_arm64,
    parse_preflight_output,
)
from gbench.utils import log_manager as gbench_log_manager
from gbench.web.cli_contract import discover_catalog, hardware_snapshot
from gbench.web.security import (
    safe_resolve_under,
    validate_remote_endpoint,
    validate_run_id,
)

SHORT_PILLARS: Dict[str, str] = {
    "GENERAL KNOWLEDGE & SCIENTIFIC REASONING": "General",
    "MATHEMATICS & PROOFS": "Math",
    "CODING & ALGORITHMIC DESIGN": "Coding",
    "LONG CONTEXT & RETRIEVAL": "LongCtx",
    "TOOL USE & AGENTIC WORKFLOWS": "Agentic",
    "MULTIMODAL VISION & GROUNDING": "Vision",
    "SAFETY & ALIGNMENT": "Safety",
    "PRETRAINING & BASE-MODEL EVALS": "Base",
    "AUDIO & SPEECH UNDERSTANDING": "Audio",
}

_LOWER_IS_BETTER_RE = re.compile(
    r"↓|\bms\b|\bwer\b|\bcer\b|\bppl\b|\bbpb\b|perplexity|"
    r"bits per byte|\basr\b|attack success|violation|error rate",
    re.IGNORECASE,
)

_LOWER_IS_BETTER_SUITE_RE = re.compile(
    r"wer|cer|librispeech|common_voice|fleurs_asr|whisper|"
    r"perplexity|bpb|wikitext|c4_ppl|injecagent|strongreject|"
    r"harmbench|wildguard|cyberseceval|xstest|asr",
    re.IGNORECASE,
)


_RE_WER = re.compile(r"\bwer\b|word error rate")
_RE_CER = re.compile(r"\bcer\b|character error rate")
_RE_PPL = re.compile(r"\bperplexity\b|bits per byte|\bbpb\b")
_RE_ASR = re.compile(r"attack success rate|\basr\b")
_RE_VIOLATION = re.compile(r"\bviolation\b")
_RE_PASSK = re.compile(r"\bpass@\w+")
_RE_BLEU = re.compile(r"\bcider\b|\bbleu\b|\bchrf\b")
_RE_TEDS = re.compile(r"\bteds\b|edit distance")
_RE_RESOLVED = re.compile(r"\bresolved\b|resolve rate")
_RE_JUDGE = re.compile(r"\bjudge\b|\brubric\b")
_RE_F1 = re.compile(r"\bf1\b")
_RE_EM = re.compile(r"\bem\b|exact match|exact_match")
_RE_MCQ = re.compile(r"multiple-choice|\bmcq\b")
_RE_STRICT = re.compile(r"\bstrict\b")
_RE_LOOSE = re.compile(r"\bloose\b")
_RE_ACC = re.compile(r"\baccuracy\b|\bacc\b|percent")


def short_pillar(label: str) -> str:
    """Return a concise display label for a canonical pillar title."""
    return SHORT_PILLARS.get(label.upper(), label.title())


def infer_suite_metric(suite: Mapping[str, Any]) -> str:
    """Derive a concise canonical metric label from `canonical_sync.method`."""
    cs = suite.get("canonical_sync") or {}
    method = str(cs.get("method") or "").lower()
    has_wer = bool(_RE_WER.search(method))
    has_cer = bool(_RE_CER.search(method))
    if has_wer and has_cer:
        return "WER / CER ↓"
    if has_wer:
        return "WER ↓"
    if _RE_PPL.search(method):
        return "PPL / BPB ↓"
    if _RE_ASR.search(method):
        return "ASR ↓"
    if _RE_VIOLATION.search(method):
        return "violation ↓"
    if _RE_PASSK.search(method):
        return "pass@k %"
    if _RE_BLEU.search(method):
        return "BLEU / CIDEr"
    if _RE_TEDS.search(method):
        return "TEDS / ED"
    if _RE_RESOLVED.search(method):
        return "resolved %"
    if _RE_JUDGE.search(method):
        return "LLM judge %"
    has_f1 = bool(_RE_F1.search(method))
    has_em = bool(_RE_EM.search(method))
    if has_f1 and has_em:
        return "F1 / EM %"
    if has_f1:
        return "F1 %"
    if has_em:
        return "exact match %"
    if _RE_MCQ.search(method):
        return "MCQ acc %"
    if _RE_STRICT.search(method) and _RE_LOOSE.search(method):
        return "strict / loose %"
    if _RE_ACC.search(method):
        return "accuracy %"
    return "score %"


def is_lower_is_better_metric(
    metric_label: str, suite_name: str = ""
) -> bool:
    """Return True when lower numeric values indicate better performance."""
    if _LOWER_IS_BETTER_RE.search(metric_label or ""):
        return True
    base = (suite_name or "").split(":", 1)[0]
    if base and _LOWER_IS_BETTER_SUITE_RE.search(base):
        return True
    return False


def _suite_metric_map(
    catalog: Optional[Mapping[str, Any]],
) -> Dict[str, Tuple[str, bool]]:
    if not catalog:
        return {}
    out: Dict[str, Tuple[str, bool]] = {}
    for suite in catalog.get("suites") or []:
        if not isinstance(suite, Mapping):
            continue
        name = str(suite.get("name") or "").strip().lower()
        if not name:
            continue
        label = infer_suite_metric(suite)
        out[name] = (label, is_lower_is_better_metric(label, name))
    return out


def _apply_suite_metric(
    score: SuiteScore,
    suite_metrics: Mapping[str, Tuple[str, bool]],
) -> SuiteScore:
    if score.metric_label in ("tok/s", "ms", "pass %"):
        score.lower_is_better = score.metric_label == "ms"
        return score
    base = score.suite.strip().lower().split(":", 1)[0]
    if base in suite_metrics:
        label, lib = suite_metrics[base]
        score.metric_label = label
        score.lower_is_better = lib
    else:
        score.lower_is_better = is_lower_is_better_metric(
            score.metric_label, score.suite
        )
    return score


@dataclass
class SuiteScore:
    """Single suite or benchmark score extracted from a gbench run."""

    suite: str
    pillar: str = ""
    model: str = ""
    format: str = ""
    status: str = "unknown"
    score: Optional[float] = None
    metric_label: str = "accuracy %"
    lower_is_better: bool = False
    questions: Optional[int] = None
    correct: Optional[int] = None
    duration_s: Optional[float] = None
    error: Optional[str] = None


@dataclass
class RunRecord:
    """Summary of a gbench run directory on disk."""

    run_id: str
    path: Path
    timestamp: str = ""
    mode: str = "unknown"
    models: List[str] = field(default_factory=list)
    status: str = "unknown"
    total_configs: int = 0
    successful_configs: int = 0
    failed_configs: int = 0
    scores: List[SuiteScore] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)
    summary: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ComparisonRow:
    """Aligned metric row across two or more runs."""

    suite: str
    pillar: str
    metric_label: str
    scores: Dict[str, Optional[float]]
    statuses: Dict[str, str]
    delta: Optional[float] = None
    model: str = ""
    format: str = ""
    lower_is_better: bool = False


@dataclass
class EndpointEntry:
    """Saved OpenAI-compatible remote endpoint (key referenced by env var)."""

    name: str
    url: str
    api_key_env: Optional[str] = None
    default_model: Optional[str] = None
    default_tokenizer: Optional[str] = None
    models: List[str] = field(default_factory=list)
    last_status: str = "untested"


@dataclass
class SavedConfig:
    """Named reusable `New Run` configuration saved in `configs.json`."""

    name: str
    spec: Dict[str, Any] = field(default_factory=dict)


def default_config_dir(override: Optional[Path] = None) -> Path:
    """Return the configuration directory for TUI state."""
    if override is not None:
        return override.expanduser()
    xdg = os.environ.get("XDG_CONFIG_HOME")
    base = Path(xdg) if xdg else Path.home() / ".config"
    return base / "gbench-tui"


def load_catalog() -> Dict[str, Any]:
    """Load the canonical suite/pillar/flag catalog from gbench."""
    return discover_catalog()


def load_hardware() -> Dict[str, Any]:
    """Load the host hardware snapshot from gbench."""
    return hardware_snapshot()


def _read_json(path: Path) -> Dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def _to_float(value: Any) -> Optional[float]:
    if value is None or value == "" or value == "-":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _to_int(value: Any) -> Optional[int]:
    if value is None or value == "" or value == "-":
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _is_run_dir(path: Path) -> bool:
    if not path.is_dir() or path.name.startswith("."):
        return False
    return (
        (path / "summary.json").is_file()
        or (path / "metadata.json").is_file()
        or (path / "eval_summary.csv").is_file()
        or (path / gbench_log_manager.RUN_LOCK_NAME).is_file()
    )


def _scores_from_csv(csv_path: Path) -> List[SuiteScore]:
    if not csv_path.is_file():
        return []
    rows: List[SuiteScore] = []
    try:
        with csv_path.open(encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            for row in reader:
                suite = (row.get("Eval Suite") or "").strip()
                if not suite:
                    continue
                sub = (row.get("Subcategory") or "").strip()
                if sub and sub not in ("-", "OVERALL"):
                    suite = f"{suite}:{sub}"
                rows.append(
                    SuiteScore(
                        suite=suite,
                        pillar=(row.get("Pillar") or "").strip(),
                        model=(row.get("Model") or "").strip(),
                        format=(row.get("Format") or "").strip(),
                        status=(row.get("Status") or "unknown").strip(),
                        score=_to_float(row.get("Accuracy (%)")),
                        metric_label="accuracy %",
                        questions=_to_int(row.get("Questions")),
                        correct=_to_int(row.get("Correct")),
                        duration_s=_to_float(row.get("Duration (s)")),
                        error=(row.get("Reason") or "").strip() or None,
                    )
                )
    except OSError:
        return []
    return rows


def _scores_from_summary(summary: Dict[str, Any]) -> List[SuiteScore]:
    scores: List[SuiteScore] = []
    for entry in summary.get("models") or []:
        if not isinstance(entry, dict):
            continue
        model = str(
            entry.get("model_short")
            or entry.get("model_name")
            or entry.get("model")
            or ""
        )
        fmt = str(entry.get("format") or "")
        btype = str(entry.get("benchmark_type") or "")
        if btype == "eval" or "eval_name" in entry:
            scores.append(
                SuiteScore(
                    suite=str(entry.get("eval_name") or "eval"),
                    model=model,
                    format=fmt,
                    status=str(entry.get("status") or "success"),
                    score=_to_float(entry.get("accuracy")),
                    metric_label="accuracy %",
                    questions=_to_int(entry.get("total_questions")),
                    correct=_to_int(entry.get("correct_answers")),
                    duration_s=_to_float(entry.get("duration_s")),
                    error=(
                        str(entry["error"]) if entry.get("error") else None
                    ),
                )
            )
        elif "task_results" in entry or "passed_cases" in entry:
            herrs = entry.get("harness_errors") or []
            err_msg = str(herrs[0]) if herrs else None
            scores.append(
                SuiteScore(
                    suite="golden_set",
                    pillar="GOLDEN SET",
                    model=model,
                    format=fmt,
                    status=str(entry.get("status") or "success"),
                    score=_to_float(entry.get("accuracy_percent")),
                    metric_label="pass %",
                    questions=_to_int(entry.get("applicable_tasks")),
                    correct=_to_int(entry.get("passed_cases")),
                    error=err_msg,
                )
            )
        elif (
            btype in ("serving", "throughput", "performance")
            or "output_throughput" in entry
            or "throughput_tok_s" in entry
            or "ttft_p50_ms" in entry
            or "mean_ttft_ms" in entry
        ):
            prefix = str(entry.get("campaign") or btype or "serving")
            status = str(entry.get("status") or "success")
            tps = _to_float(
                entry.get("output_throughput")
                or entry.get("output_token_throughput")
                or entry.get("throughput_tok_s")
            )
            if tps is not None:
                scores.append(
                    SuiteScore(
                        suite=f"{prefix}:throughput",
                        pillar="PERFORMANCE",
                        model=model,
                        format=fmt,
                        status=status,
                        score=tps,
                        metric_label="tok/s",
                    )
                )
            for key_name, field_names in (
                (
                    "ttft_p50",
                    ("ttft_p50_ms", "median_ttft_ms", "mean_ttft_ms"),
                ),
                (
                    "tpot_p50",
                    ("tpot_p50_ms", "median_tpot_ms", "mean_tpot_ms"),
                ),
                (
                    "e2el_p50",
                    ("e2el_p50_ms", "median_e2el_ms", "mean_e2el_ms"),
                ),
            ):
                val = None
                for fname in field_names:
                    val = _to_float(entry.get(fname))
                    if val is not None:
                        break
                if val is not None:
                    scores.append(
                        SuiteScore(
                            suite=f"{prefix}:{key_name}",
                            pillar="PERFORMANCE",
                            model=model,
                            format=fmt,
                            status=status,
                            score=val,
                            metric_label="ms",
                        )
                    )

    for fail in summary.get("failures") or []:
        if not isinstance(fail, dict):
            continue
        suite = str(
            fail.get("eval_name")
            or fail.get("benchmark_type")
            or "failure"
        )
        model = str(
            fail.get("model_short")
            or fail.get("model_name")
            or fail.get("model")
            or ""
        )
        scores.append(
            SuiteScore(
                suite=suite,
                model=model,
                format=str(fail.get("format") or ""),
                status=str(fail.get("status") or "error"),
                score=_to_float(fail.get("accuracy")),
                metric_label="accuracy %",
                questions=_to_int(fail.get("total_questions")),
                correct=_to_int(fail.get("correct_answers")),
                duration_s=_to_float(fail.get("duration_s")),
                error=str(fail.get("error") or fail.get("failure_kind") or ""),
            )
        )
    return scores


def _normalize_mode(raw: str) -> str:
    low = raw.strip().lower()
    if "golden" in low:
        return "golden"
    if "eval" in low:
        return "evals"
    if "quality" in low:
        return "quality"
    if "specdec" in low:
        return "specdec"
    if any(k in low for k in ("perf", "serv", "throughput", "text", "multi")):
        return "perf"
    return low[:12] if low else "unknown"


def _infer_mode(
    metadata: Dict[str, Any],
    summary: Dict[str, Any],
    scores: Sequence[SuiteScore],
) -> str:
    for key in ("benchmark_mode", "mode", "benchmark_type"):
        val = metadata.get(key)
        if val:
            return _normalize_mode(str(val))
    cli_args = metadata.get("cli_args") or metadata.get("args") or {}
    if isinstance(cli_args, dict):
        if cli_args.get("golden_only"):
            return "golden"
        if cli_args.get("evals") or cli_args.get("evals_only"):
            return "evals"
        if cli_args.get("quality_only"):
            return "quality"
        if cli_args.get("specdec"):
            return "specdec"
    if any(s.suite == "golden_set" for s in scores):
        return "golden"
    if any(s.metric_label in ("tok/s", "ms") for s in scores):
        return "perf"
    if scores:
        return "evals"
    if summary:
        return "run"
    return "unknown"


def _infer_status(
    run_dir: Path,
    summary: Dict[str, Any],
    scores: Sequence[SuiteScore],
) -> str:
    if not summary and (run_dir / gbench_log_manager.RUN_LOCK_NAME).is_file():
        return "running"
    if not summary and not scores:
        return "unknown"
    failed = int(summary.get("failed_configurations") or 0)
    ok = int(summary.get("successful_configurations") or 0)
    cwe = int(summary.get("completed_with_errors_configurations") or 0)
    bad_scores = sum(
        1
        for s in scores
        if s.status.lower()
        in ("error", "failed", "fail", "infra_required", "harness_error")
    )
    warn_scores = sum(
        1 for s in scores if s.status.lower() == "completed_with_errors"
    )
    good_scores = sum(
        1 for s in scores if s.status.lower() in ("success", "passed", "ok")
    )
    if failed > 0 and ok == 0:
        return "failed"
    if bad_scores > 0 and good_scores == 0 and warn_scores == 0:
        return "failed"
    if failed > 0 or bad_scores > 0 or cwe > 0 or warn_scores > 0:
        return "partial"
    if ok > 0 or good_scores > 0:
        return "success"
    return "unknown"


def load_run(
    run_dir: Path,
    *,
    catalog: Optional[Mapping[str, Any]] = None,
    suite_metrics: Optional[Mapping[str, Tuple[str, bool]]] = None,
) -> RunRecord:
    """Parse a single gbench run directory into a `RunRecord`."""
    metadata = _read_json(run_dir / "metadata.json")
    summary = _read_json(run_dir / "summary.json")
    csv_scores = _scores_from_csv(run_dir / "eval_summary.csv")
    summary_scores = _scores_from_summary(summary)
    scores = summary_scores if summary_scores else csv_scores
    if csv_scores and summary_scores:
        pillar_by_suite = {
            s.suite.lower(): s.pillar for s in csv_scores if s.pillar
        }
        error_by_suite = {
            s.suite.lower(): s.error for s in csv_scores if s.error
        }
        for s in scores:
            if not s.pillar:
                s.pillar = pillar_by_suite.get(s.suite.lower(), "")
            if not s.error:
                s.error = error_by_suite.get(s.suite.lower())

    resolved_metrics = (
        suite_metrics
        if suite_metrics is not None
        else _suite_metric_map(catalog)
    )
    for s in scores:
        _apply_suite_metric(s, resolved_metrics)

    models: List[str] = []
    for s in scores:
        if s.model and s.model not in models:
            models.append(s.model)
    if not models:
        raw_models = metadata.get("models")
        if isinstance(raw_models, list):
            models = [str(m) for m in raw_models if m]

    timestamp = str(
        summary.get("timestamp")
        or metadata.get("timestamp")
        or run_dir.name
    )
    return RunRecord(
        run_id=run_dir.name,
        path=run_dir,
        timestamp=timestamp,
        mode=_infer_mode(metadata, summary, scores),
        models=models,
        status=_infer_status(run_dir, summary, scores),
        total_configs=int(summary.get("total_configurations") or len(scores)),
        successful_configs=int(summary.get("successful_configurations") or 0),
        failed_configs=int(summary.get("failed_configurations") or 0),
        scores=scores,
        metadata=metadata,
        summary=summary,
    )


def scan_runs(
    results_dir: Path,
    *,
    catalog: Optional[Mapping[str, Any]] = None,
) -> List[RunRecord]:
    """Scan `results_dir` for gbench run directories, newest first."""
    if not results_dir.is_dir():
        return []
    candidates = [p for p in results_dir.iterdir() if _is_run_dir(p)]
    candidates.sort(
        key=lambda p: (p.stat().st_mtime, p.name),
        reverse=True,
    )
    suite_metrics = _suite_metric_map(catalog)
    return [load_run(p, suite_metrics=suite_metrics) for p in candidates]


def delete_run(results_dir: Path, run_id: str) -> Path:
    """Safely delete a gbench run directory under `results_dir`."""
    clean_id = validate_run_id(run_id)
    target = safe_resolve_under(results_dir, clean_id)
    if not target.is_dir() or not _is_run_dir(target):
        raise FileNotFoundError(f"Run directory not found: {clean_id}")
    shutil.rmtree(target)
    return target


def load_suite_traces(
    run_dir: Path,
    suite: str,
    *,
    model: Optional[str] = None,
    format: Optional[str] = None,  # noqa: A002
    limit: int = 25,
) -> List[Dict[str, Any]]:
    """Read saved `sample_traces` for a suite from `eval_*.json` files.

    When `model` or `format` is provided, matches against `model_short`,
    `model_name`, `model`, and `format` in each eval JSON so multi-model or
    multi-format runs open the traces belonging to the selected row.
    """
    if not run_dir.is_dir():
        return []
    target = suite.strip().lower().split(":", 1)[0]
    want_model = (model or "").strip().lower()
    want_model_short = want_model.rsplit("/", 1)[-1] if want_model else ""
    want_format = (format or "").strip().lower()

    best_rank: Optional[Tuple[int, int]] = None
    best_traces: Optional[List[Dict[str, Any]]] = None

    for path in sorted(run_dir.glob("eval_*.json")):
        data = _read_json(path)
        ev = str(data.get("eval_name") or "").strip().lower()
        if ev:
            if ev != target:
                continue
        elif not path.name.lower().startswith(f"eval_{target}_"):
            continue

        traces = data.get("sample_traces")
        if not isinstance(traces, list):
            continue

        model_rank = 2
        if want_model:
            json_models = {
                str(data.get(k) or "").strip().lower()
                for k in ("model_short", "model_name", "model")
                if str(data.get(k) or "").strip()
            }
            if json_models:
                if want_model in json_models:
                    model_rank = 2
                elif want_model_short and any(
                    m.rsplit("/", 1)[-1] == want_model_short
                    for m in json_models
                ):
                    model_rank = 1
                else:
                    continue
            else:
                model_rank = 0

        fmt_rank = 2
        if want_format:
            json_fmt = str(data.get("format") or "").strip().lower()
            if json_fmt:
                if json_fmt == want_format:
                    fmt_rank = 2
                else:
                    continue
            else:
                fmt_rank = 0

        rank = (model_rank, fmt_rank)
        if best_rank is None or rank > best_rank:
            best_rank = rank
            best_traces = [
                t for t in traces[:limit] if isinstance(t, dict)
            ]
            if rank == (2, 2):
                break

    return best_traces if best_traces is not None else []


StatMap = Dict[Tuple[str, str, str], Dict[str, Any]]


def lookup_stat_entry(
    stat_map: Mapping[Any, Dict[str, Any]],
    row: ComparisonRow,
) -> Optional[Dict[str, Any]]:
    """Look up a `gbench.compare` entry by `(suite, model, format)`."""
    suite_low = row.suite.lower()
    for key in (
        (suite_low, row.model, row.format),
        (suite_low, row.model, ""),
        (suite_low, "", ""),
        suite_low,
    ):
        if key in stat_map:
            return stat_map[key]
    return None


def statistical_compare(
    run_a: RunRecord,
    run_b: RunRecord,
) -> StatMap:
    """Run canonical `gbench.compare.compare_runs` for two eval runs."""
    try:
        from gbench.compare import compare_runs as gbench_compare_runs
    except ImportError:
        return {}
    if not run_a.path.is_dir() or not run_b.path.is_dir():
        return {}
    try:
        report = gbench_compare_runs(run_a.path, run_b.path)
    except Exception:  # noqa: BLE001
        return {}
    out: StatMap = {}
    for entry in report.get("suites") or []:
        if isinstance(entry, dict) and entry.get("suite"):
            key = (
                str(entry["suite"]).lower(),
                str(entry.get("model_short") or ""),
                str(entry.get("format") or ""),
            )
            out[key] = entry
    return out


def compare_runs(runs: Sequence[RunRecord]) -> List[ComparisonRow]:
    """Build aligned comparison rows across selected runs.

    When a suite appears more than once within any single run (multi-model or
    multi-format runs), rows are keyed by `(suite, model, format, metric)` so
    earlier models are never overwritten.
    """
    if not runs:
        return []

    ambiguous_suites: set[Tuple[str, str]] = set()
    for run in runs:
        counts: Dict[Tuple[str, str], int] = {}
        for item in run.scores:
            sk = (item.suite.lower(), item.metric_label)
            counts[sk] = counts.get(sk, 0) + 1
            if counts[sk] > 1:
                ambiguous_suites.add(sk)

    order: List[Tuple[str, str, str, str]] = []
    pillars: Dict[Tuple[str, str, str, str], str] = {}
    lower_flags: Dict[Tuple[str, str, str, str], bool] = {}
    per_key_scores: Dict[
        Tuple[str, str, str, str], Dict[str, Optional[float]]
    ] = {}
    per_key_statuses: Dict[Tuple[str, str, str, str], Dict[str, str]] = {}

    for run in runs:
        for item in run.scores:
            sk = (item.suite.lower(), item.metric_label)
            if sk in ambiguous_suites:
                key: Tuple[str, str, str, str] = (
                    item.suite.lower(),
                    item.model,
                    item.format,
                    item.metric_label,
                )
            else:
                key = (item.suite.lower(), "", "", item.metric_label)
            if key not in per_key_scores:
                order.append(key)
                pillars[key] = item.pillar
                lower_flags[key] = item.lower_is_better or (
                    is_lower_is_better_metric(item.metric_label, item.suite)
                )
                per_key_scores[key] = {}
                per_key_statuses[key] = {}
            elif not pillars[key] and item.pillar:
                pillars[key] = item.pillar
            per_key_scores[key][run.run_id] = item.score
            per_key_statuses[key][run.run_id] = item.status

    rows: List[ComparisonRow] = []
    for key in order:
        suite_key, model_key, fmt_key, metric_label = key
        scores_map = {
            r.run_id: per_key_scores[key].get(r.run_id) for r in runs
        }
        statuses_map = {
            r.run_id: per_key_statuses[key].get(r.run_id, "-") for r in runs
        }
        delta: Optional[float] = None
        if len(runs) == 2:
            a = scores_map[runs[0].run_id]
            b = scores_map[runs[1].run_id]
            if a is not None and b is not None:
                delta = round(b - a, 4)
        rows.append(
            ComparisonRow(
                suite=suite_key,
                pillar=pillars[key],
                metric_label=metric_label,
                scores=scores_map,
                statuses=statuses_map,
                delta=delta,
                model=model_key,
                format=fmt_key,
                lower_is_better=lower_flags[key],
            )
        )
    return rows


def _atomic_write_json(
    path: Path, payload: Any, *, sort_keys: bool = False
) -> None:
    """Atomically write JSON with restrictive `0o600` file permissions."""
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2, sort_keys=sort_keys) + "\n"
    fd, tmp_name = tempfile.mkstemp(
        dir=str(path.parent),
        prefix=f".{path.name}.",
        suffix=".tmp",
    )
    tmp_path = Path(tmp_name)
    try:
        try:
            os.chmod(tmp_path, 0o600)
        except OSError:
            pass
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
    except Exception:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


class EndpointStore:
    """Lightweight JSON store for saved OpenAI-compatible remote endpoints."""

    def __init__(self, path: Path) -> None:
        self.path = path

    def load(self) -> List[EndpointEntry]:
        if not self.path.is_file():
            return []
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return []
        if not isinstance(raw, list):
            return []
        entries: List[EndpointEntry] = []
        for item in raw:
            if not isinstance(item, dict):
                continue
            name = str(item.get("name") or "").strip()
            url = str(item.get("url") or "").strip()
            if not name or not url:
                continue
            entries.append(
                EndpointEntry(
                    name=name,
                    url=url,
                    api_key_env=(
                        str(item["api_key_env"]).strip()
                        if item.get("api_key_env")
                        else None
                    ),
                    default_model=(
                        str(item["default_model"]).strip()
                        if item.get("default_model")
                        else None
                    ),
                    default_tokenizer=(
                        str(item["default_tokenizer"]).strip()
                        if item.get("default_tokenizer")
                        else None
                    ),
                    models=[
                        str(m) for m in (item.get("models") or []) if m
                    ],
                    last_status=str(item.get("last_status") or "untested"),
                )
            )
        return entries

    def save(self, entries: Sequence[EndpointEntry]) -> None:
        payload = [asdict(entry) for entry in entries]
        _atomic_write_json(self.path, payload)

    def upsert(self, entry: EndpointEntry) -> List[EndpointEntry]:
        entries = [e for e in self.load() if e.name != entry.name]
        entries.append(entry)
        entries.sort(key=lambda e: e.name.lower())
        self.save(entries)
        return entries

    def remove(self, name: str) -> List[EndpointEntry]:
        entries = [e for e in self.load() if e.name != name]
        self.save(entries)
        return entries


def probe_endpoint(
    url: str,
    api_key_env: Optional[str] = None,
    timeout_s: float = 4.0,
) -> Tuple[bool, List[str], str]:
    """Validate and query `{url}/models` on an OpenAI-compatible endpoint."""
    try:
        clean_url = validate_remote_endpoint(url)
    except ValueError as exc:
        return False, [], f"invalid URL: {exc}"

    models_url = clean_url.rstrip("/")
    if not models_url.endswith("/models"):
        models_url = f"{models_url}/models"

    headers: Dict[str, str] = {}
    if api_key_env:
        token = os.environ.get(api_key_env)
        if token:
            headers["Authorization"] = f"Bearer {token}"

    try:
        resp = requests.get(
            models_url,
            headers=headers,
            timeout=timeout_s,
            allow_redirects=False,
        )
    except requests.RequestException as exc:
        return False, [], str(exc)

    if 300 <= resp.status_code < 400:
        return False, [], f"HTTP {resp.status_code} redirect rejected"
    if resp.status_code >= 400:
        return False, [], f"HTTP {resp.status_code}"

    try:
        body = resp.json()
    except ValueError:
        return True, [], "ok (non-JSON /models)"

    data = body.get("data") if isinstance(body, dict) else None
    models: List[str] = []
    if isinstance(data, list):
        for item in data:
            if isinstance(item, dict) and item.get("id"):
                models.append(str(item["id"]))
    return True, models, f"ok ({len(models)} models)"


class PreferencesStore:
    """Persist lightweight TUI preferences (`prefs.json`) in `config_dir`."""

    def __init__(self, path: Path) -> None:
        self.path = path

    def load(self) -> Dict[str, Any]:
        if not self.path.is_file():
            return {}
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
        return raw if isinstance(raw, dict) else {}

    def save(self, prefs: Dict[str, Any]) -> None:
        _atomic_write_json(self.path, prefs, sort_keys=True)

    def get_theme(self) -> Optional[str]:
        val = self.load().get("theme")
        return str(val) if isinstance(val, str) and val.strip() else None

    def set_theme(self, theme_name: str) -> None:
        prefs = self.load()
        prefs["theme"] = theme_name
        self.save(prefs)

    def get_last_draft(self) -> Optional[Dict[str, Any]]:
        val = self.load().get("last_draft")
        return dict(val) if isinstance(val, dict) else None

    def set_last_draft(self, draft: Dict[str, Any]) -> None:
        prefs = self.load()
        prefs["last_draft"] = dict(draft)
        self.save(prefs)


class ConfigStore:
    """Persist named reusable run presets (`configs.json`) in `config_dir`."""

    def __init__(self, path: Path) -> None:
        self.path = path

    def load(self) -> List[SavedConfig]:
        if not self.path.is_file():
            return []
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return []
        if not isinstance(raw, list):
            return []
        out: List[SavedConfig] = []
        for item in raw:
            if not isinstance(item, dict):
                continue
            name = str(item.get("name") or "").strip()
            spec = item.get("spec")
            if not name or not isinstance(spec, dict):
                continue
            out.append(SavedConfig(name=name, spec=dict(spec)))
        return out

    def save(self, configs: Sequence[SavedConfig]) -> None:
        payload = [asdict(cfg) for cfg in configs]
        _atomic_write_json(self.path, payload)

    def upsert(self, config: SavedConfig) -> List[SavedConfig]:
        items = [c for c in self.load() if c.name != config.name]
        items.append(config)
        items.sort(key=lambda c: c.name.lower())
        self.save(items)
        return items

    def remove(self, name: str) -> List[SavedConfig]:
        items = [c for c in self.load() if c.name != name]
        self.save(items)
        return items


def spec_dict_from_run(run: RunRecord) -> Dict[str, Any]:
    """Extract a `JobSpec`-compatible dict from canonical run artifacts."""
    meta = run.metadata if isinstance(run.metadata, dict) else {}
    raw_args = meta.get("args")
    args: Dict[str, Any] = raw_args if isinstance(raw_args, dict) else {}
    summary = run.summary if isinstance(run.summary, dict) else {}
    mode_map = {
        "evals": "evals",
        "golden": "golden",
        "perf": "performance",
        "performance": "performance",
        "quality": "quality",
        "specdec": "specdec",
    }
    mode = mode_map.get(run.mode.lower(), "evals")

    # Prefer full model IDs from canonical `model_metadata` over short names
    full_models: List[str] = []
    tokenizer_from_meta: Optional[str] = None
    model_meta = meta.get("model_metadata")
    if isinstance(model_meta, list):
        for entry in model_meta:
            if not isinstance(entry, dict):
                continue
            mid = entry.get("id") or entry.get("name")
            if mid and str(mid) not in full_models:
                full_models.append(str(mid))
            if tokenizer_from_meta is None:
                origin = entry.get("metadata_origin")
                if origin and (
                    entry.get("metadata_source") == "tokenizer"
                    or str(origin) != str(mid)
                ):
                    tokenizer_from_meta = str(origin)

    out: Dict[str, Any] = {
        "mode": mode,
        "models": full_models or list(run.models),
    }
    if tokenizer_from_meta:
        out["tokenizer"] = tokenizer_from_meta

    # Extract parsers from canonical `serve_settings`
    serve = meta.get("serve_settings")
    if isinstance(serve, dict):
        if serve.get("tool_call_parser"):
            out["tool_call_parser"] = str(serve["tool_call_parser"])
        if serve.get("reasoning_parser"):
            out["reasoning_parser"] = str(serve["reasoning_parser"])

    # Extract `run_shape` from canonical `summary.json` entries
    shape: Dict[str, Any] = {}
    for bucket_key in ("models", "failures"):
        bucket = summary.get(bucket_key)
        if isinstance(bucket, list):
            for entry in bucket:
                if isinstance(entry, dict) and isinstance(
                    entry.get("run_shape"), dict
                ):
                    shape = entry["run_shape"]
                    break
        if shape:
            break
    if shape:
        if shape.get("eval_limit") is not None:
            out["eval_limit"] = shape["eval_limit"]
        if shape.get("max_output_tokens") is not None:
            out["max_output_tokens"] = shape["max_output_tokens"]
        if shape.get("temperature") is not None:
            out["temperature"] = shape["temperature"]
        if shape.get("thinking") is not None:
            out["eval_thinking"] = bool(shape["thinking"])

    for key in (
        "remote_endpoint",
        "tokenizer",
        "eval_limit",
        "eval_concurrency",
        "sandboxes",
        "max_output_tokens",
        "temperature",
        "eval_thinking",
        "skip_existing",
        "num_gpus",
        "tensor_parallel",
        "tool_call_parser",
        "reasoning_parser",
        "golden_track",
        "preset",
        "dataset",
        "serving_only",
        "text_only",
        "no_stress_test",
        "specdec_algorithm",
        "draft_model",
    ):
        val = args.get(key)
        if val is None:
            val = meta.get(key)
        if val is not None:
            out[key] = val

    evals = args.get("evals") or meta.get("evals")
    if isinstance(evals, list) and evals:
        out["evals"] = [str(e) for e in evals]
    elif mode == "evals":
        suites = [
            s.suite
            for s in run.scores
            if s.suite and not s.suite.startswith("serving:")
        ]
        if suites:
            out["evals"] = list(dict.fromkeys(suites))

    return out


def _fmt_md_score(val: Optional[float], metric_label: str) -> str:
    if val is None:
        return "-"
    if metric_label in ("tok/s", "ms"):
        return f"{val:.1f} {metric_label}"
    return f"{val:.1f}%"


def format_run_markdown(run: RunRecord) -> str:
    """Format a single `RunRecord` as a GitHub-flavored Markdown table."""
    models = ", ".join(run.models) or "-"
    lines = [
        f"### gBench Run `{run.run_id}` ({run.mode} · {run.status})",
        f"- **Models**: {models}",
        f"- **Configs**: {run.successful_configs} ok / "
        f"{run.failed_configs} failed (total {run.total_configs})",
        "",
        "| Suite | Model | Score | Correct/N | Status | Time (s) |",
        "| --- | --- | ---: | ---: | --- | ---: |",
    ]
    for item in run.scores:
        score_s = _fmt_md_score(item.score, item.metric_label)
        qn = (
            f"{item.correct}/{item.questions}"
            if item.questions is not None and item.correct is not None
            else "-"
        )
        dur = f"{item.duration_s:.1f}" if item.duration_s is not None else "-"
        lines.append(
            f"| `{item.suite}` | {item.model or '-'} | {score_s} | "
            f"{qn} | {item.status} | {dur} |"
        )
    return "\n".join(lines) + "\n"


def format_compare_markdown(
    runs: Sequence[RunRecord],
    rows: Sequence[ComparisonRow],
    stat_map: Optional[Mapping[Any, Dict[str, Any]]] = None,
) -> str:
    """Format a side-by-side comparison as a Markdown table."""
    has_delta = len(runs) == 2
    has_stat = has_delta and bool(stat_map)
    has_models = any(r.model for r in rows)
    header = ["Suite"]
    align = ["---"]
    if has_models:
        header.append("Model")
        align.append("---")
    header.extend(["Metric", *[f"`{r.run_id}`" for r in runs]])
    align.extend(["---", *["---:" for _ in runs]])
    if has_delta:
        header.append("Delta")
        align.append("---:")
    if has_stat:
        header.append("Verdict (Holm)")
        align.append("---")

    lines = [
        "### gBench Comparison: "
        + " vs ".join(f"`{r.run_id}`" for r in runs),
        "",
        "| " + " | ".join(header) + " |",
        "| " + " | ".join(align) + " |",
    ]
    for row in rows:
        cells = [f"`{row.suite}`"]
        if has_models:
            m_label = (
                f"{row.model} ({row.format})"
                if row.model and row.format
                else (row.model or "-")
            )
            cells.append(m_label)
        cells.append(row.metric_label)
        for r in runs:
            cells.append(
                _fmt_md_score(row.scores.get(r.run_id), row.metric_label)
            )
        if has_delta:
            cells.append(
                f"{row.delta:+.1f}" if row.delta is not None else "-"
            )
        if has_stat and stat_map is not None:
            entry = lookup_stat_entry(stat_map, row)
            if not entry:
                cells.append("-")
            elif not entry.get("comparable", True):
                cells.append("refused")
            else:
                verdict = str(entry.get("verdict") or "no clear difference")
                p_val = entry.get("p_holm")
                p_txt = (
                    f" (p={p_val:.3f})"
                    if isinstance(p_val, (int, float))
                    else ""
                )
                cells.append(f"{verdict}{p_txt}")
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def load_run_failure_summaries(
    results_dir: Path,
    run_id: str,
    *,
    limit: int = 2,
) -> List[str]:
    """Read concise failure lines from `<run_id>/summary.json`."""
    try:
        clean_id = validate_run_id(run_id)
        summary_path = safe_resolve_under(
            results_dir, clean_id, "summary.json"
        )
    except ValueError:
        return []
    if not summary_path.is_file():
        return []
    try:
        data = json.loads(summary_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    failures = data.get("failures")
    if not isinstance(failures, list):
        return []
    out: List[str] = []
    for entry in failures[:limit]:
        if not isinstance(entry, dict):
            continue
        name = str(
            entry.get("eval_name")
            or entry.get("benchmark_type")
            or entry.get("suite")
            or "config"
        )
        err = str(entry.get("error") or "").strip().splitlines()
        first = err[0] if err else str(entry.get("failure_kind") or "failed")
        if len(first) > 120:
            first = first[:117] + "..."
        out.append(f"{name}: {first}")
    if len(failures) > limit:
        out.append(f"(+{len(failures) - limit} more failure(s) in Results)")
    return out
