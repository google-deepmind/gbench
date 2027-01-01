# AGENTS.md

Instructions for contributors and coding agents working in `google-deepmind/gbench`.
The source code in this checkout is authoritative when docs and code disagree.
For selecting or comparing benchmarks (without editing code), also see
`.agents/skills/gbench-benchmark-selection/SKILL.md`.

## Repository layout

- `gbench/cli.py`: CLI entry point. Flags are flat top-level options (no subparsers).
  The output directory flag is `--results-dir` (not `--output-dir`).
- `gbench/runners/eval_suites/`: built-in suites with no vendored upstream code, plus
  shared helpers (`base.py`, `canonical_sync.py`, `dataset_utils.py`, `loglikelihood_common.py`,
  `audio_common.py`, `licenses.py`).
- `gbench/third_party/eval_suites/`: built-in suites carrying vendored upstream prompts or
  code (auto-imported via `gbench/runners/eval_suites/__init__.py`). Third-party vendored
  libraries live under `gbench/third_party/_*_vendor/` with their `LICENSE` file and a
  matching `NOTICE` entry.
- `gbench/runners/`: serving, throughput, stress, specdec, golden, and quality runners.
- `gbench/analysis/perf_method.py`: methodology versioning (`METHODOLOGY_COMPONENTS`) and
  pure math helpers for serving, stress, and specdec.
- `gbench/core/scaffold.py`: `scaffold_id` and `subject_id` construction.
- `gbench/web/`, `web/`, and `gbench/web/static/`: Web UI backend (`gbench-web`) and React
  frontend. The built bundle in `gbench/web/static/` is committed to git so users do not need
  Node.js to install `gbench[web]`.
- `gbench/tui/`: optional Textual terminal UI (`gbench-tui` / `gbt`, `gbench[tui]`).
- `gbench/mcp_server/`: read-only MCP server (`gbench-mcp`, `gbench[mcp]`).
- `deploy/`: `Dockerfile` (`gbench-web`) and `Dockerfile.cli` (client-only CLI). Per-suite
  eval harness Dockerfiles live in both `gbench/docker/` and top-level `docker/`.
- `docs/`: user documentation and per-suite guides under `docs/evals/`.

## Key invariants

- **Suite counts live in one place:** exact numeric counts (`--evals all`, named-only, total)
  belong in `docs/eval-suites.md` only. Do not duplicate hardcoded counts into `README.md`,
  `docs/RESOURCES.md`, `docs/THIRD_PARTY_DATASETS.md`, `docs/smoke.md`, `docs/web-ui.md`, or
  unit tests.
- **Canonical sync gate:** every change to an eval suite or shared eval helper requires
  either bumping its `synced` anchor (when verdicts can change; per-suite manifests live in
  `gbench/runners/eval_suites/canonical_sync_manifests/<suite>.json`) or recording a
  `VERDICT_PRESERVING` entry in `gbench/runners/eval_suites/canonical_sync.py`, then running:
  ```bash
  python gbench/runners/eval_suites/canonical_sync.py --refresh-code-fp
  python gbench/runners/eval_suites/canonical_sync.py --check
  python gbench/runners/eval_suites/canonical_sync.py --check-bump --base main
  ```
- **Performance methodology gate:** bump the matching key in `METHODOLOGY_COMPONENTS`
  (`gbench/analysis/perf_method.py`) whenever a change alters a reported performance number
  or pass/fail decision, so `scaffold_id` moves and incompatible runs are not compared.
- **Honest comparability and fail-closed errors:** never fabricate a score or report a
  `skipped` status when a prerequisite, API key, or sandbox is missing; fail closed with
  `infra_required`. Set `leaderboard_comparable` to `False` with a clear reason whenever the
  prompt, judge, split, or sampling differs from upstream.
- **Documented eval commands:** every `gbench --evals ...` command in `docs/`, `README.md`,
  and `examples/` must include `--max-output-tokens` unless it passes `--help`, `--dry-run`,
  `--list`, `--merge`, or `--doctor` (enforced by `tests/test_markdown_links.py`).
- **Plain ASCII and writing style:** use plain ASCII punctuation in docs, comments,
  docstrings, and printed strings (no em dashes, en dashes, or curly quotes; vendored
  upstream code is left as upstream wrote it). See `CONTRIBUTING.md` section 4.
- **Apache 2.0 headers:** all new Python, shell, Docker, and JavaScript files must include
  the standard Apache 2.0 Google LLC header.
- **Dependencies:** keep core dependencies minimal. After editing `pyproject.toml`, run:
  ```bash
  UV_NO_CONFIG=1 uv lock --default-index https://pypi.org/simple
  ```
  and commit `uv.lock`.
- **GitHub Actions workflows:** pin every `uses:` action to a full 40-character commit SHA,
  keep `permissions` read-only (`contents: read` or `{}`), set `persist-credentials: false`
  on `actions/checkout`, set `timeout-minutes` (1 to 60) and `concurrency` (cancelling only
  `pull_request` runs), and pass `${{ ... }}` values through `env:` rather than inline in
  `run:` or `with.script` (enforced by `tests/test_dependency_policy.py`).

## Verification commands

Run before opening or updating a pull request:

```bash
python -m ruff check --select F821 gbench/
python -m ruff check --exclude gbench/third_party --select F,E9,E71,E72,W605 --ignore F401,F541,F841 gbench/
bash scripts/check_no_leaks.sh
python scripts/check_golden_changelog.py --base main
pytest -q tests/test_markdown_links.py tests/test_dependency_policy.py
```

For safe read-only CLI inspection (no plugins loaded, no network):
`gbench --help`, `gbench --list evals`, `gbench --list pillars`, `gbench --list golden`,
`gbench --eval-provenance`, and `gbench --doctor`.
