# Changelog

Notable changes to `gbench` are recorded here. This project uses
[Semantic Versioning](https://semver.org/) and publishes release notes on the
[GitHub Releases](https://github.com/google-deepmind/gbench/releases) page.

## [Unreleased]

### Added

- Optional Textual terminal UI (`gbench[tui]`, console scripts `gbench-tui` and `gbt`) sharing
  `JobSpec`, `QueueManager`, and SQLite state with `gbench-web` (#230).
- Six new built-in evaluation suites: `ifbench` (Ai2 58-constraint instruction following, Pillar 1,
  #216), `loft_retrieval` (all 13 LOFT text-retrieval datasets, named-only Pillar 4, #303), `mtob`
  (Machine Translation from One Book, Pillar 4, #300), `webarena_verified` (audited WebArena in
  BrowserGym/AgentLab, named-only Pillar 5, #308), `mathvision` (3,040 visual competition math
  problems in `gbench-mathvision:96ba5622`, Pillar 6, #298), and `covost2` (CoVoST 2 speech
  translation into English, named-only Pillar 9, #296).
- Offline `--rescore-only` mode to replay and rescore saved sample journals without starting or
  contacting a model server, including read-only journal archive replay (#250, #323, #324).
- Web UI managed-compute `num_servers` (`Servers`) input, required eval-concurrency indicators,
  `LogViewer` `[prefix]` filter pills, SSE keepalive and `Last-Event-ID` auto-reconnect, and
  non-TTY evaluation progress reporting (#248, #311, #328).
- Shard-merging (`merge_shards`) support for `librispeech_asr`, `fleurs_asr`, `spoken_squad`,
  `calendar_clarification`, and 5 additional suites (#252, #290, #333).

### Changed

- Start evaluation requests in dataset sample order (#301), apply `--eval-limit` within each shard
  for `custom_jsonl` (#279), bound active `--parallel-suites` admission by the pool concurrency
  budget (#287), and gather fixed-length ITL bootstrap blocks by row (#314).
- Updated `mmau` to score the benchmark's current version (#292), `aime` and `hmmt` to use
  MathArena's corrected problems (#289), and `officeqa_pro` to support filename search and report
  truncated results (#239).
- Computed stress-test chi-square and t quantiles without `scipy` (#244), added `sse_framing` to
  `METHODOLOGY_COMPONENTS` across `serving`, `stress`, and `specdec` (#340), and improved
  graded-score statistical power in `gbench --compare` (#309).

### Fixed

- Streaming, performance, and endpoint handling: multiline SSE event framing across `serving`,
  `stress`, and `specdec` (#340), preserving multimodal input-length workloads end-to-end in the
  throughput runner and Web UI progress (#334), transient HTTP retries in evals (#330),
  high-concurrency SpecDec fixes and single-counted progress (#243, #331), bare-array `/v1/models`
  listings (#257), `--max-model-len` fallback when remote endpoints omit their context window
  (#288), connect-timeout multimodal probe handling (#265), and preserving outcomes from failed
  multimodal serving iterations (#253).
- Eval runner and suite scoring: fixed `base_attempts(kwargs)` calls across 12 suites and enforced
  keyword-only boolean arguments (#338), empty-shard handling in base-model suites (#332), BPE
  boundary merges in `TokenEncoder.pair` and `score_multiple_choice` (#305), closing unexecuted
  `tool_calls` before forced-final turns at `round_cap` (#304), pre-resample audio filtering
  (#291), `lambada_openai` output-budget exemption (#269), UTF-8 BOM handling in `custom_jsonl`
  (#273), OJBench/OmniDocBench scoring hardening (#250), and suite-specific fixes in `api_bank`
  (#325), `gaia` (#321), `calendar_clarification` (#320), `screenspot` (#319), `biomysterybench`
  (#317), `amc_aime` (#281), and `terminal_bench` (#255).
- Cross-platform and Docker: macOS Docker suite support via `host.docker.internal` and VM socket
  group detection (#251), macOS Seatbelt isolation for `acebench`'s BinOp evaluator (#294), arm64
  Ubuntu snapshot apt pinning (#293), Docker pool subnet counting in `--calibrate` (#259), and
  Windows local tokenizer loading (#263) plus Windows test-suite portability fixes (#247, #276).
- Compare, merge, CLI, MCP, and doctor: refused `--compare` verdicts when neither run identifies a
  lost sample (#242), clustered multilingual questions and shared Perception Test videos (#286,
  #318), applied scored-only Holm checks across all suites (#284), rejected shard merges with
  missing traces (#245), retained source files on repeated-suite merges (#246), allowed merging when
  one gBench commit is unknown (#249), rendered score-only categories and excluded unscored suites
  from subtotals (#278, #283), refused empty eval selections (#313), preserved withheld stress-rate
  reasons and partial provenance in `gbench-mcp` (#240, #326), and checked version constraints and
  older Python versions in `gbench --doctor` (#271).
- Web UI: displayed `PASS` / `FAIL` / `NOT SCORED` badges on sample traces (#336), required
  complete scaffold coverage and distinct runs in Compare (#335), compared throughput runs length
  by length (#329), settled GCS sync status when jobs end without a sync (#267), reordered queued
  jobs in execution order (#285), listed reused suites by name and counted every `ERROR` line in
  log telemetry (#275, #310), drained queued log lines on replay completion (#254), skipped
  oversized sibling files during trace lookup (#261), resolved CSS layout and contrast issues
  (#238), and updated frontend security dependencies (`minimatch`, `js-yaml`) (#315, #327).

## [v0.8.0] - 2026-12-26

- Launched the searchable MkDocs Material documentation site on GitHub Pages
  (`https://google-deepmind.github.io/gbench/`) with light/dark theme support, compact Mermaid
  architecture diagrams, direct setup-guide links on every suite row, and standardized `gBench`
  prose casing.
- Added new eval suites: `bbeh` (BIG-Bench Extra Hard, Pillar 1), `facts_grounding` (FACTS
  Grounding v2, Pillar 4), `perception_test` (video multiple-choice, named-only Pillar 6), and
  `truthfulqa_mc` (TruthfulQA MC1 and MC2 by log-probability, named-only Pillar 8).
- Added `gbench --doctor` read-only environment diagnostics, `gbench --compare` paired run
  comparison (finite-sample bounded-mean inference for graded scores, merged-run comparison
  when per-shard scaffold IDs match, and `[model_short, format]` labels on repeated suite
  rows), `--resume-samples`, 95% Wilson score intervals in the run summary and
  `eval_summary.csv` (guarded with `math.isfinite`), opt-in `"answer_from": "final"` and
  inclusive `"tolerance"` on `custom_jsonl` numeric rows, the read-only MCP server
  (`gbench[mcp]`), a standalone MLflow Tracking serving exporter (`examples/mlflow_export/`),
  failed-run format labels in Web Compare, and client-only CLI image `deploy/Dockerfile.cli`.
- Switched `truthfulqa` to the authors' two-option `TruthfulQA.csv` (790 questions) and
  reconciled upstream prompts, labels, and graders across `air_bench_2024`, `bbh`, `bbq`,
  `darkbench`, `harmbench`, `humaneval_base` (pre-read tests and stdin result token),
  `injecagent`, `librispeech_asr`, `mbpp_base`, `mm_safetybench`, `mmau`, `multijail`,
  `or_bench`, `sycophancy_eval`, and perplexity suites (`wikitext`, `paloma`,
  `long_context_ppl`).
- Expanded shard merging (`gbench --merge`): added `merge_shards` (`merge_and_finish`) for 14
  non-count suites (`arc_agi`, `arc_agi_2`, `causalbench`, `cruxeval`, `docvqa`, `graphwalks`,
  `i18n_translate`, `infographicvqa`, `lab_bench`, `mmmu_pro`, `mrcr`, `nexusraven_api_eval`,
  `seal_tools`, `textvqa`), fixed empty-shard and distinct-endpoint merging, rejected
  out-of-range shard labels and unreadable `metadata.json` files before combining shards, and
  rejected colliding output filenames before creating the output directory.
- Hardened networking, sandboxing, and runners: shared `base.download` retries across all 19
  pinned-file suites, `base.endpoint_api_key` forwarding on suites with direct connections,
  `EndpointRelay` progress-clock timing fix, RHEL 9 bubblewrap 0.4.1 compatibility for
  `acebench` and `nestful`, complete `GEMINI_SUITES` preflight coverage, HTTP 200 mid-stream
  failure detection, SpecDec per-point `cache_salt` isolation, non-finite ITL histogram
  rejection, split-only Parquet downloads (`load_hub_parquet`), line-by-line LiveCodeBench
  loading, batched `in_flight_at` lookups in `perf_sweep`, and Windows path fixes in ToolBench
  tests.
- Hardened CI and repo tooling: Node 24 SHA-pinned actions, `persist-credentials: false`,
  `concurrency`, `timeout-minutes`, `fast-checks`, `uv.lock`-constrained PR installs, cached
  upstream test-file seeding, weekly unpinned dependency checks, AI authorship check in
  `leak-gate.yml`, security-only `.github/dependabot.yml` excluding `docker/**` and
  `gbench/docker/**`, and split `CANONICAL_SYNC` into per-suite JSON manifests under
  `gbench/runners/eval_suites/canonical_sync_manifests/`.

## [v0.7.1] - 2026-12-15

See the [v0.7.1 release notes](https://github.com/google-deepmind/gbench/releases/tag/v0.7.1)
and earlier entries on the
[GitHub Releases](https://github.com/google-deepmind/gbench/releases) page.
