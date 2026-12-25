# Changelog

Notable changes to `gbench` are recorded here. This project uses
[Semantic Versioning](https://semver.org/) and publishes release notes on the
[GitHub Releases](https://github.com/google-deepmind/gbench/releases) page.

## [Unreleased]

- Added `gbench --doctor` read-only environment diagnostics, `gbench --compare` paired run
  comparison, `--resume-samples`, and the read-only MCP server (`gbench[mcp]`).
- Added `facts_grounding` (FACTS Grounding v2) in Pillar 4, client-only CLI image
  `deploy/Dockerfile.cli`, and 95% Wilson score intervals in the run summary and
  `eval_summary.csv`.
- Reconciled upstream prompts, labels, and graders across `air_bench_2024`, `bbh`, `bbq`,
  `darkbench`, `harmbench`, `humaneval_base`, `injecagent`, `librispeech_asr`, `mbpp_base`,
  `mm_safetybench`, `mmau`, `multijail`, `or_bench`, `sycophancy_eval`, `truthfulqa`, and
  perplexity suites (`wikitext`, `paloma`, `long_context_ppl`).
- Hardened serving, stress, and specdec runners (HTTP 200 mid-stream failure detection,
  SpecDec per-point `cache_salt` isolation, non-finite ITL histogram rejection) and added
  split-only Parquet downloads (`load_hub_parquet`) plus line-by-line LiveCodeBench loading.
- Hardened GitHub Actions workflows (Node 24 pinned actions, `persist-credentials: false`,
  `concurrency`, `timeout-minutes`, `fast-checks`, `uv.lock`-constrained PR installs,
  cached upstream test-file seeding, and weekly unpinned dependency checks).

## [v0.7.1] - 2026-12-15

See the [v0.7.1 release notes](https://github.com/google-deepmind/gbench/releases/tag/v0.7.1)
and earlier entries on the
[GitHub Releases](https://github.com/google-deepmind/gbench/releases) page.
