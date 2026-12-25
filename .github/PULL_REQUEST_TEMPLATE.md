## Summary

<!-- Briefly describe what this PR changes and why. -->

Fixes #

## Type of Change

- [ ] Bug fix
- [ ] New feature or eval suite
- [ ] Documentation or Web UI update
- [ ] Refactor or CI / tooling improvement

## Verification

<!-- List the tests, linters, or live model runs you executed. -->

- [ ] Targeted unit tests: `pytest ...`
- [ ] Live endpoint or GPU run (required for new eval suites, runners, or serving changes)

## Checklist

- [ ] Google CLA signed (`cla/google`)
- [ ] `python -m ruff check --select F821 gbench/`, scoped `ruff` check (see `CONTRIBUTING.md`), and `bash scripts/check_no_leaks.sh` pass
- [ ] If adding or modifying eval suites: `python gbench/runners/eval_suites/canonical_sync.py --check` and `--check-bump --base main` pass, and upstream dataset license/pin metadata is documented
- [ ] If adding or changing CLI flags: `docs/cli-reference.md` is updated
- [ ] If modifying `web/src/`: `npm --prefix web run lint && npm --prefix web run build` was run and `gbench/web/static/` is committed
- [ ] If changing dependencies in `pyproject.toml`: `UV_NO_CONFIG=1 uv lock --default-index https://pypi.org/simple` was run and `uv.lock` is committed
- [ ] `Co-authored-by:` trailers (if any) credit only human code authors, not AI tools or issue reporters
