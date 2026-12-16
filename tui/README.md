# gbench tui: developer README

The source of `gbench tui`, gBench's terminal UI and agent CLI: a Node 24 / TypeScript program
bundled into one file, [`../gbench/tui/dist/gbtui.mjs`](../gbench/tui/dist), that ships in the
wheel. Users install it with `pip install "gbench[tui]"` and run `gbench tui`; their guide is
[`docs/tui.md`](../docs/tui.md).

## Develop

```console
$ npm ci                  # from tui/ (or npm --prefix tui ci from the repo root)
$ node src/main.ts        # Node 24 runs the TypeScript directly
$ npm test                # unit, screens, e2e (scripted fake gbench), contract (real gbench)
$ npm run test:fast       # unit + screens, ~1 s
$ npm run check           # typecheck + every test
$ npm run bundle          # rebuild ../gbench/tui/dist/gbtui.mjs, the file `gbench tui` runs (commit it)
```

`node src/main.ts` drives the `gbench` on your `PATH` (an editable install of this checkout:
`pip install -e ".[tui]"`) and the Python in its shebang. `gbench tui` sets both explicitly:
the launcher, [`gbench/tui/__init__.py`](../gbench/tui/__init__.py), runs the bundle with the
Node of `nodejs-wheel-binaries` and sets `GBTUI_GBENCH` (the `gbench` next to its Python) and
`GBTUI_PYTHON` (that Python).

`npm run bundle` regenerates [`src/assets.ts`](src/assets.ts) first
([`scripts/gen-assets.ts`](scripts/gen-assets.ts)): the version, the docs page's images, and each suite's opening paragraph and scoring rule from [`docs/evals`](../docs/evals). A change
to those notes needs a rebuild, like a change to `src/`.

Layout:

- [`src/gbench/`](src/gbench) is the only code that knows gBench: locating it, its catalog,
  the argv it accepts, its progress lines and result files.
- [`src/hfmem/`](src/hfmem) is the only code that knows hf-mem.
- [`src/core/`](src/core) holds the runner, jobs, this machine's probe, image provisioning,
  results, comparison and SQLite.
- [`src/cli/`](src/cli) is the agent CLI, [`src/ui/`](src/ui) the TUI.
- [`src/core/agent.ts`](src/core/agent.ts) holds what the person lets agents do (Settings >
  Agents); `plan`, `run`, `provision`, `endpoint add` and `export` apply it to agent-origin
  calls.

gBench runs where the TUI runs. The TUI never picks a runtime or creates a sandbox; it says
what this machine lacks for the suites picked ([`src/core/machine.ts`](src/core/machine.ts),
[`src/core/requirements.ts`](src/core/requirements.ts)) and gBench's preflight decides.

## What the TUI reads from gBench

- **Its catalog**: `python -m gbench.tui.catalog` ([`gbench/tui/catalog.py`](../gbench/tui/catalog.py))
  prints the flags of gBench's argparse parser, the pillars, every suite (provenance, tools,
  pillar, class, amd64-only images) and the Golden Set tasks, as JSON with a schema number.
  The TUI caches it per gBench install. What each suite needs from the machine is kept there,
  next to the suites; [`tests/test_tui_catalog.py`](../tests/test_tui_catalog.py) checks it.
- **Its preflight**: `gbench.smoke.check_suite`, run with gBench's Python, names the missing
  grader images and their exact `docker build`.
- **Its CLI and result files**, through the contract below.

### The TUI keeps gBench's contract

gBench publishes its contract in its repository: [`docs/cli-reference.md`](../docs/cli-reference.md)
(flags), [`docs/results.md`](../docs/results.md) (results layout, fields, provenance, exit
codes), [`docs/scaffold-versioning.md`](../docs/scaffold-versioning.md) (the Scaffold Contract)
and [`docs/environment-variables.md`](../docs/environment-variables.md). The TUI depends on
gBench only through that contract and the catalog module, and [`test/contract`](test/contract)
checks it in two layers, with an isolated config and a scripted OpenAI-compatible server
instead of a model.

**1. Against the documents** ([`docs.test.ts`](test/contract/docs.test.ts)), read from this
checkout (or `GBENCH_SRC`):

| Checked | Against |
|---|---|
| every flag the TUI passes exists, with the documented type (bare flag, one value, list) | `cli-reference.md` |
| exit codes are exactly 0 / 1 / 2 with the documented meaning, and the TUI maps them that way (`[INFRA REQUIRED]` is a harness error) | `results.md` |
| the files the TUI reads are in the documented layout, and the provenance fields it shows are documented | `results.md` |
| the Scaffold Contract version is the one the TUI compares runs under (`SCAFFOLD_CONTRACT` in [`src/core/compare.ts`](src/core/compare.ts)) | `scaffold-versioning.md`, `gbench/core/scaffold.py` |
| `GBENCH_SANDBOX=required` is a documented value; the web auth token is the documented one | `environment-variables.md` |

**2. Against gBench's behaviour** ([`cli.test.ts`](test/contract/cli.test.ts),
[`live.test.ts`](test/contract/live.test.ts)). `gbench tui ... --json` runs as a process and
drives the real `gbench`:

| | |
|---|---|
| `plan` | gBench accepts every command and mode the TUI builds (`--dry-run`) |
| catalog | `python -m gbench.tui.catalog` loads, every flag the TUI emits is in it |
| `run` | a real gsm8k run finishes; its `eval_*.json` carries every field `results.md` promises; `metadata.json` has each condition's scaffold and subject ids |
| exit codes | a failing Golden Set exits **1** (`verdict_failed`); a suite without its grader image exits **2** (`harness_error`) |
| `show` / `events` | the run folder reads back whole; gBench's log lines became run and suite events |
| `provision` | gBench's preflight still names each missing grader image and its exact `docker build` |

[`.github/workflows/tui.yml`](../.github/workflows/tui.yml) runs on every push and PR that
touches `tui/`, the bundle, the suites, their notes or the documents above: typecheck, all
tests, the bundle freshness check, and the contract against **this checkout's** gBench
(installed with `pip install -e ".[tui]"`), so a change to gBench's contract and the TUI that
follows it land in the same commit. In CI the contract tests can't be skipped.

The other tests use a scripted fake gBench ([`test/fake/gbench`](test/fake/gbench)) and its
Python ([`test/fake/python`](test/fake/python)), which answers the catalog module with a
recorded catalog ([`test/fixtures/gbench-0.6.0/catalog.json`](test/fixtures/gbench-0.6.0/catalog.json);
re-record it with `python -m gbench.tui.catalog`).

## Brand and logo

The name the TUI shows (gBench, Google DeepMind) and its logo live in one file,
[`src/ui/theme/brand.ts`](src/ui/theme/brand.ts). The logo is a slot: `LOGO_MARK` (one
cell, header) and `LOGO_ART` (intro) are a neutral placeholder until gBench's maintainers
provide the approved Google DeepMind asset. Replace them there, keep `LOGO_ART`'s lines
the same width, set `LOGO_PLACEHOLDER` to `false`, and run `npm run bundle`. Nothing else
draws the logo. The default theme, `gdm` (Google DeepMind), is in
[`src/ui/theme/palettes.ts`](src/ui/theme/palettes.ts).

## License

Apache-2.0
