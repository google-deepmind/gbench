# Terminal UI and agent CLI (`gbench tui`)

`gbench tui` is gBench's terminal UI and a CLI for coding agents. Point it at any
OpenAI-compatible endpoint and pick suites. It runs the gBench it was installed with, on the
same machine, builds the images the suites need (after you say yes), and shows every run live.
Agents drive the same runs through a versioned `--json` contract. It only uses gBench's public
CLI and reads its result files, so the scores are gBench's own, with their provenance.

[Back to the README](../README.md)

- [Install](#install)
- [Quick start](#quick-start)
- [Where it runs](#where-it-runs)
- [Philosophy](#philosophy)
- [For agents](#for-agents): the CLI and what agents may do
- [Export: JSONL or Parquet](#export-jsonl-or-parquet)
- [Uninstall](#uninstall)
- [Developing the TUI](#developing-the-tui)

## Install

```bash
pip install "gbench[tui]"
gbench tui                  # or: gbench --tui
```

Many suites score with packages from gBench's `evals` extra (pycocoevalcap, tree-sitter,
google-genai, h5py...); gBench's preflight names the one a suite lacks. Install both with
`pip install "gbench[tui,evals]"`. On Linux arm64 (a Docker Sandboxes microVM on Apple
Silicon) the `evals` extra does not resolve: `tree-sitter-python==0.21.0` has no arm64 wheel.
Install the rest of it and leave gorilla_apibench, the suite that needs tree-sitter, out.

The `tui` extra adds one package, `nodejs-wheel-binaries`, which ships the Node.js 24 runtime
the TUI runs on. You don't need to install Node, npm or uv. The TUI is a single prebuilt file
that comes with the package (`gbench/tui/dist/gbtui.mjs`). Without the extra, `gbench tui`
uses a `node` 24 or later from your `PATH`. If it finds none, it exits 2 with the install
hint. It runs on macOS and Linux; on Windows, use WSL.

The TUI drives the `gbench` from the same installation (the `gbench` script next to the
Python that runs `gbench tui`), so the TUI and gBench always come from the same commit. Every
argument after `tui` is passed to the TUI: `gbench tui context --json`,
`gbench tui run --evals gsm8k --max-output-tokens 2048`. `gbench tui --help` lists every command.

## Quick start

```bash
gbench tui                                                    # Home: New run, Live Run, Results...
gbench tui endpoint add --url http://localhost:11434 --model lfm3:1.7b-nvfp4
gbench tui run --evals gsm8k --eval-limit 20 --max-output-tokens 2048
```

Or ask your coding agent to benchmark a model, and watch it in Live Run (`2`).
`gbench tui docs` opens the full guide in your browser, offline.

What it does:

- **Any OpenAI-compatible endpoint.** `gbench tui endpoint add` detects Ollama, LM Studio,
  llama.cpp, vLLM, SGLang and others. It finds the Hugging Face tokenizer gBench needs by
  fingerprinting the served model. `gbench tui endpoint discover` lists the servers running on
  this machine.
- **API keys from `OPENAI_API_KEY`.** Start it as `OPENAI_API_KEY=<key> gbench tui` for a
  server that wants a key (oMLX, a vLLM started with `--api-key`, a hosted API). When an
  endpoint answers 401 without a key, the TUI retries with `Bearer $OPENAI_API_KEY` and, if
  that works, remembers that this endpoint uses it. Only those endpoints ever receive the
  key, in the TUI and in runs. The key itself is never written to the config: a different
  variable per endpoint is `--api-key-env NAME`.
- **Every suite, explained.** The Suites screen (`7`) and `gbench tui suites --explain <suite>`
  show what each suite measures and how it is scored, from its notes in
  [`docs/evals`](evals/), and what it needs from this machine. `gbench tui run --pillar coding`
  runs a whole pillar.
- **Grader images on demand.** Some suites grade inside local images that gBench builds but
  never pulls (aime, cyberseceval, the SWE-bench family...). The TUI checks for them before the
  run and builds them in this machine's Docker, but only after you say yes.
- **Reasoning budget.** An endpoint adapter caps thinking tokens and appends an end message.
- **Agentic.** New run's Pillar > `agentic` runs the Tool Use & Agentic Workflows suites
  (`gbench tui run --pillar agentic`), and What > `quality` is gBench's agentic quality
  (`--quality-only`: GemmaClaw's agent scenarios; Scenarios picks ids, `--scenarios` in the CLI).
- **Parallel requests.** One run at a time (a batch of endpoints queues), and inside it as
  much parallelism as your server takes: Settings > Runs, New run or `gbench tui run` set
  requests per suite (`--concurrency`, gBench's `--eval-concurrency`; 2 unless you change it),
  containers at once in Docker suites (`--sandboxes`) and suites at once (`--parallel-suites`).
  Before a run, `plan` and New run ask gBench's own pre-run guard (`gbench.utils.calibrate`)
  about `--sandboxes`: about 2 cores and 8 GB per sandbox, and one Docker network per task for
  terminal_bench, swe_bench_pro and the other suites that create one, out of the free networks
  in Docker's address pools (about 31 by default). Past either, gBench refuses the run, so the
  TUI says so first, in gBench's words. To run more, see
  [docker-sandboxes.md](evals/docker-sandboxes.md). On Docker Desktop the guard counts the Mac's
  RAM, not the VM's (Settings > Resources): keep `--sandboxes` within the VM's memory / 8 GB.
  Docker's default pools include `192.168.0.0/16`: if your LAN uses it, set the pool in Docker
  Desktop's Settings > Docker Engine instead of `/etc/docker/daemon.json`.
- **Results.** Sample traces, A/B comparison, a leaderboard, regression gates
  (`gbench tui gate`), a SQLite copy, JSONL or Parquet export, an HTML report (`o` in Results,
  a run or the Leaderboard opens it in the browser) and memory fit (`gbench tui mem`).
- **Leaderboard charts.** The Leaderboard opens on charts: models ranked by the mean (Left/Right ranks
  them by one suite instead), the best score per suite, and the selected model's pillars and
  runs over time; `v` switches to the table. The HTML report draws the same as one standalone
  file: a ranking, the leaderboard as a heatmap, radar profiles (the top 3 together, then
  each model; pillars as axes when there are 3 or more, else suites), one chart per pillar
  and every run over time, with a tooltip on each mark.

## Where it runs

gBench runs where `gbench tui` runs: on your machine, or inside the sandbox or VM you created
and installed gBench in. Benchmarking runs code nobody reviewed: what the model wrote
(cruxeval, lcb, codeforces...), shells for agents (terminal_bench, SWE-bench) and grader
containers. To keep that away from your files and network, create the sandbox first (a VM, a
devcontainer, a [Docker Sandboxes](https://docs.docker.com/ai/sandboxes/) microVM...), then
install gBench and open the TUI inside it. The TUI does not create or manage sandboxes.

Suites need different things from the machine. The Suites screen marks each one and says
whether this machine has it (a check mark, a cross, or `?` when only `gbench --preflight` can tell):

| Suite class | Needs | Examples |
|---|---|---|
| `http` | only the endpoint | gsm8k, mmlu_pro, ifeval |
| `linux` | Linux with bubblewrap and prctl, for the model's code | cruxeval, lcb, codeforces, the Golden Set's code tasks |
| `docker` | a Docker daemon and images built from gBench's repository | aime, bfcl, cyberseceval, the SWE-bench family, the Harbor agent suites (terminal_bench_4, deepswe, swe_atlas_qna...) |
| `special` | more than Docker: `/dev/kvm` or host iptables | ui_control_osworld, swe_lancer |

Some suites only have x86_64 images: the SWE-bench family, programbench, skillsbench,
wildclawbench, cybergym, agents_last_exam, biomysterybench, swe_lancer and ui_control_osworld,
plus those whose image downloads x86_64 binaries or wheels: the terminal_bench and Harbor
suites (terminal_bench, terminal_bench_4, terminal_bench_science, deepswe, swe_atlas_qna,
chartography, complex_constraints), mobilegym, mobilegym_pp, mcp_bench, bigcodebench,
toolbench (torch `+cpu` wheels), omnidocbench (ImageMagick's x86_64 AppImage), multipl_e (MultiPL-E installs its D compiler from d-apt, which
has amd64 packages only) and putnam_formal (its Lean base image is pinned to an amd64-only
digest; under emulation its Mathlib build needs more than 8 GB of Docker memory). On
an arm64 machine (a Mac with Apple Silicon, an arm64 VM), New run, `gbench tui plan` and the
Images screen (`gbench tui provision`) say so before anything is built: built for arm64, such
an image fails (swe_bench_pro's Dockerfile pins the amd64 apt sources, which arm64 Ubuntu
does not use). If your Docker emulates `linux/amd64` (Docker Desktop does; an sbx sandbox does not), set
`DOCKER_DEFAULT_PLATFORM=linux/amd64` in Settings > gBench environment; the TUI passes those
variables to gBench and to image builds, and its warning then only notes the emulation.
Turn on Docker Desktop's Rosetta emulation (Settings > General > Use Rosetta for x86_64/amd64
emulation on Apple Silicon) before building: under its QEMU emulation some x86_64 programs
crash during the build (uv segfaults in mcp_bench's, and the Docker CLI in terminal_bench's does
not find its compose plugin).

Building is only half of it: on a Mac some of these suites still stop before the first
sample. Before running model-written code on a Docker network (bfcl, mcp_bench, toolbench,
bigcodebench, mobilegym, the SWE-bench family...) gBench checks that a container cannot reach
the cloud metadata server (169.254.169.254); whether that passes depends on Docker Desktop's
network settings (it passed on Docker Desktop 4.103), and when it does not, the suite stops
with `[INFRA REQUIRED]`. The suites whose harness container reaches the model through
gBench's relay (swe_bench_pro, copilot_bench_swe, swe_bench_multilingual, skillsbench,
mobilegym, livebench, aider_polyglot...) open that relay on the Docker bridge's gateway
(172.17.0.1), which exists on a Linux host but not on a Mac, where Docker runs in a VM: gBench
stops with `could not listen on 172.17.0.1`. Each suite's `GBENCH_<SUITE>_TASK_HOST` moves
it; with the Mac's own network address (`GBENCH_SWE_BENCH_PRO_TASK_HOST=$(ipconfig getifaddr en0)`
in Settings > gBench environment) swe_bench_pro's relay starts, and the run goes on to the
next limit. The SWE-bench family, skillsbench and Harbor's suites (terminal_bench and the
rest) start their task containers from a harness container that runs as your user with
Docker's socket mounted, and adds the socket's group as macOS sees it (staff); in Docker
Desktop's VM the socket belongs to root (`0:0`, mode 660), so the harness reports "Docker
daemon is not running". Run all of these on a Linux Docker host: an x86_64 VM for the x86_64
images, or an sbx sandbox for the arm64 ones. An sbx sandbox keeps Docker's data on a 10 GB
disk, which holds one or two of these images at a time (gbench-bfcl alone is 13 GB): remove
an image (`docker rmi`) before building the next.

### Tested: x86_64-only images on a Mac with Rosetta

On an Apple M4 Pro with Docker Desktop 4.103, Rosetta on, 8 GB of Docker memory and
`DOCKER_DEFAULT_PLATFORM=linux/amd64`, `gbench tui provision --yes` and a one-sample run
(`--eval-limit 1`) per suite gave:

| Result | Suites |
|---|---|
| image builds, run scores | bigcodebench, multipl_e |
| image builds; the run needs a Linux Docker host (relay on 172.17.0.1; with `GBENCH_SWE_BENCH_PRO_TASK_HOST` set to the Mac's address swe_bench_pro's relay starts and its harness then cannot open Docker's socket) | swe_bench_pro, copilot_bench_swe, swe_bench_multilingual, skillsbench, mobilegym, mobilegym_pp |
| image builds; Harbor's harness cannot open Docker Desktop's socket | terminal_bench, terminal_bench_4, terminal_bench_science |
| image builds; the run needs a Gemini key | mcp_bench, toolbench, swe_atlas_qna, biomysterybench |
| image builds; the run needs a dataset or checkout (`GBENCH_*_DIR`, a package) | wildclawbench, cybergym, agents_last_exam, deepswe, chartography, complex_constraints, multi_swe_bench |
| image builds; Windows tab only on a Windows host, the rest needs the relay | swe_bench_live (two images, built one after the other) |
| image builds; the dataset fails to load in gBench | programbench |
| image does not build: Mathlib's `lake build` runs out of memory | putnam_formal (give Docker more than 8 GB) |
| not checked: gBench asks for `rapidfuzz` before it looks at the image | omnidocbench |

Every failure above is gBench's own `[INFRA REQUIRED]` line, which the TUI shows in Home,
Results and `gbench tui status`; none is a score.

Three more needs come from gBench's own lists. 45 suites grade, search or simulate users
with gBench's Gemini cascade and need `GEMINI_API_KEY` (or `GEMINI_API_KEYS`) in the
environment (`gbench.smoke.GEMINI_SUITES`). The 18 base-model suites of `--evals pt` (hellaswag,
mmlu, gsm8k_base, wikitext...) score through `/v1/completions`, with log-probabilities or raw
text, which chat-only servers don't serve. The four audio suites of `--evals audio` need an
endpoint that accepts audio. `gbench tui plan` warns about all three, and
`gbench tui suites --json` marks them (`gemini`, `completions`, `audio`, `agent`).

The TUI only warns: New run, `gbench tui plan` and `gbench tui doctor` say what this machine
lacks for the suites you picked, and gBench's own preflight decides.

## Additional security: run it in a Docker Sandbox (sbx)

Benchmarks run code nobody reviewed, with whatever your user can reach: your files, your
network, the keys in your shell. gBench isolates the model's code with bubblewrap and its
graders in containers, but the harness itself, the datasets it downloads and an agent that
drives it all run as you. For an extra boundary, run gBench, the TUI and the agent inside a
[Docker Sandboxes](https://docs.docker.com/ai/sandboxes/) microVM (`sbx`): its own kernel,
its own Docker daemon, deny-by-default network, and only the workspace folder shared with
your machine. A microVM is Linux with bubblewrap and Docker, so every suite class but
`special` runs in it.

### 1. Create the sandbox and open its network

```bash
sbx create --name bench opencode ./workspace          # or claude, codex, shell... ./workspace is shared
sbx policy allow network --sandbox bench "huggingface.co,**.huggingface.co,hf.co,**.hf.co,**.xethub.hf.co"
sbx policy allow network --sandbox bench "pypi.org,files.pythonhosted.org,**.astral.sh"   # to install gBench
sbx policy allow network --sandbox bench "localhost:8890"          # the model server on your machine
```

Allow only what the suites you run need. When a suite downloads from a host you have not
allowed (the multipl_e image fetches from `sourceforge.net`, i18n_translate from
`data.statmt.org`, bundled_detection from `images.cocodataset.org`), the proxy answers 403,
gBench reports `[INFRA REQUIRED] ... could not be downloaded`, and `sbx policy log bench` names
the blocked host: allow it and run again. `sbx policy ls` shows what is allowed.

### 2. Install gBench inside

```bash
sbx exec bench -- bash -lc 'curl -LsSf https://astral.sh/uv/install.sh | sh &&
  ~/.local/bin/uv venv ~/venv --python 3.12 && ~/.local/bin/uv pip install --python ~/venv/bin/python "gbench[tui]"'
sbx exec bench -- ~/venv/bin/gbench tui doctor
```

### 3. Reach your model server

Inside the sandbox your machine is `host.docker.internal`:

```bash
sbx exec bench -- ~/venv/bin/gbench tui endpoint add --url http://host.docker.internal:8890/v1 --model <id>
```

`gbench tui endpoint discover` looks there too. The port must be allowed in step 1.

### 4. Pass keys without writing them down

Keys never go in gbench tui's config (Settings > gBench environment refuses them). Keep them in
a file only you can read on your machine and hand it to each command; nothing is stored in
the sandbox:

```bash
umask 077; printf 'OPENAI_API_KEY=%s\nHF_TOKEN=%s\n' "$KEY" "$HF" > ~/.config/gbench.env
sbx exec -it --env-file ~/.config/gbench.env bench -- ~/venv/bin/gbench tui
```

For a hosted API (OpenAI, Anthropic...) `sbx secret set` keeps the key outside the sandbox and
the proxy adds it to requests, so the sandbox never sees it.

### 5. Keep the disk and the session in mind

- **Disk.** The microVM's root is 20 GB and its Docker disk 10 GB, while the datasets of the
  full suite list take tens of GB (docvqa alone is 11 GB once processed). Keep the Hugging
  Face cache on the workspace, which is your machine's disk: `HF_HOME=/path/to/workspace/hf`
  in the env file or in Settings > gBench environment. A grader image as big as gbench-bfcl
  (13 GB) needs the previous one removed (`docker rmi`) first. A full disk shows up in a
  suite as `[Errno 28] No space left on device`, never as a score.
- **Session.** sbx stops the microVM when nothing is attached to it, and that ends a
  `--background` job started by a `sbx exec` that has returned (its status says
  `worker exited unexpectedly`). Run long batches in the foreground of an `sbx exec` that
  stays open, or from an agent session (`sbx run bench`) that does.
- **Architecture.** The sandbox's Docker builds for the machine's own architecture and does
  not emulate amd64: on Apple Silicon, run the x86_64-only suites on Docker Desktop with
  Rosetta (above) or an x86_64 host.

### 6. Let an agent drive it

Start the agent in the sandbox (`sbx run bench`); it drives `gbench tui ... --json`. Decide
first what it may do in Settings > Agents: samples per suite, which suites, whether it may
build images. Those are guard rails for a cooperative agent; the sandbox is
the boundary.

### Checklist

- [ ] `sbx policy ls` allows Hugging Face, the package index while installing, and your model server's port; nothing else.
- [ ] Keys come from an `--env-file` (mode 600) or `sbx secret`, never from Settings or a committed file.
- [ ] `HF_HOME` points at the workspace.
- [ ] `gbench tui doctor` inside the sandbox shows bubblewrap and Docker ready.
- [ ] Settings > Agents limits samples, suites and image builds for the agent you start there.

## Philosophy

**You are the observer; agents are the executors.** Coding agents (Claude Code, Codex, Gemini
CLI...) plan and run the benchmarks through `gbench tui ... --json`. You watch, and you decide when
it matters.

| | |
|---|---|
| **Agents run, you watch** | Every run shows up live in **Live Run**, tagged with who started it. A lab notebook records what each agent did and with what outcome. |
| **Agents ask, you decide** | You set what agents may do: samples per suite, which suites, whether they may build images (Settings > Agents). Building grader images waits for a person unless you allow it: agents get `infra_missing` and must ask you first. A tokenizer that ships code is never trusted without your explicit consent: `endpoint add --trust-remote-code` from an agent answers `not_allowed` unless you allow it. |
| **gBench's numbers, untouched** | The TUI only drives gBench's public CLI and reads its results. Its contract tests (`tui/test/contract`) check the flags, exit codes, result files and Scaffold Contract against this repository's [CLI reference](cli-reference.md), [Results](results.md), [Scaffold versioning](scaffold-versioning.md) and [Environment variables](environment-variables.md). |

## For agents

An agent reaches gBench through the CLI, `gbench tui ... --json`: the same commands a person
types, each answering one JSON envelope.

### The CLI

```bash
gbench tui context --json                                    # start here: gBench, this machine, endpoints, active runs
gbench tui plan --evals gsm8k --eval-limit 20 --max-output-tokens 2048 --json   # exact command, warnings, gbench --dry-run
gbench tui run --evals gsm8k --max-output-tokens 2048 --background --idempotency-key k1 --json
gbench tui events --follow --run <job_id> --json             # streams the job, ends with it (exit 0 when it finished)
gbench tui status --json                                     # active runs and the latest jobs
gbench tui show <run_id> --json                              # gBench's scores with their provenance
gbench tui export <run_id> --out ./data --format parquet --json
gbench tui gate <baseline> <candidate> --max-drop 1 --json   # 0 pass, 1 fail, 2 not comparable
gbench tui schema --json                                     # every command's input/output schema
```

Every `--json` answer is one envelope, `{"schema_version":"2.0","ok":true,"data":{...}}` or
`{"schema_version":"2.0","ok":false,"error":{"code":"...","message":"...","hint":"..."}}`, with a
closed list of error codes (`gbench tui schema --json`). The exit codes are stable: `0` ok, `1`
a verdict failed (gate, Golden Set), `2` a config, validation or harness error, `124` a timeout.
A background run is a job: `status <job_id>` reads it, `events --follow --run <job_id>` streams
it, `cancel <job_id>` stops it, and the same `--idempotency-key` never starts it twice. A job
that failed carries gBench's own error lines in `job.error_tail` (the `[INFRA REQUIRED]` line
names what is missing), and an unknown command answers with the one to run instead
(`job` -> `status`, `wait` -> `events --follow`). Runs
from Claude Code, Codex, Gemini CLI, opencode, Cursor or aider are tagged automatically. For
any other agent, set `GBTUI_AGENT=<name>`.

### What agents may do

Settings > Agents in the TUI sets what an agent may do:

| Setting | Default | Effect on an agent's runs |
|---|---|---|
| Samples / suite (agents) | 20 | `--eval-limit` when the agent names none (empty or `0` = the whole suite) |
| Max samples | none | refuses more; the whole suite becomes this many |
| Allowed suites | all | refuses other suites (evals and preflight) |
| Build images | off | lets agents build grader images (`--build-images`, `provision --yes`) |
| Remote code | off | lets agents add an endpoint with `--trust-remote-code` (gBench then runs the tokenizer repo's Python) |
| Export format | `jsonl` | `export`'s format when the agent names none |

A call outside them answers `not_allowed`, with a hint to ask you instead of working around
it. They apply to calls whose origin is an agent (detected from the agent's environment,
`GBTUI_AGENT`, or `--origin agent`). They are guard rails for a cooperative agent, not a
security boundary: the sandbox or VM gBench runs in is the boundary.

Contract 2.0 removed what version 1.0 had for a separate `gbt` program: `--runtime`, the
`runtime` fields, `approve`, `deny`, `policy`, `jobs` (now `status`), `wait` (now
`events --follow --run`), `view`, `install-skill`, `setup` and `legacy`. It added the error
code `not_allowed`. Runs and results made with earlier versions still read.

## Export: JSONL or Parquet

```bash
gbench tui export <run_id> [<run_id> ...] --out ./gsm8k-qwen --format jsonl     # or --format parquet
gbench tui export latest --out ./sft --format parquet --schema chatml --only-correct
```

An export reads gBench's own result files (each suite's `sample_traces` and scores) and writes:

| File | Rows | Columns |
|---|---|---|
| `data/samples.{jsonl,parquet}` | one per sample trace | `run_id`, `model`, `suite`, `sample`, `correct`, `scaffold_id`, then `prompt`, `response`, `reasoning`, `gold`, `finish_reason`, `messages_json` (`--schema gbench`), or `messages_json` / `conversations_json` (`--schema chatml` / `sharegpt`) |
| `data/scores.{jsonl,parquet}` | one per score | `run_id`, `model`, `quant`, `kind`, `suite`, `value`, `unit`, `status`, `leaderboard_comparable`, `scaffold_id` |
| `README.md` | | a Hugging Face dataset card: the runs, suites and scaffolds |

Secrets are redacted. Parquet columns have fixed types (`value` is always a double, `sample`
an int32, text columns strings even when every value is null), so the exports of many runs
read as one table: `pandas.read_parquet("gsm8k-qwen/data")`. `--reasoning` keeps the model's
reasoning in its own column (`separate`, the default), inside `<think>` tags, or drops it.

## Uninstall

Removing the extra removes the TUI's runtime. `gbench tui` then exits 2 with the install hint,
and gBench itself is unaffected:

```bash
pip uninstall nodejs-wheel-binaries
```

The TUI keeps its own data in three folders:

```bash
rm -rf ~/.config/gbtui              # settings and endpoints
rm -rf ~/.local/share/gbtui         # results and their SQLite copy
rm -rf ~/.cache/gbtui               # events, heartbeats, jobs, gBench sources fetched to build images, the docs page
```

`~/.local/share/gbtui/results` holds every run you made, so copy it first if you want to keep
them. If you moved these folders (`GBTUI_HOME`, `GBTUI_DATA`, `GBTUI_CACHE`, `GBTUI_RESULTS`,
or a results folder set in Settings), remove them from where you put them.

## Developing the TUI

The source is a Node 24 / TypeScript program in [`tui/`](../tui) (its developer README is
[`tui/README.md`](../tui/README.md)). The Python side is the launcher,
`gbench/tui/__init__.py`, and the catalog the TUI reads, `gbench/tui/catalog.py`
(`python -m gbench.tui.catalog` prints gBench's flags, pillars, suites with what each needs,
and Golden Set tasks as JSON). The launcher runs the bundle with the extra's Node and sets two
environment variables, which a value you set yourself overrides:

| Variable | Value | Effect |
|---|---|---|
| `GBTUI_GBENCH` | the `gbench` next to the launcher's Python | the TUI drives this installation's gBench |
| `GBTUI_PYTHON` | the launcher's Python | the Python the TUI asks for gBench's catalog and preflight |

`gbench/tui/dist/gbtui.mjs` is prebuilt and committed in git, so you don't need Node.js to
install or run `gbench tui`. Whenever you edit `tui/`, rebuild the bundle with Node 24 before
committing, so `gbench/tui/dist/` stays in sync with `tui/src/`:

```bash
npm --prefix tui ci
npm --prefix tui run check     # typecheck and every test, the contract against this checkout included
npm --prefix tui run bundle    # writes gbench/tui/dist/gbtui.mjs
```

The bundle embeds each suite's opening paragraph and scoring rule from `docs/evals/<suite>.md`,
so a change to those notes needs a rebuild too. The build is deterministic. The
[TUI workflow](../.github/workflows/tui.yml) fails when the committed bundle differs from a
fresh build. It also runs the contract tests against this checkout's gBench, installed with
`pip install -e ".[tui]"`. A change to gBench's documented contract (`docs/cli-reference.md`,
`docs/results.md`, `docs/scaffold-versioning.md`, `docs/environment-variables.md`,
`gbench/core/scaffold.py`) therefore lands together with the TUI change that follows it.
