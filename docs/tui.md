# Terminal UI (`gbench tui`)

`gbench tui` is gBench's terminal UI. Point it at any OpenAI-compatible endpoint and pick
suites. It runs the gBench it was installed with, on the same machine, builds the images the
suites need (after you say yes), and shows every run live. It only uses gBench's public CLI
and reads its result files, so the scores are gBench's own, with their provenance.

[Back to the README](../README.md)

- [Install](#install)
- [Quick start](#quick-start)
- [Where it runs](#where-it-runs)
- [Philosophy](#philosophy)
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
Python that runs `gbench tui`), so the TUI and gBench always come from the same commit.
`gbench tui` takes no command: `gbench tui --version` prints its version, `gbench tui --help`
its usage, and any other argument exits 2.

## Quick start

```bash
gbench tui        # Home: New run, Live Run, Endpoints, Results...
```

1. Endpoints (`3`), then `a`: the server's URL and the model id (`http://localhost:11434`,
   `lfm3:1.7b-nvfp4`). `D` lists the servers running on this machine.
2. New run (`1`): the endpoint, the suites (`gsm8k`), samples per suite (`20`), Enter.
3. Live Run (`2`) follows it; Results (`5`) and Leaderboard (`6`) read it when it ends.

Docs (`0`) opens the full guide in your browser, offline.

What it does:

- **Any OpenAI-compatible endpoint.** Endpoints (`3`, then `a`) detects Ollama, LM Studio,
  llama.cpp, vLLM, SGLang and others. It finds the Hugging Face tokenizer gBench needs by
  fingerprinting the served model. `D` lists the servers running on this machine.
- **API keys from `OPENAI_API_KEY`.** Start it as `OPENAI_API_KEY=<key> gbench tui` for a
  server that wants a key (oMLX, a vLLM started with `--api-key`, a hosted API). When an
  endpoint answers 401 without a key, the TUI retries with `Bearer $OPENAI_API_KEY` and, if
  that works, remembers that this endpoint uses it. Only those endpoints ever receive the
  key, in the TUI and in runs. Only the variable's name is saved, never the key.
- **Every suite, explained.** The Suites screen (`7`) shows what each suite measures and how
  it is scored, from its notes in [`docs/evals`](evals/), and what it needs from this
  machine. In New run's suite picker, `p` takes a whole pillar.
- **Grader images on demand.** Some suites grade inside local images that gBench builds but
  never pulls (aime, cyberseceval, the SWE-bench family...). The TUI checks for them before the
  run and builds them in this machine's Docker, but only after you say yes.
- **Reasoning budget.** An endpoint adapter caps thinking tokens and appends an end message.
- **Agentic suites.** New run's Pillar > `agentic` runs the Tool Use & Agentic Workflows
  suites, and What > `quality` is gBench's agentic quality (`--quality-only`: GemmaClaw's agent
  scenarios; Scenarios picks ids, gBench's `--scenarios`).
- **Parallel requests.** One run at a time (a batch of endpoints, `b` in New run, queues), and
  inside it as much parallelism as your server takes: Settings > Runs and New run set
  requests per suite (gBench's `--eval-concurrency`; 2 unless you change it), containers at
  once in Docker suites (`--sandboxes`) and suites at once (`--parallel-suites`).
  Before a run, New run asks gBench's own pre-run guard (`gbench.utils.calibrate`)
  about `--sandboxes`: about 2 cores and 8 GB per sandbox, and one Docker network per task for
  terminal_bench, swe_bench_pro and the other suites that create one, out of the free networks
  in Docker's address pools (about 31 by default). Past either, gBench refuses the run, so the
  TUI says so first, in gBench's words. To run more, see
  [docker-sandboxes.md](evals/docker-sandboxes.md). On Docker Desktop the guard counts the Mac's
  RAM, not the VM's (Settings > Resources): keep `--sandboxes` within the VM's memory / 8 GB.
  Docker's default pools include `192.168.0.0/16`: if your LAN uses it, set the pool in Docker
  Desktop's Settings > Docker Engine instead of `/etc/docker/daemon.json`.
- **Results.** Sample traces, A/B comparison (`d` in Results), a leaderboard, a SQLite copy
  (Data, `8`), JSONL or Parquet export (`x`), an HTML report (`o` in Results, a run or the
  Leaderboard opens it in the browser) and memory fit (Memory fit, `4`).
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
an arm64 machine (a Mac with Apple Silicon, an arm64 VM), New run and the Images screen say
so before anything is built: built for arm64, such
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
`DOCKER_DEFAULT_PLATFORM=linux/amd64`, building the images from the Images screen and a
one-sample run (`--eval-limit 1`) per suite gave:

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
Live Run and Results; none is a score.

Three more needs come from gBench's own lists. 45 suites grade, search or simulate users
with gBench's Gemini cascade and need `GEMINI_API_KEY` (or `GEMINI_API_KEYS`) in the
environment (`gbench.smoke.GEMINI_SUITES`). The 18 base-model suites of `--evals pt` (hellaswag,
mmlu, gsm8k_base, wikitext...) score through `/v1/completions`, with log-probabilities or raw
text, which chat-only servers don't serve. The four audio suites of `--evals audio` need an
endpoint that accepts audio. New run warns about all three, and the Suites screen marks them.

The TUI only warns: New run and Settings > Installation say what this machine lacks for the
suites you picked, and gBench's own preflight decides.

## Additional security: run it in a Docker Sandbox (sbx)

Benchmarks run code nobody reviewed, with whatever your user can reach: your files, your
network, the keys in your shell. gBench isolates the model's code with bubblewrap and its
graders in containers, but the harness itself and the datasets it downloads run as you. For
an extra boundary, run gBench and the TUI inside a
[Docker Sandboxes](https://docs.docker.com/ai/sandboxes/) microVM (`sbx`): its own kernel,
its own Docker daemon, deny-by-default network, and only the workspace folder shared with
your machine. A microVM is Linux with bubblewrap and Docker, so every suite class but
`special` runs in it.

### 1. Create the sandbox and open its network

```bash
sbx create --name bench shell ./workspace            # ./workspace is shared with your machine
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
sbx exec bench -- ~/venv/bin/gbench tui --version
```

### 3. Reach your model server

Inside the sandbox your machine is `host.docker.internal`:

Endpoints (`3`, then `a`): `http://host.docker.internal:8890/v1` and the model id. Discover
(`D`) looks there too. The port must be allowed in step 1.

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
  batch started from a `sbx exec` that has returned (its status says
  `worker exited unexpectedly`). Keep the `sbx exec -it ... gbench tui` session open while a
  batch runs.
- **Architecture.** The sandbox's Docker builds for the machine's own architecture and does
  not emulate amd64: on Apple Silicon, run the x86_64-only suites on Docker Desktop with
  Rosetta (above) or an x86_64 host.

### Checklist

- [ ] `sbx policy ls` allows Hugging Face, the package index while installing, and your model server's port; nothing else.
- [ ] Keys come from an `--env-file` (mode 600) or `sbx secret`, never from Settings or a committed file.
- [ ] `HF_HOME` points at the workspace.
- [ ] Settings > Installation inside the sandbox shows bubblewrap and Docker ready.

## Philosophy

| | |
|---|---|
| **See every run** | Every run shows up live in **Live Run**, with its suites, progress and gBench's own log lines. A lab notebook records what started, what ended and with what outcome. |
| **You decide** | Building grader images waits for your yes. A tokenizer that ships code is never trusted without your explicit consent. Keys travel by variable name and never reach a config file or a log. |
| **gBench's numbers, untouched** | The TUI only drives gBench's public CLI and reads its results. Its contract tests (`tui/test/contract`) check the flags, exit codes, result files and Scaffold Contract against this repository's [CLI reference](cli-reference.md), [Results](results.md), [Scaffold versioning](scaffold-versioning.md) and [Environment variables](environment-variables.md). |

## Export: JSONL or Parquet

In Results (`5`), mark runs with Space (or stay on one) and press `x`. Give a folder; end it
with `.parquet` for Parquet instead of JSONL.

An export reads gBench's own result files (each suite's `sample_traces` and scores) and writes:

| File | Rows | Columns |
|---|---|---|
| `data/samples.{jsonl,parquet}` | one per sample trace | `run_id`, `model`, `suite`, `sample`, `correct`, `scaffold_id`, `prompt`, `response`, `reasoning`, `gold`, `finish_reason`, `messages_json` |
| `data/scores.{jsonl,parquet}` | one per score | `run_id`, `model`, `quant`, `kind`, `suite`, `value`, `unit`, `status`, `leaderboard_comparable`, `scaffold_id` |
| `README.md` | | a Hugging Face dataset card: the runs, suites and scaffolds |

Secrets are redacted. Parquet columns have fixed types (`value` is always a double, `sample`
an int32, text columns strings even when every value is null), so the exports of many runs
read as one table: `pandas.read_parquet("export/data")`. The model's reasoning stays in its
own column.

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
