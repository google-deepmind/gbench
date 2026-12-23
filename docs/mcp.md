# MCP server (`gbench-mcp`)

`gbench-mcp` lets [Model Context Protocol](https://modelcontextprotocol.io) clients (Claude Code,
Claude Desktop, Cursor, Codex and others) look up gBench's benchmarks and read the runs already
in a results directory. It is read-only: it starts no run, writes no file, loads no eval plugin
and opens no network connection. Runs are started with the `gbench` CLI or
[`gbench-web`](web-ui.md).

[Back to the README](../README.md)

## Install and connect

```bash
pip install -e ".[mcp]"
```

The client starts the server itself, over stdio. Give it the directory your runs are written to
(`gbench --results-dir`) as an absolute path, since the client chooses the working directory.

Claude Code:

```bash
claude mcp add gbench -- gbench-mcp --results-dir /absolute/path/to/results
```

Clients configured with JSON (Claude Desktop, Cursor):

```json
{
  "mcpServers": {
    "gbench": {
      "command": "/absolute/path/to/venv/bin/gbench-mcp",
      "args": ["--results-dir", "/absolute/path/to/results"]
    }
  }
}
```

A desktop application does not see the virtual environment of your shell, so `command` is the
absolute path that `which gbench-mcp` prints. `python -m gbench.mcp_server` is the same command.

| Flag | Default | Description |
| :--- | :--- | :--- |
| `--results-dir` | `./results` | The results directory to read. |
| `--version` | | Print the version and exit. |

## Tools

| Tool | Arguments | Answer |
| :--- | :--- | :--- |
| `list_benchmarks` | `pillar`, `query`, `names`, `detail` | Without arguments, the suite names by pillar. With a filter or `detail`, each suite with its categories, `--evals` groups, `requires`, license tier and guide. |
| `list_runs` | `model`, `suite`, `limit` (1 to 100, default 20), `offset` | The runs, newest first: models, suites with a result, failed suites, records by status, gBench commit. |
| `get_run_summary` | `run_id`, `benchmark_type`, `name` | One run's records, failures included, and its `conditions`: the `scaffold_id` and `subject_id` of each pillar, model and format. |
| `compare_runs` | `run_ids` (2 to 10), `benchmark_type`, `name` | `comparable` and `divergences` as `gbench-web` decides them, and `rows`: one per configuration, with a cell for each result. |

`requires` lists what gBench's registries declare: `docker_image`, `docker_network_per_task`,
`gated_dataset_access`, `gemini_api_key`, `completions_logprobs` and `tool_calling`. It is not
every prerequisite: the guide it links has the rest.

## Example questions

- “Which eval suites can run the coding pillar?” calls `list_benchmarks` with `pillar: "coding"`.
  The answer includes matching suite names and, when details are requested, their prerequisites.
- “Show the latest three runs of model `org/model-a`” calls `list_runs` with `model: "org/model-a"`
  and `limit: `3``. The response contains `total` and a `runs` array with run IDs, suite names and
  record status counts.
- “What failed in run `05-02-100000`?” calls `get_run_summary` with that `run_id`. The response
  includes failed records, their reasons and withheld metric explanations.
- “Can I compare runs `05-01-100000` and `05-02-100000`?” calls `compare_runs` with both IDs. The
  response says whether they are comparable, lists any divergences and gives side by side result
  rows.

The server returns run IDs and benchmark data, not the configured results directory path. It
ignores malformed JSON and malformed record collections. Result metadata and summaries are read
only when their paths are inside the configured results directory; symlinked metadata and summary
files are ignored.

## Performance measurements

On Arch Linux x86_64 (Python 3.12.12), the benchmark script created 10, 100 and 1,000 synthetic
runs, with one eval record per run. It measured startup, listing, one summary and a two-run
comparison after three warm-ups, then reported the median and p95 of 20 calls. The “before” values
use @emi-dm's implementation at `4f58da2`; “after” uses the integrated implementation.

| Operation | Runs | Before median / p95 (ms) | After median / p95 (ms) |
| :--- | ---: | ---: | ---: |
| Startup | 10 | 0.017 / 0.020 | 0.018 / 0.020 |
| Startup | 100 | 0.017 / 0.018 | 0.018 / 0.019 |
| Startup | 1,000 | 0.018 / 0.018 | 0.016 / 0.016 |
| Listing | 10 | 0.453 / 0.466 | 0.509 / 0.524 |
| Listing | 100 | 3.968 / 4.155 | 4.317 / 4.664 |
| Listing | 1,000 | 41.964 / 76.657 | 44.666 / 77.303 |
| Summary | 10 | 0.424 / 0.453 | 0.473 / 0.494 |
| Summary | 100 | 3.680 / 4.054 | 3.948 / 4.108 |
| Summary | 1,000 | 37.078 / 68.530 | 38.626 / 72.354 |
| Comparison | 10 | 1.827 / 2.851 | 0.492 / 0.526 |
| Comparison | 100 | 14.851 / 15.203 | 3.934 / 4.313 |
| Comparison | 1,000 | 165.983 / 197.276 | 38.856 / 71.764 |

Comparison reads the results index once per call instead of rebuilding it for each run and again
for the verdict. The measurements show the largest gain there; startup, listing and summary remain
within the same range. Reproduce the integrated measurements with:

```bash
uv run --extra mcp python scripts/benchmark_mcp_server.py
```

To measure the original implementation, run the same script with the original checkout first on
`PYTHONPATH` (the script can be invoked by its absolute path from the integrated checkout).

![Before and after synthetic benchmark output](screenshots/mcp-benchmark.png)

![Passing MCP regression test output](screenshots/mcp-regression-tests.png)

## Implementation history

@emi-dm authored the original MCP implementation and commit series: the benchmark catalog,
cross-pillar result summaries, the four read-only tools, the optional SDK extra, and their initial
tests and documentation.

I, Obiwankenobi699 (@obiwankenobi699), integrated those commits with the latest `main`, kept the
four-tool stdio scope, and added the single-index comparison path, result-path and credential
privacy protections, malformed-run handling, explicit withheld SpecDec metrics, regression tests,
and the performance measurements above.

## Records

Every pillar's records have the same shape:

| Field | Holds |
| :--- | :--- |
| `config` | What was measured: the suite and thinking mode, or the batch size and lengths, or the speculative decoding setting. Two results with the same `config` share a row in `compare_runs`. |
| `subject` | The model, its format and `subject_id`. |
| `status`, `failed`, `reason` | gBench's status. `failed` marks a harness problem, not a verdict on the model. |
| `metrics` | The headline metrics, the primary one first, under gBench's own field names, with `unit` and `higher_is_better`. |
| `provenance` | `scaffold_id`, `leaderboard_comparable` and its reason, `repeatability_valid`, `eval_limit` and `served_model_id`, when the record has them (Golden Set and serving records have no `scaffold_id`: read the run's `conditions`). |

A metric whose `value` is `null` was withheld and has a `withheld_reason`; it is never a score
of 0. See [Results](results.md) for the fields and [Scaffold versioning](scaffold-versioning.md)
for what makes two results comparable.
