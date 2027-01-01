# Terminal UI (`gbench-tui` / `gbt`)

`gbench-tui` (also installed as `gbt`) is an optional keyboard-first terminal interface for
configuring, running, and inspecting canonical `gbench` runs without leaving the shell. It reuses
the same `JobSpec` validation, `QueueManager`, and `<results-dir>/.gbench_web.sqlite3` queue
database as [`gbench-web`](web-ui.md), and reads canonical run directories (`summary.json`,
`metadata.json`, `eval_summary.csv`, `eval_*.json`). Queue scheduling is coordinated across
processes via `<results-dir>/.gbench_web.scheduler.lock`; if another `gbench-web` or `gbt`
instance already owns that lock, `gbt` opens in read-only inspect mode with queue mutations
disabled.

[Back to the README](../README.md)

## Install and launch

```bash
pip install -e ".[tui]"
```

Launch the TUI against your results directory (either `gbt` or `gbench-tui`, or
`python -m gbench.tui`):

```bash
gbt --results-dir ./results
```

| Flag | Default | Description |
| :--- | :--- | :--- |
| `--results-dir` | `./results` | Results directory to scan and write runs into (also stores `.gbench_web.sqlite3` shared with `gbench-web`). |
| `--config-dir` | `~/.config/gbench-tui` | Directory for TUI preferences, saved run configs, and saved remote endpoints. |
| `--theme` | saved (`dark`) | Initial color theme: `dark` or `light`. |
| `--version` | | Print the version and exit. |

## Views and keybindings

- `1` **Dashboard**: recent runs with live score preview, host/Docker summary, and model overview.
- `2` **New Run**: canonical `gbench` CLI builder backed by `JobSpec`, saved configs, saved remote
  endpoints, `Preflight` / `Dry Run`, and local `docker build` guidance for containerized suites.
- `3` **Queue**: live `QueueManager` monitor with progress, failure summaries from `summary.json`,
  searchable redacted logs, cancel/pause/resume, clone, and `Edit in New Run`.
- `4` **Results**: run browser, per-suite trace inspector (`Enter`), side-by-side comparison using
  `gbench.compare` (`c` to toggle, `x` to clear), Markdown export, delete (`d`), and `Edit in New Run`.
- `5` **Suites**: searchable catalog of canonical suites (pillars, metrics, requirements) and saved
  remote endpoint prober.
- Global shortcuts: `/` search, `f` zoom active panel, `Ctrl+K` or `:` command palette, `t` toggle
  dark/light theme, `r` refresh, `?` help, `q` quit (prompts for confirmation if jobs are active).
