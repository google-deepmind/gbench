# Agent's Last Exam (`agents_last_exam`)

* **Pillar:** 5. Tool Use & Agentic Workflows (`NAMED_ONLY_SUITES`)
* **Upstream harness:** [`rdi-berkeley/agents-last-exam`](https://github.com/rdi-berkeley/agents-last-exam) (`2e91edd3cd26baa35a38127c90c8e5241dfbe62f`, v1.1)
* **Data repositories:** `agents-last-exam/agents-last-exam`, `agents-last-exam/agents-last-exam-data`, `agents-last-exam/ale-images-qcow2`
* **Tasks:** 122 active tasks (119 CPU + 3 GPU in `selected_tasks/gpu.txt`)
* **Scoring:** Per-task deterministic/verifiable graders via `ale_run` (bundled `terminus_2` agent)

## Prerequisites

1. Docker daemon reachable and `/var/run/docker.sock` present.
2. Build the local orchestrator image:

   ```bash
   docker build -t gbench-agents-last-exam:2e91edd3 \
     -f gbench/docker/agents_last_exam.Dockerfile \
     gbench/docker
   ```

3. Download the ALE task/data bundle locally and export `GBENCH_ALE_DATA_DIR=/path/to/ale-data`.

## Running

`agents_last_exam` is in `NAMED_ONLY_SUITES` (omitted from `--evals all`):

```bash
export GBENCH_ALE_DATA_DIR=/path/to/ale-data
gbench --evals-only --evals agents_last_exam --remote-endpoint http://127.0.0.1:8000/v1 --max-output-tokens 65536 --sandboxes 4
```

### Environment Variables

| Variable | Default | Purpose |
|---|---|---|
| `GBENCH_ALE_DATA_DIR` | *(required)* | Local directory containing provisioned ALE tasks and data. |
| `GBENCH_ALE_TASK_SET` | `v1.1` | Task subset: `v1.1` (all 122), `cpu` (119 CPU tasks), or `docker` (Docker-only tasks; subsets mark `leaderboard_comparable=False`). |
| `GBENCH_ALE_IMAGE` | `gbench-agents-last-exam:2e91edd3` | Local orchestrator image name. |
| `GBENCH_ALE_TEMPERATURE` | *(run rule)* | Override sampling temperature for `agents_last_exam` only. |
