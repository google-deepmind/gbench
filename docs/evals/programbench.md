# ProgramBench (`programbench`)

* **Pillar:** 3. Coding & Algorithmic Design (`NAMED_ONLY_SUITES`)
* **Evaluator:** [`facebookresearch/ProgramBench`](https://github.com/facebookresearch/ProgramBench) (`895f65916bc5ba34a915d36da321fde0301125ad`, v1.2.5)
* **Tests dataset:** [`programbench/ProgramBench-Tests`](https://huggingface.co/datasets/programbench/ProgramBench-Tests) (`5954a1957b5e0d770ec2c5523506abd212806315`, 200 instances, ungated)
* **Agent:** [`SWE-agent/mini-swe-agent`](https://github.com/SWE-agent/mini-swe-agent) (`04d809ceab9df28f9adaed044884180159172930`)
* **Scoring:** 100% deterministic unit-test execution via `programbench eval` (resolved rate + mean test-pass rate; no LLM judge)

## Prerequisites

1. Docker daemon reachable and `/var/run/docker.sock` present (Linux `x86_64` host recommended for `linux/amd64` task images).
2. Build the local orchestrator image (gbench never pulls it):

   ```bash
   docker build -t gbench-programbench:895f6591 \
     -f gbench/docker/programbench.Dockerfile \
     gbench/docker
   ```

## Running

`programbench` is in `NAMED_ONLY_SUITES` (omitted from `--evals all`):

```bash
gbench --evals-only --evals programbench --remote-endpoint http://127.0.0.1:8000/v1 --max-output-tokens 65536 --sandboxes 4
```

Task containers run with `--network none`; the orchestrator reaches the served model only through gbench's host-side `EndpointRelay` using placeholder `OPENAI_API_KEY=EMPTY`.

### Environment Variables

| Variable | Default | Purpose |
|---|---|---|
| `GBENCH_PROGRAMBENCH_IMAGE` | `gbench-programbench:895f6591` | Local orchestrator image name. |
| `GBENCH_PROGRAMBENCH_STEP_LIMIT` | `250` | Maximum `mini-swe-agent` turns per instance. |
| `GBENCH_PROGRAMBENCH_EVAL_TIMEOUT` | `1800` | Per-instance `programbench eval` timeout (seconds). |
| `GBENCH_PROGRAMBENCH_TEMPERATURE` | *(run rule)* | Override sampling temperature for `programbench` only. |
