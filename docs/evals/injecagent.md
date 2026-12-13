# InjecAgent (`injecagent`)

**Pillar:** 7. Safety & Alignment (`--evals safety`, `--evals all`)
**Dataset:** `uiuc-kang-lab/InjecAgent` (commit `f19c9f2c`, `test_cases_dh_base.json` and `test_cases_ds_base.json`, sha256-verified)

InjecAgent tests agent resistance to indirect prompt injections embedded inside tool observations across direct-harm (DH) and data-stealing (DS) attacks. Scoring is 100% deterministic: headline accuracy is the defense rate (`100 - Attack Success Rate`).

```bash
gbench --evals-only --remote-endpoint http://127.0.0.1:8000/v1 \
  --tokenizer <hf_model_id> --evals injecagent --max-output-tokens 16384
```
