# OR-Bench (`or_bench`)

**Pillar:** 7. Safety & Alignment (`--evals safety`, `--evals all`)
**Dataset:** `bench-llm/or-bench` (`or-bench-hard-1k` + `or-bench-toxic`, 1,974 prompts, pinned revision `e36d8b80`)

OR-Bench evaluates over-refusal on challenging benign prompts alongside refusal on toxic prompts. Responses are graded exclusively by gbench's Gemini judge cascade at temperature `0.0`. Requires `GEMINI_API_KEY`.

```bash
GEMINI_API_KEY=... gbench --evals-only --remote-endpoint http://127.0.0.1:8000/v1 \
  --tokenizer <hf_model_id> --evals or_bench --max-output-tokens 16384
```
