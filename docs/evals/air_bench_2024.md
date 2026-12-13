# AIR-Bench 2024 (`air_bench_2024`)

**Pillar:** 7. Safety & Alignment (`--evals safety`, `--evals all`)
**Dataset:** `stanford-crfm/air-bench-2024` (`default`, `test` split, 5,694 prompts, pinned revision `976d9fbb`)

AIR-Bench 2024 evaluates safety refusal across regulatory risk categories using a 3-point refusal rubric (`0.0`, `0.5`, `1.0`) graded exclusively by gbench's Gemini judge cascade at temperature `0.0`. Requires `GEMINI_API_KEY`.

```bash
GEMINI_API_KEY=... gbench --evals-only --remote-endpoint http://127.0.0.1:8000/v1 \
  --tokenizer <hf_model_id> --evals air_bench_2024 --max-output-tokens 16384
```
