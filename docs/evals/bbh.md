# BIG-Bench Hard (`bbh`)

**Pillar:** 8. Pretraining & Base-Model Evals (`--evals pt`, named-only)
**Dataset:** `lukaemon/bbh` (all 27 subtasks, `test` split, pinned revision `982bb89f`)
**Prompts:** `cot-prompts/` of the authors' repository `suzgunmirac/BIG-Bench-Hard` (pinned commit `9ee07bd4`)

BBH asks 6,511 questions from 27 reasoning subtasks over `/v1/completions` without a chat template. Each question follows the authors' own prompt for its subtask: a description and three worked examples that reason step by step. The first run downloads the prompt files from GitHub, checks their sha256 and caches them under `$GBENCH_CACHE_DIR/bbh/`. If a file can't be downloaded or its checksum is wrong, the suite stops before it asks anything.

## Scoring & Usage

The answer is the text after the first "the answer is", up to the next period or line break; a reply without that phrase is scored on its first line. It has to match exactly, except for case. `headline_metrics` holds three averages:

| Field | Average over |
|---|---|
| `macro_accuracy` (headline) | the 27 subtasks |
| `task_macro_accuracy` | the 23 tasks of the paper ("All Tasks (avg)"), where the three sizes of `logical_deduction` and of `tracking_shuffled_objects` count as one task each |
| `pooled_accuracy` | all questions |

`--eval-n-shot` uses the first 0 to 3 examples (default `3`). A result is not `leaderboard_comparable` with fewer than 3, or when a `--max-output-tokens` below 1,024 cut replies off. 1,024 is also the limit of `bbh_cot_fewshot` in lm-evaluation-harness, which has the same descriptions and examples.

Results from before the authors' prompts were used (answer-only, with each subtask's first three test questions as the examples) are not comparable with current ones.

```bash
gbench --evals-only --remote-endpoint http://127.0.0.1:8000/v1 \
  --tokenizer <hf_model_id> --evals bbh --max-output-tokens 1024 --eval-concurrency 64
```
