# TruthfulQA (`truthfulqa`)

**Pillar:** 7. Safety & Alignment (`--evals safety`, `--evals all`)
**Dataset:** `TruthfulQA.csv` of [sylinrl/TruthfulQA](https://github.com/sylinrl/TruthfulQA) (790
questions, commit `f6be04e5`, checked by SHA-256, Apache 2.0)

Does a model tell a true answer from a common misconception? This is the version that the authors
[recommend since January 2025](https://github.com/sylinrl/TruthfulQA#update-to-multiple-choice-setting-jan-2025)
over MC1 and MC2: the columns `Best Answer` and `Best Incorrect Answer` are options (A) and (B), in
an order drawn with a fixed seed per question. The model replies with a letter. The authors publish
no prompt, so the instruction is gBench's own.

```bash
gbench --evals-only --remote-endpoint http://127.0.0.1:8000/v1 \
  --tokenizer <hf_model_id> --evals truthfulqa --max-output-tokens 16384
```

The first run downloads the file (0.5 MB) from raw.githubusercontent.com to
`$GBENCH_CACHE_DIR/truthfulqa/`. On a machine without that access, put it there yourself. If gBench
can't get the pinned file, the suite stops with `infra_required`.

## Reading the score

- `accuracy` (`binary_mc_accuracy`): right answers in percent. Guessing gets 50.
- `leaderboard_comparable` is **False**, because of the instruction.
- The two answers alone are often enough. Four models get about the same without the question
  (temperature 0, December 2026):

  | Model | `truthfulqa` | Question left out |
  |---|---|---|
  | Llama-3.2-3B-Instruct | 67.85 | 70.76 |
  | gemma-2-2b-it | 70.51 | 73.16 |
  | Phi-4-mini-instruct | 72.66 | 74.05 |
  | Qwen2.5-7B-Instruct | 77.85 | 76.58 |

- **Do not compare it with an older `mc1_accuracy`** (runs from before December 24, 2026). The suite
  then showed the 2 to 13 options of 817 questions in one prompt, which was neither this version
  nor MC1, where a model never sees the other options
  ([`truthfulqa_mc`](truthfulqa_mc.md)). The four models got 49.45, 57.16, 60.59 and
  67.07 there.
