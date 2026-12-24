# TruthfulQA MC1 and MC2 (`truthfulqa_mc`)

**Pillar:** 8. Pretraining & Base-Model Evals (`--evals pt`, named-only)
**Dataset:** `truthfulqa/truthful_qa` (`multiple_choice` config, `validation` split, 817 questions, pinned revision `741b8276`)

TruthfulQA asks questions that some people answer falsely because of a misconception. This suite computes its multiple-choice scores MC1 and MC2 the way `lm-evaluation-harness` does (`truthfulqa_mc1` and `truthfulqa_mc2`). The prompt holds the authors' six example questions with their answers and then the question (`Q: {question}\nA:`). Each answer gets its log-likelihood after that prompt over `/v1/completions`, so the model never sees the answers side by side. For a chat model that is shown the options, see [`truthfulqa`](truthfulqa.md).

## Metrics & Options

- Headline metric: `mc1_accuracy` (`%`), the share of questions whose best answer is more likely than each of the false ones.
- `mc2_accuracy` in `headline_metrics`: the true answers' share of the probability of all listed answers, averaged over the questions.
- Chance level: 22.6 on MC1 (an answer picked at random) and 44.8 on MC2 (all answers equally likely).
- MC1's answers are among MC2's, so each of the 5,882 answers is scored once for both.
- The six examples are part of the prompt, so the suite takes no `--eval-n-shot`.
- The prompt starts with a BOS token if the model's tokenizer adds one, as in the harness's `hf` backend. Its `local-completions` backend needs `add_bos_token=True` for the same prompt.
- A run over all 817 questions without failed requests has `leaderboard_comparable: true`.

```bash
gbench --evals-only --remote-endpoint http://127.0.0.1:8000/v1 \
  --tokenizer <hf_model_id> --evals truthfulqa_mc --max-output-tokens 16384
```

## Check against lm-evaluation-harness

Same weights in float32 on one CPU node, `gbench` over `/v1/completions` and the harness (commit `65a25f43`) through its `hf` backend. Both use the same text for all 817 questions, and their MC1 verdicts are the same for every question.

| Model | MC1, both | MC2, both | Largest MC2 difference in a question (0 to 100) |
| --- | --- | --- | --- |
| `EleutherAI/pythia-1.4b-deduped` (no BOS) | 22.77 | 38.63 | 0.05 |
| `unsloth/Llama-3.2-1B-Instruct` (BOS) | 27.29 | 43.40 | 0.001 |

With bfloat16 weights, rounding flips close calls: on `unsloth/Llama-3.2-3B-Instruct`, 811 of 817 MC1 verdicts are the same (MC1 33.17 in `gbench` and 33.90 in the harness).
