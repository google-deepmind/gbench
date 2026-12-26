# BIG-Bench Extra Hard (`bbeh`)

**Pillar:** 1. General Knowledge & Scientific Reasoning (`--evals all`)
**Dataset:** [`BBEH/bbeh`](https://huggingface.co/datasets/BBEH/bbeh), 4,520 questions, pinned revision `08e07a80`. It has the same questions in the same order as the [authors' repository](https://github.com/google-deepmind/bbeh). The dataset card is tagged Apache 2.0 but refers to the repository's license section, which puts the data under CC BY 4.0.

Google DeepMind's BIG-Bench Extra Hard ([arXiv 2502.19187](https://arxiv.org/abs/2502.19187)) replaces each of BIG-Bench Hard's 23 tasks with a harder one that tests a similar skill, such as deduction, counting, sorting, humor or finding causes. Every task has 200 questions, `disambiguation_qa` has 120. Half of the questions have under 2,500 characters, the longest has 32,064.

## Prompt & Scoring

- The model gets one message: the question, a blank line and the paper's instruction (appendix C) to think step by step and to give the answer after `The answer is:`. The paper doesn't say how it joins the two.
- Sampling is greedy with at most 8,192 output tokens, as the authors ran models without thinking ([first author's answer](https://github.com/google-deepmind/bbeh/issues/9), the paper doesn't say). With `--thinking`, the temperature is 1.0 and the run's own token budget applies.
- The authors' `evaluate.py` (commit `80d12ca9`) scores the reply. It compares what follows the last `The answer is:` with the target. Case, a space after a comma, and single quotes, square brackets or bold around the answer make no difference. Most other formatting does: `The answer is: "unknown"` and `**The answer is:** unknown` are wrong for the target `unknown`. An empty reply is wrong. There is no judge.
- `accuracy` is the share of all questions answered correctly, the paper's micro average. Table 5 of the [Gemma 4 report](https://arxiv.org/abs/2607.02770) has the same average.
- `headline_metrics` adds two more:
  - `harmonic_mean`: the paper's main score, by which its leaderboard is sorted. It is the harmonic mean of the 23 accuracies after adding 1 to each, so a few weak tasks pull it down (and a perfect run gets 101).
  - `mini_accuracy`: the accuracy on BBEH Mini, 20 questions of each task.
- `category_accuracy` has the accuracy of each task.
- `leaderboard_comparable` is true for a full, greedy run without decoding penalties in which no request failed, came back empty or was cut off. A reply that stops at the 8,192 tokens is scored as it stands and isn't counted as cut off. A `--thinking` run also needs `--temperature 0`: the authors ran thinking models greedily too, with as many tokens as the API allowed.

```bash
gbench --evals-only --remote-endpoint http://127.0.0.1:8000/v1 \
  --tokenizer <hf_model_id> --evals bbeh --max-output-tokens 16384
```

## Check against published scores

On all 4,520 questions:

| | gBench | Published |
|---|---|---|
| Gemma 4 E2B with `--thinking` | 21.7 | 21.9 (Gemma 4 report) |
| Qwen2.5-7B-Instruct | 11.5 | 12.1 (paper) |
| Qwen2.5-7B-Instruct, harmonic mean | 3.2 | 3.0 (paper) |

E2B ran with `--max-output-tokens 32768`, which cut off 30 replies. Qwen's replies come from a separate script with the same prompt and at most 4,096 output tokens, which cut off 10; gBench scored them. The paper's 12.1 follows from the accuracy of each task in its table 2. Table 4 has 12.5, the average over the tasks.

## Known errors in the data

The published scores come from the same questions, so gBench keeps these:

- 11 targets of `linguini` end with a period. The scorer removes a final period from the reply but not from the target, so the right answer counts as wrong.
- One `linguini` prompt is there seven times. It asks for ten blanks, but each copy has only one of them as its target, and the prompt doesn't say which. One `spatial_reasoning` question is there twice. The authors mention both.
