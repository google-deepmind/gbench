# IFBench (`ifbench`)

**Pillar:** 1. General Knowledge & Scientific Reasoning (`--evals all`)
**Dataset:** [`allenai/IFBench_test`](https://huggingface.co/datasets/allenai/IFBench_test), 300 prompts, pinned revision `ed7c1245`. License: ODC-BY 1.0.

Ai2's IFBench ([arXiv 2507.02833](https://arxiv.org/abs/2507.02833)) follows [IFEval](ifeval.md) with 58 other kinds of constraints, to see whether a model follows precise instructions in general or only those it was trained on. Each prompt is a user request with one or two of them, such as "Include exactly 7 numbers in the response." or "Alternate between words with odd and even numbers of syllables."

## Prompt & Scoring

- The model gets the prompt as it is, in one message.
- Sampling is greedy, as in the [authors' runs](https://github.com/allenai/IFBench#readme). They choose the token limit by the type of model, so the run's own budget applies. With `--thinking`, the temperature is 1.0.
- The authors' code (commit `36e538d6`, vendored in `gbench/third_party/eval_suites/_ifbench_vendor/`) checks the reply without its thinking, which the server has to return separately (vLLM: `--reasoning-parser`). There is no judge.
  - The strict check takes the reply as it is.
  - The loose check also accepts a reply that follows the constraint without its first line, its last line or its asterisks. This leaves out an introduction such as "Here is the text:" and Markdown emphasis.
- `accuracy` is the share of prompts whose constraints are all followed under the loose check. This is the paper's score. The [Gemma 4 report](https://arxiv.org/abs/2607.02770) also has IFBench but doesn't say which check it uses.
- `headline_metrics` has the share of prompts and the share of constraints (`instruction_level`), each under both checks.
- `category_accuracy` groups the prompts by the category of their first constraint (count, custom, format, ratio, repeat, sentence or words), `constraint_accuracy` has every constraint.
- `leaderboard_comparable` is true for a full, greedy run without decoding penalties in which no request failed, came back empty or was cut off. A `--thinking` run also needs `--temperature 0`: the authors ran thinking models greedily too.

```bash
gbench --evals-only --remote-endpoint http://127.0.0.1:8000/v1 \
  --tokenizer <hf_model_id> --evals ifbench --max-output-tokens 16384
```

## Requirements

The checkers use `nltk`, `emoji` and `syllapy`, which are in the `evals` extra, and three data packages of NLTK:

```bash
python -m nltk.downloader punkt_tab stopwords averaged_perceptron_tagger_eng
```

Without them the suite stops with `infra_required` before the first request.

## Check against the paper

Qwen2.5-7B-Instruct on all prompts (bfloat16, at most 8,192 output tokens, which cut off 10 replies):

| | gbench | Paper |
|---|---|---|
| Prompts, loose check | 29.3 | 31.3 |

The suite's verdicts on these replies, and on the 300 sample replies in the authors' repository, are the same as those of their code.

## Differences from the paper and the authors' code

- The paper's scores are over 294 prompts. A processing error had dropped keys 269 to 274 from the data and broken key 268, which the authors [fixed](https://huggingface.co/datasets/allenai/IFBench_test/discussions/2) in October 2025. On the other 293 prompts the run above gets 29.4.
- The authors have changed some checkers since the paper. With their code from then (commit `8a66c069`), the run above gets 29.0: 7 prompts have another verdict.
- Their three CSV checkers raise an exception on some broken tables, which would end the run: all three on a lone carriage return, `custom:csv_quotes` also on an empty cell without quotes. gbench counts such a reply as not following the constraint.
