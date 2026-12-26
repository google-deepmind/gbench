# `facts_grounding`: FACTS Grounding

Google DeepMind's FACTS Grounding ([arXiv 2501.03200](https://arxiv.org/abs/2501.03200)): does a
long answer stay within the document it was given? Each example asks a question about one document,
or for a summary or a rewrite of it. A reply counts when it answers the request and the document
supports every claim in it.

**Pillar:** `4. LONG CONTEXT & RETRIEVAL`
**Runner:** `gbench/third_party/eval_suites/facts_grounding.py`

## Dataset
- `google/FACTS-grounding-public`, config `examples`, split `public`, pinned at revision
  `11b6961370aa0ac73c91d58e35317e724b2ac765`: 860 examples, CC BY 4.0, not gated.
- Half of the documents are under 7,000 characters, the longest has 153,329 (up to 32k tokens
  according to the paper).
- The model gets `full_prompt` (instructions, request and document) as its only message. No
  `max_tokens` is sent, as in the benchmark's notebook, so `--max-output-tokens` has no effect.
- gBench asks all 860, the number in the paper and on the dataset card, although some are faulty
  (rows counted from 0). The model's prompt does not fit the document or the request that the judge
  gets:
  - the prompt of row 602 lacks its document, and that of row 798 has another one;
  - those of rows 44, 193, 448, 585 and 763 have document text that the judge's copy lacks, and
    those of rows 70 and 485 only a part of the judge's document;
  - those of rows 325, 540, 815 and 822 ask another question, and that of row 613 asks none.
- The copy of the data on Kaggle (version 17) leaves out rows 29, 431, 602 and 834.

## Judging
The judging is that of version 2 ([arXiv 2512.10791](https://arxiv.org/abs/2512.10791), section 6),
with both prompts verbatim and the parsing of its [starter
notebook](https://www.kaggle.com/code/prathameshbang/facts-grounding-v2-benchmark-starter) (version
4). For each reply the Gemini judge cascade, at temperature 0:

1. answers the example itself, as a baseline;
2. rates how the reply follows the request's instructions, next to the baseline and without the
   document. `Major Issue(s)` makes the reply ineligible (`INELIGIBLE`), so it scores 0;
3. labels every sentence of an eligible reply `supported`, `not_supported` or `no_rad` (it makes no
   claim to check). The reply is `GROUNDED` when no sentence has another label than `supported` or
   `no_rad`, else `NOT_GROUNDED`.

Besides the single judge (see `leaderboard_comparable` below), three things differ from the
notebook:

- A verdict that can't be read is a judge failure (`JUDGE_FAILED`) and leaves the example out of the
  score: a reply of the judge without a rating or without a labelled sentence, or one that stops at
  the judge's token limit before it labels a sentence `not_supported`. The notebook counts a missing
  rating as eligible, no sentence as unsupported, and sentences without a label as supported. (Next
  to labelled ones, gBench does the last too.)
- The instructions for steps 2 and 3 are the judge's system instruction. The notebook gives its
  library a system and a user message, and the library sends the printed list as one user message.
- A request without a reply or a judge outage leaves the example out, and an empty reply scores 0
  without the judge. The notebook has its judges read a blank reply, takes a failed rating call as
  eligible and a failed labelling call as unsupported.

## Result
- `accuracy` (headline): `GROUNDED` replies / scored examples, in percent. An empty reply scores 0
  and is not sent to the judge.
- `headline_metrics`: `factuality_score` (the headline), `eligible_rate` (eligible replies / scored
  examples) and `supported_given_eligible_rate` (`GROUNDED` replies / eligible replies). `grades`
  has the counts.
- Examples left out of the score: requests without a reply and judge failures (together
  `scoring_excluded`, the latter alone `judge_failures`), and judge outages (`judge_outages`). With
  any of them, or an empty reply, the run is `completed_with_errors`. It is `failed` if nothing was
  scored or `failed_requests` (requests without a reply, empty replies and judge failures) is the
  whole run.
- `replies_cut_off_by_budget` counts the replies that ended with the context window
  (`replies_cut_off_in_reasoning` those of them without an answer). They are scored as they are.
- `gbench --merge` computes all of these again over the union of the shards.
- Each trace has a `judge_grade`. A judged one also has the last `judge_reply`,
  `instruction_following` and, if eligible, `sentence_labels`.
- `leaderboard_comparable` is **False**. The benchmark has two judges, Gemini 2.5 Flash and GPT-5: a
  reply is ineligible only if both find major issues, and their verdicts on the document are
  averaged. The leaderboard's score also covers 859 private examples.

## Requirements
- `GEMINI_API_KEY` (or `GEMINI_API_KEYS`).
- Up to 3 judge calls per example, so up to 2,580 for the 860. Two of the three carry the document
  (up to 153,329 characters).
- A context window that holds the document and the reply.

## Example
```bash
export GEMINI_API_KEY=...
gbench --remote-endpoint http://127.0.0.1:8000/v1 --tokenizer <model> --evals facts_grounding --eval-limit 20 --max-output-tokens 16384
```
