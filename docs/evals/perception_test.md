# `perception_test`: Perception Test

Google DeepMind's Perception Test ([arXiv 2305.13786](https://arxiv.org/abs/2305.13786)): questions
about short filmed scenes, with three answers to choose from. What was moved, how often, in which
order, and what would happen next?

**Pillar:** `6. MULTIMODAL VISION & GROUNDING` (named-only, because a full run downloads 67 GB)
**Runner:** `gbench/third_party/eval_suites/perception_test.py`

## Dataset
- The validation split of the multiple-choice task: 19,140 questions about 5,260 videos of 9 to 36
  seconds, CC BY 4.0, not gated. The answers of the test split are not public.
- The files come from the authors' bucket (`dm-perception-test`), each at one generation. The
  questions and the list of cuts are pinned by SHA-256.
- The videos are in one zip of 75 GB. gbench reads its index and fetches only the videos that a run
  needs, about 13 MB each, and checks them against the CRC-32 in the index. They stay in
  `$GBENCH_CACHE_DIR/perception_test` for the next run.
- 362 of the videos go on after the point where an answer shows, such as the end of a cup game. The
  authors publish the frame at which to cut each of them. `ffmpeg` cuts without re-encoding, at
  that frame or up to three frames before it.

## Request
- One message: the video file as a `video_url` part (base64), then the question, the answers as
  `A.` to `C.`, and "Answer with the option's letter from the given choices directly." The authors
  publish no prompt, so this is the one of lmms-eval's task `perceptiontest_val_mc` (@42296f8f).
- The server takes the frames out of the video, and the score depends on how many. vLLM takes 32
  evenly spaced ones for most models; `--media-io-kwargs '{"video": {"num_frames": 64}}'` changes
  that. Newer versions sample some model families in their own way: Qwen-VL gets 2 frames per
  second, whatever `num_frames` says. Give the server's version and this setting with a score.
- `GBENCH_PERCEPTION_TEST_FRAMES=16` sends 16 evenly spaced frames as images instead (128 at most),
  for a model that takes no video. If the model's config doesn't say how many tokens an image takes,
  gbench counts 1,120 (17,920 for 16 images); `GBENCH_IMAGE_SOFT_TOKENS` changes that.
- Before any video is fetched, a tiny video (or tiny images) shows whether the endpoint takes it and
  adds it to the prompt. If not, the suite stops with `infra_required`.

## Result
- `accuracy` (headline): right answers / scored questions, in percent. The reply is read with
  `option_letters.extract_letter`. One without a readable letter counts as wrong;
  `replies_without_a_letter` has their number.
- To compare: guessing gets 33.3, and the most frequent answer to each question in the training set
  gets 55.1 without the video (both from the paper).
- `--eval-limit` takes about equally many questions from each area and type of reasoning, while 83%
  of all questions are descriptive. So a limited accuracy is no estimate of the full one: a full
  run of LLaVA-OneVision 0.5B got 48.8, but 37 on the questions of `--eval-limit 100`.
- `headline_metrics` has the accuracy by area and by type of reasoning, `skill_accuracy` that of the
  34 skills. As in the authors'
  [notebook](https://github.com/google-deepmind/perception_test/blob/main/baselines/mc_vqa.ipynb), a
  question has several skills and counts in the area of each.
- `gbench --merge` computes all of these again over the union of the shards. A shard has whole
  videos, so no two shards fetch the same one.
- `video_input` is `video_url`, or `image_url` with `frames_per_video`. Scores of the two do not
  compare.
- `leaderboard_comparable` is **False**. The challenge's leaderboard uses the test split, and the
  prompt is not the authors'. The reason also says how the videos were sent.

## Requirements
- An endpoint that takes `video_url` parts with base64 data, or images with
  `GBENCH_PERCEPTION_TEST_FRAMES`. The largest video has 137 MB, a third more as base64.
- `ffmpeg` on `PATH`: it cuts videos and takes the frames. `gbench --preflight` checks for it.
- Free space for the videos: 67 GB for a full run, about 1.5 GB for `--eval-limit 100`. The cut
  copies take 3 GB more in a full run, and 16 frames per video about 14 GB more.

## Example
```bash
gbench --remote-endpoint http://127.0.0.1:8000/v1 --tokenizer <model> --evals perception_test --eval-limit 100 --max-output-tokens 16384
```
