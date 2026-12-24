# -*- coding: utf-8 -*-
# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# Evaluation Suite: perception_test
# Description: Google DeepMind Perception Test (questions about short videos)

"""gbench native built-in runner for perception_test (Multimodal Vision &
Grounding).

Perception Test (Google DeepMind, arXiv:2305.13786), multiple-choice task,
validation split: 19,140 questions with three options each about 5,260 videos
of 9 to 36 seconds.

- The videos are in one zip of 75 GB. The suite reads its index and fetches
  only the videos that a run needs, each checked against the index's CRC-32.
- 362 of the videos go on after the point where an answer shows. The authors
  publish the frame at which to cut each. `ffmpeg` cuts it there, or up to
  three frames before, without re-encoding.
- The endpoint gets the video file and samples its frames itself. For a model
  that takes images only, GBENCH_PERCEPTION_TEST_FRAMES=N sends N evenly spaced
  frames as images instead.

The authors publish no prompt, so it is the one of lmms-eval's task
perceptiontest_val_mc. The scoring, `TAG_AREA` included, follows the authors'
notebook (baselines/mc_vqa.ipynb of google-deepmind/perception_test, Apache
2.0).

Sampling: gbench's temperature (0.0, or 1.0 with `--thinking`; override with
--temperature or GBENCH_PERCEPTION_TEST_TEMPERATURE).
"""

import bz2
import concurrent.futures
import hashlib
import http.client
import io
import json
import logging
import os
import shutil
import subprocess
import tempfile
import zipfile
import zlib
from typing import Any, Callable, Dict, List, Optional, Tuple

import requests
from tqdm import tqdm

from .base import (
    MediaFile,
    add_comparability_reason,
    apply_shard,
    download,
    endpoint_auth_headers,
    finalize_shard_fields,
    gbench_cache_dir,
    is_scored,
    run_eval_suite,
    strip_thinking_tags,
)
from .limit_plan import base_attempts, eval_limit_plan
from .metrics import record_budget_cutoffs
from .option_letters import extract_letter
from .sampling import presharded_for_base, stratified_sample
from .swebench_common import infra_required

logger = logging.getLogger(__name__)

PILLAR = "Multimodal Vision & Grounding"
DOCS_URL = "docs/evals/perception_test.md"
FRAMES_ENV = "GBENCH_PERCEPTION_TEST_FRAMES"

_BUCKET = "https://storage.googleapis.com/dm-perception-test/"
#: The bucket's files, each at one generation: a changed file has another.
_QUESTIONS = ("zip_data/mc_question_valid_annotations.zip"
              "?generation=1686575054970958")
_QUESTIONS_SHA256 = (
    "3f3ebb388b042e35d5c07fa6e2404d78feb63e4e477740948fc92dfc83c480ad")
_CUT_FRAMES = ("misc/cut_frame_mapping_valid.json"
               "?generation=1692694363800279")
_CUT_FRAMES_SHA256 = (
    "3cd9ae2d56f28ba70fa80ccca04aca6481ebab1bf1099f3aabe92afad89a67f7")
_VIDEOS = "zip_data/valid_videos.zip?generation=1685479088600941"
_VIDEOS_SIZE = 75_375_143_328
_FULL_SIZE = 19_140
#: The most frames to send as images: the shortest video shows 139.
_MAX_FRAMES = 128
_DOWNLOAD_TIMEOUT_S = 120
_PROBE_TIMEOUT_S = 60

LETTERS = "ABC"
PROMPT_END = "Answer with the option's letter from the given choices directly."

#: The area of every skill tag (the notebook's TAG_AREA).
TAG_AREA = {
    "change detection": "memory",
    "event recall": "memory",
    "sequencing": "memory",
    "visual discrimination": "memory",
    "action counting": "abstraction",
    "event counting": "abstraction",
    "feature matching": "abstraction",
    "object counting": "abstraction",
    "pattern breaking": "abstraction",
    "pattern discovery": "abstraction",
    "collision": "physics",
    "conservation": "physics",
    "containment": "physics",
    "material": "physics",
    "motion": "physics",
    "occlusion": "physics",
    "object attributes": "physics",
    "object permanence": "physics",
    "quantity": "physics",
    "solidity": "physics",
    "spatial relations": "physics",
    "stability": "physics",
    "action recognition": "semantics",
    "adversarial action": "semantics",
    "colour recognition": "semantics",
    "distractor action": "semantics",
    "distractor object": "semantics",
    "general knowledge": "semantics",
    "language": "semantics",
    "object recognition": "semantics",
    "part recognition": "semantics",
    "place recognition": "semantics",
    "state recognition": "semantics",
    "task completion": "semantics",
}

#: Eight gray frames of 64x64 pixels in two seconds (H.264): the video of the
#: request that asks whether the endpoint takes any.
_PROBE_VIDEO = (
    "AAAAIGZ0eXBpc29tAAACAGlzb21pc28yYXZjMW1wNDEAAAAIZnJlZQAAAGdtZGF0AAAAFGWI"
    "hAS8mKDJycnXXXXXXXXXXXXgAAAABkGaOAl4RgAAAAdBmlQCXhGAAAAABkGaYBLwjAAAAAZB"
    "moAS8IwAAAAGQZqgEvCMAAAABkGawBHwjAAAAAZBmuAQ8IwAAAMfbW9vdgAAAGxtdmhkAAAA"
    "AAAAAAAAAAAAAAAD6AAAB9AAAQAAAQAAAAAAAAAAAAAAAAEAAAAAAAAAAAAAAAAAAAABAAAA"
    "AAAAAAAAAAAAAABAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAgAAAm50cmFrAAAA"
    "XHRraGQAAAADAAAAAAAAAAAAAAABAAAAAAAAB9AAAAAAAAAAAAAAAAAAAAAAAAEAAAAAAAAA"
    "AAAAAAAAAAABAAAAAAAAAAAAAAAAAABAAAAAAEAAAABAAAAAAAAkZWR0cwAAABxlbHN0AAAA"
    "AAAAAAEAAAfQAAAAAAABAAAAAAHmbWRpYQAAACBtZGhkAAAAAAAAAAAAAAAAAABAAAAAgABV"
    "xAAAAAAALWhkbHIAAAAAAAAAAHZpZGUAAAAAAAAAAAAAAABWaWRlb0hhbmRsZXIAAAABkW1p"
    "bmYAAAAUdm1oZAAAAAEAAAAAAAAAAAAAACRkaW5mAAAAHGRyZWYAAAAAAAAAAQAAAAx1cmwg"
    "AAAAAQAAAVFzdGJsAAAAuXN0c2QAAAAAAAAAAQAAAKlhdmMxAAAAAAAAAAEAAAAAAAAAAAAA"
    "AAAAAAAAAEAAQABIAAAASAAAAAAAAAABDExhdmMgbGlieDI2NAAAAAAAAAAAAAAAAAAAAAAA"
    "AAAAGP//AAAAL2F2Y0MBQsAK/+EAF2dCwArZBCbARAAAAwAEAAADACA8SJkgAQAFaMuA5LIA"
    "AAAQcGFzcAAAAAEAAAABAAAAFGJ0cnQAAAAAAAABfAAAAAAAAAAYc3R0cwAAAAAAAAABAAAA"
    "CAAAEAAAAAAUc3RzcwAAAAAAAAABAAAAAQAAABxzdHNjAAAAAAAAAAEAAAABAAAACAAAAAEA"
    "AAA0c3RzegAAAAAAAAAAAAAACAAAABgAAAAKAAAACwAAAAoAAAAKAAAACgAAAAoAAAAKAAAA"
    "FHN0Y28AAAAAAAAAAQAAADAAAAA9dWR0YQAAADVtZXRhAAAAAAAAACFoZGxyAAAAAAAAAABt"
    "ZGlyYXBwbAAAAAAAAAAAAAAAAAhpbHN0")
#: A gray image of 64x64 pixels (PNG), for the same request with FRAMES_ENV.
#: One pixel is not enough: the image processors of transformers 4 refuse it.
_PROBE_IMAGE = (
    "iVBORw0KGgoAAAANSUhEUgAAAEAAAABACAAAAACPAi4CAAAAK0lEQVR42u3MMREAAAgEoNfk"
    "RjeEmwcBqMlNRyAQCAQCgUAgEAgEAsHzYAFAdAEArKmlZAAAAABJRU5ErkJggg==")


def check_perception_test_prerequisites() -> Tuple[bool, str]:
    """Whether there is an ffmpeg: it cuts 362 videos and takes frames."""
    if shutil.which("ffmpeg"):
        return True, ""
    return False, ("`ffmpeg` is not on PATH. It cuts the videos that go on "
                   "after an answer shows.")


def _get(name: str, start: int = 0, size: Optional[int] = None) -> bytes:
    """A file of the bucket, or `size` bytes of it from `start` on."""
    return download(_BUCKET + name, timeout=_DOWNLOAD_TIMEOUT_S,
                    part=None if size is None else (start, size))


def _make(paths: List[str], write: Callable[[str], None]) -> List[str]:
    """`paths`, files of one folder, made by `write` if one is missing.

    `write` gets a temporary folder to put them in, so a run that stops or
    runs at the same time never leaves a part of a file."""
    if not all(os.path.exists(path) for path in paths):
        folder = os.path.dirname(paths[0])
        os.makedirs(folder, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=folder) as tmp:
            write(tmp)
            for path in paths:
                os.replace(os.path.join(tmp, os.path.basename(path)), path)
    return paths


def _cached(*parts: str) -> str:
    return os.path.join(gbench_cache_dir(), "perception_test", *parts)


def _pinned(name: str, sha256: str) -> bytes:
    """The content of a small file of the bucket. A cached one with another
    content than the pinned one is fetched again."""
    def is_pinned(data: bytes) -> bool:
        return hashlib.sha256(data).hexdigest() == sha256

    def write(folder: str) -> None:
        data = _get(name)
        if not is_pinned(data):
            raise ValueError(f"sha256 mismatch: {_BUCKET}{name} is not the "
                             f"pinned file ({sha256})")
        with open(os.path.join(folder, os.path.basename(path)), "wb") as fh:
            fh.write(data)

    def read() -> bytes:
        with open(_make([path], write)[0], "rb") as fh:
            return fh.read()

    path = _cached(os.path.basename(name.partition("?")[0]))
    try:
        data = read()
        if not is_pinned(data):
            logger.warning("[perception_test] %s is not the pinned file, "
                           "fetching it again", path)
            os.remove(path)
            data = read()
        return data
    except (OSError, ValueError, http.client.HTTPException) as e:
        raise infra_required(
            "perception_test",
            f"Could not get the questions from {_BUCKET}: {e}.",
            DOCS_URL) from e


class _VideoZip(io.RawIOBase):
    """The zip of the videos, read by range requests."""

    def __init__(self) -> None:
        super().__init__()
        self.position = 0

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.position

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        self.position = offset + (0, self.position, _VIDEOS_SIZE)[whence]
        return self.position

    def readinto(self, buffer: Any) -> int:
        size = min(len(buffer), _VIDEOS_SIZE - self.position)
        if size <= 0:
            return 0
        try:
            buffer[:size] = _get(_VIDEOS, self.position, size)
        except OSError as e:
            # zipfile would replace it with "File is not a zip file".
            raise ValueError(str(e)) from e
        self.position += size
        return size


def _video_index() -> Dict[str, zipfile.ZipInfo]:
    """Video -> its entry in the zip's index."""
    with zipfile.ZipFile(io.BufferedReader(_VideoZip(), 1 << 20)) as zf:
        return {os.path.basename(info.filename)[:-len(".mp4")]: info
                for info in zf.infolist() if info.filename.endswith(".mp4")}


def _download(info: zipfile.ZipInfo, folder: str) -> None:
    """Put one video of the zip into `folder`. It takes a single request: in
    this zip the data follow a header of 30 bytes and the name."""
    header = 30 + len(info.filename)
    data = _get(_VIDEOS, info.header_offset, header + info.compress_size)
    video = bz2.decompress(data[header:])
    if len(video) != info.file_size or zlib.crc32(video) != info.CRC:
        raise ValueError(f"{info.filename}: the CRC-32 is not the zip's")
    path = os.path.join(folder, os.path.basename(info.filename))
    with open(path, "wb") as fh:
        fh.write(video)


def _ffmpeg(source: str, options: List[str], target: str) -> str:
    """Run ffmpeg on `source` and return what it prints (target "-")."""
    run = subprocess.run(
        ["ffmpeg", "-nostdin", "-loglevel", "error", "-i", source, *options,
         target], capture_output=True, text=True, check=False)
    if run.returncode:
        raise ValueError(f"ffmpeg failed on {source}: {run.stderr[-300:]}")
    return run.stdout


def _times(source: str) -> List[int]:
    """When each frame of a video is shown, in the order they are stored."""
    packets = _ffmpeg(
        source, ["-map", "0:v:0", "-c", "copy", "-f", "framecrc"], "-")
    return [int(line.split(",")[2]) for line in packets.splitlines()
            if not line.startswith("#")]


def _packets_before(times: List[int], end: int) -> int:
    """The most packets, up to `end`, that are the first frames of a video
    without a gap: `end`, or a few less. A frame can be stored after a later
    one that it is predicted from."""
    shown = sorted(times)
    return next(n for n in range(end, 0, -1)
                if max(times[:n]) == shown[n - 1])


def _cut(source: str, end: int) -> str:
    """The video without its frames from `end` on, and without their sound."""
    def write(folder: str) -> None:
        packets = _packets_before(_times(source), end)
        _ffmpeg(source, ["-frames:v", str(packets), "-c", "copy"],
                os.path.join(folder, os.path.basename(path)))

    path = _cached("cut", os.path.basename(source))
    return _make([path], write)[0]


def _frames(source: str, end: int, count: int) -> List[str]:
    """`count` evenly spaced frames, the first and the last included, of a
    video that is cut at frame `end` (-1: it is not)."""
    def write(folder: str) -> None:
        # The metadata of 165 videos have a few frames too many or too few.
        last = (len(_times(source)) if end == -1 else end) - 1
        shown = [f"eq(n,{round(i * last / max(count - 1, 1))})"
                 for i in range(count)]
        # Newer ffmpegs (7.1.5, 8.1, 9) read at most 100 terms in a row, and
        # 7.x knows no frame rate after setpts: without -r it drops frames.
        select = "+".join(f"({'+'.join(shown[i:i + 50])})"
                          for i in range(0, count, 50))
        _ffmpeg(source, ["-vf", f"select='{select}',setpts=N/TB", "-r", "1",
                         "-frames:v", str(count), "-q:v", "2"],
                os.path.join(folder, f"{name}-%03d.jpg"))

    name = os.path.splitext(os.path.basename(source))[0]
    return _make([_cached(f"frames-{count}", f"{name}-{i + 1:03d}.jpg")
                  for i in range(count)], write)


def _fetch_media(videos: Dict[str, int],
                 frames: int) -> Dict[str, List[Dict[str, Any]]]:
    """Video -> the parts of a request that show it. `videos` has the frame at
    which each is cut (-1: it is not)."""
    def fetch(video: str) -> Tuple[str, List[Dict[str, Any]]]:
        end = videos[video]
        path = _make([path_of[video]],
                     lambda folder: _download(index[video], folder))[0]
        if frames:
            shown = _frames(path, end, frames)
        else:
            shown = [path if end == -1 else _cut(path, end)]
        kind = "image_url" if frames else "video_url"
        return video, [{"type": kind, kind: {"url": MediaFile(p)}}
                       for p in shown]

    path_of = {video: _cached("videos", f"{video}.mp4") for video in videos}
    try:
        missing = [v for v in videos if not os.path.exists(path_of[v])]
        index = _video_index() if missing else {}
        need = sum(index[v].file_size for v in missing)
        os.makedirs(_cached(), exist_ok=True)
        free = shutil.disk_usage(_cached()).free
        if need > free:
            raise ValueError(f"{len(missing)} videos need {need / 1e9:.1f} GB "
                             f"in {_cached()}, which has {free / 1e9:.1f} GB")
        with concurrent.futures.ThreadPoolExecutor(
                min(16, (os.cpu_count() or 1) + 4)) as pool:
            return dict(tqdm(pool.map(fetch, videos), total=len(videos),
                             desc="Videos [Perception Test]"))
    except (OSError, ValueError, zipfile.BadZipFile,
            http.client.HTTPException) as e:
        raise infra_required(
            "perception_test",
            f"Could not get the videos from {_BUCKET}: {e}.",
            DOCS_URL) from e


def _load_perception_test_samples(
    limit: Optional[int] = None,
    frames: int = 0,
) -> List[Tuple[List[Dict[str, Any]], Any, Dict[str, Any]]]:
    archive = io.BytesIO(_pinned(_QUESTIONS, _QUESTIONS_SHA256))
    with zipfile.ZipFile(archive) as zf:
        videos = json.loads(zf.read("mc_question_valid.json"))
    cut_at = json.loads(_pinned(_CUT_FRAMES, _CUT_FRAMES_SHA256))

    # A shard gets whole videos, so no two shards fetch the same one.
    rows = [{**question, "video": video}
            for video in apply_shard(list(videos), "perception_test")[0]
            for question in videos[video]["mc_question"]]
    rows = stratified_sample(rows, limit,
                             lambda r: (r["area"], r["reasoning"]),
                             seed="perception_test")
    media = _fetch_media({row["video"]: cut_at[row["video"]] for row in rows},
                         frames)

    samples = []
    for row in rows:
        options = [f"{letter}. {option}"
                   for letter, option in zip(LETTERS, row["options"])]
        prompt = "\n".join([row["question"], *options, PROMPT_END])
        samples.append((
            [{"role": "user", "content": [
                *media[row["video"]], {"type": "text", "text": prompt}]}],
            {"answer": LETTERS[row["answer_id"]], "tags": row["tag"]},
            {"category": row["reasoning"],
             "sample_id": f"{row['video']}/{row['id']}"}))
    return samples


def _letter(reply: Any) -> Optional[str]:
    return extract_letter(strip_thinking_tags(str(reply or "")), LETTERS)


def score_perception_test(reply: str, gold: Dict[str, Any]) -> bool:
    """Whether the option that a reply picks is the right one."""
    return _letter(reply) == gold["answer"]


def _check_endpoint(base_url: str, model_name: str, frames: int) -> None:
    """Raise unless the endpoint takes a small video (or `frames` images) and
    its model reads it: to find that out before the videos are fetched."""
    if frames:
        parts = [{"type": "image_url", "image_url": {
            "url": f"data:image/png;base64,{_PROBE_IMAGE}"}}] * frames
    else:
        parts = [{"type": "video_url", "video_url": {
            "url": f"data:video/mp4;base64,{_PROBE_VIDEO}"}}]
    text = {"type": "text", "text": "Reply OK."}

    def prompt_tokens(content: List[Dict[str, Any]]) -> int:
        resp = requests.post(
            f"{base_url.rstrip('/')}/chat/completions",
            json=dict(model=model_name, max_tokens=1, temperature=0.0,
                      messages=[{"role": "user", "content": content}]),
            headers=endpoint_auth_headers(), timeout=_PROBE_TIMEOUT_S)
        if not resp.ok:
            raise ValueError(f"HTTP {resp.status_code}: {resp.text}")
        return (resp.json().get("usage") or {}).get("prompt_tokens") or 0

    try:
        added = prompt_tokens([*parts, text]) - prompt_tokens([text])
        problem = "" if added > 0 else "it added no tokens to the prompt"
    except (requests.RequestException, ValueError) as e:
        problem = str(e)
    if problem:
        what = f"{frames} images" if frames else "a video"
        hint = "" if frames else (
            f" For a model that takes images only, set {FRAMES_ENV}=16.")
        raise infra_required(
            "perception_test", f"The endpoint did not take {what} in a "
            f"request ({problem[:300]}).{hint}", DOCS_URL)


def _record_rates(result: Dict[str, Any]) -> None:
    """Set the accuracy by area, type of reasoning and skill as the notebook
    computes them: a question counts once in the area of each of its tags."""
    counts: Dict[str, Dict[str, List[int]]] = {
        "area": {}, "reasoning": {}, "skill": {}}
    unread = 0
    for trace in result.get("sample_traces") or []:
        if not is_scored(trace):
            continue
        unread += _letter(trace.get("response_text")) is None
        tags = trace["gold_answer"]["tags"]
        for kind, names in (
                ("area", {TAG_AREA[tag] for tag in tags}),
                ("reasoning", {trace["category"]}), ("skill", set(tags))):
            for name in names:
                right_all = counts[kind].setdefault(name, [0, 0])
                right_all[0] += bool(trace.get("is_correct"))
                right_all[1] += 1
    rates = {kind: {name: round(right / total * 100.0, 2)
                    for name, (right, total) in sorted(by_name.items())}
             for kind, by_name in counts.items()}
    result["headline_metrics"] = {
        "top1_accuracy": result["accuracy"],
        **{f"{name}_accuracy": rate for name, rate in rates["area"].items()},
        **{f"{name}_accuracy": rate
           for name, rate in rates["reasoning"].items()},
    } if result.get("accuracy") is not None else {}
    result["skill_accuracy"] = {
        name: {"accuracy": rate, "correct": counts["skill"][name][0],
               "total": counts["skill"][name][1]}
        for name, rate in rates["skill"].items()}
    result["replies_without_a_letter"] = unread


def merge_shards(results: List[Dict[str, Any]]) -> Dict[str, Any]:
    """gbench --merge: the generic merge, and the rates over the union."""
    from ...merge import generic_merge

    rates = ("headline_metrics", "skill_accuracy", "replies_without_a_letter")
    merged = generic_merge("perception_test", [
        {k: v for k, v in r.items() if k not in rates} for r in results])
    _record_rates(merged)
    return merged


def run_perception_test(
    model_name: str,
    base_url: str,
    concurrency: int,
    enable_thinking: bool = False,
    **kwargs,
) -> Dict[str, Any]:
    """Execute perception_test native built-in evaluation suite."""
    setting = os.environ.get(FRAMES_ENV) or "0"
    if not setting.isdigit() or int(setting) > _MAX_FRAMES:
        raise ValueError(f"{FRAMES_ENV} must be an integer up to "
                         f"{_MAX_FRAMES}, got {setting!r}")
    frames = int(setting)
    ok, reason = check_perception_test_prerequisites()
    if not ok:
        raise infra_required("perception_test", reason, DOCS_URL)
    _check_endpoint(base_url, model_name, frames)
    limit = kwargs.get("limit")
    samples = _load_perception_test_samples(limit=limit, frames=frames)
    eval_plan = eval_limit_plan("perception_test", limit, len(samples),
                                attempts=base_attempts())
    result = run_eval_suite(
        eval_name="perception_test",
        model_name=model_name,
        base_url=base_url,
        concurrency=concurrency,
        samples=presharded_for_base(samples),
        eval_fn=score_perception_test,
        thinking=enable_thinking,
        extra_payload=kwargs.get("extra_payload"),
        limit=limit,
        max_output_tokens=kwargs.get("max_output_tokens"),
        temperature=kwargs.get("temperature"),
    )
    result["eval_limit_plan"] = eval_plan
    result["dataset"] = _BUCKET + _QUESTIONS
    result["metric"] = "top-1 accuracy over all questions"
    result["video_input"] = "image_url" if frames else "video_url"
    if frames:
        result["frames_per_video"] = frames
    reasons = [
        "the validation split (the challenge's leaderboard uses the test "
        "split)",
        "lmms-eval's prompt (the authors publish none)",
        f"{frames} frames of each video sent as images ({FRAMES_ENV})"
        if frames else "videos sent as video_url (the server picks frames)"]
    if limit:
        reasons.append(f"--eval-limit subset ({len(samples)} of "
                       f"{_FULL_SIZE:,} questions)")
    cut_off = record_budget_cutoffs(result)
    if cut_off:
        reasons.append(cut_off)
    for reason in reasons:
        add_comparability_reason(result, reason)
    _record_rates(result)
    return finalize_shard_fields(result)
