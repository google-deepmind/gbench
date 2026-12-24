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

"""perception_test: what is fetched, cut and sent, the figures of a run and of
merged shards, and the media files of base.py's requests."""

import asyncio
import base64
import hashlib
import http.client
import io
import json
import os
import shutil
import subprocess
import threading
import types
import zipfile
from urllib.error import URLError

import pytest

from gbench.runners.eval_suites import base
from gbench.runners.eval_suites import perception_test as P

#: Video -> the frame at which it is cut, and its questions: the tags, the type
#: of reasoning and the index of the right option.
_VIDEOS = {
    "video_1": (-1, [(["motion"], "descriptive", 0),
                     (["motion", "sequencing"], "explanatory", 1)]),
    "video_2": (5, [(["object permanence", "occlusion"], "predictive", 2)]),
    "video_3": (-1, [(["language"], "descriptive", 0)]),
    "video_4": (-1, [(["event recall", "language"], "descriptive", 1)]),
}
#: Display times of a video's 12 packets: the fourth shows the sixth frame.
_TIMES = [0, 2, 1, 5, 3, 4, 8, 6, 7, 11, 9, 10]


def _content(video):
    return f"the bytes of {video} ".encode() * 9


@pytest.fixture(name="bucket")
def _bucket(monkeypatch, tmp_path):
    """The authors' bucket in small, and ffmpeg. Returns what was asked of
    either."""
    questions, videos = io.BytesIO(), io.BytesIO()
    with zipfile.ZipFile(questions, "w") as zf:
        zf.writestr("mc_question_valid.json", json.dumps({
            video: {"mc_question": [
                {"id": i, "question": f"{video}, question {i}?",
                 "options": ["one", "two", "three"], "answer_id": answer,
                 "area": P.TAG_AREA[tags[0]], "reasoning": reasoning,
                 "tag": tags}
                for i, (tags, reasoning, answer) in enumerate(entries)]}
            for video, (_, entries) in _VIDEOS.items()}))
    with zipfile.ZipFile(videos, "w", zipfile.ZIP_BZIP2) as zf:
        for video in [*_VIDEOS, "video_of_another_task"]:
            zf.writestr(f"valid/{video}.mp4", _content(video))
    files = {P._QUESTIONS: questions.getvalue(),
             P._CUT_FRAMES: json.dumps({
                 video: cut for video, (cut, _) in _VIDEOS.items()}
             ).encode(),
             P._VIDEOS: videos.getvalue()}
    log = types.SimpleNamespace(files=files, requests=[], ffmpeg=[])

    def get(name, start=0, size=None):
        log.requests.append((name, start, size))
        data = files[name]
        return data if size is None else data[start:start + size]

    def ffmpeg(source, options, target):
        log.ffmpeg.append((os.path.basename(source), options))
        if target == "-":
            return "#tb 0: 1/10\n" + "\n".join(
                f"0, {i}, {t}, 1, 99, 0x1" for i, t in enumerate(_TIMES))
        count = int(options[options.index("-frames:v") + 1])
        for i in range(count if "%03d" in target else 1):
            with open(target.replace("%03d", f"{i + 1:03d}"), "wb") as fh:
                fh.write(f"{count} frames of {source}".encode())
        return ""

    monkeypatch.setattr(P, "_get", get)
    monkeypatch.setattr(P, "_ffmpeg", ffmpeg)
    monkeypatch.setattr(P, "_VIDEOS_SIZE", len(files[P._VIDEOS]))
    for name in ("_QUESTIONS", "_CUT_FRAMES"):
        monkeypatch.setattr(P, f"{name}_SHA256", hashlib.sha256(
            files[getattr(P, name)]).hexdigest())
    monkeypatch.setattr(P.shutil, "which", lambda name: f"/usr/bin/{name}")
    monkeypatch.setenv("GBENCH_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.delenv("GBENCH_SHARD", raising=False)
    monkeypatch.delenv(P.FRAMES_ENV, raising=False)
    return log


def _bytes(part):
    with open(part[part["type"]]["url"], "rb") as fh:
        return fh.read()


def test_a_question_is_a_video_and_a_text(bucket):
    samples = P._load_perception_test_samples()
    (message,), gold, meta = samples[1]
    video, text = message["content"]
    assert message["role"] == "user" and video["type"] == "video_url"
    assert _bytes(video) == _content("video_1")
    # lmms-eval's perceptiontest_val_doc_to_text.
    assert text == {"type": "text", "text": (
        "video_1, question 1?\nA. one\nB. two\nC. three\n"
        "Answer with the option's letter from the given choices directly.")}
    assert gold == {"answer": "B", "tags": ["motion", "sequencing"]}
    assert meta == {"category": "explanatory", "sample_id": "video_1/1"}
    assert [s[2]["sample_id"] for s in samples] == list(_REPLIES)
    # Both questions about a video have the same file.
    assert samples[0][0][0]["content"][0] == video


def test_only_the_videos_of_a_run_are_fetched_and_only_once(bucket):
    samples = P._load_perception_test_samples(limit=2)
    assert len(samples) == 2
    names = {s[2]["sample_id"].split("/")[0] for s in samples}
    folder = P._cached("videos")
    assert set(os.listdir(folder)) == {f"{name}.mp4" for name in names}
    # One request per video, for its bytes in the zip alone.
    size = max(len(_content(v)) for v in _VIDEOS) + 100
    assert all(asked is None or asked < size or start + asked == P._VIDEOS_SIZE
               for _, start, asked in bucket.requests)
    bucket.requests.clear()
    assert P._load_perception_test_samples(limit=2) == samples
    assert bucket.requests == []


def test_a_limited_run_draws_by_area_and_type_of_reasoning(
        bucket, monkeypatch):
    drawn = []

    def draw(rows, limit, stratum, **_):
        drawn.append((limit, [stratum(row) for row in rows]))
        return rows[-1:]

    monkeypatch.setattr(P, "stratified_sample", draw)
    samples = P._load_perception_test_samples(limit=1)
    assert [s[2]["sample_id"] for s in samples] == ["video_4/0"]
    assert drawn == [(1, [
        ("physics", "descriptive"), ("physics", "explanatory"),
        ("physics", "predictive"), ("semantics", "descriptive"),
        ("memory", "descriptive")])]


def test_a_stopped_run_leaves_no_part_of_a_file(bucket, monkeypatch):
    ffmpeg = P._ffmpeg

    def stopped(source, options, target):
        ffmpeg(source, options, target)
        if target != "-":
            raise ValueError("stopped")
        return ffmpeg(source, options, target)

    with monkeypatch.context() as patch:
        patch.setattr(P, "_ffmpeg", stopped)
        with pytest.raises(RuntimeError, match="stopped"):
            P._load_perception_test_samples()
    assert os.listdir(P._cached("cut")) == []
    # A run with one image missing makes the images of that video again.
    content = P._load_perception_test_samples(frames=3)[2][0][0]["content"]
    images = [part["image_url"]["url"] for part in content[:3]]
    os.remove(images[1])
    P._load_perception_test_samples(frames=3)
    assert all(os.path.exists(image) for image in images)


def test_a_damaged_video_stops_the_run(bucket):
    data = bucket.files[P._VIDEOS]
    crc = zipfile.ZipFile(io.BytesIO(data)).getinfo("valid/video_3.mp4").CRC
    wrong = (crc ^ 1).to_bytes(4, "little")
    bucket.files[P._VIDEOS] = data.replace(crc.to_bytes(4, "little"), wrong)
    with pytest.raises(RuntimeError, match="INFRA REQUIRED.*CRC-32"):
        P._load_perception_test_samples()
    assert "video_3.mp4" not in os.listdir(P._cached("videos"))


def test_other_questions_than_the_pinned_ones_stop_the_run(bucket):
    bucket.files[P._CUT_FRAMES] += b" "
    with pytest.raises(RuntimeError, match="INFRA REQUIRED.*sha256 mismatch"):
        P._load_perception_test_samples()


@pytest.mark.parametrize("name", ["_QUESTIONS", "_CUT_FRAMES"])
@pytest.mark.parametrize("cached", [b"", b"{}", None])
def test_a_wrong_file_in_the_cache_is_fetched_again(bucket, name, cached):
    samples = P._load_perception_test_samples()
    bucket.requests.clear()
    pinned = getattr(P, name)
    path = P._cached(os.path.basename(pinned.partition("?")[0]))
    with open(path, "rb") as fh:
        whole = fh.read()
    with open(path, "wb") as fh:
        fh.write(whole[:-20] if cached is None else cached)
    assert P._load_perception_test_samples() == samples
    assert [asked for asked, _, _ in bucket.requests] == [pinned]
    with open(path, "rb") as fh:
        assert fh.read() == whole


def test_too_little_space_stops_the_run_before_the_videos(bucket, monkeypatch):
    monkeypatch.setattr(P.shutil, "disk_usage",
                        lambda path: types.SimpleNamespace(free=100))
    with pytest.raises(RuntimeError, match="4 videos need .* GB"):
        P._load_perception_test_samples()
    assert not os.path.exists(P._cached("videos"))


def test_a_video_is_cut_before_the_answer_shows(bucket):
    samples = P._load_perception_test_samples()
    cut = samples[2][0][0]["content"][0]
    assert cut["video_url"]["url"].endswith("/cut/video_2.mp4")
    # The first packets that show no frame after the fifth: three.
    assert bucket.ffmpeg == [
        ("video_2.mp4", ["-map", "0:v:0", "-c", "copy", "-f", "framecrc"]),
        ("video_2.mp4", ["-frames:v", "3", "-c", "copy"])]
    assert _bytes(cut).startswith(b"3 frames of")


@pytest.mark.parametrize("times, end, packets", [
    ([0, 1, 2, 3], 3, 3),
    # I0 P2 B1 P4 B3: after three packets frames 0 to 2, after four not 3.
    ([0, 2, 1, 4, 3], 3, 3),
    ([0, 2, 1, 4, 3], 4, 3),
    ([0, 2, 1, 4, 3], 5, 5),
    # Times don't start at 0 and are not frame numbers.
    ([512, 2560, 1536, 4608, 3584], 4, 3),
])
def test_packets_before(times, end, packets):
    assert P._packets_before(times, end) == packets


def test_frames_as_images(bucket, monkeypatch):
    monkeypatch.setenv(P.FRAMES_ENV, "3")
    samples = P._load_perception_test_samples(frames=3)
    *images, text = samples[0][0][0]["content"]
    assert [i["type"] for i in images] == ["image_url"] * 3
    assert [os.path.basename(i["image_url"]["url"]) for i in images] == [
        "video_1-001.jpg", "video_1-002.jpg", "video_1-003.jpg"]
    assert text["type"] == "text"
    # The first and the last frame are among them, up to where a video is cut.
    selected = {name: options[1] for name, options in bucket.ffmpeg
                if options[0] == "-vf"}
    assert "(eq(n,0)+eq(n,6)+eq(n,11))'" in selected["video_1.mp4"]
    assert "(eq(n,0)+eq(n,2)+eq(n,4))'" in selected["video_2.mp4"]


def test_nothing_is_asked_or_fetched_without_ffmpeg(bucket, monkeypatch):
    from gbench import smoke

    sent = _probe(monkeypatch)
    monkeypatch.setattr(P.shutil, "which", lambda name: None)
    with pytest.raises(RuntimeError, match="INFRA REQUIRED.*ffmpeg"):
        P.run_perception_test("m", "http://x/v1", 1)
    assert sent == bucket.requests == []
    assert not smoke.check_suite("perception_test", None).ok


@pytest.mark.parametrize("setting", ["-1", "129", "all"])
def test_a_wrong_number_of_frames_is_an_error(monkeypatch, setting):
    monkeypatch.setenv(P.FRAMES_ENV, setting)
    with pytest.raises(ValueError, match="up to 128, got"):
        P.run_perception_test("m", "http://x/v1", 1)


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs ffmpeg")
def test_the_real_ffmpeg(monkeypatch, tmp_path):
    monkeypatch.setenv("GBENCH_CACHE_DIR", str(tmp_path))
    source = tmp_path / "clip.mp4"
    source.write_bytes(base64.b64decode(P._PROBE_VIDEO))

    def frames(path):
        lines = P._ffmpeg(str(path), ["-map", "0:v:0", "-f", "framecrc"],
                          "-").splitlines()
        return [line for line in lines if line[0] != "#"]

    assert len(frames(source)) == 8
    assert frames(P._cut(str(source), 5)) == frames(source)[:5]
    for end in (5, -1):
        images = P._frames(str(source), end, 3)
        assert [os.path.basename(i) for i in images] == [
            "clip-001.jpg", "clip-002.jpg", "clip-003.jpg"]
        assert all(open(i, "rb").read(2) == b"\xff\xd8" for i in images)
        shutil.rmtree(P._cached("frames-3"))
    with pytest.raises(ValueError, match="ffmpeg failed"):
        P._ffmpeg(str(tmp_path / "missing.mp4"), ["-c", "copy"], "-")


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs ffmpeg")
@pytest.mark.parametrize("count", [1, 16, P._MAX_FRAMES])
def test_the_real_ffmpeg_takes_the_right_frames(monkeypatch, tmp_path, count):
    from PIL import Image

    monkeypatch.setenv("GBENCH_CACHE_DIR", str(tmp_path))
    # 150 gray frames, 30 per second; no frame looks like the ones next to it.
    gray = [20 + i * 37 % 200 for i in range(150)]
    source = str(tmp_path / "clip.mp4")
    subprocess.run(
        ["ffmpeg", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "gray",
         "-s", "64x64", "-r", "30", "-i", "-", "-c:v", "mpeg4", "-q:v", "1",
         source], input=b"".join(bytes([g]) * 64 * 64 for g in gray),
        check=True)
    images = P._frames(source, 140, count)
    shown = [Image.open(i).convert("L").getpixel((32, 32)) for i in images]
    wanted = [gray[round(i * 139 / max(count - 1, 1))] for i in range(count)]
    assert len(shown) == count
    assert all(abs(s - w) < 8 for s, w in zip(shown, wanted)), shown


@pytest.mark.parametrize("size, part", [(None, None), (4, (10, 4))])
def test_get(monkeypatch, size, part):
    monkeypatch.setattr(P, "download", lambda url, timeout, part: (url, part))
    assert P._get("b.zip?generation=1", 10, size) == (
        P._BUCKET + "b.zip?generation=1", part)


@pytest.mark.parametrize("name", [P._QUESTIONS, P._VIDEOS])
@pytest.mark.parametrize("error", [
    http.client.IncompleteRead(b"da"), URLError("no route")])
def test_a_download_that_fails_stops_the_run(bucket, monkeypatch, name, error):
    get = P._get

    def broken(asked, *part):
        if asked == name:
            raise error
        return get(asked, *part)

    monkeypatch.setattr(P, "_get", broken)
    with pytest.raises(RuntimeError, match="INFRA REQUIRED") as stop:
        P._load_perception_test_samples()
    assert str(error) in str(stop.value)


def test_every_skill_has_the_area_of_the_notebook():
    table = json.dumps(sorted(P.TAG_AREA.items())).encode()
    assert hashlib.sha256(table).hexdigest()[:16] == "20fe25c071d4db17"


@pytest.mark.parametrize("reply, right", [
    ("B", True), ("B. two", True), ("The answer is (B).", True),
    ("<thought>A or C</thought>\nB", True), ("A", False), ("", False),
    ("The person lifts a cup.", False), ("D", False),
])
def test_score(reply, right):
    assert P.score_perception_test(reply, {"answer": "B"}) is right


def _probe(monkeypatch, status=200, error=None, tokens=256):
    """An endpoint: a video or an image adds `tokens` to the prompt."""
    sent = []

    def post(url, json=None, headers=None, timeout=None):
        sent.append((url, json, headers))
        if error:
            raise P.requests.ConnectionError(error)
        usage = {"prompt_tokens": 12 + tokens * (
            len(json["messages"][0]["content"]) - 1)}
        return types.SimpleNamespace(
            ok=status == 200, status_code=status,
            text="At most 0 video(s) may be provided",
            json=lambda: {"usage": usage})

    monkeypatch.setattr(P.requests, "post", post)
    return sent


@pytest.mark.parametrize("answer, problem", [
    ({"status": 400}, "did not take a video .*At most 0 video.*"
     "GBENCH_PERCEPTION_TEST_FRAMES=16"),
    ({"error": "refused"}, "refused"),
    # A server that leaves out what it can't read.
    ({"tokens": 0}, "it added no tokens to the prompt"),
])
def test_nothing_is_fetched_if_the_endpoint_takes_no_video(
        bucket, monkeypatch, answer, problem):
    _probe(monkeypatch, **answer)
    with pytest.raises(RuntimeError, match=f"INFRA REQUIRED.*{problem}"):
        P.run_perception_test("m", "http://x/v1", 1)
    assert bucket.requests == []


def test_the_probe_is_no_question_of_the_smoke_run(monkeypatch):
    from gbench import smoke

    monkeypatch.setenv("VLLM_API_KEY", "key")
    sent = _probe(monkeypatch)
    P._check_endpoint("http://x/v1/", "m", 0)
    P._check_endpoint("http://x/v1", "m", 2)
    assert {url for url, _, _ in sent} == {"http://x/v1/chat/completions"}
    assert all(h["Authorization"] == "Bearer key" for _, _, h in sent)
    assert [[p["type"] for p in body["messages"][0]["content"]]
            for _, body, _ in sent] == [
                ["video_url", "text"], ["text"],
                ["image_url", "image_url", "text"], ["text"]]
    assert all(smoke.is_probe(body) and body["temperature"] == 0.0
               for _, body, _ in sent)


#: Reply of the endpoint to each question; None: no reply.
_REPLIES = {"video_1/0": "A", "video_1/1": "C. three", "video_2/0": "C",
            "video_3/0": "I can't tell.", "video_4/0": None}


def _run(monkeypatch, shard=None, sent=None, finish_reason="stop", **kwargs):
    """The suite's result for _REPLIES. The bucket, ffmpeg and the endpoint are
    the only stubs."""
    async def send(**request):
        if sent is not None:
            sent.append(request)
        video, text = request["messages"][0]["content"][-2:]
        name, _, rest = text["text"].partition(", question ")
        reply = _REPLIES[f"{name}/{rest[0]}"]
        if reply is None:
            return base.Reply(text=None, tool_calls=None, error="HTTP 500")
        return base.Reply(text=reply, tool_calls=None,
                          finish_reason=finish_reason, completion_tokens=5)

    if shard:
        monkeypatch.setenv("GBENCH_SHARD", shard)
    else:
        monkeypatch.delenv("GBENCH_SHARD", raising=False)
    _probe(monkeypatch)
    monkeypatch.setattr(base, "_send_single_request", send)
    return P.run_perception_test("m", "http://x/v1", 2, **kwargs)


def test_the_figures_of_a_run(bucket, monkeypatch):
    sent = []
    result = _run(monkeypatch, sent=sent, extra_payload={"top_k": 1})
    assert result["accuracy"] == 50.0
    # A question counts in the area of each of its tags, and there once.
    assert result["headline_metrics"] == {
        "top1_accuracy": 50.0,
        "memory_accuracy": 0.0, "physics_accuracy": 66.67,
        "semantics_accuracy": 0.0,
        "descriptive_accuracy": 50.0, "explanatory_accuracy": 0.0,
        "predictive_accuracy": 100.0}
    assert result["skill_accuracy"]["motion"] == {
        "accuracy": 50.0, "correct": 1, "total": 2}
    assert result["skill_accuracy"]["language"]["total"] == 1
    assert result["replies_without_a_letter"] == 1
    # The request without a reply is no wrong answer.
    assert result["status"] == "completed_with_errors"
    assert result["scoring_excluded"] == 1
    assert result["leaderboard_comparable"] is False
    reason = result["leaderboard_comparable_reason"]
    assert "validation split" in reason and "lmms-eval's prompt" in reason
    assert "subset" not in reason and "cut off" not in reason
    assert "sent as video_url" in reason
    assert result["video_input"] == "video_url"
    assert "frames_per_video" not in result
    assert len(sent) == 5
    assert all(r["extra_payload"] == {"top_k": 1} for r in sent)
    # A trace has the name of the video, not its bytes or its folder.
    urls = [t["messages"][0]["content"][0]["video_url"]["url"]
            for t in result["sample_traces"]]
    assert urls == ["video_1.mp4", "video_1.mp4", "video_2.mp4",
                    "video_3.mp4", "video_4.mp4"]


@pytest.mark.parametrize("thinking", [False, True])
def test_a_thinking_run_asks_for_thinking(bucket, monkeypatch, thinking):
    sent = []
    _run(monkeypatch, sent=sent, enable_thinking=thinking)
    assert {r["thinking"] for r in sent} == {thinking}


def test_the_reasons_of_a_limited_run(bucket, monkeypatch):
    monkeypatch.setenv(P.FRAMES_ENV, "4")
    result = _run(monkeypatch, limit=3, finish_reason="length")
    reason = result["leaderboard_comparable_reason"]
    assert "--eval-limit subset (3 of 19,140 questions)" in reason
    assert "cut off" in reason
    assert "4 frames of each video sent as images" in reason
    assert result["video_input"] == "image_url"
    assert result["frames_per_video"] == 4
    assert base.run_shaping_env(["perception_test"]) == {
        "prompt": {P.FRAMES_ENV: "4"}}


def test_merged_shards_have_the_figures_of_the_whole_run(bucket, monkeypatch):
    from gbench.merge import merge_suite

    whole = _run(monkeypatch)
    videos, shards = [], []
    for i in (1, 2, 3):
        shutil.rmtree(P._cached("videos"))
        shards.append(_run(monkeypatch, shard=f"{i}/3"))
        videos.append(sorted(os.listdir(P._cached("videos"))))
    # A shard has whole videos and fetches no others.
    assert videos == [["video_1.mp4", "video_4.mp4"], ["video_2.mp4"],
                      ["video_3.mp4"]]
    assert [s["total_questions"] for s in shards] == [3, 1, 1]
    merged = merge_suite("perception_test", json.loads(json.dumps(shards)))
    for field in ("accuracy", "headline_metrics", "skill_accuracy",
                  "replies_without_a_letter", "scoring_excluded"):
        assert merged[field] == whole[field], field
    assert "merge_unreconciled_fields" not in merged


def test_a_media_file_is_read_when_its_request_is_sent(tmp_path):
    posted = []

    class Response:
        status = 200

        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            return False

        async def json(self):
            return {"choices": [{"message": {"content": "A"},
                                 "finish_reason": "stop"}], "usage": {}}

    def post(url, json):
        posted.append(json)
        return Response()

    clip, image = tmp_path / "clip.mp4", tmp_path / "frame.jpg"
    messages = [
        {"role": "system", "content": "Answer."},
        {"role": "user", "content": [
            {"type": "video_url",
             "video_url": {"url": base.MediaFile(str(clip))}},
            {"type": "image_url", "image_url": {
                "url": base.MediaFile(str(image)), "detail": "high"}},
            {"type": "text", "text": "Q"}]}]
    clip.write_bytes(b"\x00video")
    image.write_bytes(b"\x01image")
    asyncio.run(base._send_single_request(
        session=types.SimpleNamespace(post=post), api_url="http://x",
        model_name="m", messages=messages, extra_payload={},
        semaphore=asyncio.Semaphore(1), pbar=None, temperature=0.0))
    video, frame, text = posted[0]["messages"][1]["content"]
    assert video["video_url"] == {"url": "data:video/mp4;base64," +
                                  base64.b64encode(b"\x00video").decode()}
    assert frame["image_url"] == {
        "url": "data:image/jpeg;base64," +
               base64.b64encode(b"\x01image").decode(), "detail": "high"}
    assert text == {"type": "text", "text": "Q"}
    assert posted[0]["messages"][0] == messages[0]
    # The sample keeps the path.
    assert messages[1]["content"][0]["video_url"]["url"] == str(clip)


def test_media_files_are_read_in_a_thread_when_it_is_their_turn(
        monkeypatch, tmp_path):
    log = []
    encode = base.base64.b64encode

    def logged(data):
        log.append(("read", threading.current_thread()
                    is not threading.main_thread()))
        return encode(data)

    class Response:
        status = 200

        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            return False

        async def json(self):
            log.append(("reply", True))
            return {"choices": [{"message": {"content": "A"},
                                 "finish_reason": "stop"}], "usage": {}}

    monkeypatch.setattr(base.base64, "b64encode", logged)
    clip = tmp_path / "clip.mp4"
    clip.write_bytes(b"video")
    messages = [{"role": "user", "content": [
        {"type": "video_url",
         "video_url": {"url": base.MediaFile(str(clip))}}]}]

    async def run():
        one = asyncio.Semaphore(1)
        await asyncio.gather(*[base._send_single_request(
            session=types.SimpleNamespace(post=lambda url, json: Response()),
            api_url="http://x", model_name="m", messages=messages,
            extra_payload={}, semaphore=one, pbar=None, temperature=0.0)
            for _ in range(3)])

    asyncio.run(run())
    assert log == [("read", True), ("reply", True)] * 3


def test_a_trace_keeps_no_video():
    uri = "data:video/mp4;base64," + "A" * 500
    trace = base._sanitize_for_trace([{"video_url": {"url": uri}}, uri])
    assert trace[0]["video_url"]["url"] == uri[:48] + "..."
    assert len(trace[1]) < 100
    assert base._sanitize_for_trace(
        {"url": base.MediaFile("/home/me/cache/v.mp4")}) == {"url": "v.mp4"}
