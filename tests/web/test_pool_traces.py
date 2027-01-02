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

"""Trace inspection of linked pool runs and their private GCS mirrors."""

import json
import os

import pytest
from test_api import _build_test_client
from test_gcs_sync import _FakeBlob, _FakeClient

from gbench.web import trace_sources
from gbench.web.gcs_sync import GcsSyncManager, _trace_filename_matches

RUN = "pool-04-12-150000"
PREFIX = f"team-runs/{RUN}/"
NAME = "eval_mmlu_gemma_hf.json"
CHILD = f"mmlu/04-12-150001/{NAME}"
SECRET = "trace-test-credential"
HEADERS = {"Authorization": "Bearer bootstrap-secret-token-1234567890"}


def _result(model="orgA/gemma", fmt="hf", suite="mmlu", tag="answer"):
    return json.dumps(
        {
            "benchmark_type": "eval",
            "eval_name": suite,
            "model_name": model,
            "model_short": model.split("/")[-1],
            "format": fmt,
            "sample_traces": [
                {"sample_idx": 0, "answer": tag},
                {"sample_idx": 1, "prompt": SECRET},
            ],
        }
    ).encode()


def _manifest(*paths):
    return json.dumps(
        {
            "order": ["mmlu", "mmlu_pro", "failed"],
            "suites": {
                "mmlu": {"exit_code": 0, "result_files": paths},
                "mmlu_pro": {
                    "exit_code": 0,
                    "result_files": [
                        "mmlu_pro/04-12-150002/eval_mmlu_pro_gemma_hf.json"
                    ],
                },
                "failed": {"exit_code": 2, "result_files": []},
            },
        }
    ).encode()


def _write(root, files):
    for path, data in files.items():
        target = root / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)


def _symlink(link, target, *, target_is_directory=False):
    try:
        link.symlink_to(target, target_is_directory=target_is_directory)
    except OSError as exc:
        if getattr(exc, "winerror", None) == 1314:
            pytest.skip("symlink creation requires elevated privilege")
        raise


def _manager(tmp_path, source, files):
    files = {"metadata.json": b"{}", **files}
    if source == "local":
        _write(tmp_path / RUN, files)
        return GcsSyncManager(results_dir=tmp_path)
    store = {PREFIX + path: data for path, data in files.items()}
    return GcsSyncManager(
        results_dir=tmp_path,
        bucket="test-bucket",
        prefix="team-runs",
        client_factory=lambda: _FakeClient(store),
    )


@pytest.mark.parametrize(
    ("source", "pooled", "linked"),
    [
        ("local", False, False),
        ("gcs", False, False),
        ("local", True, False),
        ("gcs", True, False),
        ("local", True, True),
    ],
)
def test_trace_page_parity(tmp_path, monkeypatch, source, pooled, linked):
    monkeypatch.setenv("HF_TOKEN", SECRET)
    files = (
        {CHILD: _result(), "pool.json": _manifest(CHILD)}
        if pooled
        else {NAME: _result()}
    )
    mgr = _manager(tmp_path, source, files)
    if linked:
        _symlink(tmp_path / RUN / NAME, CHILD)
    assert mgr.get_run_traces(
        RUN, "mmlu", model="orgA/gemma", offset=1, limit=1
    ) == {
        "run_id": RUN,
        "suite": "mmlu",
        "total": 2,
        "offset": 1,
        "limit": 1,
        "traces": [{"sample_idx": 1, "prompt": "[REDACTED]"}],
    }


@pytest.mark.parametrize("linked", [False, True])
def test_sync_round_trip_uploads_child(tmp_path, linked):
    root = tmp_path / RUN
    _write(
        root,
        {
            "metadata.json": b"{}",
            "pool.json": _manifest(CHILD),
            CHILD: _result(),
            "mmlu/04-12-150001/metadata.json": b"{}",
        },
    )
    if linked:
        _symlink(root / NAME, CHILD)
    store = {}
    client = _FakeClient(store)
    kwargs = dict(
        bucket="test-bucket", prefix="team-runs", client_factory=lambda: client
    )
    writer = GcsSyncManager(results_dir=tmp_path, **kwargs)
    assert writer.sync_run(root)["status"] == "synced"
    assert PREFIX + NAME not in store
    assert PREFIX + CHILD in store and PREFIX + "pool.json" in store
    reader = GcsSyncManager(results_dir=tmp_path / "empty", **kwargs)
    assert reader.get_run_traces(RUN, "mmlu")["total"] == 2


@pytest.mark.parametrize("linked", [False, True])
def test_pool_without_union_summary_and_no_directory_fd_support(
    tmp_path,
    monkeypatch,
    linked,
):
    # A failed union can leave a manifest and child results without root links.
    _write(tmp_path / RUN, {"pool.json": _manifest(CHILD), CHILD: _result()})
    mgr = GcsSyncManager(results_dir=tmp_path)
    monkeypatch.setattr(os, "supports_dir_fd", set())
    if not linked:
        assert mgr.get_run_traces(RUN, "mmlu")["total"] == 2
        return
    child_dir = tmp_path / RUN / "mmlu"
    outside = child_dir.rename(tmp_path / "elsewhere")
    _symlink(child_dir, outside, target_is_directory=True)
    with pytest.raises(FileNotFoundError):
        mgr.get_run_traces(RUN, "mmlu")


def test_cloud_lookup_lists_only_the_run_root_and_fetches_exact_keys(tmp_path):
    class Client(_FakeClient):
        def list_blobs(self, bucket_name, prefix="", delimiter=None):
            assert prefix in (PREFIX, PREFIX + "eval_mmlu_")
            assert delimiter == "/"
            return super().list_blobs(bucket_name, prefix, delimiter)

    store = {
        PREFIX + "pool.json": _manifest(CHILD),
        PREFIX + CHILD: _result(),
        PREFIX + "unlisted/" + NAME: _result(tag="wrong"),
        PREFIX + NAME + "/other.json": _result(tag="wrong"),
        "team-runs/other/" + CHILD: _result(tag="wrong"),
    }
    mgr = GcsSyncManager(
        results_dir=tmp_path,
        bucket="test-bucket",
        prefix="team-runs",
        client_factory=lambda: Client(store),
    )
    assert mgr.get_run_traces(RUN, "mmlu")["traces"][0]["answer"] == "answer"


def test_manifest_preserves_the_results_root_sibling_boundary(tmp_path):
    files = {
        "pool.json": _manifest(CHILD),
        CHILD: _result(),
        "mmlu/metadata.json": b"{}",
    }
    root = tmp_path / RUN
    _write(root, files)
    parent = GcsSyncManager(results_dir=tmp_path)
    assert parent.get_run_traces(RUN, "mmlu")["total"] == 2
    direct = GcsSyncManager(results_dir=root)
    with pytest.raises(FileNotFoundError):
        direct.get_run_traces(RUN, "mmlu")


@pytest.mark.parametrize(
    "error",
    [FileNotFoundError, type("MissingGcsObject", (Exception,), {"code": 404})],
)
def test_gcs_disappearing_blob(tmp_path, monkeypatch, error):
    original = _FakeBlob.download_as_bytes

    def download(blob, **kwargs):
        if blob.name == PREFIX + CHILD:
            raise error()
        return original(blob, **kwargs)

    monkeypatch.setattr(_FakeBlob, "download_as_bytes", download)
    files = {"pool.json": _manifest(CHILD), CHILD: _result(tag="gone")}
    mgr = _manager(tmp_path, "gcs", {**files, NAME: _result(tag="root")})
    assert mgr.get_run_traces(RUN, "mmlu")["traces"][0]["answer"] == "root"
    mgr = _manager(tmp_path, "gcs", files)
    with pytest.raises(FileNotFoundError, match="no eval result"):
        mgr.get_run_traces(RUN, "mmlu")


def test_cloud_budget_counts_manifest_and_prioritizes_filename(
    tmp_path,
    monkeypatch,
):
    unrelated = CHILD.replace("gemma", "aaa")
    last = CHILD.replace("gemma", "zzz")
    manifest = _manifest(unrelated, CHILD, last)
    result = _result()
    limit = len(manifest) + 2 * len(result) - 1
    monkeypatch.setattr(trace_sources, "MAX_TRACE_READ_BYTES", limit)
    original = _FakeBlob.download_as_bytes
    reads = []

    def download(blob, **kwargs):
        data = original(blob, **kwargs)
        reads.append((blob.name, len(data)))
        return data

    monkeypatch.setattr(_FakeBlob, "download_as_bytes", download)
    mgr = _manager(
        tmp_path,
        "gcs",
        {
            "pool.json": manifest,
            CHILD: result,
            unrelated: _result("orgB/gemma"),
            last: _result("orgC/gemma"),
        },
    )
    with pytest.raises(trace_sources.TraceBudgetExceededError):
        mgr.get_run_traces(RUN, "mmlu", model="orgA/gemma")
    assert [name for name, _ in reads] == [
        PREFIX + "pool.json",
        PREFIX + CHILD,
        PREFIX + unrelated,
    ]
    assert sum(size for _, size in reads) == limit


@pytest.mark.parametrize("source", ["local", "gcs"])
def test_pool_requires_explicit_unambiguous_identity(tmp_path, source):
    other = f"mmlu/04-12-150002/{NAME}"
    pro = "mmlu_pro/04-12-150002/eval_mmlu_pro_gemma_hf.json"
    mgr = _manager(
        tmp_path,
        source,
        {
            "pool.json": _manifest(CHILD, other, CHILD),
            CHILD: _result("orgB/gemma", tag="B"),
            other: _result(tag="A"),
            pro: _result(suite="mmlu_pro", tag="pro"),
            "eval_mmlu_pro_gemma_hf.json": _result(
                suite="mmlu_pro", tag="pro"
            ),
        },
    )
    for model, expected in [("orgA/gemma", "A"), ("orgB/gemma", "B")]:
        page = mgr.get_run_traces(RUN, "mmlu", model=model)
        assert page["traces"][0]["answer"] == expected
    assert mgr.get_run_traces(RUN, "mmlu_pro")["traces"][0]["answer"] == "pro"
    for model in [None, "gemma"]:
        with pytest.raises(trace_sources.AmbiguousTracesError):
            mgr.get_run_traces(RUN, "mmlu", model=model)
    with pytest.raises(FileNotFoundError):
        mgr.get_run_traces(RUN, "mmlu", model="orgC/gemma")
    with pytest.raises(FileNotFoundError):
        mgr.get_run_traces(RUN, "failed")


@pytest.mark.parametrize("source", ["local", "gcs"])
def test_flat_qualified_model_cannot_match_another_org(tmp_path, source):
    mgr = _manager(tmp_path, source, {NAME: _result("orgB/gemma")})
    with pytest.raises(FileNotFoundError):
        mgr.get_run_traces(RUN, "mmlu", model="orgA/gemma")
    assert mgr.get_run_traces(RUN, "mmlu", model="gemma")["total"] == 2


@pytest.mark.parametrize("source", ["local", "gcs"])
def test_flat_shards_stop_after_first_match(tmp_path, monkeypatch, source):
    files = {
        f"eval_mmlu_gemma_hf.shard-{i}of3.json": _result(tag=str(i))
        for i in range(1, 4)
    }
    mgr = _manager(tmp_path, source, files)
    size = len(next(iter(files.values())))
    monkeypatch.setattr(trace_sources, "MAX_TRACE_READ_BYTES", 2 * size + 1)
    reads = []
    original = trace_sources.TraceReadBudget.read

    def read(budget, name, *args):
        reads.append(name)
        return original(budget, name, *args)

    monkeypatch.setattr(trace_sources.TraceReadBudget, "read", read)
    page = mgr.get_run_traces(RUN, "mmlu", model="orgA/gemma")
    assert page["traces"][0]["answer"] == "1"
    assert reads == ["eval_mmlu_gemma_hf.shard-1of3.json"]


@pytest.mark.parametrize("source", ["local", "gcs"])
@pytest.mark.parametrize("model", [None, "orgA/gemma"])
@pytest.mark.parametrize("fmt", ["gguf", "remote-endpoint"])
def test_flat_oversized_sibling_in_either_order(tmp_path, source, model, fmt):
    oversized = NAME.replace("_hf", "_" + fmt)
    files = {oversized: _result(fmt=fmt, tag="x" * 1024)}
    mgr = _manager(tmp_path, source, files)
    with pytest.raises(trace_sources.TraceTooLargeError):
        mgr.get_run_traces(RUN, "mmlu", model=model, max_bytes=512)
    mgr = _manager(tmp_path, source, {**files, NAME: _result()})
    page = mgr.get_run_traces(RUN, "mmlu", model=model, max_bytes=512)
    assert page["total"] == 2


@pytest.mark.parametrize("source", ["local", "gcs"])
@pytest.mark.parametrize("fields", [{}, {"model_name": "/"}])
def test_legacy_filename_and_empty_model(tmp_path, source, fields):
    name = "eval_mmlu_gemma4.json"
    raw = json.dumps({**fields, "sample_traces": [{}]}).encode()
    mgr = _manager(tmp_path, source, {name: raw})
    for model in (" ", "/"):
        assert not _trace_filename_matches(name, "mmlu", model)
    assert mgr.get_run_traces(RUN, "mmlu", model=" ")["total"] == 1
    with pytest.raises(FileNotFoundError):
        mgr.get_run_traces(RUN, "mmlu", model="/")


def test_qualified_served_model_id_also_matches(tmp_path):
    data = json.loads(_result("orgB/gemma"))
    data["served_model_id"] = "alias/gemma"
    mgr = _manager(tmp_path, "local", {NAME: json.dumps(data).encode()})
    assert mgr.get_run_traces(RUN, "mmlu", model="alias/gemma")["total"] == 2


@pytest.mark.parametrize("source", ["local", "gcs"])
@pytest.mark.parametrize(
    "manifest",
    [
        b"{",
        b"[]",
        b'{"suites":[]}',
        b'{"suites":{"mmlu":{"result_files":"bad"}}}',
        _manifest("mmlu/missing/" + NAME),
        _manifest(None, {}, 1),
    ],
)
def test_no_recursive_discovery(tmp_path, source, manifest):
    mgr = _manager(tmp_path, source, {"pool.json": manifest, CHILD: _result()})
    with pytest.raises(FileNotFoundError):
        mgr.get_run_traces(RUN, "mmlu")


@pytest.mark.parametrize("source", ["local", "gcs"])
def test_only_literal_suite_paths_are_read(tmp_path, source):
    bad = [
        "/" + CHILD,
        "../" + CHILD,
        "mmlu/../" + CHILD,
        "mmlu/./" + NAME,
        "mmlu//" + NAME,
        "mmlu/.hidden/" + NAME,
        "C:/" + CHILD,
        "mmlu/C:/" + NAME,
        "mmlu/dir:stream/" + NAME,
        "mmlu/.. /" + NAME,
        "mmlu/%2e%2e/" + NAME,
        CHILD.replace("/", "\\"),
        "//host/share/" + CHILD,
        "team-runs/another-run/" + CHILD,
        "another-suite/ts/" + NAME,
        "mmlu/ts/eval_mmlu_x.bak.json",
        "mmlu/ts/eval_other_gemma_hf.json",
    ]
    manifest = _manifest(*bad)
    assert trace_sources.pool_paths(manifest, "mmlu") == []
    files = {"pool.json": manifest, CHILD: _result()}
    if source == "gcs":
        files.update({name: _result() for name in bad})
    mgr = _manager(tmp_path, source, files)
    with pytest.raises(FileNotFoundError):
        mgr.get_run_traces(RUN, "mmlu")


@pytest.mark.parametrize(
    "link", ["pool.json", "mmlu", "mmlu/04-12-150001", CHILD]
)
def test_symlinks_refused_at_every_level(tmp_path, link):
    mgr = _manager(
        tmp_path, "local", {"pool.json": _manifest(CHILD), CHILD: _result()}
    )
    path = tmp_path / RUN / link
    outside = tmp_path / "outside"
    path.rename(outside)
    _symlink(path, outside, target_is_directory=outside.is_dir())
    with pytest.raises(FileNotFoundError):
        mgr.get_run_traces(RUN, "mmlu")


@pytest.mark.parametrize("source", ["local", "gcs"])
@pytest.mark.parametrize("is_copy", [True, False])
def test_root_and_child_must_agree(tmp_path, source, is_copy):
    mgr = _manager(
        tmp_path,
        source,
        {
            "pool.json": _manifest(CHILD, CHILD),
            CHILD: _result(),
            NAME: _result() if is_copy else _result(tag="different"),
        },
    )
    if is_copy:
        assert mgr.get_run_traces(RUN, "mmlu")["total"] == 2
    else:
        with pytest.raises(trace_sources.AmbiguousTracesError):
            mgr.get_run_traces(RUN, "mmlu")


def test_hardlinked_pool_root_is_charged_once(tmp_path, monkeypatch):
    _, client, results = _build_test_client(tmp_path)
    root = results / RUN
    manifest, result = _manifest(CHILD), _result()
    _write(root, {"pool.json": manifest, CHILD: result})
    (root / NAME).hardlink_to(root / CHILD)
    budget = trace_sources.TraceReadBudget()
    budget.remaining = len(manifest) + len(result) + 1
    monkeypatch.setattr(trace_sources, "TraceReadBudget", lambda: budget)
    with client:
        page = client.get(f"/api/runs/{RUN}/traces/mmlu", headers=HEADERS)
    assert page.status_code == 200 and page.json()["total"] == 2
    assert budget.remaining == 1


def test_hardlinked_children_are_still_ambiguous(tmp_path, monkeypatch):
    other = f"mmlu/other/{NAME}"
    manifest, result = _manifest(CHILD, other), _result()
    mgr = _manager(tmp_path, "local", {"pool.json": manifest, CHILD: result})
    twin = tmp_path / RUN / other
    twin.parent.mkdir()
    twin.hardlink_to(tmp_path / RUN / CHILD)
    monkeypatch.setattr(
        trace_sources, "MAX_TRACE_READ_BYTES", len(manifest) + len(result) + 1
    )
    with pytest.raises(trace_sources.AmbiguousTracesError):
        mgr.get_run_traces(RUN, "mmlu")


def test_rejected_hardlink_is_charged_once(tmp_path, monkeypatch):
    manifest, wrong = _manifest(CHILD), _result("orgB/gemma")
    match = _result()
    files = {
        "pool.json": manifest,
        CHILD: wrong,
        NAME.replace("_hf", "_remote-endpoint"): match,
    }
    mgr = _manager(tmp_path, "local", files)
    (tmp_path / RUN / NAME).hardlink_to(tmp_path / RUN / CHILD)
    limit = len(manifest) + len(wrong) + len(match) + 1
    monkeypatch.setattr(trace_sources, "MAX_TRACE_READ_BYTES", limit)
    assert mgr.get_run_traces(RUN, "mmlu", model="orgA/gemma")["total"] == 2


@pytest.mark.parametrize("source", ["local", "gcs"])
def test_size_bounds_and_oversized_sibling(tmp_path, source):
    big = "mmlu/04-12-150001/eval_mmlu_big_hf.json"
    mgr = _manager(
        tmp_path,
        source,
        {
            "pool.json": _manifest(big, CHILD),
            CHILD: _result(),
            big: _result("org/big", tag="x" * 2048),
        },
    )
    assert mgr.get_run_traces(RUN, "mmlu", max_bytes=512)["total"] == 2
    with pytest.raises(
        ValueError, match="eval_mmlu_big_hf.json exceeds 512 bytes"
    ):
        mgr.get_run_traces(RUN, "mmlu", model="org/big", max_bytes=512)
    with pytest.raises(FileNotFoundError):
        mgr.get_run_traces(RUN, "mmlu", model="org/absent", max_bytes=512)


@pytest.mark.parametrize("source", ["local", "gcs"])
def test_oversized_qualified_filename_cannot_be_ignored(tmp_path, source):
    big = CHILD.replace("gemma_hf", "orgB--gemma-2_remote-endpoint")
    files = {
        "pool.json": _manifest(big),
        big: _result("orgB/gemma", tag="x" * 2048),
    }
    mgr = _manager(tmp_path, source, files)
    with pytest.raises(trace_sources.TraceTooLargeError, match="orgB--gemma"):
        mgr.get_run_traces(RUN, "mmlu", model="orgB/gemma", max_bytes=512)
    mgr = _manager(
        tmp_path,
        source,
        {
            **files,
            "pool.json": _manifest(CHILD, big),
            CHILD: _result("orgB/gemma"),
        },
    )
    with pytest.raises(trace_sources.AmbiguousTracesError, match="size limit"):
        mgr.get_run_traces(RUN, "mmlu", model="orgB/gemma", max_bytes=512)


@pytest.mark.parametrize("source", ["local", "gcs"])
def test_bounded_manifest_does_not_block_flat_results(
    tmp_path, source, monkeypatch
):
    monkeypatch.setattr(trace_sources, "MAX_MANIFEST_BYTES", 64)
    mgr = _manager(
        tmp_path, source, {"pool.json": _manifest(CHILD), CHILD: _result()}
    )
    with pytest.raises(ValueError, match="pool.json exceeds 64 bytes"):
        mgr.get_run_traces(RUN, "mmlu")
    mgr = _manager(
        tmp_path, source, {"pool.json": _manifest(CHILD), NAME: _result()}
    )
    assert mgr.get_run_traces(RUN, "mmlu")["total"] == 2


def test_excessive_references_are_not_silently_truncated():
    paths = [f"mmlu/{i}/{NAME}" for i in range(257)]
    with pytest.raises(trace_sources.TraceTooLargeError):
        trace_sources.pool_paths(_manifest(*paths), "mmlu")


def test_oversized_sibling_http_status(tmp_path, monkeypatch):
    original = GcsSyncManager.get_run_traces

    def small_limit(self, *args, **kwargs):
        return original(self, *args, max_bytes=512, **kwargs)

    monkeypatch.setattr(GcsSyncManager, "get_run_traces", small_limit)
    _, client, results = _build_test_client(tmp_path)
    root = results / RUN
    big = NAME.replace("_hf", "_remote-endpoint")
    _write(root, {big: _result(tag="x" * 1024), "metadata.json": b"{}"})
    url = f"/api/runs/{RUN}/traces/mmlu"
    with client:
        assert client.get(url, headers=HEADERS).status_code == 413
        _write(root, {NAME: _result()})
        for params in ({}, {"model": "orgA/gemma"}):
            page = client.get(url, headers=HEADERS, params=params)
            assert page.status_code == 200
        (root / NAME).unlink()
        _write(root, {"pool.json": _manifest(CHILD), CHILD: _result()})
        for params in ({}, {"model": "orgA/gemma"}):
            page = client.get(url, headers=HEADERS, params=params)
            assert page.status_code == 409


def test_authenticated_pool_api_and_ambiguous_formats(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_TOKEN", SECRET)
    _, client, results = _build_test_client(tmp_path)
    root = results / RUN
    _write(
        root,
        {
            "metadata.json": b"{}",
            "pool.json": _manifest(CHILD),
            CHILD: _result(),
        },
    )
    url = f"/api/runs/{RUN}/traces/mmlu"
    headers = HEADERS
    params = {"offset": 1, "limit": 1, "model": "orgA/gemma"}
    with client:
        assert client.get(url).status_code == 401
        page = client.get(url, headers=headers, params=params)
        assert page.status_code == 200
        assert page.json()["traces"] == [
            {"sample_idx": 1, "prompt": "[REDACTED]"}
        ]
        other = CHILD.replace("_hf.json", "_remote-endpoint.json")
        _write(
            root,
            {
                "pool.json": _manifest(CHILD, other),
                other: _result(fmt="remote-endpoint"),
            },
        )
        conflict = client.get(url, headers=headers, params=params)
        assert conflict.status_code == 409
        assert "multiple pooled results" in conflict.json()["detail"]
        assert str(root) not in conflict.text
        with monkeypatch.context() as patch:
            patch.setattr(trace_sources, "MAX_TRACE_READ_BYTES", 1)
            exhausted = client.get(url, headers=headers)
        assert exhausted.status_code == 413
        assert (
            exhausted.json()["detail"] == "trace lookup read budget exceeded"
        )
        monkeypatch.setattr(trace_sources, "MAX_MANIFEST_BYTES", 64)
        too_large = client.get(url, headers=headers)
        assert too_large.status_code == 413
        assert str(root) not in too_large.text
        (root / "pool.json").write_text("{}", encoding="utf-8")
        missing = client.get(url, headers=headers)
        assert missing.status_code == 404
        assert str(root) not in missing.text
