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

"""Tests for gbench.web.db and gbench.web.queue_manager."""

import asyncio
import json
import os
import signal
import sys
import time

import pytest

from gbench.core.config import GpuInfo
from gbench.web.db import JobDatabase
from gbench.web.gcs_sync import GcsSyncManager
from gbench.web.queue_manager import QueueManager, is_gbench_process_alive
from gbench.web.schemas import JobSpec
from gbench.web.security import PathSecurityError


def _wait_until(pred, timeout: float = 5.0):
    async def _poll():
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if pred():
                return True
            await asyncio.sleep(0.02)
        return False

    return _poll()


def test_sqlite_wal_mode_and_parameterized_crud(tmp_path):
    db_path = tmp_path / "gbench.web.db"
    db = JobDatabase(db_path)
    assert db.journal_mode().lower() == "wal"

    spec = JobSpec(
        mode="performance",
        models=["google/gemma-4-E4B-it"],
        num_gpus=1,
    )
    job = db.create_job(
        spec=spec,
        argv=["--models", "google/gemma-4-E4B-it", "--num-gpus=1"],
        results_dir=str(tmp_path / "results" / "job1"),
    )
    fetched = db.get_job(job["id"])
    assert fetched is not None
    assert fetched["status"] == "queued"
    assert fetched["mode"] == "performance"

    # SQL-injection-like ID safely treated as literal parameter
    assert db.get_job("' OR 1=1 --") is None
    db.close()


def test_disjoint_gpu_and_port_leasing_concurrent_with_remote(tmp_path):
    async def _run():
        db = JobDatabase(tmp_path / "queue.db")
        gpus = [
            GpuInfo(0, "GPU-111", 80.0, 79.0, ()),
            GpuInfo(1, "GPU-222", 80.0, 79.0, ()),
        ]
        script = (
            "import os, sys, time; "
            "print(f\"CVD={os.environ.get('CUDA_VISIBLE_DEVICES')} "
            "PORT={os.environ.get('GBENCH_SERVER_PORT')}\", flush=True); "
            "time.sleep(0.25)"
        )
        qm = QueueManager(
            db=db,
            results_dir=tmp_path / "results",
            gpu_provider=lambda: gpus,
            port_checker=lambda p: True,
            process_cmd_prefix=[sys.executable, "-c", script],
        )
        await qm.start()
        try:
            local_spec = JobSpec(
                mode="performance",
                models=["google/gemma-4-E4B-it"],
                num_gpus=1,
            )
            remote_spec = JobSpec(
                mode="performance",
                models=["gemma-4"],
                remote_endpoint="http://127.0.0.1:18000/v1",
                tokenizer="google/gemma-4-E4B-it",
            )
            j1 = await qm.enqueue(local_spec)
            j2 = await qm.enqueue(local_spec)
            j3 = await qm.enqueue(local_spec)
            jr = await qm.enqueue(remote_spec)

            ok = await _wait_until(
                lambda: all(
                    db.get_job(jid)["status"] == "succeeded"
                    for jid in (j1["id"], j2["id"], j3["id"], jr["id"])
                ),
                timeout=8.0,
            )
            assert ok, [db.get_job(x) for x in (j1["id"], j2["id"], j3["id"])]

            logs1 = "\n".join(qm.get_logs(j1["id"]))
            logs2 = "\n".join(qm.get_logs(j2["id"]))
            logsr = "\n".join(qm.get_logs(jr["id"]))
            assert "CVD=GPU-111" in logs1 or "CVD=GPU-222" in logs1
            assert "CVD=GPU-111" in logs2 or "CVD=GPU-222" in logs2
            # Disjoint GPUs and ports when j1 and j2 ran concurrently
            assert logs1 != logs2
            assert "CVD=None PORT=None" in logsr
        finally:
            await qm.stop()
            db.close()

    asyncio.run(_run())


def test_docker_subnet_budget_throttles_per_task_network_jobs(tmp_path):
    async def _run():
        db = JobDatabase(tmp_path / "docker.db")
        script = "import time; print('running', flush=True); time.sleep(0.2)"
        qm = QueueManager(
            db=db,
            results_dir=tmp_path / "results",
            gpu_provider=lambda: [],
            port_checker=lambda p: True,
            docker_net_provider=lambda: {
                "capacity": 31,
                "in_use": 27,
                "free": 4,
            },
            process_cmd_prefix=[sys.executable, "-c", script],
        )
        await qm.start()
        try:
            spec_3 = JobSpec(
                mode="evals",
                models=["m"],
                remote_endpoint="http://127.0.0.1:18000/v1",
                tokenizer="google/gemma-4-E4B-it",
                evals=["terminal_bench"],
                max_output_tokens=1024,
                sandboxes=3,
            )
            spec_2 = JobSpec(
                mode="evals",
                models=["m"],
                remote_endpoint="http://127.0.0.1:18000/v1",
                tokenizer="google/gemma-4-E4B-it",
                evals=["swe_bench_pro"],
                max_output_tokens=1024,
                sandboxes=2,
            )
            j1 = await qm.enqueue(spec_3)
            j2 = await qm.enqueue(spec_2)

            # Wait until j1 is running; j2 (3+2=5 > 4 free) must stay queued
            started = await _wait_until(
                lambda: db.get_job(j1["id"])["status"] == "running",
                timeout=3.0,
            )
            assert started
            assert db.get_job(j2["id"])["status"] == "queued"

            done = await _wait_until(
                lambda: (
                    db.get_job(j1["id"])["status"] == "succeeded"
                    and db.get_job(j2["id"])["status"] == "succeeded"
                ),
                timeout=6.0,
            )
            assert done
        finally:
            await qm.stop()
            db.close()

    asyncio.run(_run())


def test_cancel_kills_process_group_and_releases_lease(tmp_path):
    async def _run():
        db = JobDatabase(tmp_path / "cancel.db")
        gpus = [GpuInfo(0, "GPU-AAA", 80.0, 79.0, ())]
        script = (
            "import os, signal, time; "
            "print('started', flush=True); "
            "time.sleep(30)"
        )
        qm = QueueManager(
            db=db,
            results_dir=tmp_path / "results",
            gpu_provider=lambda: gpus,
            port_checker=lambda p: True,
            process_cmd_prefix=[sys.executable, "-c", script],
            cancel_grace_seconds=0.3,
        )
        await qm.start()
        try:
            spec = JobSpec(
                mode="performance",
                models=["google/gemma-4-E4B-it"],
                num_gpus=1,
            )
            job = await qm.enqueue(spec)
            running = await _wait_until(
                lambda: (
                    (j := db.get_job(job["id"])) is not None
                    and j["status"] == "running"
                    and j["pid"] is not None
                ),
                timeout=3.0,
            )
            assert running
            rec = db.get_job(job["id"])
            pid = rec["pid"]
            assert pid is not None
            assert len(db.list_leases()) == 1

            cancelled = await qm.cancel_job(job["id"])
            assert cancelled["status"] == "cancelled"
            assert db.list_leases() == []
            # Process should no longer exist
            await asyncio.sleep(0.1)
            try:
                os.kill(pid, 0)
                alive = True
            except OSError:
                alive = False
            assert alive is False
        finally:
            await qm.stop()
            db.close()

    asyncio.run(_run())


def test_pause_resume_reorder_clone_and_exit_codes(tmp_path):
    async def _run():
        db = JobDatabase(tmp_path / "controls.db")
        script = "import sys; sys.exit(2)"
        qm = QueueManager(
            db=db,
            results_dir=tmp_path / "results",
            gpu_provider=lambda: [],
            port_checker=lambda p: True,
            process_cmd_prefix=[sys.executable, "-c", script],
        )
        await qm.pause_queue()
        assert qm.paused is True

        spec = JobSpec(
            mode="performance",
            models=["google/gemma-4-E4B-it"],
            remote_endpoint="http://127.0.0.1:18000/v1",
            tokenizer="google/gemma-4-E4B-it",
        )
        j1 = await qm.enqueue(spec)
        j2 = await qm.enqueue(spec)
        j3 = await qm.clone_job(j1["id"])
        assert j3["id"] != j1["id"]

        reordered = await qm.reorder_jobs([j3["id"], j2["id"], j1["id"]])
        assert [j["id"] for j in reordered] == [j3["id"], j2["id"], j1["id"]]

        await qm.start()
        try:
            await asyncio.sleep(0.1)
            # Still paused -> jobs remain queued
            assert db.get_job(j1["id"])["status"] == "queued"

            await qm.resume_queue()
            done = await _wait_until(
                lambda: all(
                    db.get_job(x["id"])["status"] == "harness_error"
                    for x in (j1, j2, j3)
                ),
                timeout=6.0,
            )
            assert done
            assert db.get_job(j1["id"])["exit_code"] == 2
        finally:
            await qm.stop()
            db.close()

    asyncio.run(_run())


def test_sse_log_broadcast_redacts_secrets(tmp_path, monkeypatch):
    async def _run():
        monkeypatch.setenv("HF_TOKEN", "hf_secret_abc_98765")
        db = JobDatabase(tmp_path / "logs.db")
        script = (
            "import os; "
            "print('token=' + os.environ.get('HF_TOKEN', ''), flush=True)"
        )
        qm = QueueManager(
            db=db,
            results_dir=tmp_path / "results",
            gpu_provider=lambda: [],
            port_checker=lambda p: True,
            process_cmd_prefix=[sys.executable, "-c", script],
        )
        await qm.start()
        try:
            spec = JobSpec(
                mode="performance",
                models=["google/gemma-4-E4B-it"],
                remote_endpoint="http://127.0.0.1:18000/v1",
                tokenizer="google/gemma-4-E4B-it",
            )
            job = await qm.enqueue(spec)
            done = await _wait_until(
                lambda: db.get_job(job["id"])["status"] == "succeeded",
                timeout=5.0,
            )
            assert done
            lines = qm.get_logs(job["id"])
            joined = "\n".join(lines)
            assert "hf_secret_abc_98765" not in joined
            assert "[REDACTED]" in joined
        finally:
            await qm.stop()
            db.close()

    asyncio.run(_run())


def test_crash_recovery_detects_dead_and_recycled_pids(tmp_path):
    async def _run():
        db = JobDatabase(tmp_path / "recover.db")
        spec = JobSpec(
            mode="performance",
            models=["google/gemma-4-E4B-it"],
            num_gpus=1,
        )
        j_dead = db.create_job(spec, ["--models", "a"], str(tmp_path / "r1"))
        j_recycled = db.create_job(
            spec, ["--models", "b"], str(tmp_path / "r2")
        )
        # Mark both as running with orphaned leases
        db.mark_running(j_dead["id"], pid=99999999, pgid=99999999)
        db.acquire_lease(j_dead["id"], ["GPU-111"], 8000, 0)
        from gbench.utils.proc_compat import get_process_group

        db.mark_running(
            j_recycled["id"], pid=os.getpid(), pgid=get_process_group(os.getpid())
        )
        db.acquire_lease(j_recycled["id"], ["GPU-222"], 8001, 0)

        # Fake /proc reader: current PID is python/pytest, not gbench.cli
        assert is_gbench_process_alive(99999999) is False
        assert is_gbench_process_alive(os.getpid()) is False

        qm = QueueManager(db=db, results_dir=tmp_path / "results")
        recovered = await qm.recover_on_startup()
        assert set(recovered) == {j_dead["id"], j_recycled["id"]}
        assert db.get_job(j_dead["id"])["status"] == "interrupted"
        assert db.get_job(j_recycled["id"])["status"] == "interrupted"
        assert db.list_leases() == []
        db.close()

    asyncio.run(_run())


def test_long_stdout_line_and_pre_spawn_cancel_and_finally_kill(tmp_path):
    async def _run():
        db = JobDatabase(tmp_path / "longline.db")
        big_bytes = 5 * 1024 * 1024
        script = (
            f"import sys; "
            f"sys.stdout.write('x' * {big_bytes} + '\\n'); "
            f"print('after-big-line', flush=True)"
        )
        qm = QueueManager(
            db=db,
            results_dir=tmp_path / "results",
            gpu_provider=lambda: [],
            port_checker=lambda p: True,
            process_cmd_prefix=[sys.executable, "-c", script],
        )
        await qm.start()
        try:
            spec = JobSpec(
                mode="performance",
                models=["m"],
                remote_endpoint="http://127.0.0.1:18000/v1",
                tokenizer="google/gemma-4-E4B-it",
            )
            job = await qm.enqueue(spec)
            done = await _wait_until(
                lambda: db.get_job(job["id"])["status"] == "succeeded",
                timeout=8.0,
            )
            assert done
            assert any("after-big-line" in ln for ln in qm.get_logs(job["id"]))

            # Pre-spawn cancel check prevents spawning subprocess
            qm_cancel = QueueManager(
                db=db,
                results_dir=tmp_path / "results",
                gpu_provider=lambda: [],
                port_checker=lambda p: True,
                process_cmd_prefix=[
                    sys.executable,
                    "-c",
                    "import time; time.sleep(10)",
                ],
            )
            j2 = await qm_cancel.enqueue(spec)
            qm_cancel._cancelled_ids.add(j2["id"])
            lease2 = db.acquire_lease(j2["id"], [], None, 0)
            db.mark_running(j2["id"], pid=None, pgid=None)
            await qm_cancel._run_job(db.get_job(j2["id"]), lease2)
            assert db.get_job(j2["id"])["status"] == "cancelled"
            assert db.list_leases() == []

            # Cancelling _run_job task directly kills proc BEFORE lease release
            j3 = await qm_cancel.enqueue(spec)
            lease3 = db.acquire_lease(j3["id"], ["GPU-999"], 8999, 0)
            db.mark_running(j3["id"], pid=None, pgid=None)
            task = asyncio.create_task(
                qm_cancel._run_job(db.get_job(j3["id"]), lease3)
            )
            started = await _wait_until(
                lambda: db.get_job(j3["id"])["pid"] is not None, timeout=3.0
            )
            assert started
            child_pid = db.get_job(j3["id"])["pid"]
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass
            assert db.list_leases() == []
            from gbench.utils.proc_compat import pid_alive

            assert pid_alive(child_pid) is False
        finally:
            await qm.stop()
            db.close()

    asyncio.run(_run())


def test_is_gbench_process_alive_strict_cmdline_and_start_ticks(tmp_path):
    proc_root = tmp_path / "proc"
    pid_dir = proc_root / "4242"
    pid_dir.mkdir(parents=True)
    fields = ["S"] + ["0"] * 18 + ["987654", "0"]
    (pid_dir / "stat").write_text(f"4242 (python) {' '.join(fields)}\n")

    # Loose "gbench" substring in -c script must NOT pass
    (pid_dir / "cmdline").write_bytes(b"python\x00-c\x00print('gbench')\x00")
    assert is_gbench_process_alive(4242, 987654, proc_root=proc_root) is False

    # Exact -m gbench.cli with matching ticks passes; mismatched ticks fails
    (pid_dir / "cmdline").write_bytes(
        b"/usr/bin/python3\x00-m\x00gbench.cli\x00--preset=quick\x00"
    )
    assert is_gbench_process_alive(4242, 987654, proc_root=proc_root) is True
    assert is_gbench_process_alive(4242, 111111, proc_root=proc_root) is False

    # argv[0] basename gbench also passes
    (pid_dir / "cmdline").write_bytes(
        b"/venv/bin/gbench\x00--preset=quick\x00"
    )
    assert is_gbench_process_alive(4242, 987654, proc_root=proc_root) is True


def test_recover_watches_alive_pid_and_cancel_kills_pgid(
    tmp_path, monkeypatch
):
    async def _run():
        db = JobDatabase(tmp_path / "recover_alive.db")
        spec = JobSpec(
            mode="performance",
            models=["google/gemma-4-E4B-it"],
            num_gpus=1,
        )
        j_watch = db.create_job(spec, ["--models", "a"], str(tmp_path / "r1"))
        db.mark_running(
            j_watch["id"], pid=12345, pgid=12345, proc_start_ticks=555
        )
        db.acquire_lease(j_watch["id"], ["GPU-111"], 8000, 0)

        j_cancel = db.create_job(spec, ["--models", "b"], str(tmp_path / "r2"))
        db.mark_running(
            j_cancel["id"], pid=23456, pgid=23456, proc_start_ticks=777
        )
        db.acquire_lease(j_cancel["id"], ["GPU-222"], 8001, 0)

        alive_state = {12345: True, 23456: True}
        killed: list[tuple[int, object]] = []

        def fake_alive(pid, expected_ticks=None):
            return bool(alive_state.get(pid, False))

        monkeypatch.setattr(
            "gbench.web.queue_manager.is_gbench_process_alive", fake_alive
        )
        if hasattr(os, "killpg"):
            def fake_killpg(pgid, sig):
                killed.append((pgid, sig))
                if pgid == 23456 and sig in (signal.SIGTERM, signal.SIGKILL):
                    alive_state[23456] = False

            monkeypatch.setattr(os, "killpg", fake_killpg)
        else:
            def fake_term(pgid, *, force=False, proc=None):
                killed.append((pgid, "force" if force else "graceful"))
                if pgid == 23456:
                    alive_state[23456] = False

            monkeypatch.setattr(
                "gbench.web.queue_manager.terminate_process_group", fake_term
            )

        qm = QueueManager(
            db=db,
            results_dir=tmp_path / "results",
            cancel_grace_seconds=0.1,
        )
        recovered = await qm.recover_on_startup()
        assert recovered == []
        assert j_watch["id"] in qm._active_tasks
        assert j_cancel["id"] in qm._active_tasks

        # Cancel j_cancel via pgid while proc is None
        res_cancel = await qm.cancel_job(j_cancel["id"])
        assert res_cancel["status"] == "cancelled"
        if hasattr(os, "killpg"):
            assert (23456, signal.SIGTERM) in killed
        else:
            assert (23456, "graceful") in killed

        # Simulate j_watch exiting naturally
        alive_state[12345] = False
        done = await _wait_until(
            lambda: db.get_job(j_watch["id"])["status"] == "interrupted",
            timeout=3.0,
        )
        assert done
        assert db.list_leases() == []
        await qm.stop()
        db.close()

    asyncio.run(_run())


def test_concurrent_run_dir_attribution_and_dedup_gpus(tmp_path):
    async def _run():
        db = JobDatabase(tmp_path / "attrib.db")
        res_root = tmp_path / "results"
        res_root.mkdir()
        gpus = [GpuInfo(0, "GPU-111", 80.0, 79.0, ())]

        # Duplicate physical GPU via index + UUID must not acquire
        qm_dup = QueueManager(
            db=db,
            results_dir=res_root,
            gpu_provider=lambda: gpus,
            port_checker=lambda p: True,
        )
        dup_spec = JobSpec(
            mode="performance",
            models=["m"],
            num_gpus=2,
            gpus=["0", "GPU-111"],
        )
        j_dup = db.create_job(dup_spec, [], str(res_root))
        assert await qm_dup._try_acquire_resources(j_dup) is None

        # Stdout Results directory attribution + fallback exclusion
        script = (
            "import pathlib, sys; "
            "r = pathlib.Path(sys.argv[1]); "
            "r.mkdir(parents=True, exist_ok=True); "
            "print(f'Results directory: {r}', flush=True)"
        )
        qm = QueueManager(
            db=db,
            results_dir=res_root,
            gpu_provider=lambda: [],
            port_checker=lambda p: True,
            process_cmd_prefix=[sys.executable, "-c", script],
        )
        spec = JobSpec(
            mode="performance",
            models=["m"],
            remote_endpoint="http://127.0.0.1:18000/v1",
            tokenizer="google/gemma-4-E4B-it",
        )
        j1 = db.create_job(
            spec, [str(res_root / "run-alpha")], str(res_root)
        )
        j2 = db.create_job(
            spec, [str(res_root / "run-beta")], str(res_root)
        )
        await qm.start()
        try:
            done = await _wait_until(
                lambda: (
                    db.get_job(j1["id"])["status"] == "succeeded"
                    and db.get_job(j2["id"])["status"] == "succeeded"
                ),
                timeout=6.0,
            )
            assert done
            assert db.get_job(j1["id"])["run_id"] == "run-alpha"
            assert db.get_job(j2["id"])["run_id"] == "run-beta"

            # Fallback exclusion skips run dirs already claimed in SQLite
            detected = qm._detect_new_run_dir(
                res_root,
                before_dirs=set(),
                excluded_names=db.claimed_run_ids(),
            )
            assert detected is None

            # Containment blocks external reported directory
            outside = tmp_path / "outside"
            outside.mkdir()
            assert qm._resolve_reported_run_dir(str(outside)) is None
        finally:
            await qm.stop()
            db.close()

    asyncio.run(_run())


def test_gcs_upload_failure_isolated_from_job_status(tmp_path, monkeypatch):
    async def _run():
        monkeypatch.setenv("HF_TOKEN", "hf_leak_secret_xyz")
        db = JobDatabase(tmp_path / "gcs_iso.db")
        res_root = tmp_path / "results"
        res_root.mkdir()
        script = (
            "import pathlib, sys; "
            "d = pathlib.Path(sys.argv[1]); "
            "d.mkdir(parents=True, exist_ok=True); "
            "print(f'Results directory: {d}', flush=True)"
        )

        class _BoomGcs:
            def sync_run(self, *_args, **_kwargs):
                raise RuntimeError("upload failed with hf_leak_secret_xyz")

        qm = QueueManager(
            db=db,
            results_dir=res_root,
            gpu_provider=lambda: [],
            port_checker=lambda p: True,
            process_cmd_prefix=[sys.executable, "-c", script],
            gcs_sync=_BoomGcs(),
        )
        spec = JobSpec(
            mode="performance",
            models=["m"],
            remote_endpoint="http://127.0.0.1:18000/v1",
            tokenizer="google/gemma-4-E4B-it",
            gcs_sync=True,
        )
        job = db.create_job(spec, [str(res_root / "run-gcs")], str(res_root))
        await qm.start()
        try:
            done = await _wait_until(
                lambda: (
                    db.get_job(job["id"])["status"] == "succeeded"
                    and db.get_job(job["id"])["gcs_status"] != "pending"
                ),
                timeout=5.0,
            )
            assert done
            rec = db.get_job(job["id"])
            assert rec["status"] == "succeeded"
            assert rec["exit_code"] == 0
            assert rec["gcs_status"] == "error"
            assert "hf_leak_secret_xyz" not in (rec["gcs_error"] or "")
            assert "[REDACTED]" in (rec["gcs_error"] or "")
        finally:
            await qm.stop()
            db.close()

    asyncio.run(_run())


def test_scheduler_offloads_blocking_probes_and_sanitizes_sse(tmp_path):
    async def _run():
        db = JobDatabase(tmp_path / "nonblock.db")

        def slow_gpu_provider():
            time.sleep(0.15)
            return [GpuInfo(0, "GPU-111", 80.0, 79.0, ())]

        qm = QueueManager(
            db=db,
            results_dir=tmp_path / "results",
            gpu_provider=slow_gpu_provider,
            port_checker=lambda p: True,
        )
        spec = JobSpec(
            mode="performance",
            models=["google/gemma-4-E4B-it"],
            num_gpus=1,
        )
        job = db.create_job(spec, [], str(tmp_path / "results"))

        # Event loop heartbeat must tick while _try_acquire_resources awaits
        ticks = 0

        async def heartbeat():
            nonlocal ticks
            for _ in range(5):
                await asyncio.sleep(0.02)
                ticks += 1

        hb_task = asyncio.create_task(heartbeat())
        lease = await qm._try_acquire_resources(job)
        await hb_task
        assert lease is not None
        assert ticks >= 3

        # SSE framing sanitization & bounded subscriber queue
        q: asyncio.Queue = asyncio.Queue(maxsize=1000)
        qm._subscribers[job["id"]] = [q]
        for i in range(1005):
            qm._publish_log_line(job["id"], f"line-{i}\revent: evil\ndata: x")
        assert q.qsize() == 1000
        first = q.get_nowait()
        assert "\r" not in first and "\n" not in first
        assert "line-5" in first
        qm._notify_log_eof(job["id"])
        db.close()

    asyncio.run(_run())


def test_log_subscribers_drain_live_tail_when_job_finishes_during_replay(tmp_path):
    async def _run():
        db = JobDatabase(tmp_path / "replay.db")
        try:
            qm = QueueManager(db=db, results_dir=tmp_path / "results")
            spec = JobSpec(
                mode="performance",
                models=["google/gemma-4-E4B-it"],
                num_gpus=1,
            )
            job = db.create_job(spec, [], str(tmp_path / "results"))
            job_id = job["id"]
            qm._publish_log_line(job_id, "first")
            qm._publish_log_line(job_id, "second")

            lines = qm.subscribe_logs(job_id)
            events = qm.subscribe_log_events(job_id, last_event_id="0")
            assert await anext(lines) == "first"
            replay = await anext(events)
            assert (replay.cursor, replay.line) == ("1", "second")

            # Both consumers are suspended at a historical yield.
            qm._publish_log_line(job_id, "tail")
            await qm.cancel_job(job_id)
            remaining = [line async for line in lines]
            resumed = [(event.cursor, event.line) async for event in events]
            assert remaining == ["second", "tail"]
            assert resumed == [("2", "tail")]
        finally:
            db.close()

    asyncio.run(asyncio.wait_for(_run(), timeout=5))


def test_gcs_status_transitions_to_skipped_on_harness_error_and_cancel(
    tmp_path,
):
    async def _run():
        db = JobDatabase(tmp_path / "gcs_skip.db")
        res_root = tmp_path / "results"
        res_root.mkdir()
        qm = QueueManager(
            db=db,
            results_dir=res_root,
            gpu_provider=lambda: [],
            port_checker=lambda p: True,
            process_cmd_prefix=[
                sys.executable,
                "-c",
                "import sys; sys.exit(2)",
            ],
        )
        spec = JobSpec(
            mode="performance",
            models=["m"],
            remote_endpoint="http://127.0.0.1:18000/v1",
            tokenizer="google/gemma-4-E4B-it",
            gcs_sync=True,
        )
        j_err = db.create_job(spec, [], str(res_root))
        j_cancel = db.create_job(spec, [], str(res_root))
        cancelled = await qm.cancel_job(j_cancel["id"])
        assert cancelled["status"] == "cancelled"
        assert cancelled["gcs_status"] == "skipped"

        await qm.start()
        try:
            done = await _wait_until(
                lambda: (
                    db.get_job(j_err["id"])["status"] == "harness_error"
                    and db.get_job(j_err["id"])["gcs_status"] != "pending"
                ),
                timeout=5.0,
            )
            assert done
            err_job = db.get_job(j_err["id"])
            assert err_job["exit_code"] == 2
            assert err_job["gcs_status"] == "skipped"
        finally:
            await qm.stop()
            db.close()

    asyncio.run(_run())


def test_gcs_status_does_not_stay_pending_when_a_job_ends_abnormally(
    tmp_path,
):
    """A dead job found on restart, and one whose process cannot be started,
    never reach the GCS sync step."""

    async def _run():
        db = JobDatabase(tmp_path / "gcs_pending.db")
        res_root = tmp_path / "results"
        res_root.mkdir()
        qm = QueueManager(
            db=db,
            results_dir=res_root,
            gpu_provider=lambda: [],
            port_checker=lambda p: True,
            process_cmd_prefix=[str(tmp_path / "no-such-executable")],
        )
        spec = JobSpec(
            mode="performance",
            models=["m"],
            remote_endpoint="http://127.0.0.1:18000/v1",
            tokenizer="google/gemma-4-E4B-it",
            gcs_sync=True,
        )
        dead = db.create_job(spec, [], str(res_root))
        db.mark_running(dead["id"], pid=99999999, pgid=99999999)
        unstartable = db.create_job(spec, [], str(res_root))
        await qm.start()
        try:
            dead_rec = db.get_job(dead["id"])
            assert dead_rec["status"] == "interrupted"
            assert dead_rec["gcs_status"] == "skipped"
            assert await _wait_until(
                lambda: (
                    db.get_job(unstartable["id"])["status"] == "harness_error"
                    and unstartable["id"] not in qm._active_tasks
                ),
                timeout=5.0,
            )
            assert db.get_job(unstartable["id"])["gcs_status"] == "skipped"
        finally:
            await qm.stop()
            db.close()

    asyncio.run(_run())


def test_gcs_status_is_settled_when_a_recovered_job_watcher_is_cancelled(
    tmp_path, monkeypatch
):
    """The watcher marks the job finished before it syncs; a cancellation in
    between must not leave the sync pending."""

    async def _run():
        db = JobDatabase(tmp_path / "gcs_watch.db")
        res_root = tmp_path / "results"
        res_root.mkdir()
        qm = QueueManager(
            db=db,
            results_dir=res_root,
            gpu_provider=lambda: [],
            port_checker=lambda p: True,
        )
        syncing = asyncio.Event()

        async def _hang(*_args):
            syncing.set()
            await asyncio.Event().wait()

        monkeypatch.setattr(qm, "_finalize_gcs_sync", _hang)
        spec = JobSpec(
            mode="performance",
            models=["m"],
            remote_endpoint="http://127.0.0.1:18000/v1",
            tokenizer="google/gemma-4-E4B-it",
            gcs_sync=True,
        )
        job = db.create_job(spec, [], str(res_root))
        db.mark_running(job["id"], pid=99999999, pgid=99999999)
        task = asyncio.create_task(
            qm._watch_recovered_job(job["id"], 99999999, None)
        )
        try:
            await asyncio.wait_for(syncing.wait(), timeout=5.0)
            assert db.get_job(job["id"])["gcs_status"] == "pending"
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            assert db.get_job(job["id"])["gcs_status"] == "skipped"
        finally:
            db.close()

    asyncio.run(_run())


@pytest.mark.parametrize(
    ("gcs_sync", "expected"), [(True, "skipped"), (False, "none")]
)
def test_cancelling_a_queued_job_settles_only_a_requested_gcs_sync(
    tmp_path, gcs_sync, expected
):
    async def _run():
        db = JobDatabase(tmp_path / "gcs_queued.db")
        res_root = tmp_path / "results"
        res_root.mkdir()
        qm = QueueManager(
            db=db,
            results_dir=res_root,
            gpu_provider=lambda: [],
            port_checker=lambda p: True,
        )
        spec = JobSpec(
            mode="performance",
            models=["m"],
            remote_endpoint="http://127.0.0.1:18000/v1",
            tokenizer="google/gemma-4-E4B-it",
            gcs_sync=gcs_sync,
        )
        job = db.create_job(spec, [], str(res_root))
        try:
            cancelled = await qm.cancel_job(job["id"])
            assert cancelled["status"] == "cancelled"
            assert cancelled["gcs_status"] == expected
        finally:
            db.close()

    asyncio.run(_run())


def test_file_backed_logs_drain_and_lazy_replay_after_restart(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("HF_TOKEN", "hf_file_secret_54321")

    async def _run():
        db_path = tmp_path / "file_logs.db"
        res_dir = tmp_path / "results"
        db1 = JobDatabase(db_path)
        script = (
            "import os, sys; "
            "print('line-one', flush=True); "
            "print('secret=' + os.environ.get('HF_TOKEN', ''), flush=True); "
            "sys.stdout.write('trailing-without-newline'); "
            "sys.stdout.flush()"
        )
        qm1 = QueueManager(
            db=db1,
            results_dir=res_dir,
            gpu_provider=lambda: [],
            port_checker=lambda p: True,
            process_cmd_prefix=[sys.executable, "-c", script],
        )
        await qm1.start()
        try:
            spec = JobSpec(
                mode="performance",
                models=["m"],
                remote_endpoint="http://127.0.0.1:18000/v1",
                tokenizer="google/gemma-4-E4B-it",
            )
            job = await qm1.enqueue(spec)
            done = await _wait_until(
                lambda: db1.get_job(job["id"])["status"] == "succeeded",
                timeout=5.0,
            )
            assert done
            log_file = res_dir / ".gbench_web_logs" / f"{job['id']}.log"
            assert log_file.is_file()
            if os.name != "nt":
                assert (log_file.parent.stat().st_mode & 0o777) == 0o700
                assert (log_file.stat().st_mode & 0o777) == 0o600
            lines1 = qm1.get_logs(job["id"])
            assert "line-one" in lines1
            assert "trailing-without-newline" in lines1
            assert all("hf_file_secret_54321" not in ln for ln in lines1)
        finally:
            await qm1.stop()
            db1.close()

        # Fresh QueueManager after restart lazily replays redacted logs
        db2 = JobDatabase(db_path)
        qm2 = QueueManager(db=db2, results_dir=res_dir)
        try:
            with pytest.raises(PathSecurityError):
                qm2._job_log_path("../escape")
            replayed = qm2.get_logs(job["id"])
            assert "line-one" in replayed
            assert "trailing-without-newline" in replayed
            assert any("[REDACTED]" in ln for ln in replayed)
            assert all("hf_file_secret_54321" not in ln for ln in replayed)

            streamed = [
                ln async for ln in qm2.subscribe_logs(job["id"])
            ]
            assert streamed == replayed
        finally:
            db2.close()

    asyncio.run(_run())


def test_recover_replays_progress_tails_live_log_and_excludes_from_gcs(
    tmp_path, monkeypatch
):
    async def _run():
        res_dir = tmp_path / "results"
        res_dir.mkdir()
        run_dir = res_dir / "04-12-190000"
        run_dir.mkdir()
        (run_dir / "metadata.json").write_text(
            json.dumps({"timestamp": "04-12-190000", "host": "h1"}),
            encoding="utf-8",
        )

        db = JobDatabase(tmp_path / "recover_logs.db")
        spec = JobSpec(
            mode="evals",
            models=["m"],
            remote_endpoint="http://127.0.0.1:18000/v1",
            tokenizer="google/gemma-4-E4B-it",
            evals=["mmlu", "gpqa"],
            max_output_tokens=1024,
            parallel_suites=2,
        )
        job = db.create_job(spec, ["--models", "m"], str(res_dir))
        db.mark_running(
            job["id"], pid=54321, pgid=54321, proc_start_ticks=123
        )
        db.acquire_lease(job["id"], ["GPU-111"], 8000, 0)

        log_dir = res_dir / ".gbench_web_logs"
        log_dir.mkdir(mode=0o700)
        log_file = log_dir / f"{job['id']}.log"
        # Write >5000 lines plus Results directory and pool completion
        pre_lines = [f"noise-{i}\n" for i in range(5050)]
        pre_lines.insert(10, f"Results directory: {run_dir}\n")
        pre_lines.insert(20, "[pool] mmlu finished: ok\n")
        log_file.write_text("".join(pre_lines), encoding="utf-8")

        alive = True
        monkeypatch.setattr(
            "gbench.web.queue_manager.is_gbench_process_alive",
            lambda pid, expected_ticks=None: pid == 54321 and alive,
        )

        qm = QueueManager(db=db, results_dir=res_dir)
        await qm.recover_on_startup()
        try:
            # Ring buffer capped at 5000, while ProgressTracker saw all lines
            logs = qm.get_logs(job["id"])
            assert len(logs) == 5000
            assert logs[-1] == "noise-5049"
            assert db.get_job(job["id"])["run_id"] == "04-12-190000"
            prog = qm.job_progress(db.get_job(job["id"]))
            assert prog["completed"] == 1
            assert prog["total"] == 2

            # Append live lines while recovered PID is running
            seen: list[str] = []

            async def _collect():
                async for ln in qm.subscribe_logs(job["id"]):
                    seen.append(ln)

            sub_task = asyncio.create_task(_collect())
            await asyncio.sleep(0.05)
            with open(log_file, "ab") as fh:
                fh.write(b"[pool] gpqa finished: ok\n")
                fh.write(b"final-recovered-tail")
            await asyncio.sleep(0.25)
            alive = False
            await asyncio.wait_for(sub_task, timeout=3.0)

            assert "[pool] gpqa finished: ok" in seen
            assert "final-recovered-tail" in seen
            final_prog = qm.job_progress(db.get_job(job["id"]))
            assert final_prog["completed"] == 2
        finally:
            await qm.stop()
            db.close()

        # .gbench_web_logs must be hidden from GcsSyncManager everywhere
        store: dict[str, bytes] = {}

        class _Blob:
            def __init__(self, name):
                self.name = name

            def upload_from_filename(self, filename):
                store[self.name] = open(filename, "rb").read()

        class _Bucket:
            def blob(self, name):
                return _Blob(name)

        class _Client:
            def bucket(self, _name):
                return _Bucket()

            def list_blobs(self, _b, prefix=""):
                return []

        # Also test when results_dir itself is a run directory
        (res_dir / "metadata.json").write_text(
            json.dumps({"timestamp": "results", "host": "h1"}),
            encoding="utf-8",
        )
        mgr = GcsSyncManager(
            results_dir=res_dir,
            bucket="priv-bucket",
            prefix="runs",
            client_factory=_Client,
        )
        sync_res = mgr.sync_run(res_dir)
        assert sync_res["status"] == "synced"
        assert not any(".gbench_web_logs" in k for k in store)
        runs = mgr.list_runs()
        assert all(r["run_id"] != ".gbench_web_logs" for r in runs)
        detail = mgr.get_run_detail("results")
        assert detail is not None
        assert not any(".gbench_web_logs" in f for f in detail["files"])
        with pytest.raises(PathSecurityError):
            mgr.resolve_download_file(
                "results", f".gbench_web_logs/{job['id']}.log"
            )

    asyncio.run(_run())


def test_recovered_job_infers_status_from_summary_and_syncs_gcs(
    tmp_path, monkeypatch
):
    import json

    async def _run():
        res_dir = tmp_path / "results"
        res_dir.mkdir()
        db = JobDatabase(tmp_path / "state.db")

        run_ok = res_dir / "11-29-100001"
        run_ok.mkdir()
        (run_ok / "summary.json").write_text(
            json.dumps(
                {
                    "total_configurations": 4,
                    "successful_configurations": 4,
                    "failed_configurations": 0,
                    "models": [],
                    "failures": [],
                }
            ),
            encoding="utf-8",
        )

        run_fail = res_dir / "11-29-100002"
        run_fail.mkdir()
        (run_fail / "summary.json").write_text(
            json.dumps(
                {
                    "total_configurations": 1,
                    "failed_configurations": 0,
                    "models": [{"status": "failed", "task_results": []}],
                    "failures": [],
                }
            ),
            encoding="utf-8",
        )

        run_err = res_dir / "11-29-100003"
        run_err.mkdir()
        (run_err / "summary.json").write_text(
            json.dumps(
                {
                    "total_configurations": 2,
                    "failed_configurations": 1,
                    "models": [],
                    "failures": [{"error": "boom"}],
                }
            ),
            encoding="utf-8",
        )

        spec = JobSpec(
            mode="performance",
            models=["google/gemma-4-E4B-it"],
            num_gpus=1,
            gcs_sync=True,
        )
        j_ok = db.create_job(spec, [], str(res_dir))
        db.mark_running(j_ok["id"], pid=70001, pgid=70001, proc_start_ticks=1)
        db.update_run_id(j_ok["id"], run_ok.name)

        j_fail = db.create_job(spec, [], str(res_dir))
        db.mark_running(
            j_fail["id"], pid=70002, pgid=70002, proc_start_ticks=2
        )
        db.update_run_id(j_fail["id"], run_fail.name)

        j_err = db.create_job(spec, [], str(res_dir))
        db.mark_running(j_err["id"], pid=70003, pgid=70003, proc_start_ticks=3)
        db.update_run_id(j_err["id"], run_err.name)

        synced_ids: list[str] = []

        class _FakeGcs:
            def sync_run(self, _run_dir, *, run_id=None, **_kw):
                synced_ids.append(str(run_id))
                return {
                    "status": "synced",
                    "gcs_uri": f"gs://priv/{run_id}",
                }

        alive = True
        monkeypatch.setattr(
            "gbench.web.queue_manager.is_gbench_process_alive",
            lambda pid, expected_ticks=None: (
                pid in (70001, 70002, 70003) and alive
            ),
        )

        qm = QueueManager(db=db, results_dir=res_dir, gcs_sync=_FakeGcs())
        await qm.recover_on_startup()
        try:
            await asyncio.sleep(0.05)
            alive = False
            done = await _wait_until(
                lambda: all(
                    db.get_job(j["id"])["status"] != "running"
                    and db.get_job(j["id"])["gcs_status"] != "pending"
                    for j in (j_ok, j_fail, j_err)
                ),
                timeout=4.0,
            )
            assert done
            ok_rec = db.get_job(j_ok["id"])
            assert ok_rec["status"] == "succeeded"
            assert ok_rec["exit_code"] == 0
            assert ok_rec["gcs_status"] == "synced"

            fail_rec = db.get_job(j_fail["id"])
            assert fail_rec["status"] == "failed"
            assert fail_rec["exit_code"] == 1
            assert fail_rec["gcs_status"] == "synced"

            err_rec = db.get_job(j_err["id"])
            assert err_rec["status"] == "harness_error"
            assert err_rec["exit_code"] == 2
            assert err_rec["gcs_status"] == "skipped"

            assert sorted(synced_ids) == ["11-29-100001", "11-29-100002"]
        finally:
            await qm.stop()
            db.close()

    asyncio.run(_run())


def test_scheduler_lock_prevents_concurrent_queue_managers(tmp_path):
    from gbench.web.queue_manager import (
        SCHEDULER_LOCK_NAME,
        SchedulerLockError,
    )

    async def _run():
        res_dir = tmp_path / "results"
        res_dir.mkdir()
        db_path = res_dir / ".gbench_web.sqlite3"
        db1 = JobDatabase(db_path)
        db2 = JobDatabase(db_path)
        qm1 = QueueManager(
            db=db1,
            results_dir=res_dir,
            gpu_provider=lambda: [],
            port_checker=lambda p: True,
        )
        qm2 = QueueManager(
            db=db2,
            results_dir=res_dir,
            gpu_provider=lambda: [],
            port_checker=lambda p: True,
        )
        recover_called = False
        orig_recover = qm2.recover_on_startup

        async def _spy_recover():
            nonlocal recover_called
            recover_called = True
            return await orig_recover()

        qm2.recover_on_startup = _spy_recover

        await qm1.start()
        try:
            assert qm1.holds_scheduler_lock is True
            assert (res_dir / SCHEDULER_LOCK_NAME).is_file()

            # Pause qm1 and seed a running job with lease + a queued job
            await qm1.pause_queue()
            spec = JobSpec(
                mode="evals",
                models=["google/gemma-3-27b-it"],
                evals=["gsm8k"],
                remote_endpoint="http://127.0.0.1:8000/v1",
                tokenizer="google/gemma-3-27b-it",
            )
            j_run = db1.create_job(
                spec=spec, argv=["--evals", "gsm8k"], results_dir=str(res_dir)
            )
            db1.acquire_lease(
                j_run["id"],
                gpu_uuids=["GPU-0"],
                server_port=8000,
                docker_subnets=0,
            )
            db1.mark_running(j_run["id"], pid=99999999, pgid=99999999)
            j_queued = db1.create_job(
                spec=spec, argv=["--evals", "gsm8k"], results_dir=str(res_dir)
            )

            with pytest.raises(SchedulerLockError):
                await qm2.start()

            assert recover_called is False
            assert qm2.holds_scheduler_lock is False
            assert db1.get_job(j_run["id"])["status"] == "running"
            assert len(db1.list_leases()) == 1
            assert db1.get_job(j_queued["id"])["status"] == "queued"
        finally:
            await qm1.stop()

        assert qm1.holds_scheduler_lock is False
        # After qm1 stops and releases the lock, qm2 can start cleanly
        await qm2.pause_queue()
        await qm2.start()
        try:
            assert qm2.holds_scheduler_lock is True
            assert recover_called is True
        finally:
            await qm2.stop()
            db1.close()
            db2.close()

    asyncio.run(_run())


def test_persisted_remote_job_skips_dns_on_read_and_rechecks_dns_at_launch(
    tmp_path, monkeypatch
):
    import socket

    db = JobDatabase(tmp_path / "rebind.db")
    res_dir = tmp_path / "results"
    script = "import sys; print('ok', flush=True); sys.exit(0)"
    qm = QueueManager(
        db=db,
        results_dir=res_dir,
        gpu_provider=lambda: [],
        port_checker=lambda p: True,
        process_cmd_prefix=[sys.executable, "-c", script],
    )

    # Seed a persisted remote job whose hostname does not exist in DNS, plus
    # an unknown legacy key in spec_json.
    persisted_spec = {
        "mode": "performance",
        "models": ["m"],
        "remote_endpoint": "https://rebind-target.invalid/v1",
        "tokenizer": "google/gemma-4-E4B-it",
        "legacy_removed_key": 123,
        "gcs_sync": True,
    }
    valid_seed = JobSpec(
        mode="performance",
        models=["m"],
        remote_endpoint="http://127.0.0.1:18000/v1",
        tokenizer="google/gemma-4-E4B-it",
        gcs_sync=True,
    )
    bad_job = db.create_job(valid_seed, ["--models", "m"], str(res_dir))
    with db._lock:
        db._conn.execute(
            "UPDATE jobs SET spec_json = ? WHERE id = ?",
            (json.dumps(persisted_spec), bad_job["id"]),
        )

    dns_calls = []

    def _dns_rebind_to_metadata(host, port, *args, **kwargs):
        dns_calls.append((host, port))
        return [
            (
                socket.AF_INET,
                socket.SOCK_STREAM,
                6,
                "",
                ("169.254.169.254", port),
            )
        ]

    monkeypatch.setattr(socket, "getaddrinfo", _dns_rebind_to_metadata)

    # Read/rehydration paths must NOT trigger DNS resolution.
    refetched = db.get_job(bad_job["id"])
    assert refetched is not None
    prog = qm.job_progress(refetched)
    assert prog["unit"] == "configs"
    qm._replay_log_file(refetched, flush_tail=True)
    cloned_preview = asyncio.run(qm.clone_job(bad_job["id"], enqueue=False))
    assert cloned_preview["spec"]["remote_endpoint"] == (
        "https://rebind-target.invalid/v1"
    )
    assert dns_calls == []

    # Enqueue a second healthy job after the rebinding job and run scheduler.
    healthy_spec = JobSpec(
        mode="performance",
        models=["m"],
        remote_endpoint="http://127.0.0.1:18001/v1",
        tokenizer="google/gemma-4-E4B-it",
    )
    good_job = db.create_job(healthy_spec, ["--models", "m"], str(res_dir))

    async def _run():
        await qm.start()
        try:
            ok = await _wait_until(
                lambda: (
                    db.get_job(bad_job["id"])["status"] == "failed"
                    and db.get_job(good_job["id"])["status"] == "succeeded"
                ),
                timeout=5.0,
            )
            assert ok, (
                db.get_job(bad_job["id"]),
                db.get_job(good_job["id"]),
            )
            failed_rec = db.get_job(bad_job["id"])
            assert failed_rec is not None
            assert failed_rec["status"] == "failed"
            assert "169.254.169.254" in (failed_rec["error"] or "")
            assert failed_rec["gcs_status"] == "skipped"
            assert db.list_leases() == []
            assert ("rebind-target.invalid", 443) in dns_calls
        finally:
            await qm.stop()
            db.close()

    asyncio.run(_run())


def test_corrupted_persisted_spec_never_crashes_progress_replay_or_scheduler(
    tmp_path,
):
    db = JobDatabase(tmp_path / "corrupt.db")
    res_dir = tmp_path / "results"
    script = "import sys; print('healthy', flush=True); sys.exit(0)"
    qm = QueueManager(
        db=db,
        results_dir=res_dir,
        gpu_provider=lambda: [],
        port_checker=lambda p: True,
        process_cmd_prefix=[sys.executable, "-c", script],
    )

    valid_seed = JobSpec(
        mode="evals",
        models=["m"],
        remote_endpoint="http://127.0.0.1:18002/v1",
        tokenizer="google/gemma-4-E4B-it",
        evals=["mmlu"],
    )
    corrupt_job = db.create_job(valid_seed, ["--evals", "mmlu"], str(res_dir))
    with db._lock:
        # Invalid spec: local run missing models and num_gpus, plus bad mode.
        db._conn.execute(
            "UPDATE jobs SET spec_json = ? WHERE id = ?",
            (json.dumps({"mode": "not-a-real-mode", "models": []}), corrupt_job["id"]),
        )

    # Write a log file for the corrupt job to verify _replay_log_file still
    # replays log lines without raising.
    log_path = qm._job_log_path(corrupt_job["id"], create_dir=True)
    log_path.write_text("replayed line 1\n", encoding="utf-8")

    rec = db.get_job(corrupt_job["id"])
    assert rec is not None
    prog = qm.job_progress(rec)
    assert prog == {
        "completed": 0,
        "total": None,
        "phase": None,
        "unit": "suites",
    }
    offset, _rdir, _raw = qm._replay_log_file(rec, flush_tail=True)
    assert offset > 0
    assert qm.get_logs(corrupt_job["id"]) == ["replayed line 1"]

    # Enqueue a healthy job behind the corrupt queued job; scheduler must fail
    # only the corrupt job and still execute the healthy job.
    good_job = db.create_job(valid_seed, ["--evals", "mmlu"], str(res_dir))

    async def _run():
        await qm.start()
        try:
            ok = await _wait_until(
                lambda: (
                    db.get_job(corrupt_job["id"])["status"] == "failed"
                    and db.get_job(good_job["id"])["status"] == "succeeded"
                ),
                timeout=5.0,
            )
            assert ok, (
                db.get_job(corrupt_job["id"]),
                db.get_job(good_job["id"]),
            )
            assert db.get_job(corrupt_job["id"])["error"]
            assert db.list_leases() == []
        finally:
            await qm.stop()
            db.close()

    asyncio.run(_run())


def test_cancel_during_dns_never_resurrects_or_overwrites_cancelled_status(
    tmp_path, monkeypatch
):
    import socket
    import threading

    for dns_outcome in ("succeed", "fail"):
        sub = tmp_path / dns_outcome
        db = JobDatabase(sub / "cancel_dns.db")
        res_dir = sub / "results"
        script = "import sys; print('ran', flush=True); sys.exit(0)"
        qm = QueueManager(
            db=db,
            results_dir=res_dir,
            gpu_provider=lambda: [],
            port_checker=lambda p: True,
            process_cmd_prefix=[sys.executable, "-c", script],
        )

        seed = JobSpec(
            mode="performance",
            models=["m"],
            remote_endpoint="http://127.0.0.1:18000/v1",
            tokenizer="google/gemma-4-E4B-it",
        )
        job = db.create_job(seed, ["--models", "m"], str(res_dir))
        persisted = dict(job["spec"])
        persisted["remote_endpoint"] = "https://slow-dns.invalid/v1"
        with db._lock:
            db._conn.execute(
                "UPDATE jobs SET spec_json = ? WHERE id = ?",
                (json.dumps(persisted), job["id"]),
            )

        dns_entered = threading.Event()
        dns_release = threading.Event()

        def _blocking_dns(host, port, *args, **kwargs):
            if host == "slow-dns.invalid":
                dns_entered.set()
                dns_release.wait(timeout=5.0)
                if dns_outcome == "fail":
                    raise socket.gaierror("DNS failed")
                return [
                    (
                        socket.AF_INET,
                        socket.SOCK_STREAM,
                        6,
                        "",
                        ("127.0.0.1", port),
                    )
                ]
            return [
                (
                    socket.AF_INET,
                    socket.SOCK_STREAM,
                    6,
                    "",
                    ("127.0.0.1", port),
                )
            ]

        monkeypatch.setattr(socket, "getaddrinfo", _blocking_dns)

        async def _run():
            await qm.start()
            try:
                entered = await _wait_until(
                    lambda: dns_entered.is_set(), timeout=3.0
                )
                assert entered
                # Cancel while scheduler is awaiting DNS in-flight.
                cancelled = await qm.cancel_job(job["id"])
                assert cancelled["status"] == "cancelled"
                dns_release.set()
                # Allow scheduler loop to finish handling the DNS result.
                await asyncio.sleep(0.15)
                final = db.get_job(job["id"])
                assert final is not None
                assert final["status"] == "cancelled"
                assert final["pid"] is None
                assert db.list_leases() == []
            finally:
                dns_release.set()
                await qm.stop()
                db.close()

        asyncio.run(_run())


def test_shutdown_during_dns_exits_promptly_and_dns_timeout_fails_job(
    tmp_path, monkeypatch
):
    import socket
    import threading

    import gbench.web.queue_manager as qm_mod

    # Part 1: shutdown while DNS is hung exits promptly without launching job.
    db1 = JobDatabase(tmp_path / "shutdown.db")
    res1 = tmp_path / "res1"
    qm1 = QueueManager(
        db=db1,
        results_dir=res1,
        gpu_provider=lambda: [],
        port_checker=lambda p: True,
        process_cmd_prefix=[sys.executable, "-c", "import sys; sys.exit(0)"],
    )
    seed = JobSpec(
        mode="performance",
        models=["m"],
        remote_endpoint="http://127.0.0.1:18000/v1",
        tokenizer="google/gemma-4-E4B-it",
    )
    j_shut = db1.create_job(seed, ["--models", "m"], str(res1))
    persisted = dict(j_shut["spec"])
    persisted["remote_endpoint"] = "https://hung-shutdown.invalid/v1"
    with db1._lock:
        db1._conn.execute(
            "UPDATE jobs SET spec_json = ? WHERE id = ?",
            (json.dumps(persisted), j_shut["id"]),
        )

    dns_entered = threading.Event()
    dns_unblock = threading.Event()

    def _hung_dns(host, port, *args, **kwargs):
        if host in ("hung-shutdown.invalid", "hung-timeout.invalid"):
            dns_entered.set()
            dns_unblock.wait(timeout=5.0)
            return [
                (
                    socket.AF_INET,
                    socket.SOCK_STREAM,
                    6,
                    "",
                    ("127.0.0.1", port),
                )
            ]
        return [
            (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("127.0.0.1", port))
        ]

    monkeypatch.setattr(socket, "getaddrinfo", _hung_dns)

    async def _run_shutdown():
        await qm1.start()
        try:
            assert await _wait_until(lambda: dns_entered.is_set(), timeout=3.0)
            t0 = time.monotonic()
            await qm1.stop()
            elapsed = time.monotonic() - t0
            assert elapsed < 2.0
            rec = db1.get_job(j_shut["id"])
            assert rec is not None
            assert rec["status"] == "queued"
            assert db1.list_leases() == []
        finally:
            dns_unblock.set()
            db1.close()

    asyncio.run(_run_shutdown())

    # Part 2: DNS verification timeout fails only the timed-out job and
    # continues scheduling a healthy job queued behind it.
    dns_entered.clear()
    dns_unblock.clear()
    monkeypatch.setattr(qm_mod, "_DNS_VERIFY_TIMEOUT_S", 0.08)

    db2 = JobDatabase(tmp_path / "timeout.db")
    res2 = tmp_path / "res2"
    qm2 = QueueManager(
        db=db2,
        results_dir=res2,
        gpu_provider=lambda: [],
        port_checker=lambda p: True,
        process_cmd_prefix=[sys.executable, "-c", "import sys; sys.exit(0)"],
    )
    j_timeout = db2.create_job(seed, ["--models", "m"], str(res2))
    persisted_to = dict(j_timeout["spec"])
    persisted_to["remote_endpoint"] = "https://hung-timeout.invalid/v1"
    with db2._lock:
        db2._conn.execute(
            "UPDATE jobs SET spec_json = ? WHERE id = ?",
            (json.dumps(persisted_to), j_timeout["id"]),
        )
    j_good = db2.create_job(seed, ["--models", "m"], str(res2))

    async def _run_timeout():
        await qm2.start()
        try:
            ok = await _wait_until(
                lambda: (
                    db2.get_job(j_timeout["id"])["status"] == "failed"
                    and db2.get_job(j_good["id"])["status"] == "succeeded"
                ),
                timeout=5.0,
            )
            assert ok, (
                db2.get_job(j_timeout["id"]),
                db2.get_job(j_good["id"]),
            )
            assert "timed out" in (db2.get_job(j_timeout["id"])["error"] or "")
            assert db2.list_leases() == []
        finally:
            dns_unblock.set()
            await qm2.stop()
            db2.close()

    asyncio.run(_run_timeout())
