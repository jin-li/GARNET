"""SpoolRunner and its worker loop (tools/th_spool_worker.sh), LocalRunner.

Each test has its own temporary spool and its own worker subprocess.
"""
import os
import subprocess
import threading
import time

import pytest

from garnet.th.runner import LocalRunner, RunnerError, SpoolRunner

WORKER = os.path.join(os.path.dirname(__file__), "..", "..", "tools", "th_spool_worker.sh")


def _start_worker(spool):
    proc = subprocess.Popen(["bash", WORKER, str(spool)], stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL, start_new_session=True)
    t0 = time.time()
    while not os.path.exists(os.path.join(str(spool), "worker.alive")):
        assert time.time() - t0 < 5, "worker did not start"
        time.sleep(0.02)
    return proc


def _stop_worker(spool, proc):
    with open(os.path.join(str(spool), "stop"), "w"):
        pass
    try:
        proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()


@pytest.fixture
def spool(tmp_path):
    folder = tmp_path / "spool"
    folder.mkdir()
    proc = _start_worker(folder)
    yield folder
    _stop_worker(folder, proc)


def test_exit_code_and_log(spool, tmp_path):
    runner = SpoolRunner(str(spool), start_timeout=5)
    log = tmp_path / "a.log"
    assert runner.run(["sh", "-c", "echo hello; exit 3"], str(tmp_path), str(log)) == 3
    assert log.read_text().strip() == "hello"
    assert runner.run(["true"], str(tmp_path), str(tmp_path / "b.log")) == 0
    assert sorted(os.listdir(spool)) == ["worker.alive"]


def test_queued_job_waits_and_heartbeat_stays_fresh(spool, tmp_path):
    runner = SpoolRunner(str(spool), start_timeout=1)
    out = {}
    stale = []

    def first():
        out["first"] = runner.run(["sleep", "3"], str(tmp_path), str(tmp_path / "1.log"))

    def second():
        out["second"] = runner.run(["true"], str(tmp_path), str(tmp_path / "2.log"))

    t1 = threading.Thread(target=first)
    t1.start()
    while not runner.worker_busy():
        time.sleep(0.01)
    t2 = threading.Thread(target=second)
    t2.start()
    t0 = time.time()
    while t1.is_alive() and time.time() - t0 < 10:
        age = time.time() - os.path.getmtime(spool / "worker.alive")
        if age > 2.6:  # the heartbeat comes every 2 s
            stale.append(age)
        time.sleep(0.05)
    t1.join()
    t2.join()
    assert out == {"first": 0, "second": 0}
    assert not stale, f"heartbeat went stale during the job: {stale[:3]}"
    assert time.time() - t0 >= 2.5


def test_no_worker_raises_and_withdraws_job(tmp_path):
    folder = tmp_path / "empty"
    runner = SpoolRunner(str(folder), start_timeout=1)
    t0 = time.time()
    with pytest.raises(RunnerError, match="no live worker"):
        runner.run(["true"], str(tmp_path), str(tmp_path / "x.log"))
    assert 0.9 < time.time() - t0 < 3.5
    assert os.listdir(folder) == []


def test_run_timeout_frees_the_worker(spool, tmp_path):
    runner = SpoolRunner(str(spool), start_timeout=5)
    t0 = time.time()
    with pytest.raises(RunnerError, match="time-out after"):
        runner.run(["sleep", "30"], str(tmp_path), str(tmp_path / "t.log"), timeout=1)
    assert time.time() - t0 < 6
    t1 = time.time()
    assert runner.run(["true"], str(tmp_path), str(tmp_path / "n.log")) == 0
    assert time.time() - t1 < 3


def test_jobs_run_in_order_of_submission(spool, tmp_path):
    runner = SpoolRunner(str(spool), start_timeout=5)
    order = tmp_path / "order.txt"
    t1 = threading.Thread(target=runner.run,
                          args=(["sleep", "2"], str(tmp_path), str(tmp_path / "l0.log")))
    t1.start()
    while not runner.worker_busy():
        time.sleep(0.01)
    threads = []
    names = ["c", "a", "d", "b", "e"]  # not alphabetical
    for name in names:
        th = threading.Thread(target=runner.run, args=(
            ["sh", "-c", f"echo {name} >> {order}"], str(tmp_path), str(tmp_path / f"{name}.log")))
        th.start()
        threads.append(th)
        time.sleep(0.1)  # distinct modification times, in this order
    for th in [t1, *threads]:
        th.join()
    assert order.read_text().split() == names


def test_queue_timeout_withdraws_job(spool, tmp_path):
    runner = SpoolRunner(str(spool), start_timeout=5, queue_timeout=1)
    marker = tmp_path / "ran.txt"
    t1 = threading.Thread(target=runner.run,
                          args=(["sleep", "5"], str(tmp_path), str(tmp_path / "l0.log")))
    t1.start()
    while not runner.worker_busy():
        time.sleep(0.01)
    t0 = time.time()
    with pytest.raises(RunnerError, match="queued for more than"):
        runner.run(["touch", str(marker)], str(tmp_path), str(tmp_path / "q.log"))
    assert time.time() - t0 < 3.5
    t1.join()
    time.sleep(0.5)
    assert not marker.exists()


def test_local_runner(tmp_path):
    log = tmp_path / "l.log"
    assert LocalRunner().run(["sh", "-c", "echo hi; exit 2"], str(tmp_path), str(log)) == 2
    assert log.read_text().strip() == "hi"
    with pytest.raises(RunnerError):
        LocalRunner().run(["sleep", "5"], str(tmp_path), str(log), timeout=0.5)
