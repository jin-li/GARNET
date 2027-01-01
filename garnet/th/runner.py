"""Running an external solver's command for an adapter.

An adapter of an external solver (MOOSE, GeN-Foam) writes input files into a
case folder, asks a runner to run one command there and reads the result
files. Two runners:

* :class:`LocalRunner` starts the command as a subprocess, optionally behind
  a prefix (``("mpiexec", "-n", "4")``, ``("docker", "exec", "name")``).
* :class:`SpoolRunner` writes the command as a job file into a spool folder
  and waits for a worker loop that runs where the solver is installed
  (``tools/th_spool_worker.sh``, for example inside the solver's container,
  with the case folder mounted at the same path).

Both return the command's exit code and write its output to ``log``.
"""

from __future__ import annotations

import os
import shlex
import subprocess
import time
import uuid


class RunnerError(RuntimeError):
    """The command could not be run at all (no worker, time-out)."""


class LocalRunner:
    def __init__(self, prefix=(), env: dict | None = None):
        self.prefix = tuple(prefix)
        self.env = dict(env) if env is not None else None

    def run(self, argv, cwd: str, log: str, timeout: float | None = None) -> int:
        env = None if self.env is None else {**os.environ, **self.env}
        with open(log, "wb") as out:
            try:
                done = subprocess.run([*self.prefix, *argv], cwd=cwd, stdout=out,
                                      stderr=subprocess.STDOUT, env=env, timeout=timeout,
                                      check=False)
            except subprocess.TimeoutExpired as err:
                raise RunnerError(f"time-out after {timeout} s: {shlex.join(argv)}") from err
            except OSError as err:
                raise RunnerError(f"cannot start {argv[0]!r}: {err}") from err
        return int(done.returncode)


class SpoolRunner:
    """Jobs for a worker loop. A job is a shell script ``<id>.job`` in
    ``spool``; the worker renames it to ``<id>.run`` while it runs and writes
    ``<id>.rc`` with the exit code when it is done. Files are written under a
    temporary name and renamed, so neither side reads a partial file.

    ``start_timeout``: how long (s, in a row) the worker may be neither alive
    nor busy while the job is queued. ``queue_timeout``: how long the job may
    wait in the queue at all (None: without limit)."""

    def __init__(self, spool: str, poll: float = 0.01, start_timeout: float = 60.0,
                 queue_timeout: float | None = 3600.0):
        self.spool = os.path.abspath(spool)
        self.poll = float(poll)
        self.start_timeout = float(start_timeout)
        self.queue_timeout = None if queue_timeout is None else float(queue_timeout)
        os.makedirs(self.spool, exist_ok=True)

    def worker_alive(self) -> bool:
        """True if a worker has written its heartbeat in the last 10 s."""
        try:
            return time.time() - os.path.getmtime(os.path.join(self.spool, "worker.alive")) < 10.0
        except OSError:
            return False

    def worker_busy(self) -> bool:
        """True if a job is running (a ``*.run`` file is in the spool)."""
        try:
            return any(n.endswith(".run") for n in os.listdir(self.spool))
        except OSError:
            return False

    def run(self, argv, cwd: str, log: str, timeout: float | None = None) -> int:
        job = uuid.uuid4().hex
        path = os.path.join(self.spool, job)
        cmd = shlex.join([str(a) for a in argv])
        if timeout is not None:
            cmd = "timeout -k 5 %s %s" % (shlex.quote(f"{float(timeout):g}"), cmd)
        script = ("cd %s || exit 97\n%s > %s 2>&1\n"
                  % (shlex.quote(os.path.abspath(cwd)), cmd, shlex.quote(os.path.abspath(log))))
        with open(path + ".tmp", "w") as f:
            f.write(script)
        os.rename(path + ".tmp", path + ".job")
        t0 = time.time()
        taken = None          # time at which the job was seen taken
        dead_since = None     # start of the current stretch without a live or busy worker
        try:
            while not os.path.exists(path + ".rc"):
                now = time.time()
                if taken is None:
                    if os.path.exists(path + ".job"):
                        if self.worker_alive() or self.worker_busy():
                            dead_since = None
                        else:
                            if dead_since is None:
                                dead_since = now
                            if now - dead_since > self.start_timeout:
                                self._withdraw(path)
                                raise RunnerError(
                                    f"no live worker for {self.start_timeout} s "
                                    f"(spool {self.spool}); job withdrawn: {cmd}")
                        if self.queue_timeout is not None and now - t0 > self.queue_timeout:
                            self._withdraw(path)
                            raise RunnerError(
                                f"queued for more than {self.queue_timeout} s "
                                f"(spool {self.spool}); job withdrawn: {cmd}")
                    else:
                        taken = now
                elif timeout is not None and now - taken > timeout + 30.0:
                    raise RunnerError(f"no exit code {timeout + 30.0:g} s after the job was "
                                      f"taken (spool {self.spool}): {cmd}")
                time.sleep(self.poll)
            with open(path + ".rc") as f:
                rc = int(f.read().strip())
            if timeout is not None and rc in (124, 137):
                raise RunnerError(f"time-out after {timeout} s (exit code {rc}, "
                                  f"spool {self.spool}): {shlex.join([str(a) for a in argv])}")
            return rc
        finally:
            for ext in (".job", ".run", ".rc"):
                try:
                    os.remove(path + ext)
                except OSError:
                    pass

    @staticmethod
    def _withdraw(path: str) -> None:
        try:
            os.remove(path + ".job")
        except OSError:
            pass
