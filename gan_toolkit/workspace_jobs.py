"""Run a user-selected analysis plan in its workspace and publish complete results."""

from collections import deque
from contextlib import ExitStack
from dataclasses import dataclass, replace
import hashlib
import os
from pathlib import Path
import shlex
import signal
import subprocess
import sys
import tempfile
import threading

from . import workspace_plan as plan
from .training import _run_lock


@dataclass(frozen=True)
class JobEvent:
    kind: str
    key: str
    text: str


def worker_env():
    """Resolve the same toolkit when running a source checkout from a data directory."""
    env = os.environ.copy()
    package_root = str(Path(__file__).resolve().parent.parent)
    old = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = os.pathsep.join([package_root, old]) if old else package_root
    env.update(PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1", PYTHONSAFEPATH="1")
    return env


def worker_command(argv):
    if sys.version_info >= (3, 11):
        return [sys.executable, "-u", "-P", "-m", "gan_toolkit", *argv]
    # Python 3.10 has no -P. Replace the -c working-directory entry before
    # loading anything from the filesystem so a data folder cannot shadow us.
    root = str(Path(__file__).resolve().parent.parent)
    bootstrap = ("import sys; sys.path[0:1] = [sys.argv.pop(1)]; "
                 "import runpy; runpy.run_module('gan_toolkit', run_name='__main__', alter_sys=True)")
    return [sys.executable, "-u", "-c", bootstrap, root, *argv]


def _ordered(actions, selected):
    tasks = {task.key: task for task in actions}
    if selected is None:
        selected = [key for key, task in tasks.items() if task.status == "ready" and not task.prior_report]
    elif isinstance(selected, str):
        selected = [selected]
    ordered, visiting, done = [], set(), set()

    def visit(key):
        if key in done:
            return
        if key not in tasks:
            raise ValueError(f"Unknown analysis in plan: {key}")
        if key in visiting:
            raise ValueError(f"Circular analysis dependency: {key}")
        visiting.add(key)
        for dependency in tasks[key].dependencies:
            visit(dependency)
        visiting.remove(key)
        done.add(key)
        ordered.append(tasks[key])

    for key in selected:
        visit(key)
    return ordered


def _stop(process):
    if process.poll() is not None:
        return

    def send(force=False):
        try:
            if os.name == "posix":
                os.killpg(process.pid, signal.SIGKILL if force else signal.SIGTERM)
            elif force:
                process.kill()
            else:
                process.terminate()
        except ProcessLookupError:
            pass

    send()
    try:
        process.wait(timeout=2)
    except subprocess.TimeoutExpired:
        send(True)
        process.wait()


def _execute(argv, cwd, cancel, on_line, log_path):
    """Drain output while the worker waits for completion or cancellation."""
    process = subprocess.Popen(worker_command(argv), cwd=cwd,
                               env=worker_env(), stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace",
                               start_new_session=(os.name == "posix"))
    # Long TensorFlow runs can be very noisy. Keep the first and last output in
    # the saved log while forwarding the entire stream to the desktop's live log.
    stream_errors = []

    def drain():
        try:
            with process.stdout as pipe, log_path.open("a", encoding="utf-8") as log:
                remaining = 256_000
                tail = deque(maxlen=32)
                while chunk := pipe.readline(4096):
                    on_line(chunk)
                    log.write(chunk[:remaining])
                    remaining = max(0, remaining - len(chunk))
                    if remaining == 0:
                        tail.append(chunk)
                if tail:
                    log.write("\n[End of job output]\n")
                    log.writelines(tail)
        except (OSError, ValueError) as exc:
            stream_errors.append(exc)

    reader = threading.Thread(target=drain, daemon=True)
    try:
        reader.start()
        while process.poll() is None:
            if cancel.wait(0.1):
                _stop(process)
                break
    finally:
        _stop(process)
        reader.join()
    if stream_errors:
        raise OSError(f"Could not read or save analysis output: {stream_errors[0]}")
    return process.returncode


def _finished_in_other_attempt(action):
    """A parallel workspace refresh may have planned a second, now obsolete attempt."""
    prefix = action.signature[:20]
    attempt = action.receipt.parent
    if attempt.name == prefix:
        return False
    for parent in attempt.parent.glob(prefix + "*"):
        if parent == attempt or parent.is_symlink() or not (parent / action.receipt.name).is_file():
            continue
        other = replace(action, output=parent / action.output.name, receipt=parent / action.receipt.name,
                        artifacts=tuple(parent / p.relative_to(attempt) for p in action.artifacts))
        if plan.current(other):
            return True
    return False


def _run_one(task, dependencies, root, cancel, emit):
    def log(text):
        emit(JobEvent("log", task.key, text))

    def valid_inputs():
        return plan.unchanged(task) and all(plan.current(dep) for dep in dependencies)

    if not valid_inputs():
        log("Inputs changed since discovery. Refresh the run and build a new plan.\n")
        return "blocked"
    if plan.current(task):
        return "skipped"
    if task.output is None or task.receipt is None:
        log("No output location was planned for this analysis.\n")
        return "blocked"
    destination = task.output
    attempt = task.receipt.parent
    if destination.parent != attempt or not attempt.resolve().is_relative_to(root):
        raise ValueError("The planned result must be in its own attempt directory inside the workspace.")
    if not task.argv or task.argv[0] in {"gui", "train"} or task.argv.count(str(destination)) != 1:
        raise ValueError("Invalid analysis command or result path.")
    key_digest = hashlib.sha256(task.signature.encode()).hexdigest()
    lock_dir = attempt.parent / ".locks" / key_digest
    if not lock_dir.resolve().is_relative_to(root):
        raise ValueError("The analysis lock must stay within the workspace.")
    lock_dir.mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack:
        try:
            stack.enter_context(_run_lock(lock_dir))
        except ValueError:
            log("Another session is running this analysis. Refresh after it finishes.\n")
            return "blocked"
        if plan.current(task):
            return "skipped"
        if _finished_in_other_attempt(task):
            log("Another attempt already completed this analysis. Refresh to use its results.\n")
            return "blocked"
        if cancel.is_set():
            return "cancelled"
        try:
            attempt.mkdir()
        except FileExistsError:
            log("Existing attempt was preserved. Refresh for a new output location.\n")
            return "blocked"

        log_path = attempt / "job.log"
        cmd = [sys.executable, "-u", "-m", "gan_toolkit", *task.argv]
        display_command = subprocess.list2cmdline(cmd) if os.name == "nt" else shlex.join(cmd)
        log_path.write_text(display_command + "\n", encoding="utf-8")
        emit(JobEvent("status", task.key, "running"))
        log(display_command + "\n")
        with tempfile.TemporaryDirectory(dir=attempt, prefix=".work-") as temp:
            staged = Path(temp) / destination.name
            argv = [str(staged) if arg == str(destination) else arg for arg in task.argv]
            code = _execute(argv, root, cancel, log, log_path)
            if cancel.is_set():
                status, message = "cancelled", "Cancelled. Partial outputs were discarded."
            elif code != 0:
                status, message = "failed", f"Exited with status {code}. See {log_path}."
            elif not valid_inputs():
                status, message = "blocked", "Inputs changed during analysis. Refresh and run again."
            else:
                for artifact in task.artifacts:
                    required = Path(temp) / artifact.relative_to(attempt)
                    if not required.exists():
                        raise ValueError(f"Analysis exited without the expected artifact: {artifact.name}")
                if destination.exists() or destination.is_symlink():
                    raise FileExistsError(f"Another result appeared at {destination}. It was preserved.")
                staged.rename(destination)
                plan.record_success(task)
                return "completed"
        with log_path.open("a", encoding="utf-8") as stream:
            stream.write("\n" + message + "\n")
        log(message + "\n")
        return status


def run_jobs(workspace_root, tasks, selected_keys=None, *, on_event=None, cancel=None):
    """Run selected analyses and required dependencies. Safe to call on a worker thread.

    Each key has a final status. Failure or cancellation never marks partial
    artifacts as current. Independent tasks can still run after a failed task.
    """
    root = Path(workspace_root).resolve(strict=True)
    if not root.is_dir():
        raise ValueError(f"Workspace is not a directory: {root}")
    cancel = cancel if cancel is not None else threading.Event()
    emit = on_event or (lambda event: None)
    ordered = _ordered(tasks, selected_keys)
    by_key = {task.key: task for task in ordered}
    results = {}
    for task in ordered:
        if cancel.is_set():
            status = "cancelled"
        elif task.status == "blocked":
            emit(JobEvent("log", task.key, task.reason + "\n"))
            status = "blocked"
        elif any(results[key] not in {"completed", "skipped"} for key in task.dependencies):
            emit(JobEvent("log", task.key, "A required analysis did not finish.\n"))
            status = "blocked"
        else:
            try:
                deps = [by_key[k] for k in task.dependencies]
                status = _run_one(task, deps, root, cancel, emit)
            except (OSError, ValueError) as exc:
                emit(JobEvent("log", task.key, str(exc) + "\n"))
                status = "failed"
        results[task.key] = status
        emit(JobEvent("status", task.key, status))
    return results
