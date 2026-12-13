"""Wait for the known runner and resume missing combinations only if it exits early."""
from datetime import datetime
import os
from pathlib import Path
import subprocess
import sys
from time import sleep
from uuid import uuid4

import psutil

from production import OUT, MANIFEST, atomic, folder, jobs, p, verify_inputs
from final_verification import verify


def belongs(process, mode):
    try:
        args = process.cmdline()
        return (len(args) >= 3 and Path(args[1]).resolve() == OUT / "production.py"
                and args[2] == mode)
    except (psutil.AccessDenied, psutil.NoSuchProcess):
        return False


def production_processes(mode):
    return [process for process in psutil.process_iter() if belongs(process, mode)]


def wait_out(process):
    while process.is_running():
        try:
            process.wait(timeout=60)
            return
        except psutil.TimeoutExpired:
            continue


def main(initial_pid, first_cleanup_pid):
    lock = OUT / "running.lock"
    monitor_token = OUT / "completion_monitor.lock"
    with monitor_token.open("x") as file:
        file.write(str(os.getpid()))
    try:
        manifest = verify_inputs(deep=True)
        if psutil.pid_exists(initial_pid):
            original = psutil.Process(initial_pid)
            assert belongs(original, "run"), "Original PID no longer identifies the production runner"
            wait_out(original)
        for process in production_processes("combo"):
            wait_out(process)
        if psutil.pid_exists(first_cleanup_pid):
            cleanup = psutil.Process(first_cleanup_pid)
            if "recover_sealed_attempts.py" in " ".join(cleanup.cmdline()):
                wait_out(cleanup)
        subprocess.run([sys.executable, str(OUT / "recover_sealed_attempts.py")], check=True)
        pending = [key for key in jobs(manifest) if not (folder(key) / "production_receipt.json").exists()]
        if pending:
            assert not production_processes("run") and not production_processes("combo")
            verify_inputs(deep=True)
            for key in jobs(manifest):
                dest = folder(key)
                if not dest.exists():
                    continue
                receipt = p.load(dest / "production_receipt.json")
                assert receipt["manifest_sha256"] == p.sha(MANIFEST) and receipt["key"] == list(key)
                for name, digest in receipt["files"].items():
                    assert p.sha(dest / name) == digest
            if lock.exists():
                assert int(lock.read_text()) == initial_pid and not psutil.pid_exists(initial_pid)
                lock.rename(OUT / f"stale_running_{initial_pid}_{uuid4().hex}.lock")
            p.append(OUT / "monitor_events.jsonl", dict(event="resume_pending", n=len(pending),
                      original_pid=initial_pid, at=datetime.now().astimezone().isoformat()))
            subprocess.run([sys.executable, str(OUT / "production.py"), "run", "8"], check=True)
            subprocess.run([sys.executable, str(OUT / "recover_sealed_attempts.py")], check=True)
        assert not production_processes("run") and not production_processes("combo")
        subprocess.run([sys.executable, str(OUT / "aggregate.py"), "--partial"], check=True)
        verify()
    finally:
        monitor_token.unlink()


if __name__ == "__main__":
    main(int(sys.argv[1]), int(sys.argv[2]))
