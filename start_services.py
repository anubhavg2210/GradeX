"""Supervisor script to run and monitor all GradeX services:
- Backend: port 8000
- OCR Engine: port 8001
- AI Engine: port 8002
- Frontend: port 5173
"""

from __future__ import annotations

from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

ROOT_DIR = Path(__file__).resolve().parent
LOGS_DIR = ROOT_DIR / "logs"

_VENV_PYTHON = ROOT_DIR / ".venv" / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
PYTHON = str(_VENV_PYTHON) if _VENV_PYTHON.is_file() else sys.executable
NPX = shutil.which("npx.cmd" if sys.platform == "win32" else "npx") or "npx"

SERVICES = [
    {
        "name": "backend",
        "cmd": [PYTHON, "-m", "uvicorn", "app.main:app", "--host", "127.0.0.1", "--port", "8000"],
        "cwd": str(ROOT_DIR / "backend"),
        "port": 8000,
    },
    {
        "name": "ocr-engine",
        "cmd": [PYTHON, "-m", "uvicorn", "app.api.app:app", "--host", "127.0.0.1", "--port", "8001"],
        "cwd": str(ROOT_DIR / "ocr-engine"),
        "port": 8001,
    },
    {
        "name": "ai-engine",
        "cmd": [PYTHON, "-m", "uvicorn", "app.server:app", "--host", "127.0.0.1", "--port", "8002"],
        "cwd": str(ROOT_DIR / "ai-engine"),
        "port": 8002,
    },
    {
        "name": "frontend",
        "cmd": [NPX, "vite", "--port", "5173", "--strictPort"],
        "cwd": str(ROOT_DIR / "frontend"),
        "port": 5173,
    },
]

running_procs: dict[str, tuple[subprocess.Popen, dict]] = {}
log_files: dict[str, object] = {}
restart_state: dict[str, tuple[float, int]] = {}  # name -> (next_allowed_monotonic, consecutive_failures)

_BASE_BACKOFF_SECONDS = 2.0
_MAX_BACKOFF_SECONDS = 60.0
_STABLE_UPTIME_SECONDS = 30.0


def _close_log(name: str) -> None:
    handle = log_files.pop(name, None)
    if handle is not None:
        try:
            handle.close()
        except Exception:
            pass


def start_service(svc: dict) -> None:
    name = svc["name"]
    _close_log(name)
    log_path = LOGS_DIR / f"{name}.log"
    handle = open(log_path, "a", encoding="utf-8", buffering=1)
    log_files[name] = handle
    handle.write(f"\n--- Starting {name} at {time.strftime('%Y-%m-%d %H:%M:%S')} ---\n")
    handle.flush()
    proc = subprocess.Popen(
        svc["cmd"],
        cwd=svc["cwd"],
        stdout=handle,
        stderr=subprocess.STDOUT,
        stdin=subprocess.DEVNULL,
    )
    running_procs[name] = (proc, svc)
    restart_state.setdefault(name, (time.monotonic(), 0))
    print(f"[{name}] Started with PID {proc.pid}", flush=True)


def cleanup(*_args) -> None:
    print("\nShutting down all services...", flush=True)
    for name, (proc, _) in running_procs.items():
        try:
            print(f"[{name}] Terminating PID {proc.pid}", flush=True)
            proc.terminate()
            proc.wait(timeout=3)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass
    for name in list(log_files):
        _close_log(name)
    sys.exit(0)


signal.signal(signal.SIGINT, cleanup)
signal.signal(signal.SIGTERM, cleanup)


def main() -> None:
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    started_at: dict[str, float] = {}
    for svc in SERVICES:
        start_service(svc)
        started_at[svc["name"]] = time.monotonic()

    print("All services launched. Monitoring...", flush=True)
    while True:
        time.sleep(2)
        now = time.monotonic()
        for name, (proc, svc) in list(running_procs.items()):
            ret = proc.poll()
            if ret is None:
                continue
            uptime = now - started_at.get(name, now)
            _, failures = restart_state.get(name, (now, 0))
            failures = 1 if uptime >= _STABLE_UPTIME_SECONDS else failures + 1
            delay = min(_MAX_BACKOFF_SECONDS, _BASE_BACKOFF_SECONDS * (2 ** (failures - 1)))
            next_allowed, _ = restart_state.get(name, (now, 0))
            if now < next_allowed:
                continue
            print(
                f"[{name}] Process exited with code {ret} after {uptime:.1f}s. "
                f"Restarting (next backoff {delay:.0f}s)...",
                flush=True,
            )
            start_service(svc)
            started_at[name] = time.monotonic()
            restart_state[name] = (started_at[name] + delay, failures)


if __name__ == "__main__":
    main()
