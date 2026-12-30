"""Sanitized hardware, OS, and dependency metadata collection."""

from __future__ import annotations

from datetime import datetime, timezone
import importlib.metadata
import os
from pathlib import Path
import platform
import subprocess
import sys
from typing import Any

import psutil

from freshness import __version__


def _read_cpu_model() -> str:
    if sys.platform == "win32":
        try:
            import winreg  # type: ignore[import-not-found]

            with winreg.OpenKey(
                winreg.HKEY_LOCAL_MACHINE,
                r"HARDWARE\DESCRIPTION\System\CentralProcessor\0",
            ) as key:
                value, _ = winreg.QueryValueEx(key, "ProcessorNameString")
                if isinstance(value, str) and value.strip():
                    return " ".join(value.strip().split())
        except OSError:
            pass
    elif sys.platform.startswith("linux"):
        cpuinfo = Path("/proc/cpuinfo")
        if cpuinfo.exists():
            for line in cpuinfo.read_text(encoding="utf-8", errors="ignore").splitlines():
                if line.lower().startswith("model name"):
                    parts = line.split(":", 1)
                    if len(parts) == 2 and parts[1].strip():
                        return " ".join(parts[1].strip().split())
    proc = platform.processor()
    return proc.strip() if proc else platform.machine()


def _pkg_version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "not-installed"


def _git_revision() -> str:
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            check=False,
            timeout=3,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            return proc.stdout.strip()
    except OSError:
        pass
    return "untracked"


def rss_sampling_description() -> dict[str, Any]:
    if sys.platform == "win32":
        return {
            "metric": "psutil.Process.memory_info().peak_wset (MiB)",
            "includes_loaded_input": True,
            "note": (
                "Process peak working set sampled inside each isolated benchmark subprocess. "
                "Includes Python runtime and pre-loaded input arrays; must not be interpreted "
                "as standalone feature-table size."
            ),
        }
    return {
        "metric": "resource.getrusage(RUSAGE_SELF).ru_maxrss (MiB)",
        "includes_loaded_input": True,
        "note": (
            "Process maximum resident set size sampled inside each isolated benchmark subprocess. "
            "Includes Python runtime and pre-loaded input arrays; must not be interpreted "
            "as standalone feature-table size."
        ),
    }


def collect_sanitized_environment(num_threads: int) -> dict[str, Any]:
    """Collect hardware/OS/package details without usernames, hostnames, or absolute paths."""
    mem = psutil.virtual_memory()
    return {
        "run_timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "package_version": __version__,
        "git_revision": _git_revision(),
        "os": {
            "system": platform.system(),
            "release": platform.release(),
            "machine": platform.machine(),
        },
        "hardware": {
            "cpu_model": _read_cpu_model(),
            "physical_cores": psutil.cpu_count(logical=False),
            "logical_cores": psutil.cpu_count(logical=True),
            "total_ram_gib": round(mem.total / (1024**3), 2),
        },
        "runtime": {
            "python_version": platform.python_version(),
            "num_threads_configured": num_threads,
            "thread_env": {
                k: str(num_threads)
                for k in (
                    "OMP_NUM_THREADS",
                    "OPENBLAS_NUM_THREADS",
                    "MKL_NUM_THREADS",
                    "NUMEXPR_NUM_THREADS",
                    "VECLIB_MAXIMUM_THREADS",
                )
            },
        },
        "dependencies": {
            "numpy": _pkg_version("numpy"),
            "psutil": _pkg_version("psutil"),
            "matplotlib": _pkg_version("matplotlib"),
            "pyarrow": _pkg_version("pyarrow"),
            "pytest": _pkg_version("pytest"),
        },
        "rss_sampling": rss_sampling_description(),
    }


def to_portable_relpath(path: Path, base_dir: Path | None = None) -> str:
    """Return a clean POSIX-style relative path without drive letters or usernames."""
    base = (base_dir or Path.cwd()).resolve()
    resolved = path.resolve()
    try:
        return resolved.relative_to(base).as_posix()
    except ValueError:
        pass
    try:
        rel = Path(os.path.relpath(resolved, base)).as_posix()
    except ValueError:
        return resolved.name
    username = os.environ.get("USERNAME") or os.environ.get("USER")
    if username and len(username) >= 3 and username.lower() in rel.lower().split("/"):
        return resolved.name
    return rel
