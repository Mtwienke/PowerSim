"""Shared artifact I/O and provenance for datasets, solvers, and research runs."""
from datetime import datetime, timezone
from hashlib import file_digest
from importlib.metadata import PackageNotFoundError, version
import json
from pathlib import Path
import platform
from shutil import which
import subprocess


def artifact_hash(path):
    with Path(path).open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def package_versions():
    result = {"python": platform.python_version()}
    for name in ("powersim-research", "pandapower", "numpy", "scipy", "pandas", "torch", "numba"):
        try:
            result[name] = version(name)
        except PackageNotFoundError:
            result[name] = None
    return result


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def write_json_atomic(path, value):
    """Publish a whole JSON document under the caller's run lock."""
    temporary = path.with_suffix(path.suffix + ".tmp")
    write_json(temporary, value)
    temporary.replace(path)


def utc_timestamp():
    return datetime.now(timezone.utc).isoformat()


def git_output(repository: Path, *arguments: str) -> bytes:
    """Read bounded Git metadata or a source archive without launching a shell."""
    executable = which("git")
    if executable is None:
        raise FileNotFoundError("Git is required for source provenance")
    return subprocess.check_output([executable, *arguments], cwd=repository, timeout=120)
