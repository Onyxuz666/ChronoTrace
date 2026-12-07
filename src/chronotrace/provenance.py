"""Code provenance: which exact code produced a run or a report.

``source_sha256`` hashes every file of the installed ``chronotrace`` package, so it
identifies the code even without git (e.g. a ZIP download). Git commit and dirty
state are added when the package sits inside a git checkout.
"""

from __future__ import annotations

import hashlib
import shutil
import subprocess
from functools import lru_cache
from pathlib import Path

from chronotrace import __version__

PACKAGE_DIR = Path(__file__).resolve().parent


def source_sha256() -> str:
    h = hashlib.sha256()
    for p in sorted(PACKAGE_DIR.rglob("*.py")):
        rel = p.relative_to(PACKAGE_DIR).as_posix()
        h.update(rel.encode() + b"\0" + p.read_bytes().replace(b"\r\n", b"\n") + b"\0")
    return h.hexdigest()


def _git(*args: str) -> str | None:
    exe = shutil.which("git")
    if not exe:
        return None
    try:
        out = subprocess.run(
            [exe, "-C", str(PACKAGE_DIR), *args],
            capture_output=True,
            text=True,
            timeout=5,
            check=True,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip()


@lru_cache(maxsize=1)
def code_provenance() -> dict:
    commit = _git("rev-parse", "HEAD")
    status = _git("status", "--porcelain", "--untracked-files=no", "--", ".") if commit else None
    return {
        "version": __version__,
        "source_sha256": source_sha256(),
        "git_commit": commit,
        "git_dirty": None if status is None else bool(status),
    }
