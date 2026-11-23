"""Path-safety, strict JSON serialization, cross-process file locks, and atomic writes."""

from __future__ import annotations

import json
import os
import re
import sys
import tempfile
import threading
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager, suppress
from pathlib import Path
from typing import Any

from .errors import CorruptDataError, PathSafetyError

if sys.platform == "win32":
    import msvcrt
else:
    import fcntl

_THREAD_LOCKS_GUARD = threading.Lock()
_THREAD_LOCKS: dict[Path, threading.RLock] = {}
_THREAD_STATE = threading.local()


def _get_thread_lock(lock_path: Path) -> threading.RLock:
    resolved = lock_path.resolve()
    with _THREAD_LOCKS_GUARD:
        lock = _THREAD_LOCKS.get(resolved)
        if lock is None:
            lock = threading.RLock()
            _THREAD_LOCKS[resolved] = lock
        return lock


def _thread_lock_depths() -> dict[Path, int]:
    depths = getattr(_THREAD_STATE, "depths", None)
    if depths is None:
        depths = {}
        _THREAD_STATE.depths = depths
    return depths


def safe_path(root: Path, relative: str | Path) -> Path:
    """Resolve a data-relative path, rejecting traversal, NUL bytes, and escaping symlinks."""
    rel_str = str(relative)
    if "\x00" in rel_str:
        raise PathSafetyError("Path must not contain NUL bytes.")
    try:
        part = Path(relative)
        if part.is_absolute():
            raise PathSafetyError(f"Expected a relative path, got absolute path: {relative}")
        base = root.resolve()
        target = (base / part).resolve()
        if not target.is_relative_to(base):
            raise PathSafetyError(f"Refusing path outside data root: {relative}")
    except PathSafetyError:
        raise
    except (OSError, RuntimeError, ValueError) as exc:
        raise PathSafetyError(f"Cannot resolve path {relative!s}: {exc}") from exc
    return target


def validate_record_id(
    record_id: str,
    *,
    pattern: re.Pattern[str] | None = None,
    label: str = "id",
) -> str:
    """Validate that an identifier is safe for use as a filename stem."""
    if (
        not record_id
        or record_id in {".", ".."}
        or any(ch in record_id for ch in ("/", "\\", "\x00"))
    ):
        raise PathSafetyError(f"Invalid {label}: {record_id!r}")
    if pattern is not None and not pattern.fullmatch(record_id):
        raise PathSafetyError(f"Malformed {label}: {record_id!r}")
    return record_id


def _reject_constant(value: str) -> None:
    raise ValueError(f"Non-JSON numeric constant: {value}")


def strict_json_loads(raw: str, *, source: str = "<json>") -> Any:
    """Parse JSON rejecting NaN, Infinity, and -Infinity."""
    try:
        return json.loads(raw, parse_constant=_reject_constant)
    except ValueError as exc:
        raise CorruptDataError(f"Invalid JSON in {source}: {exc}") from exc


def strict_json_dumps(value: Any, *, indent: int | None = None, compact: bool = False) -> str:
    """Serialize JSON rejecting NaN, Infinity, and -Infinity."""
    try:
        if compact:
            return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        return json.dumps(value, ensure_ascii=False, allow_nan=False, indent=indent)
    except (TypeError, ValueError) as exc:
        raise CorruptDataError(f"Cannot serialize JSON: {exc}") from exc


@contextmanager
def file_lock(lock_path: Path) -> Iterator[None]:
    """Acquire both an in-process RLock and an OS-level exclusive lock on lock_path.

    Re-entrant within the same thread: nested calls on the same resolved lock_path
    reuse the outermost OS file descriptor and flock rather than self-deadlocking.
    """
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    resolved = lock_path.resolve()
    thread_lock = _get_thread_lock(resolved)
    with thread_lock:
        depths = _thread_lock_depths()
        depth = depths.get(resolved, 0)
        if depth > 0:
            depths[resolved] = depth + 1
            try:
                yield
            finally:
                depths[resolved] = depth
            return

        fd = os.open(resolved, os.O_CREAT | os.O_RDWR, 0o600)
        try:
            if sys.platform == "win32":
                msvcrt.locking(fd, msvcrt.LK_LOCK, 1)
            else:
                fcntl.flock(fd, fcntl.LOCK_EX)
            depths[resolved] = 1
            try:
                yield
            finally:
                depths.pop(resolved, None)
                if sys.platform == "win32":
                    os.lseek(fd, 0, os.SEEK_SET)
                    msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
                else:
                    fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)


def atomic_json_write(path: Path, data: Any, *, indent: int | None = 2) -> None:
    """Atomically write strict JSON to path via a same-directory temp file + fsync + replace."""
    payload = strict_json_dumps(data, indent=indent) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
    except BaseException:
        with suppress(OSError):
            tmp_path.unlink(missing_ok=True)
        raise


def read_json_file(path: Path, *, missing: Any = None) -> Any:
    """Read and strictly parse a JSON file, returning missing if it does not exist."""
    try:
        raw = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return missing
    except (OSError, UnicodeError) as exc:
        raise CorruptDataError(f"Cannot read {path}: {exc}") from exc
    return strict_json_loads(raw, source=str(path))


def locked_jsonl_append(
    path: Path,
    lock_path: Path,
    records: Sequence[Mapping[str, Any]],
) -> None:
    """Pre-serialize all records strictly, then append atomically under file_lock."""
    if not records:
        return
    lines = [strict_json_dumps(dict(rec), compact=True) + "\n" for rec in records]
    payload = "".join(lines)
    path.parent.mkdir(parents=True, exist_ok=True)
    with file_lock(lock_path), path.open("a", encoding="utf-8") as handle:
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())


def read_jsonl_file(path: Path) -> list[dict[str, Any]]:
    """Read all non-empty JSONL object lines from path; returns [] if missing."""
    try:
        raw = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return []
    except (OSError, UnicodeError) as exc:
        raise CorruptDataError(f"Cannot read {path}: {exc}") from exc
    out: list[dict[str, Any]] = []
    for line_no, line in enumerate(raw.splitlines(), 1):
        stripped = line.strip()
        if not stripped:
            continue
        parsed = strict_json_loads(stripped, source=f"{path}:{line_no}")
        if not isinstance(parsed, dict):
            raise CorruptDataError(f"Expected JSON object in {path}:{line_no}")
        out.append(parsed)
    return out


def atomic_jsonl_write(path: Path, records: Sequence[Mapping[str, Any]]) -> None:
    """Atomically rewrite a JSONL file from pre-validated records."""
    payload = "".join(strict_json_dumps(dict(rec), compact=True) + "\n" for rec in records)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
    except BaseException:
        with suppress(OSError):
            tmp_path.unlink(missing_ok=True)
        raise
