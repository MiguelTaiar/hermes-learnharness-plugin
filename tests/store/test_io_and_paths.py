"""Tests for store.io, store.paths, store.errors, and store.models."""

from __future__ import annotations

import math
import sys
import types
from pathlib import Path

import pytest

from store.errors import CorruptDataError, PathSafetyError
from store.io import (
    atomic_json_write,
    atomic_jsonl_write,
    file_lock,
    locked_jsonl_append,
    read_json_file,
    read_jsonl_file,
    safe_path,
    strict_json_loads,
    validate_record_id,
)
from store.paths import resolve_data_dir


def test_safe_path_allows_valid_relative_paths(tmp_path: Path) -> None:
    resolved = safe_path(tmp_path, "chats/chat_0123456789ab.json")
    assert resolved == (tmp_path.resolve() / "chats" / "chat_0123456789ab.json")


@pytest.mark.parametrize(
    "bad_rel",
    [
        "/etc/passwd",
        "../outside.json",
        "chats/../../outside.json",
        "chats/bad\x00name.json",
    ],
)
def test_safe_path_rejects_traversal_absolute_and_nul(tmp_path: Path, bad_rel: str) -> None:
    with pytest.raises(PathSafetyError):
        safe_path(tmp_path, bad_rel)


def test_safe_path_rejects_escaping_symlink(tmp_path: Path) -> None:
    root = tmp_path / "root"
    root.mkdir()
    outside = tmp_path / "outside.txt"
    outside.write_text("secret", encoding="utf-8")
    escape_link = root / "link.txt"
    escape_link.symlink_to(outside)

    with pytest.raises(PathSafetyError):
        safe_path(root, "link.txt")


@pytest.mark.parametrize("bad_id", ["", ".", "..", "a/b", "a\\b", "a\x00b"])
def test_validate_record_id_rejects_unsafe_values(bad_id: str) -> None:
    with pytest.raises(PathSafetyError):
        validate_record_id(bad_id, label="chat_id")


def test_strict_json_rejects_nan_and_infinity(tmp_path: Path) -> None:
    for raw in ['{"x": NaN}', '{"x": Infinity}', '{"x": -Infinity}']:
        with pytest.raises(CorruptDataError):
            strict_json_loads(raw, source="test")

    target = tmp_path / "bad.json"
    with pytest.raises(CorruptDataError):
        atomic_json_write(target, {"x": math.nan})
    assert not target.exists()
    assert list(tmp_path.glob("*.tmp")) == []


def test_atomic_json_and_jsonl_roundtrip_and_prevalidation(tmp_path: Path) -> None:
    json_path = tmp_path / "record.json"
    atomic_json_write(json_path, {"title": "λ-calculus ⟹ types", "count": 2})
    assert read_json_file(json_path) == {"title": "λ-calculus ⟹ types", "count": 2}
    assert read_json_file(tmp_path / "missing.json", missing={"ok": False}) == {"ok": False}

    jsonl_path = tmp_path / "nodes.jsonl"
    lock_path = tmp_path / ".graph.lock"
    with pytest.raises(CorruptDataError):
        locked_jsonl_append(
            jsonl_path,
            lock_path,
            [{"id": "n_1"}, {"id": "n_2", "bad": float("inf")}],
        )
    assert not jsonl_path.exists()

    locked_jsonl_append(jsonl_path, lock_path, [{"id": "n_1"}, {"id": "n_2"}])
    assert read_jsonl_file(jsonl_path) == [{"id": "n_1"}, {"id": "n_2"}]

    atomic_jsonl_write(jsonl_path, [{"id": "n_2"}])
    assert read_jsonl_file(jsonl_path) == [{"id": "n_2"}]
    assert list(tmp_path.glob("*.tmp")) == []


def test_resolve_data_dir_precedence_and_no_caching(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    custom = tmp_path / "custom-lh"
    assert resolve_data_dir(custom) == custom.resolve()
    assert custom.is_dir()

    tilde_home = tmp_path / "home"
    tilde_home.mkdir()
    monkeypatch.setenv("HOME", str(tilde_home))
    assert resolve_data_dir("~/my-lh") == (tilde_home / "my-lh").resolve()

    hermes_a = tmp_path / "hermes-a"
    hermes_b = tmp_path / "hermes-b"
    monkeypatch.setenv("HERMES_HOME", str(hermes_a))
    assert resolve_data_dir() == (hermes_a / "plugin-data" / "learnharness").resolve()

    monkeypatch.setenv("HERMES_HOME", str(hermes_b))
    assert resolve_data_dir() == (hermes_b / "plugin-data" / "learnharness").resolve()

    fake_plugins = types.ModuleType("plugins")
    fake_storage = types.ModuleType("plugins.plugin_storage")
    hermes_plugin_dir = tmp_path / "hermes-plugin-storage"
    fake_storage.plugin_data_dir = lambda name: str(hermes_plugin_dir / name)  # type: ignore[attr-defined]
    fake_plugins.plugin_storage = fake_storage  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "plugins", fake_plugins)
    monkeypatch.setitem(sys.modules, "plugins.plugin_storage", fake_storage)

    assert resolve_data_dir() == (hermes_plugin_dir / "learnharness").resolve()
    # Explicit configured_data_dir still overrides Hermes plugin_data_dir
    assert resolve_data_dir(custom) == custom.resolve()


def test_file_lock_is_reentrant_within_same_thread(tmp_path: Path) -> None:
    lock_path = tmp_path / ".reentrant.lock"
    entered: list[str] = []
    with file_lock(lock_path):
        entered.append("outer")
        with file_lock(lock_path):
            entered.append("inner")
    assert entered == ["outer", "inner"]
