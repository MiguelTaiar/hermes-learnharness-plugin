"""Runtime data-directory resolution without cross-profile caching."""

from __future__ import annotations

import os
from pathlib import Path


def resolve_data_dir(
    configured_data_dir: str | Path | None = None,
    *,
    plugin_name: str = "learnharness",
) -> Path:
    """Resolve the active LearnHarness data root directory without caching.

    Precedence:
    1. Explicit non-empty ``configured_data_dir`` (supports ``~`` expansion).
    2. Hermes ``plugins.plugin_storage.plugin_data_dir(plugin_name)`` when running inside Hermes.
    3. ``$HERMES_HOME/plugin-data/<plugin_name>`` (defaulting ``HERMES_HOME`` to ``~/.hermes``).
    """
    if configured_data_dir is not None:
        raw = str(configured_data_dir).strip()
        if raw:
            root = Path(raw).expanduser().resolve()
            root.mkdir(parents=True, exist_ok=True)
            return root

    try:
        from plugins.plugin_storage import plugin_data_dir  # type: ignore[import-not-found]
    except ImportError:
        plugin_data_dir = None

    if plugin_data_dir is not None:
        root = Path(plugin_data_dir(plugin_name)).expanduser().resolve()
        root.mkdir(parents=True, exist_ok=True)
        return root

    hermes_home = Path(os.environ.get("HERMES_HOME", "~/.hermes")).expanduser()
    root = (hermes_home / "plugin-data" / plugin_name).resolve()
    root.mkdir(parents=True, exist_ok=True)
    return root
