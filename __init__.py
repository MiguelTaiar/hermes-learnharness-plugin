"""Hermes Agent plugin entry point for LearnHarness."""

from __future__ import annotations

from typing import Any

if __package__:
    from .harness.runtime import LearnHarnessPlugin
else:
    from harness.runtime import LearnHarnessPlugin


def register(ctx: Any) -> LearnHarnessPlugin:
    """Register LearnHarness tools, hooks, /learn command, skill, and background steward."""
    plugin = LearnHarnessPlugin(ctx)
    plugin.register_all()
    return plugin


__all__ = ["LearnHarnessPlugin", "register"]
