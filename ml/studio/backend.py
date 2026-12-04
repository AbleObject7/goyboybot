"""The single place where the Studio chooses its backend.

``STUDIO_BACKEND=mock`` (default) uses ``ml.studio.mock_api``.
``STUDIO_BACKEND=real`` uses ``ml.api`` (Part 1). Both expose the same functions
(contract section 9.3), so nothing else in the Studio knows which one it talks to.
"""
from __future__ import annotations

import os
from types import ModuleType


def name() -> str:
    value = os.environ.get("STUDIO_BACKEND", "mock").strip().lower()
    if value not in ("mock", "real"):
        raise RuntimeError(f"STUDIO_BACKEND must be 'mock' or 'real', got {value!r}")
    return value


def api() -> ModuleType:
    """Return the backend module. The real module is imported only in real mode."""
    if name() == "mock":
        from ml.studio import mock_api

        return mock_api
    import importlib

    return importlib.import_module("ml.api")
