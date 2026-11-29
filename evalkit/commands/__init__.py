"""CLI commands. Every module here that defines `register(subparsers)` is picked up automatically."""
from __future__ import annotations

import importlib
import pkgutil
from typing import Iterator


def iter_command_modules() -> Iterator[object]:
    for info in sorted(pkgutil.iter_modules(__path__), key=lambda m: m.name):
        module = importlib.import_module(f"{__name__}.{info.name}")
        if hasattr(module, "register"):
            yield module
