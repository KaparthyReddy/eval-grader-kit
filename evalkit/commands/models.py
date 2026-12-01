from __future__ import annotations

import argparse

from ..backends.ollama import DEFAULT_HOST, OllamaBackend


def register(sub) -> None:
    p = sub.add_parser("models", help="list local Ollama models as ready-to-use backend specs")
    p.add_argument("--host", help=f"Ollama host (default {DEFAULT_HOST})")
    p.set_defaults(func=models)


def models(args: argparse.Namespace) -> int:
    names = OllamaBackend("", args.host or DEFAULT_HOST).installed_models()
    for name in sorted(names):
        print(f"ollama:{name}")
    return 0
