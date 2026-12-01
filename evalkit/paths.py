from __future__ import annotations

from pathlib import Path
from typing import Iterable


def expand_jsonl_paths(paths: str | Path | Iterable[str | Path]) -> list[Path]:
    """Turn files and directories into a flat, sorted list of .jsonl files."""
    if isinstance(paths, (str, Path)):
        paths = [paths]
    files: list[Path] = []
    for p in map(Path, paths):
        if p.is_dir():
            files.extend(sorted(p.glob("*.jsonl")))
        elif p.exists():
            files.append(p)
        else:
            raise FileNotFoundError(f"no such file or directory: {p}")
    if not files:
        raise ValueError("no .jsonl files found in the given paths")
    return files
