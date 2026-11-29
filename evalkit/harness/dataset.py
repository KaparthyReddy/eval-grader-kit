from __future__ import annotations

from pathlib import Path
from typing import Sequence

from ..io import iter_jsonl
from ..schema import Item


def load_dataset(path: str | Path, tags: Sequence[str] | None = None, limit: int | None = None) -> list[Item]:
    """Load and validate a JSONL dataset, optionally filtering by tag and truncating."""
    items: list[Item] = []
    seen: set[str] = set()
    for lineno, record in iter_jsonl(path):
        try:
            item = Item.from_dict(record)
        except ValueError as e:
            raise ValueError(f"{path}:{lineno}: {e}") from e
        if item.id in seen:
            raise ValueError(f"{path}:{lineno}: duplicate item id {item.id!r}")
        seen.add(item.id)
        items.append(item)

    if tags:
        wanted = set(tags)
        items = [i for i in items if wanted & set(i.tags)]
    if limit is not None:
        items = items[:limit]
    if not items:
        raise ValueError(f"{path}: no items selected (empty file, or the tag filter matched nothing)")
    return items
