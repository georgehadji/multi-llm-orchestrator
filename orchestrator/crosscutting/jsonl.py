"""Small stores that hold one JSON object per line, and survive a damaged line."""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any

logger = logging.getLogger("orchestrator.crosscutting.jsonl")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    """Return the objects in *path*. A line that holds none is skipped, with a warning."""
    if not path.exists():
        return []
    rows, damaged = [], 0
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except ValueError:
            row = None
        if isinstance(row, dict):
            rows.append(row)
        else:
            damaged += 1
    if damaged:
        logger.warning("Skipped %d damaged lines in %s", damaged, path)
    return rows


def upsert_jsonl(path: Path, key: str, row: dict[str, Any]) -> None:
    """Replace the row in *path* with the same *key*, or add it. Never leaves half a file."""
    rows = [*(r for r in read_jsonl(path) if r.get(key) != row[key]), row]
    path.parent.mkdir(parents=True, exist_ok=True)
    draft = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    draft.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    os.replace(draft, path)
