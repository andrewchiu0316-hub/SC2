"""Keep a bounded number of periodic checkpoints per training replica."""

from __future__ import annotations

import re
from collections import defaultdict
from pathlib import Path


_EPISODE_CHECKPOINT = re.compile(r"^(?P<replica>replica_\d+_)?episode_(?P<episode>\d+)\.pt$")


def periodic_checkpoints_to_prune(directory: Path, keep_last: int) -> list[Path]:
    """Select old episode checkpoints, leaving best/final files untouched."""
    if keep_last < 1:
        raise ValueError("keep_last must be at least 1")
    if not directory.is_dir():
        return []
    groups: dict[str, list[tuple[int, Path]]] = defaultdict(list)
    for path in directory.iterdir():
        match = _EPISODE_CHECKPOINT.fullmatch(path.name)
        if match and path.is_file():
            groups[match.group("replica") or ""].append(
                (int(match.group("episode")), path)
            )
    obsolete = []
    for checkpoints in groups.values():
        checkpoints.sort(key=lambda entry: entry[0], reverse=True)
        obsolete.extend(path for _, path in checkpoints[keep_last:])
    return sorted(obsolete)


def prune_periodic_checkpoints(directory: Path, keep_last: int) -> list[Path]:
    obsolete = periodic_checkpoints_to_prune(directory, keep_last)
    for path in obsolete:
        path.unlink()
    return obsolete
