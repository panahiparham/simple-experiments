"""What a checkpointed shard function is handed, and what it hands back.

What a checkpoint holds, and how it is laid out, is the project's business: the
harness hands the shard function a folder and only ever deletes it.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path

__all__ = ["UNFINISHED", "Resume", "Unfinished"]


@dataclasses.dataclass(frozen=True)
class Resume:
    """What a checkpointed shard function is handed besides its runs.

    Attributes:
        directory: The shard's checkpoint folder, which exists. Anything in it
            besides ``harness.json`` was written by an earlier chunk.
        chunks: How many chunks each run of the shard is split into.
    """

    directory: Path
    chunks: int


class Unfinished:
    """The type of :data:`UNFINISHED`."""

    def __repr__(self) -> str:
        return "UNFINISHED"


# What a checkpointed shard function returns after a chunk that left its runs
# unfinished, once it has written a checkpoint to resume them from.
UNFINISHED = Unfinished()
