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
        directory: The shard's checkpoint folder, which exists.
    """

    directory: Path


class Unfinished:
    """The type of :data:`UNFINISHED`."""

    def __repr__(self) -> str:
        return "UNFINISHED"


# What a checkpointed shard function returns when it stops before its runs are
# complete, once it has written a checkpoint to resume them from.
UNFINISHED = Unfinished()
