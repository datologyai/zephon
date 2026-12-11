"""Read-through storage backend over a directory that many nodes share."""

from __future__ import annotations

import hashlib
import os
import uuid
from pathlib import Path

from .router import RouterStorageBackend


class ReadThroughStorageBackend(RouterStorageBackend):
    """Serve ``download`` from a shared directory, filling it on a miss.

    An entry is a whole copy of one source object, named by the source's path,
    size and mtime, so a replaced object gets a new entry. Entries are published
    by rename and never modified afterwards.

    Every file under ``shared_root`` is disposable and its mtime is its last
    use, so any process may expire files by age. This backend deletes nothing.
    """

    def __init__(self, shared_root: Path) -> None:
        super().__init__()
        self._shared_root = shared_root

    def download(self, src: str, dst: str, timeout: float | None = None) -> None:
        stat = self.stat(src)
        key = hashlib.sha256(
            f"{src}\0{stat['size']}\0{stat['mtime']}".encode()
        ).hexdigest()
        entry = self._shared_root / key[:2] / key
        if entry.is_file():
            os.utime(entry)
        else:
            entry.parent.mkdir(parents=True, exist_ok=True)
            # Nodes share no lock, so two may fetch one object at once: each
            # writes its own file and the renames publish equal bytes.
            tmp = entry.with_name(f".{uuid.uuid4().hex}.tmp")
            try:
                super().download(src, str(tmp), timeout)
                if tmp.stat().st_size != stat["size"]:
                    raise OSError(f"{src} changed while it was downloaded")
                os.replace(tmp, entry)
            finally:
                tmp.unlink(missing_ok=True)
        self._local.download(str(entry), dst, timeout)


__all__ = ["ReadThroughStorageBackend"]
