"""Router storage backend that delegates by URL scheme."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import IO, Any, Mapping, cast
from urllib.parse import urlparse

from .azure import AzureBackend
from .base import LocalPathBackend, StorageBackend
from .gcs import GCSBackend
from .hf import HFBackend
from .local import LocalFSBackend
from .obstore import ObstoreBackend
from .s3 import S3Backend

_BACKENDS_BY_SCHEME: dict[str, type[StorageBackend]] = {
    **dict.fromkeys(S3Backend.valid_schemes, S3Backend),
    **dict.fromkeys(GCSBackend.valid_schemes, GCSBackend),
    **dict.fromkeys(AzureBackend.valid_schemes, AzureBackend),
    "hf": HFBackend,
}


class RouterStorageBackend(StorageBackend):
    """Delegate storage operations to a backend chosen by path scheme.

    - ``s3://`` -> S3 backend
    - ``gs://`` or ``gcs://`` -> GCS backend
    - ``az://``, ``azure://``, ``abfs://`` or ``abfss://`` -> Azure backend
    - ``hf://`` -> HuggingFace backend (a split's uploaded or converted files)
    - no ``://`` -> Local filesystem
    - any other ``<scheme>://`` -> ``ValueError``, rather than a local path named
      after the URL
    """

    def __init__(self, *, local_root: Path | None = None) -> None:
        self._local = LocalFSBackend(root=local_root or Path("/"))
        self._backends: dict[type[StorageBackend], StorageBackend] = {
            LocalFSBackend: self._local
        }

    @staticmethod
    def _backend_type(path: str) -> type[StorageBackend] | None:
        # ``dataset:v1/x.jsonl`` is a local file that urlparse reads as a scheme.
        if "://" not in path:
            return LocalFSBackend
        return _BACKENDS_BY_SCHEME.get(urlparse(path).scheme)

    @classmethod
    def uses_obstore(cls, path: str) -> bool:
        """Identify obstore routes without constructing a backend or opening storage."""
        backend = cls._backend_type(path)
        return backend is not None and issubclass(backend, ObstoreBackend)

    def _backend_for(self, path: str) -> StorageBackend:
        backend = self._backend_type(path)
        if backend is None:
            raise ValueError(
                f"Unsupported storage URL scheme {urlparse(path).scheme!r} in {path!r}; expected a "
                "local path or one of s3://, gs://, gcs://, az://, azure://, "
                "abfs://, abfss://, hf://"
            )
        if backend not in self._backends:
            self._backends[backend] = backend()
        return self._backends[backend]

    def open(self, path: str, mode: str = "rb", **kwargs: Any) -> IO[bytes] | IO[str]:
        return self._backend_for(path).open(path, mode, **kwargs)

    def exists(self, path: str) -> bool:
        return self._backend_for(path).exists(path)

    def canonical_root(self, path: str, fmt: str | None = None) -> str:
        return self._backend_for(path).canonical_root(path, fmt)

    def local_path(self, path: str) -> Path | None:
        """Delegate optional native-file access to the selected backend."""
        backend = self._backend_for(path)
        return (
            backend.local_path(path) if isinstance(backend, LocalPathBackend) else None
        )

    def download(self, src: str, dst: str, timeout: float | None = None) -> None:
        return self._backend_for(src).download(src, dst, timeout)

    def read_range(
        self,
        path: str,
        start: int,
        *,
        end: int | None = None,
        length: int | None = None,
    ) -> bytes | memoryview:
        if start < 0:
            raise ValueError("start must be non-negative")
        if end is not None and length is not None:
            raise ValueError("Specify at most one of end or length")

        backend = self._backend_for(path)
        try:
            return backend.read_range(path, start, end=end, length=length)
        except (AttributeError, NotImplementedError):
            with backend.open(path, "rb") as handle:
                fh = cast(IO[bytes], handle)
                fh.seek(start)
                if end is not None:
                    return fh.read(max(0, end - start))
                if length is not None:
                    return fh.read(length)
                return fh.read()

    def listdir(self, path: str) -> list[str]:
        return self._backend_for(path).listdir(path)

    def stat(self, path: str) -> Mapping[str, int | float]:
        return self._backend_for(path).stat(path)

    def put(self, path: str, data: bytes) -> None:
        return self._backend_for(path).put(path, data)

    def delete(self, path: str) -> None:
        return self._backend_for(path).delete(path)

    def glob(self, pattern: str) -> list[str]:
        return self._backend_for(pattern).glob(pattern)

    def mkdir(self, path: str, parents: bool = False, exist_ok: bool = False) -> None:
        return self._backend_for(path).mkdir(path, parents, exist_ok)

    def is_cloud_path(self, path: str) -> bool:
        """Return True if path uses a cloud storage scheme."""
        return self._backend_for(path) is not self._local

    def walk(self, path: str) -> Iterator[tuple[str, int]]:
        """Recursively yield ``(rel_path, size)`` under ``path``.

        Delegates to whichever backend matches ``path``'s scheme; local
        filesystems use :class:`pathlib.Path.rglob` under the hood.
        """
        yield from self._backend_for(path).walk(path)


__all__ = ["RouterStorageBackend"]
