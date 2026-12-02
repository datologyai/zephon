# Copyright 2025 DatologyAI
# SPDX-License-Identifier: Apache-2.0

"""IPC transport helpers for multiprocessing queues.

AF_UNIX socketpair alternative to the ``os.pipe()`` under
``multiprocessing.Queue``. Unlike pipes, socket buffers are not charged
against the shared per-UID pipe budget (``fs.pipe-user-pages-soft``; once
exhausted, new pipes silently drop from 64 KiB to 8 KiB capacity) and are
sized per-socket with an unprivileged ``setsockopt``.
"""

from __future__ import annotations

import array
import fcntl
import socket
import struct
import sys
import termios
import threading
from multiprocessing.connection import Connection
from multiprocessing.reduction import ForkingPickler
from typing import TYPE_CHECKING, overload

if TYPE_CHECKING:
    from collections.abc import Callable

    from zephon._internal.utils.fd_transport import ReceivedMessage
    from zephon.options import IpcTransport

DEFAULT_IPC_TRANSPORT: IpcTransport = "socketpair"

# See RuntimeOptions.ipc_buffer_bytes / mtp_buffer_bytes for semantics.
DEFAULT_IPC_BUFFER_BYTES = 512 * 1024
DEFAULT_MTP_BUFFER_BYTES = 8 * 1024 * 1024

# Requested sizes already reported, so a fleet of queues warns once.
_clamp_warned: set[int] = set()
_LENGTH = struct.Struct("!i")
# Connection buffers ordinary reads internally. For multi-MiB frames,
# the direct socket body read avoids that extra buffering.
_MAX_CONNECTION_READ_BYTES = 4 * 1024 * 1024
# Negative values in that length prefix are markers, not lengths.
_LARGE_FRAME = -1  # CPython: a frame over 2 GiB; its real length follows as a u64.
_FD_FRAME = -2  # Zephon: an FD subframe follows (see fd_transport).


class QueueTransportError(RuntimeError):
    """A queue stream is no longer safe to reuse."""


def _read_exact(sock: socket.socket, size: int) -> bytes:
    if not size:
        return b""
    result = sock.recv(size, socket.MSG_WAITALL)
    if len(result) == size:
        return result
    chunks = []
    while len(result) < size:
        if not result:
            raise QueueTransportError("Queue ended inside a message")
        chunks.append(result)
        size -= len(result)
        result = sock.recv(size, socket.MSG_WAITALL)
    chunks.append(result)
    return b"".join(chunks)


# Each reading thread caches at most one idle bytearray across all its queues.
_MIN_REUSE_BYTES = 128 * 1024
_MAX_REUSE_BYTES = 2 * 1024 * 1024
_read_buffers = threading.local()


class BufferedPickle:
    """Read one ordinary pickle into a reusable bytearray owned by the reading thread.

    The frame keeps the bytearray until decode() finishes. A nested queue read
    during unpickling must use a different buffer.
    """

    def __init__(self, sock: socket.socket, size: int) -> None:
        buffer: bytearray | None = getattr(_read_buffers, "available", None)
        _read_buffers.available = None
        if buffer is None or len(buffer) < size:
            buffer = bytearray(size)
        self._data = memoryview(buffer)[:size]
        offset = 0
        # Receive directly into the reusable storage to avoid a fresh bytes allocation.
        # Even with MSG_WAITALL a read can be short, so fill the remaining slice.
        while offset < size:
            received = sock.recv_into(
                self._data[offset:], size - offset, socket.MSG_WAITALL
            )
            if not received:
                raise QueueTransportError("Queue ended inside a message")
            offset += received

    def decode(self) -> object:
        """Return the buffer only after user reducers and any nested get() finish."""
        try:
            return ForkingPickler.loads(self._data)
        finally:
            buffer = self._data.obj
            self._data.release()
            _read_buffers.available = buffer


@overload
def read_frame(
    sock: socket.socket,
    *,
    nonblocking_start: bool = False,
    connection: Connection | None = None,
    fd_frame: None = None,
) -> bytes | None: ...


@overload
def read_frame(
    sock: socket.socket,
    *,
    nonblocking_start: bool = False,
    connection: Connection | None = None,
    fd_frame: Callable[[socket.socket], ReceivedMessage],
    reuse_buffer: bool = False,
) -> bytes | BufferedPickle | ReceivedMessage | None: ...


def read_frame(
    sock: socket.socket,
    *,
    nonblocking_start: bool = False,
    connection: Connection | None = None,
    fd_frame: Callable[[socket.socket], ReceivedMessage] | None = None,
    reuse_buffer: bool = False,
) -> bytes | BufferedPickle | ReceivedMessage | None:
    """Read one native frame, optionally delegating an FD extension to its decoder.

    nonblocking_start returns None only if the first read consumes no bytes.
    After any progress the reader must finish the frame or fail the stream;
    returning an empty-queue result would lose the next frame boundary.
    reuse_buffer allows an ordinary pickle in the reuse size range to be
    returned as a BufferedPickle. Its caller must decode it to recycle the buffer.
    """
    flags = socket.MSG_DONTWAIT if nonblocking_start else 0
    if connection is not None and sock.gettimeout() is None:
        # Peek under the caller's read lock. An ordinary, complete header can
        # use Connection's native receive with the full header still on the socket.
        try:
            prefix = sock.recv(4, flags | socket.MSG_PEEK)
        except BlockingIOError:
            if nonblocking_start:
                return None
            raise
        if not prefix:
            raise QueueTransportError("Queue ended inside a message")
        if (
            len(prefix) == 4
            and 0 <= (size := _LENGTH.unpack(prefix)[0]) <= _MAX_CONNECTION_READ_BYTES
        ):
            if reuse_buffer and _MIN_REUSE_BYTES <= size <= _MAX_REUSE_BYTES:
                # The peek left the header on the socket. Consume it before the body.
                _read_exact(sock, 4)
                return BufferedPickle(sock, size)
            try:
                return connection.recv_bytes()
            except EOFError as exc:
                raise QueueTransportError("Queue ended inside a message") from exc
            except OSError as exc:
                # Connection reports EOF after a partial read as a plain OSError.
                if exc.errno is None:
                    raise QueueTransportError("Queue ended inside a message") from exc
                raise
    try:
        header = sock.recv(4, flags)
    except BlockingIOError:
        if nonblocking_start:
            return None  # No bytes consumed; the queue can wait outside its lock.
        raise
    if not header:
        raise QueueTransportError("Queue ended inside a message")
    if len(header) < 4:
        header += _read_exact(sock, 4 - len(header))
    size = _LENGTH.unpack(header)[0]
    if size == _FD_FRAME and fd_frame is not None:
        return fd_frame(sock)
    if size == _LARGE_FRAME:
        size = struct.unpack("!Q", _read_exact(sock, 8))[0]
    if size < 0 or size > sys.maxsize:
        raise QueueTransportError("Invalid queue frame length")
    # The header has been consumed, so either reader starts at the body.
    if reuse_buffer and _MIN_REUSE_BYTES <= size <= _MAX_REUSE_BYTES:
        return BufferedPickle(sock, size)
    return _read_exact(sock, size)


class SocketConnection(Connection):
    """Expose a socket through Connection while keeping a single FD owner.

    Difference to CPython: a stock Connection holds only a raw FD; this keeps the
    socket for sendmsg/recvmsg/shutdown and can defer close during a read.

    Connection's byte methods and the socket's ancillary methods use the same
    descriptor; only the socket closes it. A framed reader holds close_guard
    during a receive. Concurrent close requests are deferred until that reader
    unwinds, preventing descriptor reuse underneath an active socket operation.
    """

    def __init__(
        self, sock: socket.socket, *, readable: bool = True, writable: bool = True
    ) -> None:
        sock.setblocking(True)
        self.socket = sock
        self.close_guard: threading.Lock | None = None
        self.close_requested = False
        super().__init__(sock.fileno(), readable=readable, writable=writable)

    def _close(self) -> None:
        """Close the descriptor.

        Difference to CPython: closes through the socket, the FD's only owner.
        """
        self.socket.close()

    def close(self) -> None:
        """Defer feeder close until an active framed reader has unwound.

        Difference to CPython: the stock close is immediate, so the FD number
        could be reused while another thread is still inside recv on it.
        """
        self.close_requested = True
        if self.close_guard is None:
            super().close()
        elif self.close_guard.acquire(False):
            try:
                super().close()
            finally:
                self.close_guard.release()

    def __getstate__(self) -> tuple[socket.socket, bool, bool]:
        """Pickle the connection for a spawned child.

        Difference to CPython: the stock reducer only handles plain Connections;
        shipping the socket makes the child rebuild a working SocketConnection.
        """
        return self.socket, self.readable, self.writable

    def __setstate__(self, state: tuple[socket.socket, bool, bool]) -> None:
        """Rebuild around the unpickled socket."""
        sock, readable, writable = state
        self.__init__(sock, readable=readable, writable=writable)


def _warn_buffer_shortfall(granted: int, requested: int, exc: OSError | None) -> None:
    if requested in _clamp_warned:
        return
    _clamp_warned.add(requested)
    cause = f"rejected ({exc})" if exc is not None else f"clamped to {granted} bytes"
    print(
        f"[zephon] socketpair buffer request of {requested} bytes was "
        f"{cause} by the kernel (Linux reports granted sizes with "
        f"bookkeeping overhead included). Raise net.core.wmem_max and "
        f"net.core.rmem_max (Linux) or kern.ipc.maxsockbuf (macOS) to "
        f"honor larger requests.",
        file=sys.stderr,
        flush=True,
    )


def readable_bytes(fd: int) -> int:
    """Bytes queued for reading on ``fd`` (``FIONREAD``); works for pipes and sockets."""
    buf = array.array("i", [0])
    fcntl.ioctl(fd, termios.FIONREAD, buf)
    return buf[0]


def socketpair_connections(
    buffer_bytes: int | None = None,
) -> tuple[SocketConnection, SocketConnection]:
    """Return a socketpair-backed ``(reader, writer)`` Connection pair.

    Mirrors ``multiprocessing.connection.Pipe``: ``duplex=False`` semantics
    over the socketpair transport of ``duplex=True``.

    ``buffer_bytes`` requests kernel buffering, best-effort: Linux clamps to
    ``2 * net.core.wmem_max``, macOS honors it up to ``kern.ipc.maxsockbuf``.
    Both ends are sized because in-flight bytes count against the sender's
    ``SO_SNDBUF`` on Linux but the receiver's ``SO_RCVBUF`` on macOS (8 KiB
    default there).  A request the kernel won't fully grant is reported to
    stderr once per size.
    """
    read_sock, write_sock = socket.socketpair()
    if buffer_bytes is not None:
        setsockopt_exc: OSError | None = None
        try:
            write_sock.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, buffer_bytes)
            read_sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, buffer_bytes)
        except OSError as exc:
            # Linux and macOS silently clamp oversized requests (caught by
            # the readback below); BSD kernels may reject with ENOBUFS.
            setsockopt_exc = exc
        granted = min(
            write_sock.getsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF),
            read_sock.getsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF),
        )
        if granted < buffer_bytes:
            _warn_buffer_shortfall(granted, buffer_bytes, setsockopt_exc)
    # Undo socket.setdefaulttimeout() (it sets O_NONBLOCK): Connection does
    # raw os.read/os.write with no EAGAIN handling. Mirrors stdlib Pipe().
    read_sock.setblocking(True)
    write_sock.setblocking(True)
    reader = SocketConnection(read_sock, writable=False)
    writer = SocketConnection(write_sock, readable=False)
    return reader, writer
