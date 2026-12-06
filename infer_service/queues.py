"""Thread-safe bounded shared queues between pipeline stages.

A :class:`SharedQueue` bounds both the number of items and their total byte
size, providing backpressure. It supports :meth:`remove_request` so cancellation
can evict every queued chunk belonging to a request, and exposes snapshots for
the reference auditor.
"""

from __future__ import annotations

import collections
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Iterable

from .errors import QueueClosed, StageCancelled
from .resources import CancelToken


class QueueFull(Exception):
    """Raised by ``put(..., timeout=0)`` when the queue is at capacity."""


@dataclass
class SharedQueue:
    name: str
    max_items: int = 4096
    max_bytes: int = 256 * 1024 * 1024
    _deque: collections.deque = field(default_factory=collections.deque, repr=False)
    _lock: threading.Condition = field(init=False, repr=False)
    _bytes: int = 0
    closed: bool = False
    # Observability
    puts: int = 0
    gets: int = 0
    removed_items: int = 0
    removed_bytes: int = 0
    blocked_puts: int = 0
    blocked_gets: int = 0
    peak_items: int = 0
    peak_bytes: int = 0
    put_wait_ns: int = 0

    def __post_init__(self) -> None:
        if self.max_items < 1 or self.max_bytes < 1:
            raise ValueError("queue capacities must be positive")
        # RLock-backed condition so stats() can safely call locked helpers.
        self._lock = threading.Condition(threading.RLock())

    # ------------------------------------------------------------------ #
    @staticmethod
    def _item_bytes(item: Any) -> int:
        size = getattr(item, "size_bytes", None)
        if size is None:
            payload = getattr(item, "payload", None)
            size = len(payload) if isinstance(payload, (bytes, bytearray)) else 0
        return int(size)

    def qsize(self) -> int:
        with self._lock:
            return len(self._deque)

    def byte_size(self) -> int:
        with self._lock:
            return self._bytes

    def snapshot(self) -> list[Any]:
        """Return a shallow copy of the queued items (for auditing)."""
        with self._lock:
            return list(self._deque)

    def accounting_consistent(self) -> bool:
        with self._lock:
            return self._bytes == sum(self._item_bytes(it) for it in self._deque)

    def _accounting_consistent_locked(self) -> bool:
        return self._bytes == sum(self._item_bytes(it) for it in self._deque)

    # ------------------------------------------------------------------ #
    def put(
        self,
        item: Any,
        timeout: float | None = None,
        abort_token: CancelToken | None = None,
    ) -> None:
        n_bytes = self._item_bytes(item)
        if n_bytes > self.max_bytes:
            raise ValueError(
                f"{self.name}: item of {n_bytes}B exceeds queue byte cap {self.max_bytes}B"
            )
        deadline = None if timeout is None else time.monotonic() + timeout
        waited = False
        t0 = time.perf_counter_ns()
        with self._lock:
            if self.closed:
                raise QueueClosed(f"queue {self.name!r} is closed")
            while len(self._deque) >= self.max_items or self._bytes + n_bytes > self.max_bytes:
                if self.closed:
                    raise QueueClosed(f"queue {self.name!r} is closed")
                if abort_token is not None and abort_token.cancelled:
                    raise StageCancelled(
                        abort_token.request_id, stage=None, reason=f"put to {self.name} aborted"
                    )
                if timeout == 0:
                    raise QueueFull(self.name)
                if deadline is not None:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise QueueFull(f"queue {self.name!r} timed out waiting for space")
                    self._lock.wait(remaining)
                else:
                    self._lock.wait(0.05)
                waited = True
            self._deque.append(item)
            self._bytes += n_bytes
            self.puts += 1
            if len(self._deque) > self.peak_items:
                self.peak_items = len(self._deque)
            if self._bytes > self.peak_bytes:
                self.peak_bytes = self._bytes
            if waited:
                self.blocked_puts += 1
                self.put_wait_ns += time.perf_counter_ns() - t0
            self._lock.notify_all()

    def get(
        self,
        timeout: float | None = 0.05,
        abort_token: CancelToken | None = None,
    ) -> Any | None:
        """Pop the next item; return ``None`` on timeout (workers re-check stop)."""
        deadline = None if timeout is None else time.monotonic() + timeout
        waited = False
        with self._lock:
            while not self._deque:
                if self.closed:
                    return None
                if abort_token is not None and abort_token.cancelled:
                    # Consumers of a request-specific token are not the usual
                    # pattern; the service uses the service stop event instead.
                    pass
                if timeout == 0:
                    return None
                if deadline is not None:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        return None
                    self._lock.wait(remaining)
                else:
                    self._lock.wait(0.05)
                waited = True
            item = self._deque.popleft()
            self._bytes -= self._item_bytes(item)
            self.gets += 1
            if waited:
                self.blocked_gets += 1
            self._lock.notify_all()
            return item

    def remove_request(self, request_id: str) -> list[Any]:
        """Evict every queued item belonging to ``request_id``.

        Returns the removed items so the caller can account/release them.
        The byte counter is adjusted and waiting producers are woken.
        """
        removed: list[Any] = []
        kept: collections.deque = collections.deque()
        with self._lock:
            for item in self._deque:
                if getattr(item, "request_id", None) == request_id:
                    removed.append(item)
                    self._bytes -= self._item_bytes(item)
                else:
                    kept.append(item)
            self._deque = kept
            self.removed_items += len(removed)
            self.removed_bytes += sum(self._item_bytes(it) for it in removed)
            if self._bytes < 0:
                self._bytes = 0
            self._lock.notify_all()
        return removed

    def close(self) -> None:
        with self._lock:
            self.closed = True
            self._lock.notify_all()

    def stats(self) -> dict:
        with self._lock:
            return {
                "name": self.name,
                "items": len(self._deque),
                "bytes": self._bytes,
                "max_items": self.max_items,
                "max_bytes": self.max_bytes,
                "peak_items": self.peak_items,
                "peak_bytes": self.peak_bytes,
                "puts": self.puts,
                "gets": self.gets,
                "removed_items": self.removed_items,
                "removed_bytes": self.removed_bytes,
                "blocked_puts": self.blocked_puts,
                "put_wait_ms": self.put_wait_ns / 1_000_000.0,
                "accounting_consistent": self._accounting_consistent_locked(),
            }

    def __len__(self) -> int:
        return self.qsize()
