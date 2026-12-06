"""Concurrency limits, memory budgets, cancellation tokens and scenario gates.

Each pipeline stage owns one :class:`ConcurrencyGate` (max simultaneous
executor calls) and one :class:`MemoryBudget` (resident-byte cap). Both are
observable: peak usage is recorded so tests and the demo can prove the limits
were respected.
"""

from __future__ import annotations

import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Iterator, Optional

from .errors import StageCancelled


class CancelToken:
    """Cooperative cancellation signal for one request."""

    def __init__(self, request_id: str = ""):
        self.request_id = request_id
        self._event = threading.Event()
        self.reason: str = ""
        self.cancelled_at_ns: int | None = None

    def cancel(self, reason: str = "") -> None:
        self.reason = reason or self.reason
        if self.cancelled_at_ns is None:
            self.cancelled_at_ns = time.perf_counter_ns()
        self._event.set()

    @property
    def cancelled(self) -> bool:
        return self._event.is_set()

    def raise_if_cancelled(self, stage: str | None = None) -> None:
        if self._event.is_set():
            raise StageCancelled(self.request_id, stage=stage, reason=self.reason)

    def wait(self, timeout: float) -> bool:
        """Wait up to ``timeout`` seconds; returns True if cancelled."""
        return self._event.wait(timeout)


@dataclass
class ConcurrencyGate:
    """Semaphore-backed concurrency cap with an active/peak gauge."""

    name: str
    max_concurrency: int
    _sem: threading.BoundedSemaphore = field(init=False, repr=False)
    _lock: threading.Lock = field(init=False, repr=False)
    active: int = 0
    peak_active: int = 0
    total_slots_granted: int = 0

    def __post_init__(self) -> None:
        if self.max_concurrency < 1:
            raise ValueError("max_concurrency must be >= 1")
        self._sem = threading.BoundedSemaphore(self.max_concurrency)
        self._lock = threading.Lock()

    @contextmanager
    def slot(self) -> Iterator[None]:
        self._sem.acquire()
        try:
            with self._lock:
                self.active += 1
                self.total_slots_granted += 1
                if self.active > self.peak_active:
                    self.peak_active = self.active
            yield
        finally:
            with self._lock:
                self.active -= 1
            self._sem.release()

    def snapshot(self) -> dict:
        with self._lock:
            return {
                "name": self.name,
                "max": self.max_concurrency,
                "active": self.active,
                "peak": self.peak_active,
                "granted": self.total_slots_granted,
            }


@dataclass
class MemoryBudget:
    """Byte budget for buffers resident inside one stage.

    ``acquire`` blocks (with backpressure) until enough bytes are free. A
    cancelled token aborts the wait so cancellation can unwind promptly.
    """

    name: str
    limit_bytes: int
    _cond: threading.Condition = field(init=False, repr=False)
    used_bytes: int = 0
    peak_used_bytes: int = 0
    acquisitions: int = 0
    blocked_acquisitions: int = 0
    total_wait_ns: int = 0

    def __post_init__(self) -> None:
        if self.limit_bytes < 1:
            raise ValueError("memory limit must be >= 1 byte")
        self._cond = threading.Condition(threading.Lock())

    def acquire(
        self,
        n_bytes: int,
        timeout: float | None = None,
        abort_token: CancelToken | None = None,
    ) -> bool:
        if n_bytes > self.limit_bytes:
            raise ValueError(
                f"{self.name}: reservation {n_bytes}B exceeds budget {self.limit_bytes}B"
            )
        deadline = None if timeout is None else time.monotonic() + timeout
        waited = False
        t0 = time.perf_counter_ns()
        with self._cond:
            while self.used_bytes + n_bytes > self.limit_bytes:
                if abort_token is not None and abort_token.cancelled:
                    raise StageCancelled(
                        abort_token.request_id, stage=self.name, reason="memory wait aborted"
                    )
                if deadline is not None:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        return False
                    self._cond.wait(remaining)
                else:
                    self._cond.wait(0.05)
                waited = True
            self.used_bytes += n_bytes
            self.acquisitions += 1
            if self.used_bytes > self.peak_used_bytes:
                self.peak_used_bytes = self.used_bytes
            if waited:
                self.blocked_acquisitions += 1
                self.total_wait_ns += time.perf_counter_ns() - t0
            return True

    def release(self, n_bytes: int) -> None:
        with self._cond:
            self.used_bytes -= n_bytes
            if self.used_bytes < 0:
                self.used_bytes = 0
            self._cond.notify_all()

    @contextmanager
    def reserve(
        self,
        n_bytes: int,
        timeout: float | None = None,
        abort_token: CancelToken | None = None,
    ) -> Iterator[None]:
        self.acquire(n_bytes, timeout=timeout, abort_token=abort_token)
        try:
            yield
        finally:
            self.release(n_bytes)

    def snapshot(self) -> dict:
        with self._cond:
            return {
                "name": self.name,
                "limit_bytes": self.limit_bytes,
                "used_bytes": self.used_bytes,
                "peak_used_bytes": self.peak_used_bytes,
                "acquisitions": self.acquisitions,
                "blocked_acquisitions": self.blocked_acquisitions,
                "wait_ms": self.total_wait_ns / 1_000_000.0,
            }


class StageGate:
    """Deterministic scenario barrier installed at one stage's checkpoint.

    The first chunk entering the stage marks ``entered``; every chunk reaching
    the checkpoint blocks in :meth:`checkpoint` until :meth:`release` is called
    or the request token is cancelled. This lets a scenario prove exactly which
    stage a cancellation stops at.
    """

    def __init__(self, stage: str, poll_interval: float = 0.01):
        self.stage = stage
        self.entered = threading.Event()
        self._release = threading.Event()
        self.poll_interval = poll_interval
        self.enter_count = 0
        self._lock = threading.Lock()

    def checkpoint(self, ctx) -> None:  # noqa: ANN001 - ExecContext avoids import cycle
        with self._lock:
            self.enter_count += 1
        self.entered.set()
        while not self._release.wait(self.poll_interval):
            token = getattr(ctx, "token", None)
            if token is not None and token.cancelled:
                # Cancellation was requested; let the checkpoint raise below.
                return
        token = getattr(ctx, "token", None)
        if token is not None:
            token.raise_if_cancelled(stage=self.stage)

    def release(self) -> None:
        self._release.set()

    def wait_entered(self, timeout: float = 5.0) -> bool:
        return self.entered.wait(timeout)
