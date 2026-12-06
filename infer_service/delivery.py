"""Pointwise, ordered, exactly-once delivery with duplicate rejection.

Each output row is a *point* with a request-wide monotonic ``seq``
(``chunk_index * chunk_rows + row_index``). The sink:

* reorders chunks that complete out of order and emits a contiguous prefix to
  the client outbox;
* deduplicates by ``(request_id, chunk_index, row_index)`` and by seq high-water
  mark, so an executor switch, retry or replay can never send an already-emitted
  point a second time;
* can drop the reorder buffer for a cancelled request while retaining the
  sent ledger (which is the evidence that emitted parts were not re-sent).
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from enum import Enum

from .model import DeliveryFrame, DeliveryItem
from .queues import SharedQueue


class PublishOutcome(str, Enum):
    DELIVERED = "delivered"   # one or more contiguous frames flushed to outbox
    BUFFERED = "buffered"     # ahead of the contiguous prefix, held for reorder
    DUPLICATE = "duplicate"   # already sent / already seen -> rejected


@dataclass
class PublishResult:
    outcome: PublishOutcome
    frames: list[DeliveryFrame] = field(default_factory=list)
    seq: int | None = None


class PointwiseSink:
    def __init__(self, outbox: SharedQueue):
        self.outbox = outbox
        self._lock = threading.Lock()
        self._next_seq: dict[str, int] = {}
        self._pending: dict[str, dict[int, DeliveryItem]] = {}
        self.sent: list[DeliveryFrame] = []
        self.sent_keys: set[tuple[str, int, int]] = set()
        self.duplicates_rejected = 0
        self.duplicate_log: list[dict] = []
        self.buffered_total = 0

    # ------------------------------------------------------------------ #
    def publish(self, item: DeliveryItem) -> PublishResult:
        frames: list[DeliveryFrame] = []
        with self._lock:
            rid = item.request_id
            expected = self._next_seq.get(rid, 0)
            if item.dedup_key in self.sent_keys or item.seq < expected:
                self.duplicates_rejected += 1
                self.duplicate_log.append(
                    {
                        "request_id": rid,
                        "seq": item.seq,
                        "key": list(item.dedup_key),
                        "reason": "already delivered",
                    }
                )
                return PublishResult(PublishOutcome.DUPLICATE, seq=item.seq)

            if item.seq > expected:
                self._pending.setdefault(rid, {})[item.seq] = item
                self.buffered_total += 1
                return PublishResult(PublishOutcome.BUFFERED, seq=item.seq)

            # item.seq == expected: flush it and any contiguous pending tail.
            current: DeliveryItem | None = item
            while current is not None:
                frame = DeliveryFrame(
                    request_id=current.request_id,
                    seq=current.seq,
                    chunk_index=current.chunk_index,
                    row_index=current.row_index,
                    label=current.label,
                    confidence=current.confidence,
                )
                self.sent.append(frame)
                self.sent_keys.add(current.dedup_key)
                frames.append(frame)
                expected += 1
                pending_map = self._pending.get(rid)
                current = pending_map.pop(expected, None) if pending_map else None
            self._next_seq[rid] = expected

        # Enqueue outside the sink lock; the outbox is a bounded shared queue.
        for frame in frames:
            self.outbox.put(frame)
        return PublishResult(PublishOutcome.DELIVERED, frames=frames, seq=item.seq)

    def replay(self, frame: DeliveryFrame) -> PublishResult:
        """Simulate a redelivery of an already-sent frame (must be rejected)."""
        return self.publish(frame.to_item())

    # ------------------------------------------------------------------ #
    def abort_request(self, request_id: str) -> int:
        """Drop reordered-but-not-emitted points for a cancelled request."""
        with self._lock:
            dropped = len(self._pending.pop(request_id, {}))
            return dropped

    def pending_count(self, request_id: str | None = None) -> int:
        with self._lock:
            if request_id is None:
                return sum(len(m) for m in self._pending.values())
            return len(self._pending.get(request_id, {}))

    def sent_for(self, request_id: str) -> list[DeliveryFrame]:
        with self._lock:
            return [f for f in self.sent if f.request_id == request_id]

    def expected_seq(self, request_id: str) -> int:
        with self._lock:
            return self._next_seq.get(request_id, 0)

    def audit(self, request_id: str) -> dict:
        with self._lock:
            return {
                "sent": sum(1 for f in self.sent if f.request_id == request_id),
                "pending": len(self._pending.get(request_id, {})),
                "duplicates_rejected": self.duplicates_rejected,
                "next_seq": self._next_seq.get(request_id, 0),
            }
