"""Tests for the pointwise ordered exactly-once sink."""

import unittest

from infer_service.delivery import PointwiseSink, PublishOutcome
from infer_service.model import DeliveryFrame, DeliveryItem
from infer_service.queues import SharedQueue


def item(rid: str, seq: int, rows: int = 4, label: int | None = None) -> DeliveryItem:
    chunk_index = seq // rows
    row_index = seq % rows
    return DeliveryItem(
        request_id=rid,
        seq=seq,
        chunk_index=chunk_index,
        row_index=row_index,
        label=label if label is not None else seq % 4,
        confidence=0.9,
    )


def frame(rid: str, seq: int, rows: int = 4) -> DeliveryFrame:
    return DeliveryFrame(
        request_id=rid, seq=seq, chunk_index=seq // rows,
        row_index=seq % rows, label=seq % 4, confidence=0.9,
    )


class TestPointwiseSink(unittest.TestCase):
    def setUp(self):
        self.outbox = SharedQueue("test-outbox", max_items=1000, max_bytes=1 << 20)
        self.sink = PointwiseSink(self.outbox)

    def test_in_order_delivery_flushes_each_point(self):
        for seq in range(3):
            result = self.sink.publish(item("r1", seq))
            self.assertEqual(result.outcome, PublishOutcome.DELIVERED)
            self.assertEqual([f.seq for f in result.frames], [seq])
        self.assertEqual([f.seq for f in self.sink.sent_for("r1")], [0, 1, 2])
        self.assertEqual(self.outbox.qsize(), 3)
        self.assertEqual(self.sink.expected_seq("r1"), 3)
        self.assertEqual(self.sink.audit("r1")["pending"], 0)

    def test_out_of_order_chunks_reorder_and_flush_contiguous_prefix(self):
        # seq 2 and 1 arrive before seq 0: both buffered.
        r2 = self.sink.publish(item("r2", 2))
        r1 = self.sink.publish(item("r2", 1))
        self.assertEqual(r2.outcome, PublishOutcome.BUFFERED)
        self.assertEqual(r1.outcome, PublishOutcome.BUFFERED)
        self.assertEqual(self.sink.pending_count("r2"), 2)
        # The gap closes: seq 0 flushes 0,1,2 in order.
        r0 = self.sink.publish(item("r2", 0))
        self.assertEqual(r0.outcome, PublishOutcome.DELIVERED)
        self.assertEqual([f.seq for f in r0.frames], [0, 1, 2])
        queued = [f.seq for f in self.outbox.snapshot()]
        self.assertEqual(queued, [0, 1, 2])
        self.assertEqual(self.sink.pending_count("r2"), 0)
        self.assertEqual(self.sink.expected_seq("r2"), 3)

    def test_duplicate_publish_and_replay_are_rejected(self):
        first = self.sink.publish(item("r3", 0))
        self.assertEqual(first.outcome, PublishOutcome.DELIVERED)
        # Same point republished (retry / replay of a delivered frame).
        dup_item = self.sink.publish(item("r3", 0))
        self.assertEqual(dup_item.outcome, PublishOutcome.DUPLICATE)
        replay = self.sink.replay(frame("r3", 0))
        self.assertEqual(replay.outcome, PublishOutcome.DUPLICATE)
        # A late item behind the high-water mark is also rejected.
        late = self.sink.publish(item("r3", 0, ))
        self.assertEqual(late.outcome, PublishOutcome.DUPLICATE)
        self.assertEqual(self.sink.duplicates_rejected, 3)
        # The outbox must contain exactly one frame for seq 0.
        self.assertEqual(self.outbox.qsize(), 1)

    def test_requests_have_independent_sequence_spaces(self):
        self.sink.publish(item("A", 0))
        res_b = self.sink.publish(item("B", 0))
        self.assertEqual(res_b.outcome, PublishOutcome.DELIVERED)
        self.assertEqual(len(self.sink.sent_for("A")), 1)
        self.assertEqual(len(self.sink.sent_for("B")), 1)
        keys = {f.dedup_key for f in self.sink.sent}
        self.assertEqual(
            keys,
            {("A", 0, 0), ("B", 0, 0)},
        )

    def test_abort_drops_only_reorder_buffer(self):
        self.sink.publish(item("r4", 5))  # gap -> buffered
        self.sink.publish(item("r4", 6))
        self.assertEqual(self.sink.pending_count("r4"), 2)
        dropped = self.sink.abort_request("r4")
        self.assertEqual(dropped, 2)
        self.assertEqual(self.sink.pending_count("r4"), 0)
        # No contiguous prefix was ever emitted; seq 0 can still flow.
        res = self.sink.publish(item("r4", 0))
        self.assertEqual(res.outcome, PublishOutcome.DELIVERED)

    def test_dedup_key_is_chunk_row_identity(self):
        a = item("r5", seq=4, rows=4)  # chunk 1, row 0
        b = item("r5", seq=4, rows=4)
        self.assertEqual(a.dedup_key, ("r5", 1, 0))
        self.assertEqual(a.dedup_key, b.dedup_key)


if __name__ == "__main__":
    unittest.main()
