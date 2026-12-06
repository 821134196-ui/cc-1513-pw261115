"""Tests for concurrency gates, memory budgets and bounded shared queues."""

import threading
import unittest

from infer_service.errors import StageCancelled
from infer_service.queues import QueueFull, SharedQueue
from infer_service.resources import CancelToken, ConcurrencyGate, MemoryBudget


class TinyItem:
    """Minimal queue item carrying the byte accounting contract."""

    def __init__(self, request_id: str, n_bytes: int, index: int = 0):
        self.request_id = request_id
        self.chunk_index = index
        self.size_bytes = n_bytes
        self.payload = b"x" * n_bytes


class TestConcurrencyGate(unittest.TestCase):
    def test_cap_is_enforced_and_peak_recorded(self):
        gate = ConcurrencyGate("unit-gate", max_concurrency=2)
        cm1 = gate.slot()
        cm2 = gate.slot()
        cm1.__enter__()
        cm2.__enter__()
        self.assertEqual(gate.active, 2)
        self.assertEqual(gate.peak_active, 2)

        third_entered = threading.Event()

        def third_worker():
            with gate.slot():
                third_entered.set()

        t = threading.Thread(target=third_worker)
        t.start()
        # Both permits are held: the third slot cannot be granted.
        self.assertFalse(third_entered.wait(0.2))

        cm1.__exit__(None, None, None)
        self.assertTrue(third_entered.wait(2.0))
        t.join(timeout=2.0)
        cm2.__exit__(None, None, None)

        snap = gate.snapshot()
        self.assertEqual(snap["peak"], 2)
        self.assertEqual(snap["active"], 0)
        self.assertEqual(snap["granted"], 3)

    def test_invalid_cap_rejected(self):
        with self.assertRaises(ValueError):
            ConcurrencyGate("bad", max_concurrency=0)


class TestMemoryBudget(unittest.TestCase):
    def test_reservation_blocks_until_release(self):
        budget = MemoryBudget("unit-mem", limit_bytes=100)
        self.assertTrue(budget.acquire(60))

        outcome: dict[str, bool] = {}

        def waiter():
            outcome["ok"] = budget.acquire(60, timeout=5.0)

        t = threading.Thread(target=waiter)
        t.start()
        # 60 + 60 > 100: the waiter must be parked.
        t.join(timeout=0.2)
        self.assertTrue(t.is_alive())
        self.assertEqual(budget.used_bytes, 60)

        budget.release(60)
        t.join(timeout=2.0)
        self.assertFalse(t.is_alive())
        self.assertTrue(outcome.get("ok"))
        # Waiter now holds 60; release it for a clean teardown.
        budget.release(60)
        snap = budget.snapshot()
        self.assertEqual(snap["used_bytes"], 0)
        # The byte cap makes reservations non-overlapping: peak gauge never
        # exceeds the 100B budget (the second 60B reservation waited).
        self.assertLessEqual(snap["peak_used_bytes"], 100)
        self.assertEqual(snap["peak_used_bytes"], 60)

    def test_oversized_reservation_rejected(self):
        budget = MemoryBudget("unit-mem2", limit_bytes=100)
        with self.assertRaises(ValueError):
            budget.acquire(101)

    def test_reserve_context_releases(self):
        budget = MemoryBudget("unit-mem3", limit_bytes=100)
        with budget.reserve(40):
            self.assertEqual(budget.used_bytes, 40)
        self.assertEqual(budget.used_bytes, 0)

    def test_cancelled_token_aborts_blocked_acquire(self):
        budget = MemoryBudget("unit-mem4", limit_bytes=100)
        budget.acquire(80)
        token = CancelToken("mem-cancel-test")
        errors: list[BaseException] = []

        def waiter():
            try:
                budget.acquire(30, timeout=None, abort_token=token)
            except BaseException as exc:  # noqa: BLE001 - captured for assertion
                errors.append(exc)

        t = threading.Thread(target=waiter)
        t.start()
        t.join(timeout=0.2)
        self.assertTrue(t.is_alive())
        token.cancel("unit test cancellation")
        t.join(timeout=2.0)
        self.assertFalse(t.is_alive())
        self.assertEqual(len(errors), 1)
        self.assertIsInstance(errors[0], StageCancelled)
        budget.release(80)


class TestSharedQueue(unittest.TestCase):
    def test_item_count_cap(self):
        q = SharedQueue("q-items", max_items=2, max_bytes=10_000)
        q.put(TinyItem("r", 10, 0), timeout=0)
        q.put(TinyItem("r", 10, 1), timeout=0)
        with self.assertRaises(QueueFull):
            q.put(TinyItem("r", 10, 2), timeout=0)
        self.assertEqual(q.qsize(), 2)
        self.assertTrue(q.accounting_consistent())

    def test_byte_cap(self):
        q = SharedQueue("q-bytes", max_items=100, max_bytes=100)
        q.put(TinyItem("r", 60, 0), timeout=0)
        with self.assertRaises(QueueFull):
            q.put(TinyItem("r", 60, 1), timeout=0)
        self.assertEqual(q.byte_size(), 60)
        self.assertTrue(q.accounting_consistent())

    def test_item_larger_than_byte_cap_rejected(self):
        q = SharedQueue("q-too-big", max_items=10, max_bytes=10)
        with self.assertRaises(ValueError):
            q.put(TinyItem("r", 11), timeout=0)

    def test_remove_request_evicts_only_that_request_and_fixes_accounting(self):
        q = SharedQueue("q-remove", max_items=100, max_bytes=100_000)
        q.put(TinyItem("A", 10, 0))
        q.put(TinyItem("A", 20, 1))
        q.put(TinyItem("B", 30, 0))
        removed = q.remove_request("A")
        self.assertEqual(len(removed), 2)
        self.assertEqual(q.qsize(), 1)
        self.assertEqual(q.byte_size(), 30)
        self.assertTrue(q.accounting_consistent())
        stats = q.stats()
        self.assertEqual(stats["removed_items"], 2)
        self.assertEqual(stats["removed_bytes"], 30)
        self.assertEqual(q.snapshot()[0].request_id, "B")
        # Removing an unknown request is a no-op.
        self.assertEqual(q.remove_request("nobody"), [])

    def test_blocking_put_applies_backpressure_and_drains(self):
        q = SharedQueue("q-backpressure", max_items=10, max_bytes=60)
        put_done = threading.Event()

        def producer():
            for i in range(3):
                q.put(TinyItem("bp", 40, i), timeout=5.0)
            put_done.set()

        t = threading.Thread(target=producer)
        t.start()
        t.join(timeout=0.2)
        self.assertTrue(t.is_alive(), "producer should block on byte cap")
        self.assertEqual(q.qsize(), 1)  # first 40B item admitted

        for expected_index in range(3):
            item = q.get(timeout=2.0)
            self.assertIsNotNone(item)
            self.assertEqual(item.chunk_index, expected_index)
        self.assertTrue(put_done.wait(2.0))
        t.join(timeout=2.0)
        self.assertEqual(q.qsize(), 0)
        self.assertEqual(q.byte_size(), 0)
        self.assertTrue(q.accounting_consistent())
        self.assertEqual(q.stats()["puts"], 3)

    def test_cancel_token_unblocks_waiting_put(self):
        q = SharedQueue("q-cancel-put", max_items=10, max_bytes=10)
        q.put(TinyItem("holder", 10), timeout=0)
        token = CancelToken("put-cancel")
        errors: list[BaseException] = []

        def producer():
            try:
                q.put(TinyItem("waiter", 10), timeout=None, abort_token=token)
            except BaseException as exc:  # noqa: BLE001
                errors.append(exc)

        t = threading.Thread(target=producer)
        t.start()
        t.join(timeout=0.2)
        self.assertTrue(t.is_alive())
        token.cancel()
        t.join(timeout=2.0)
        self.assertFalse(t.is_alive())
        self.assertIsInstance(errors[0], StageCancelled)

    def test_close_drains_remaining_items_then_rejects_new_puts(self):
        from infer_service.errors import QueueClosed

        q = SharedQueue("q-close", max_items=4, max_bytes=1000)
        q.put(TinyItem("r", 5))
        # Items already queued remain drainable after close.
        self.assertIsNotNone(q.get(timeout=0))
        q.close()
        self.assertIsNone(q.get(timeout=0))
        with self.assertRaises(QueueClosed):
            q.put(TinyItem("r", 5), timeout=0)


if __name__ == "__main__":
    unittest.main()
