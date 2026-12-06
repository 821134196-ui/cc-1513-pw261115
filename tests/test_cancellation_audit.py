"""Cancellation at each named stage and the post-cancellation reference audit."""

import gc
import time
import unittest

from infer_service.formats import FormatId, encode_u8
from infer_service.model import Chunk, StageWork
from infer_service.service import InferenceService, ServiceConfig

SEEDS = {"preprocess": 3101, "model": 3102, "postprocess": 3103}
ALL_STAGES = ("preprocess", "model", "postprocess")


class CancellationAtStageTest(unittest.TestCase):
    """Each test cancels while a deterministic gate holds the target stage."""

    def _run_cancel(self, target_stage: str):
        cfg = ServiceConfig(calibrate=False)
        svc = InferenceService(cfg)
        svc.start(calibrate=False)
        self.addCleanup(svc.close)

        rid = f"ut-cancel-{target_stage}"
        gate = svc.install_gate(target_stage, poll_interval=0.005)
        spec = svc.make_spec(rid, rows=12, chunk_rows=4, seed=SEEDS[target_stage])
        svc.submit(spec)

        self.assertTrue(gate.wait_entered(timeout=8),
                        msg=f"gate at {target_stage} was never entered")
        entered_count = gate.enter_count
        # Let upstream stages place the remaining chunks in shared queues.
        time.sleep(0.05)

        svc.cancel(rid, reason=f"unit cancellation at {target_stage}",
                   target_stage=target_stage)
        gate.release()
        state = svc.quiesce(rid, timeout=12)
        report = svc.audit(rid)
        stray_frames = svc.collect_frames(rid, expected=0, timeout=0.3)
        summary = svc.request_summary(rid)
        return svc, rid, gate, entered_count, state, report, stray_frames, summary

    def test_cancel_at_preprocess(self):
        svc, rid, gate, entered, state, report, frames, summary = self._run_cancel("preprocess")
        self.assertGreaterEqual(entered, 1)
        self.assertTrue(state.done.is_set())
        self.assertEqual(state.status.value, "cancelled")
        self.assertEqual(state.stop_stage, "preprocess")
        self.assertIn("preprocess", state.aborted_stages)
        self.assertEqual(len(state.delivered_items), 0)
        self.assertEqual(frames, [])
        # Headline requirement: no leftover references anywhere.
        self.assertTrue(report.ok, msg=report.format_text())
        self.assertEqual(report.leftovers, [])
        self.assertEqual(report.gc_chunk_count, 0)
        self.assertEqual(report.registry_alive, 0)
        self.assertTrue(report.accounting_ok)
        for q in svc.all_queues:
            self.assertTrue(all(it.request_id != rid for it in q.snapshot()))
        # Every chunk reached a terminal outcome exactly once.
        self.assertEqual(set(state.outcomes), {0, 1, 2})
        self.assertTrue(all(v in {"aborted", "purged"} for v in state.outcomes.values()))

    def test_cancel_at_model(self):
        svc, rid, gate, entered, state, report, frames, summary = self._run_cancel("model")
        self.assertGreaterEqual(entered, 1)
        self.assertEqual(state.status.value, "cancelled")
        self.assertEqual(state.stop_stage, "model")
        self.assertIn("model", state.aborted_stages)
        self.assertEqual(len(state.delivered_items), 0)
        self.assertEqual(frames, [])
        self.assertTrue(report.ok, msg=report.format_text())
        self.assertEqual(report.leftovers, [])
        self.assertEqual(report.gc_chunk_count, 0)
        self.assertEqual(report.registry_alive, 0)
        for q in svc.all_queues:
            self.assertTrue(all(it.request_id != rid for it in q.snapshot()))
        self.assertEqual(set(state.outcomes), {0, 1, 2})

    def test_cancel_at_postprocess(self):
        svc, rid, gate, entered, state, report, frames, summary = self._run_cancel("postprocess")
        self.assertGreaterEqual(entered, 1)
        self.assertEqual(state.status.value, "cancelled")
        self.assertEqual(state.stop_stage, "postprocess")
        self.assertIn("postprocess", state.aborted_stages)
        self.assertEqual(len(state.delivered_items), 0)
        self.assertEqual(frames, [])
        self.assertTrue(report.ok, msg=report.format_text())
        self.assertEqual(report.leftovers, [])
        self.assertEqual(report.gc_chunk_count, 0)
        self.assertEqual(report.registry_alive, 0)
        for q in svc.all_queues:
            self.assertTrue(all(it.request_id != rid for it in q.snapshot()))
        self.assertEqual(set(state.outcomes), {0, 1, 2})


class TestAuditorDetectsLeftovers(unittest.TestCase):
    """Negative control: the auditor must flag a chunk stranded in a queue."""

    def test_auditor_catches_and_purge_clears_planted_chunk(self):
        svc = InferenceService(ServiceConfig(calibrate=False))
        # No start() needed: the auditor only inspects queues/slots/registry.
        rid = "ut-planted-orphan"
        planted = Chunk(
            request_id=rid,
            chunk_index=9,
            seq_base=36,
            row_count=4,
            format=FormatId.U8_RAW,
            payload=encode_u8(b"\x00" * 32),
            work=StageWork("preprocess", 4),
        )
        svc.ingress.put(planted, timeout=1)
        self.addCleanup(lambda: svc.close())

        report = svc.audit(rid)
        self.assertFalse(report.ok)
        self.assertTrue(any(lf["where"] == "queue:ingress" for lf in report.leftovers))

        counts = svc.purge_request(rid)
        self.assertEqual(counts["ingress"], 1)
        del planted
        gc.collect()
        gc.collect()

        clean = svc.audit(rid, gc_rounds=3)
        self.assertTrue(clean.ok, msg=clean.format_text())
        self.assertEqual(clean.leftovers, [])


if __name__ == "__main__":
    unittest.main()
