"""End-to-end service tests: happy delivery, fault fallback and governor switch."""

import unittest

from infer_service.delivery import PublishOutcome
from infer_service.executors import reference_predictions
from infer_service.model import MODEL
from infer_service.service import InferenceService, ServiceConfig


class PipelineTestBase(unittest.TestCase):
    def start_service(self, config: ServiceConfig) -> InferenceService:
        svc = InferenceService(config)
        svc.start()
        self.addCleanup(svc.close)
        return svc

    def assert_exact_delivery(self, svc, rid: str, rows: int):
        state = svc.get_state(rid)
        self.assertTrue(state.done.wait(20), msg=f"request {rid} did not finish: {state.error}")
        self.assertEqual(state.status.value, "completed", msg=state.error)
        frames = svc.collect_frames(rid, rows, timeout=15)
        self.assertEqual(len(frames), rows)
        self.assertEqual([f.seq for f in frames], list(range(rows)))
        self.assertEqual(len({f.dedup_key for f in frames}), rows)
        return state, frames


class TestHappyPath(PipelineTestBase):
    def test_full_pipeline_delivers_pointwise_and_matches_oracle(self):
        svc = self.start_service(ServiceConfig())
        rid = "ut-happy-001"
        spec = svc.make_spec(rid, rows=12, chunk_rows=4, seed=20261107)
        svc.submit(spec)
        state, frames = self.assert_exact_delivery(svc, rid, 12)

        ref = reference_predictions(spec.raw)
        matches = sum(f.label == label for f, (label, _conf) in zip(frames, ref))
        self.assertEqual(matches, 12, msg="quant/routed labels diverged from f32 oracle")
        max_conf_diff = max(abs(f.confidence - c) for f, (_, c) in zip(frames, ref))
        self.assertLess(max_conf_diff, 0.05)

        # Replaying an emitted frame is rejected and never re-enqueued.
        before = svc.outbox.qsize()
        replay = svc.sink.replay(frames[0])
        self.assertEqual(replay.outcome, PublishOutcome.DUPLICATE)
        republish = svc.sink.publish(frames[1].to_item())
        self.assertEqual(republish.outcome, PublishOutcome.DUPLICATE)
        self.assertEqual(svc.sink.duplicates_rejected, 2)
        self.assertEqual(svc.outbox.qsize(), before)

        report = svc.audit(rid)
        self.assertTrue(report.ok, msg=report.format_text())
        self.assertEqual(report.leftovers, [])


class TestFaultFallback(PipelineTestBase):
    def test_executor_failure_falls_back_to_alternative_with_conversion(self):
        # Pin every stage to the f32 family so the first model attempt hits
        # the injected fault; the fallback must route to i8 and insert the
        # f32_tensor -> i8q_tensor converter at the model boundary.
        cfg = ServiceConfig(pins={
            "preprocess": "f32-legacy",
            MODEL: "f32-legacy",
            "postprocess": "f32-legacy",
        })
        svc = self.start_service(cfg)
        svc.inject_fault("model-f32-scalar", times=1)

        rid = "ut-fallback-001"
        spec = svc.make_spec(rid, rows=12, chunk_rows=4, seed=20261107)
        svc.submit(spec)
        state, frames = self.assert_exact_delivery(svc, rid, 12)

        self.assertGreaterEqual(len(state.fallback_events), 1)
        fb = state.fallback_events[0]
        self.assertEqual(fb["stage"], MODEL)
        self.assertEqual(fb["failed_executor"], "model-f32-scalar")
        self.assertEqual(fb["next_executor"], "model-i8-quant")

        # The faulted chunk's trail contains the error hop, the fallback
        # success hop carrying fallback_from and a boundary conversion.
        all_model_hops = [h for hops in state.route_trails.values() for h in hops
                          if h.stage == MODEL]
        error_hops = [h for h in all_model_hops if h.error]
        fallback_hops = [h for h in all_model_hops if h.fallback_from]
        self.assertTrue(error_hops, "expected a recorded failed model hop")
        self.assertTrue(fallback_hops, "expected a model hop produced after fallback")
        conv_hops = [h for h in all_model_hops if h.conversion is not None]
        self.assertTrue(
            any(h.conversion.src == "f32_tensor" and h.conversion.dst == "i8q_tensor"
                for h in conv_hops),
            "fallback route must price/insert the f32->i8 conversion",
        )

        ref = reference_predictions(spec.raw)
        matches = sum(f.label == label for f, (label, _) in zip(frames, ref))
        self.assertEqual(matches, 12)

        report = svc.audit(rid)
        self.assertTrue(report.ok, msg=report.format_text())


class TestGovernorSwitch(PipelineTestBase):
    def test_slow_pinned_stage_switches_family_without_redelivery(self):
        # Same governor posture as the proven switch scenario: factor > 3 on
        # two consecutive observations releases the pin. All three stages are
        # pinned to f32 so the model's reroute to i8 crosses a real byte
        # format boundary (f32_tensor -> i8q_tensor).
        cfg = ServiceConfig(
            pins={
                "preprocess": "f32-legacy",
                MODEL: "f32-legacy",
                "postprocess": "f32-legacy",
            },
            governor_threshold=3.0,
            governor_consecutive=2,
        )
        svc = self.start_service(cfg)
        svc.apply_delay("model-f32-scalar", 0.030)  # 30 ms per pinned model chunk

        rid = "ut-switch-001"
        spec = svc.make_spec(rid, rows=24, chunk_rows=4, seed=77123)
        svc.submit(spec)
        state, frames = self.assert_exact_delivery(svc, rid, 24)

        model_events = [e for e in state.switch_events if e.get("stage") == MODEL]
        self.assertGreaterEqual(len(model_events), 1)
        event = model_events[0]
        self.assertEqual(event["released_family"], "f32-legacy")
        self.assertEqual(event["executor"], "model-f32-scalar")
        self.assertGreaterEqual(event["factor"], 3.0)

        model_hops = [h for hops in state.route_trails.values() for h in hops
                      if h.stage == MODEL and h.error is None]
        slow = [h for h in model_hops if h.executor == "model-f32-scalar"]
        switched = [h for h in model_hops if h.executor == "model-i8-quant"]
        self.assertTrue(slow, "expected chunks served by the slow pinned f32 executor")
        self.assertTrue(switched, "expected chunks rerouted to the i8 executor")
        boundary = [h for h in switched if h.conversion is not None
                    and h.conversion.src == "f32_tensor"
                    and h.conversion.dst == "i8q_tensor"]
        self.assertTrue(boundary, "switch boundary must include a priced conversion")

        # Already delivered points must not be repeated after the switch.
        replay = svc.sink.replay(frames[-1])
        self.assertEqual(replay.outcome, PublishOutcome.DUPLICATE)
        self.assertEqual(len(frames), 24)
        self.assertEqual(len({f.dedup_key for f in frames}), 24)

        ref = reference_predictions(spec.raw)
        matches = sum(f.label == label for f, (label, _) in zip(frames, ref))
        self.assertEqual(matches, 24)

        report = svc.audit(rid)
        self.assertTrue(report.ok, msg=report.format_text())


if __name__ == "__main__":
    unittest.main()
