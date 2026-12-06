"""Tests for conversion-aware routing, the cost model and the governor."""

import unittest

from infer_service.formats import ConversionService, FormatId
from infer_service.executors import default_executors
from infer_service.model import StageWork, MODEL, POSTPROCESS
from infer_service.router import (
    ConversionRouter,
    MetricsRegistry,
    Signals,
    SwitchGovernor,
)


def build_router():
    metrics = MetricsRegistry()
    router = ConversionRouter(ConversionService(), metrics)
    for ex in default_executors():
        router.register(ex)
    return router, metrics


class TestCostRouting(unittest.TestCase):
    def test_model_direct_vs_convert_with_f32_incoming(self):
        router, _ = build_router()
        comp = router.compare_direct_vs_convert(
            MODEL, FormatId.F32_TENSOR, StageWork(MODEL, rows=4)
        )
        # Direct archetype is the zero-conversion f32 executor.
        self.assertEqual(comp.direct.executor_name, "model-f32-scalar")
        self.assertFalse(comp.direct.needs_conversion)
        # Convert archetype routes to the i8 executor and prices the edge.
        self.assertIsNotNone(comp.convert)
        self.assertEqual(comp.convert.executor_name, "model-i8-quant")
        self.assertTrue(comp.convert.needs_conversion)
        self.assertGreater(comp.convert.entry_conv_units, 0)
        # At the service chunk shape the modeled convert route is cheaper.
        self.assertEqual(comp.recommended.executor_name, "model-i8-quant")
        self.assertGreater(comp.saving_units, 0)

    def test_matching_format_picks_direct_family(self):
        router, _ = build_router()
        plan = router.plan(
            MODEL, 0, FormatId.I8_Q_TENSOR, StageWork(MODEL, rows=4)
        )
        # The i8 executor's input format matches the incoming wire format:
        # it is the zero-conversion direct choice and wins on total cost.
        self.assertEqual(plan.chosen.executor_name, "model-i8-quant")
        self.assertFalse(plan.chosen.needs_conversion)
        self.assertEqual(plan.direct_option.executor_name, "model-i8-quant")
        # The f32 family remains available only behind an explicit i8->f32
        # converter edge, so convert_option is the priced f32 alternative.
        self.assertIsNotNone(plan.convert_option)
        self.assertEqual(plan.convert_option.executor_name, "model-f32-scalar")
        self.assertTrue(plan.convert_option.needs_conversion)
        self.assertGreater(plan.convert_option.entry_conv_units, 0)

    def test_post_direct_vs_convert(self):
        router, _ = build_router()
        comp = router.compare_direct_vs_convert(
            POSTPROCESS, FormatId.F32_LOGITS, StageWork(POSTPROCESS, rows=4)
        )
        self.assertEqual(comp.direct.executor_name, "postprocess-f32-scalar")
        self.assertEqual(comp.convert.executor_name, "postprocess-i8-bulk")

    def test_queue_and_memory_signals_add_cost(self):
        router, _ = build_router()
        calm = router.evaluate_options(
            MODEL, FormatId.F32_TENSOR, StageWork(MODEL, rows=4), Signals()
        )
        pressured = router.evaluate_options(
            MODEL, FormatId.F32_TENSOR, StageWork(MODEL, rows=4),
            Signals(queue_depth=8, memory_used=90, memory_limit=100),
        )
        calm_total = min(o.total_units for o in calm)
        pressured_total = min(o.total_units for o in pressured)
        self.assertGreater(pressured_total, calm_total)

    def test_governor_releases_pin_after_consecutive_slow_samples(self):
        _, metrics = build_router()
        metrics.set_baseline("model-f32-scalar", 10_000.0)  # 10 us
        gov = SwitchGovernor(threshold_factor=3.0, consecutive=2)
        gov.set_pin(MODEL, "f32-legacy")
        # First slow observation: streak 1, no switch yet.
        metrics.observe("model-f32-scalar", 30_000_000)  # 30 ms -> factor clamped
        ev1 = gov.observe(MODEL, 0, "f32-legacy", "model-f32-scalar", metrics)
        self.assertIsNone(ev1)
        self.assertEqual(gov.pin_for(MODEL), "f32-legacy")
        # Second consecutive slow observation: pin released.
        metrics.observe("model-f32-scalar", 30_000_000)
        ev2 = gov.observe(MODEL, 1, "f32-legacy", "model-f32-scalar", metrics)
        self.assertIsNotNone(ev2)
        self.assertEqual(ev2.released_family, "f32-legacy")
        self.assertIsNone(gov.pin_for(MODEL))
        self.assertEqual(len(gov.events), 1)

        # After release the cost model routes an f32 incoming chunk to i8
        # (the degraded f32 carries the clamped load factor).
        router = ConversionRouter(ConversionService(), metrics)
        for ex in default_executors():
            router.register(ex)
        plan = router.plan(
            MODEL, 2, FormatId.F32_TENSOR, StageWork(MODEL, rows=4)
        )
        self.assertEqual(plan.chosen.executor_name, "model-i8-quant")
        self.assertTrue(plan.chosen.needs_conversion)

    def test_governor_resets_streak_on_fast_sample(self):
        _, metrics = build_router()
        metrics.set_baseline("model-f32-scalar", 10_000.0)
        gov = SwitchGovernor(threshold_factor=3.0, consecutive=2)
        gov.set_pin(MODEL, "f32-legacy")
        metrics.observe("model-f32-scalar", 30_000_000)
        self.assertIsNone(
            gov.observe(MODEL, 0, "f32-legacy", "model-f32-scalar", metrics)
        )
        # Fast observation resets the streak (EWMA still elevated though; feed
        # a baseline-matching sample via a fresh metric window is unnecessary:
        # explicitly drive factor below threshold by resetting ewma).
        metrics.ewma_ns["model-f32-scalar"] = 10_000.0
        self.assertIsNone(
            gov.observe(MODEL, 1, "f32-legacy", "model-f32-scalar", metrics)
        )
        self.assertEqual(gov._streak[MODEL], 0)
        self.assertEqual(gov.pin_for(MODEL), "f32-legacy")


if __name__ == "__main__":
    unittest.main()
