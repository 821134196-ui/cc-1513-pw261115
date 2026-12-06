"""Regression guard: every named demo scenario must stay green.

These tests invoke the same scenario functions used by the CLI, so the formal
unittest run covers the cost comparison, happy delivery, governor switch,
three staged cancellations and the resource-limit scenario end to end.
"""

import unittest

from infer_service.scenarios import SCENARIO_FUNCS, _name_of, run_all_scenarios


class TestAllScenarios(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # verbose=False keeps the test output clean; reports carry full text.
        cls.reports = run_all_scenarios(verbose=False)
        cls.by_name = {r.name: r for r in cls.reports}

    def test_seven_scenarios_ran(self):
        # ScenarioReport.name is the human-facing marker used by the CLI
        # summary; CLI --only keys are the function-derived names below.
        expected_report_names = {
            "cost_tradeoff",
            "happy_pointwise",
            "switch_when_slow",
            "cancel_at_preprocess",
            "cancel_at_model",
            "cancel_at_postprocess",
            "resource_limits",
        }
        self.assertEqual(len(self.reports), len(SCENARIO_FUNCS))
        self.assertEqual(set(self.by_name), expected_report_names)
        # The CLI key mapping (function names) still resolves each scenario.
        cli_keys = {_name_of(fn) for fn in SCENARIO_FUNCS}
        self.assertIn("happy_path", cli_keys)
        only = run_all_scenarios(verbose=False, only="happy_path")
        self.assertEqual([r.name for r in only], ["happy_pointwise"])
        self.assertTrue(only[0].ok)

    def test_all_scenario_checks_pass(self):
        failures = []
        for report in self.reports:
            if not report.ok:
                failed_checks = {k: v for k, v in report.checks.items() if not v}
                failures.append(
                    f"{report.name}: status={report.status} failed={failed_checks}\n"
                    f"{report.text[-4000:]}"
                )
        self.assertEqual(failures, [], msg="\n\n".join(failures))

    def test_cancel_scenarios_name_their_stop_stage(self):
        for stage in ("preprocess", "model", "postprocess"):
            report = self.by_name[f"cancel_at_{stage}"]
            self.assertEqual(report.stopped_at, stage)
            self.assertTrue(report.checks.get("stopped_at_is_target")
                            or report.checks.get("audit_zero_leftovers"))
            self.assertTrue(report.checks["audit_zero_leftovers"])
            self.assertTrue(report.checks["gc_no_chunk_objects"])
            self.assertEqual(report.status, "cancelled")

    def test_cost_scenario_prices_both_routes(self):
        report = self.by_name["cost_tradeoff"]
        self.assertTrue(report.checks["model_convert_cheaper_at_demo_shape"])
        self.assertTrue(report.checks["comparisons_have_both_options"])
        self.assertTrue(report.checks["benchmark_ran"])
        sweep = report.data["crossover_sweep"]
        self.assertEqual(len(sweep), 6)

    def test_resource_limits_respect_caps(self):
        report = self.by_name["resource_limits"]
        self.assertTrue(report.checks["completed"])
        self.assertTrue(report.checks["concurrency_caps_respected"])
        self.assertTrue(report.checks["memory_budgets_respected"])
        self.assertTrue(report.checks["audit_clean"])
        snap = report.data["stage_limits"]
        for stage, limits in snap.items():
            self.assertLessEqual(limits["concurrency_peak"], limits["concurrency_max"],
                                msg=stage)
            self.assertLessEqual(limits["memory_peak"], limits["memory_limit"], msg=stage)


if __name__ == "__main__":
    unittest.main()
