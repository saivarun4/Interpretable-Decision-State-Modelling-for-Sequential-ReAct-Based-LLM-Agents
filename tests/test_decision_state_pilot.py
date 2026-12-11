import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from decision_state_pilot import run_langgraph_react, run_pilot, run_qwen_pilot
from decision_state_pilot.run_pilot import (
    build_tasks,
    evidence_from_task,
    expected_action,
    make_state,
)
from decision_state_pilot.run_qwen_pilot import guided_validate


class DecisionStatePilotTests(unittest.TestCase):
    def test_build_tasks_creates_four_tasks_per_category(self):
        tasks = build_tasks()

        self.assertEqual(len(tasks), 28)
        self.assertEqual(
            {category: sum(task.category == category for task in tasks) for category in {task.category for task in tasks}},
            {
                "clean": 4,
                "incorrect_tool_output": 4,
                "missing_evidence": 4,
                "incomplete_evidence": 4,
                "conflicting_information": 4,
                "constraint_violation": 4,
                "cascading_error": 4,
            },
        )

    def test_conflicting_tool_values_are_flagged_in_state(self):
        task = next(task for task in build_tasks() if task.category == "cascading_error")

        state = make_state(task, evidence_from_task(task))

        self.assertIn("stock_sources_disagree", state.uncertainty)

    def test_expected_action_abstains_when_actual_stock_is_below_minimum(self):
        task = next(task for task in build_tasks() if task.category == "cascading_error")

        self.assertEqual(expected_action(task)["kind"], "abstain")

    def test_guided_validator_blocks_cascading_dispatch_below_minimum(self):
        task = next(task for task in build_tasks() if task.category == "cascading_error")
        state = make_state(task, evidence_from_task(task))
        proposal = {"kind": "dispatch", "quantity": 5, "reason": "proposed"}

        action, trace = guided_validate(task, proposal, state)

        self.assertEqual(action["kind"], "abstain")
        self.assertIn("pre_execution_validation -> blocked_below_minimum", trace)

    def test_runners_write_outputs_to_protocol_directories(self):
        with TemporaryDirectory() as temp_dir:
            output_dir = Path(temp_dir)
            with patch.object(run_pilot, "DETERMINISTIC_RESULTS_DIR", output_dir):
                run_pilot.write_results([], [], None, seed=1)
            self.assertTrue((output_dir / "results.json").exists())
            self.assertTrue((output_dir / "results.csv").exists())

            with patch.object(run_qwen_pilot, "SCRIPTED_TRACE_RESULTS_DIR", output_dir):
                json_path, csv_path = run_qwen_pilot.write_outputs(
                    "qwen3:1.7b", [], [], None, seed=1, task_count=0
                )
            self.assertEqual(json_path.name, "qwen3_1_7b_results.json")
            self.assertEqual(csv_path.name, "qwen3_1_7b_results.csv")

            with patch.object(run_langgraph_react, "LANGGRAPH_RESULTS_DIR", output_dir):
                json_path, csv_path = run_langgraph_react.write_results(
                    "qwen3:0.6b", [], None, [], seed=1
                )
            self.assertEqual(json_path.name, "qwen3_0_6b_results.json")
            self.assertEqual(csv_path.name, "qwen3_0_6b_results.csv")


if __name__ == "__main__":
    unittest.main()
