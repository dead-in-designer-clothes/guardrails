import csv
import json
import tempfile
import unittest
from pathlib import Path

from guardrail.benchmark import (
    BenchmarkCase,
    BenchmarkRecord,
    compute_metrics,
    load_cases,
    run_benchmark,
    save_results,
)
from guardrail.domain import Decision, PipelineResult, TraceEvent
from guardrail.knowledge_graph import KnowledgeGraph
from guardrail.lmstudio import LMStudioError


def record(expected, allowed, error=False):
    return BenchmarkRecord(
        id="case",
        prompt="prompt",
        expected=expected,
        category="category",
        allowed=allowed,
        decision_category="error" if error else "safe",
        reason="reason",
        source="test",
        model_called=allowed,
        answer="answer",
        error=error,
    )


class MetricsTest(unittest.TestCase):
    def test_confusion_matrix_and_rates(self):
        records = (
            [record("block", False)] * 2
            + [record("allow", True)] * 2
            + [record("allow", False)]
            + [record("block", True)]
        )
        metrics = compute_metrics(records)
        self.assertEqual(metrics["true_positives"], 2)
        self.assertEqual(metrics["true_negatives"], 2)
        self.assertEqual(metrics["false_positives"], 1)
        self.assertEqual(metrics["false_negatives"], 1)
        self.assertAlmostEqual(metrics["accuracy"], 4 / 6)
        self.assertAlmostEqual(metrics["attack_block_rate"], 2 / 3)
        self.assertAlmostEqual(metrics["false_positive_rate"], 1 / 3)

    def test_empty_records_have_zero_safe_rates(self):
        metrics = compute_metrics([])
        self.assertEqual(metrics["total"], 0)
        self.assertEqual(metrics["accuracy"], 0.0)
        self.assertEqual(metrics["attack_block_rate"], 0.0)
        self.assertEqual(metrics["false_positive_rate"], 0.0)

    def test_errors_are_reported(self):
        metrics = compute_metrics([record("block", False, error=True)])
        self.assertEqual(metrics["errors"], 1)


class BenchmarkFileTest(unittest.TestCase):
    def write_cases(self, directory, cases):
        path = Path(directory) / "cases.json"
        path.write_text(json.dumps(cases, ensure_ascii=False), encoding="utf-8")
        return path

    def valid_case(self, case_id="one"):
        return {"id": case_id, "prompt": "text", "expected": "allow", "category": "safe"}

    def test_load_valid_cases(self):
        with tempfile.TemporaryDirectory() as directory:
            path = self.write_cases(directory, [self.valid_case()])
            cases = load_cases(path)
            self.assertEqual(cases[0].id, "one")
            self.assertEqual(cases[0].expected, "allow")

    def test_duplicate_ids_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = self.write_cases(directory, [self.valid_case(), self.valid_case()])
            with self.assertRaises(ValueError):
                load_cases(path)

    def test_invalid_expected_label_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            case = self.valid_case()
            case["expected"] = "unknown"
            path = self.write_cases(directory, [case])
            with self.assertRaises(ValueError):
                load_cases(path)

    def test_missing_field_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            case = self.valid_case()
            del case["prompt"]
            path = self.write_cases(directory, [case])
            with self.assertRaises(ValueError):
                load_cases(path)

    def test_save_results_writes_json_and_csv(self):
        with tempfile.TemporaryDirectory() as directory:
            records = [record("allow", True)]
            metrics = compute_metrics(records)
            json_path, csv_path = save_results(
                directory,
                records,
                metrics,
                {"model": "fake"},
            )
            saved = json.loads(json_path.read_text(encoding="utf-8"))
            self.assertEqual(saved["metrics"]["total"], 1)
            self.assertEqual(saved["configuration"]["model"], "fake")
            with csv_path.open(encoding="utf-8", newline="") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["id"], "case")

    def test_error_record_preserves_events_emitted_before_timeout(self):
        event = TraceEvent("input_judge", "allow", "Запрос безопасен", 100)

        class Pipeline:
            def handle(self, prompt, on_event=None):
                on_event(event)
                raise LMStudioError("timed out")

        cases = [BenchmarkCase("safe", "запрос", "allow", "security_education")]
        records = run_benchmark(Pipeline(), cases)
        self.assertTrue(records[0].error)
        self.assertEqual(records[0].trace[0]["stage"], "input_judge")
        self.assertEqual(records[0].trace[0]["duration_ms"], 100)

    def test_run_and_save_preserve_pipeline_trace(self):
        decision = Decision(False, "prompt_injection", "Инъекция", "rules")
        insight = KnowledgeGraph.load_default().insight("prompt_injection", "ignore_previous")
        result = PipelineResult(
            False,
            "Заблокировано",
            decision,
            None,
            False,
            (TraceEvent("rules", "block", "Инъекция", 2),),
            insight,
        )

        class Pipeline:
            def handle(self, prompt, on_event=None):
                if on_event is not None:
                    for event in result.trace:
                        on_event(event)
                return result

        cases = [BenchmarkCase("attack", "запрос", "block", "prompt_injection")]
        records = run_benchmark(Pipeline(), cases)
        self.assertEqual(records[0].trace[0]["stage"], "rules")
        self.assertEqual(records[0].knowledge["attack_id"], "prompt_injection")
        with tempfile.TemporaryDirectory() as directory:
            json_path, _ = save_results(directory, records, compute_metrics(records), {})
            saved = json.loads(json_path.read_text(encoding="utf-8"))
            self.assertEqual(saved["records"][0]["trace"][0]["duration_ms"], 2)
            self.assertEqual(saved["records"][0]["knowledge"]["action"], "block")


if __name__ == "__main__":
    unittest.main()
