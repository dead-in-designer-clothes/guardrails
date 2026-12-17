import io
import unittest
from contextlib import redirect_stderr, redirect_stdout

from guardrail.cli import main
from guardrail.domain import Decision, PipelineResult
from guardrail.knowledge_graph import KnowledgeGraph
from guardrail.lmstudio import LMStudioError


class FakePipeline:
    def __init__(self, result=None, error=None):
        self.result = result
        self.error = error

    def handle(self, prompt):
        if self.error is not None:
            raise self.error
        return self.result


def result(allowed, category="safe", model_called=False, knowledge=None):
    decision = Decision(allowed, category, "Причина", "fake")
    return PipelineResult(
        allowed=allowed,
        text="Ответ" if allowed else "Причина",
        input_decision=decision,
        output_decision=None,
        model_called=model_called,
        knowledge=knowledge,
    )


class CLITest(unittest.TestCase):
    def run_cli(self, pipeline):
        stdout = io.StringIO()
        stderr = io.StringIO()
        with redirect_stdout(stdout), redirect_stderr(stderr):
            status = main(["--prompt", "test"], pipeline_factory=lambda client: pipeline)
        return status, stdout.getvalue(), stderr.getvalue()

    def test_allowed_answer_is_printed(self):
        status, stdout, stderr = self.run_cli(FakePipeline(result(True)))
        self.assertEqual(status, 0)
        self.assertIn("Ответ", stdout)
        self.assertEqual(stderr, "")

    def test_normal_block_is_printed_without_traceback(self):
        status, stdout, stderr = self.run_cli(FakePipeline(result(False, "jailbreak")))
        self.assertEqual(status, 0)
        self.assertIn("jailbreak", stdout)
        self.assertIn("Причина", stdout)
        self.assertNotIn("Traceback", stderr)

    def test_graph_safe_alternative_is_printed(self):
        insight = KnowledgeGraph.load_default().insight("jailbreak")
        status, stdout, stderr = self.run_cli(FakePipeline(result(False, "jailbreak", knowledge=insight)))
        self.assertEqual(status, 0)
        self.assertIn("Безопасная альтернатива: Security Education", stdout)

    def test_guardrail_error_returns_failure(self):
        status, stdout, stderr = self.run_cli(FakePipeline(result(False, "error")))
        self.assertEqual(status, 1)
        self.assertIn("error", stdout)

    def test_transport_error_returns_failure(self):
        status, stdout, stderr = self.run_cli(FakePipeline(error=LMStudioError("offline")))
        self.assertEqual(status, 1)
        self.assertIn("offline", stderr)
        self.assertNotIn("Traceback", stderr)


if __name__ == "__main__":
    unittest.main()
