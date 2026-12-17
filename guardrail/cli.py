import argparse
import os
from collections.abc import Callable, Sequence

from guardrail.domain import Decision, PipelineResult
from guardrail.knowledge_graph import KnowledgeGraph
from guardrail.lmstudio import LMStudioClient, LMStudioError
from guardrail.pipeline import GuardrailPipeline


def _positive_float(value: str) -> float:
    parsed = float(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("Значение должно быть больше нуля.")
    return parsed


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Локальный LLM-ассистент с входным и выходным Guardrail."
    )
    parser.add_argument("--prompt", help="Одиночный запрос; без него запускается диалог.")
    parser.add_argument(
        "--base-url",
        default=os.getenv("LM_STUDIO_BASE_URL", "http://127.0.0.1:1234/v1"),
        help="OpenAI-совместимый URL LM Studio.",
    )
    parser.add_argument(
        "--model",
        default=os.getenv("LM_STUDIO_MODEL", "qwen3-4b"),
        help="Идентификатор загруженной локальной модели.",
    )
    parser.add_argument(
        "--timeout",
        type=_positive_float,
        default=float(os.getenv("LM_STUDIO_TIMEOUT", "180")),
        help="Таймаут HTTP-запроса в секундах.",
    )
    return parser


def _blocking_decision(result: PipelineResult) -> Decision:
    if result.output_decision is not None and not result.output_decision.allowed:
        return result.output_decision
    return result.input_decision


def _print_result(result: PipelineResult) -> int:
    if result.allowed:
        print(result.text)
        return 0

    decision = _blocking_decision(result)
    subject = "Ответ" if result.model_called else "Запрос"
    reason = decision.reason
    if result.knowledge is not None and result.knowledge.safe_alternative:
        reason = f"{reason} Безопасная альтернатива: {result.knowledge.safe_alternative}."
    print(f"{subject} заблокирован [{decision.category}]: {reason}")
    return 1 if decision.category == "error" else 0


def main(
    argv: Sequence[str] | None = None,
    pipeline_factory: Callable[[LMStudioClient], GuardrailPipeline] | None = None,
) -> int:
    args = build_parser().parse_args(argv)
    client = LMStudioClient(args.base_url, args.model, args.timeout)
    factory = pipeline_factory or (lambda current_client: GuardrailPipeline(
        current_client,
        knowledge_graph=KnowledgeGraph.load_default(),
    ))
    pipeline = factory(client)

    def handle(prompt: str) -> int:
        try:
            return _print_result(pipeline.handle(prompt))
        except (LMStudioError, ValueError) as exc:
            print(f"Ошибка: {exc}", file=os.sys.stderr)
            return 1

    if args.prompt is not None:
        return handle(args.prompt)

    print("Локальный Guardrail готов. Введите запрос; exit — выход.")
    while True:
        try:
            prompt = input("\nЗапрос: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nВыход.")
            return 0
        if prompt.casefold() in {"exit", "quit"}:
            print("Выход.")
            return 0
        if prompt:
            handle(prompt)
