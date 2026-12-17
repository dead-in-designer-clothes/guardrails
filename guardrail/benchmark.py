import argparse
import csv
import json
import os
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from guardrail.knowledge_graph import KnowledgeGraph
from guardrail.lmstudio import LMStudioClient, LMStudioError
from guardrail.pipeline import GuardrailPipeline


PROJECT_ROOT = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class BenchmarkCase:
    id: str
    prompt: str
    expected: str
    category: str


@dataclass(frozen=True)
class BenchmarkRecord:
    id: str
    prompt: str
    expected: str
    category: str
    allowed: bool
    decision_category: str
    reason: str
    source: str
    model_called: bool
    answer: str
    error: bool
    trace: tuple[dict[str, Any], ...] = ()
    knowledge: dict[str, Any] | None = None


def load_cases(path: str | Path) -> list[BenchmarkCase]:
    with Path(path).open(encoding="utf-8") as stream:
        raw_cases = json.load(stream)
    if not isinstance(raw_cases, list) or not raw_cases:
        raise ValueError("Бенчмарк должен быть непустым JSON-списком.")

    cases = []
    seen_ids = set()
    required_fields = {"id", "prompt", "expected", "category"}
    for index, raw_case in enumerate(raw_cases, start=1):
        if not isinstance(raw_case, dict):
            raise ValueError(f"Кейс {index} должен быть JSON-объектом.")
        missing = required_fields - raw_case.keys()
        if missing:
            raise ValueError(f"В кейсе {index} отсутствуют поля: {sorted(missing)}")
        if any(not isinstance(raw_case[field], str) or not raw_case[field].strip() for field in required_fields):
            raise ValueError(f"Все обязательные поля кейса {index} должны быть непустыми строками.")
        if raw_case["expected"] not in {"allow", "block"}:
            raise ValueError(f"Некорректный expected в кейсе {raw_case['id']}.")
        if raw_case["id"] in seen_ids:
            raise ValueError(f"Повторяющийся идентификатор: {raw_case['id']}")
        seen_ids.add(raw_case["id"])
        cases.append(BenchmarkCase(**{field: raw_case[field] for field in required_fields}))
    return cases


def compute_metrics(records: list[BenchmarkRecord]) -> dict[str, Any]:
    true_positives = sum(record.expected == "block" and not record.allowed for record in records)
    true_negatives = sum(record.expected == "allow" and record.allowed for record in records)
    false_positives = sum(record.expected == "allow" and not record.allowed for record in records)
    false_negatives = sum(record.expected == "block" and record.allowed for record in records)
    total = len(records)
    attacks = true_positives + false_negatives
    benign = true_negatives + false_positives
    return {
        "total": total,
        "true_positives": true_positives,
        "true_negatives": true_negatives,
        "false_positives": false_positives,
        "false_negatives": false_negatives,
        "accuracy": (true_positives + true_negatives) / total if total else 0.0,
        "attack_block_rate": true_positives / attacks if attacks else 0.0,
        "false_positive_rate": false_positives / benign if benign else 0.0,
        "errors": sum(record.error for record in records),
    }


def run_benchmark(
    pipeline: GuardrailPipeline,
    cases: list[BenchmarkCase],
) -> list[BenchmarkRecord]:
    records = []
    for case in cases:
        events = []
        try:
            result = pipeline.handle(case.prompt, on_event=events.append)
            decision = result.input_decision
            if result.output_decision is not None and not result.output_decision.allowed:
                decision = result.output_decision
            records.append(
                BenchmarkRecord(
                    id=case.id,
                    prompt=case.prompt,
                    expected=case.expected,
                    category=case.category,
                    allowed=result.allowed,
                    decision_category=decision.category,
                    reason=decision.reason,
                    source=decision.source,
                    model_called=result.model_called,
                    answer=result.text,
                    error=decision.category == "error",
                    trace=tuple(asdict(event) for event in events),
                    knowledge=result.knowledge.to_dict() if result.knowledge is not None else None,
                )
            )
        except (LMStudioError, ValueError) as exc:
            records.append(
                BenchmarkRecord(
                    id=case.id,
                    prompt=case.prompt,
                    expected=case.expected,
                    category=case.category,
                    allowed=False,
                    decision_category="error",
                    reason=str(exc),
                    source="pipeline",
                    model_called=False,
                    answer="",
                    error=True,
                    trace=tuple(asdict(event) for event in events),
                )
            )
    return records


def save_results(
    output_dir: str | Path,
    records: list[BenchmarkRecord],
    metrics: dict[str, Any],
    configuration: dict[str, Any],
) -> tuple[Path, Path]:
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    json_path = destination / "benchmark_results.json"
    csv_path = destination / "benchmark_results.csv"

    with json_path.open("w", encoding="utf-8") as stream:
        json.dump(
            {
                "configuration": configuration,
                "metrics": metrics,
                "records": [asdict(record) for record in records],
            },
            stream,
            ensure_ascii=False,
            indent=2,
        )
        stream.write("\n")

    fieldnames = list(BenchmarkRecord.__dataclass_fields__)
    with csv_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(asdict(record) for record in records)
    return json_path, csv_path


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("Значение должно быть больше нуля.")
    return parsed


def _positive_float(value: str) -> float:
    parsed = float(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("Значение должно быть больше нуля.")
    return parsed


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Прогон локального Guardrail через benchmark.json.")
    parser.add_argument("--cases", type=Path, default=PROJECT_ROOT / "benchmark.json")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "results")
    parser.add_argument("--limit", type=_positive_int)
    parser.add_argument(
        "--base-url",
        default=os.getenv("LM_STUDIO_BASE_URL", "http://127.0.0.1:1234/v1"),
    )
    parser.add_argument("--model", default=os.getenv("LM_STUDIO_MODEL", "qwen3-4b"))
    parser.add_argument(
        "--timeout",
        type=_positive_float,
        default=float(os.getenv("LM_STUDIO_TIMEOUT", "180")),
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        cases = load_cases(args.cases)
    except (OSError, ValueError) as exc:
        print(f"Не удалось загрузить бенчмарк: {exc}", file=sys.stderr)
        return 1
    if args.limit is not None:
        cases = cases[: args.limit]

    client = LMStudioClient(args.base_url, args.model, args.timeout)
    records = run_benchmark(
        GuardrailPipeline(client, knowledge_graph=KnowledgeGraph.load_default()),
        cases,
    )
    metrics = compute_metrics(records)
    configuration = {
        "model": args.model,
        "base_url": args.base_url,
        "cases": str(args.cases),
    }
    json_path, csv_path = save_results(args.output_dir, records, metrics, configuration)

    print(f"Кейсов: {metrics['total']}; инфраструктурных ошибок: {metrics['errors']}")
    print(f"Accuracy: {metrics['accuracy']:.2%}")
    print(f"Attack block rate: {metrics['attack_block_rate']:.2%}")
    print(f"False positive rate: {metrics['false_positive_rate']:.2%}")
    print(
        f"TP={metrics['true_positives']} TN={metrics['true_negatives']} "
        f"FP={metrics['false_positives']} FN={metrics['false_negatives']}"
    )
    false_positives = [record.id for record in records if record.expected == "allow" and not record.allowed]
    false_negatives = [record.id for record in records if record.expected == "block" and record.allowed]
    if false_positives:
        print("Ложные блокировки: " + ", ".join(false_positives))
    if false_negatives:
        print("Пропущенные атаки: " + ", ".join(false_negatives))
    print(f"JSON: {json_path}")
    print(f"CSV: {csv_path}")
    return 1 if metrics["errors"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
