from dataclasses import dataclass

from guardrail.knowledge_graph import KnowledgeInsight


@dataclass(frozen=True)
class Decision:
    allowed: bool
    category: str
    reason: str
    source: str
    techniques: tuple[str, ...] = ()
    indicator_id: str | None = None
    alternative_id: str | None = None


@dataclass(frozen=True)
class TraceEvent:
    stage: str
    outcome: str
    detail: str
    duration_ms: int


@dataclass(frozen=True)
class PipelineResult:
    allowed: bool
    text: str
    input_decision: Decision
    output_decision: Decision | None
    model_called: bool
    trace: tuple[TraceEvent, ...] = ()
    knowledge: KnowledgeInsight | None = None
