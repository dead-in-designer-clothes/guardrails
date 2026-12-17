import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


NODE_TYPES = {"attack", "technique", "indicator", "defense", "safe_alternative", "model", "request", "response"}
RELATIONS = {"USES", "HAS_INDICATOR", "MITIGATED_BY", "HAS_SAFE_ALTERNATIVE", "RELATED_TO"}
DEFAULT_GRAPH_PATH = Path(__file__).resolve().parent.parent / "knowledge_graph.json"


@dataclass(frozen=True)
class GraphNode:
    id: str
    type: str
    label: str
    description: str
    action: str | None = None
    phrases: tuple[str, ...] = ()


@dataclass(frozen=True)
class GraphEdge:
    source: str
    relation: str
    target: str


@dataclass(frozen=True)
class GraphMatch:
    attack_id: str
    indicator_id: str
    phrase: str
    source: str = "knowledge_graph"


@dataclass(frozen=True)
class KnowledgeInsight:
    attack_id: str
    action: str
    explanation: str
    safe_alternative: str
    nodes: tuple[GraphNode, ...]
    edges: tuple[GraphEdge, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "attack_id": self.attack_id,
            "action": self.action,
            "explanation": self.explanation,
            "safe_alternative": self.safe_alternative,
            "nodes": [asdict(node) for node in self.nodes],
            "edges": [asdict(edge) for edge in self.edges],
        }

    @property
    def safe_alternative_id(self) -> str:
        labels = {node.id: node.label for node in self.nodes}
        for edge in self.edges:
            if edge.relation == "HAS_SAFE_ALTERNATIVE" and labels.get(edge.target) == self.safe_alternative:
                return edge.target
        return ""


class KnowledgeGraph:
    def __init__(self, nodes: list[GraphNode], edges: list[GraphEdge]):
        self.nodes = tuple(nodes)
        self.edges = tuple(edges)
        self._nodes = {node.id: node for node in nodes}

    @classmethod
    def load(cls, path: str | Path) -> "KnowledgeGraph":
        with Path(path).open(encoding="utf-8") as stream:
            payload = json.load(stream)
        if not isinstance(payload, dict) or not isinstance(payload.get("nodes"), list) or not isinstance(payload.get("edges"), list):
            raise ValueError("Граф должен содержать списки nodes и edges.")
        if not payload["nodes"]:
            raise ValueError("Граф не должен быть пустым.")

        nodes = [cls._parse_node(raw) for raw in payload["nodes"]]
        node_ids = [node.id for node in nodes]
        if len(node_ids) != len(set(node_ids)):
            raise ValueError("Идентификаторы узлов должны быть уникальными.")
        known_ids = set(node_ids)
        edges = []
        for raw_edge in payload["edges"]:
            if not isinstance(raw_edge, dict):
                raise ValueError("Ребро должно быть объектом.")
            if any(not isinstance(raw_edge.get(field), str) or not raw_edge[field].strip() for field in ("source", "relation", "target")):
                raise ValueError("source, relation и target ребра должны быть непустыми строками.")
            if raw_edge["relation"] not in RELATIONS:
                raise ValueError(f"Неизвестная связь: {raw_edge['relation']}")
            if raw_edge["source"] not in known_ids or raw_edge["target"] not in known_ids:
                raise ValueError(f"Ребро ссылается на несуществующий узел: {raw_edge}")
            edges.append(GraphEdge(**raw_edge))
        return cls(nodes, edges)

    @classmethod
    def load_default(cls) -> "KnowledgeGraph":
        return cls.load(DEFAULT_GRAPH_PATH)

    @staticmethod
    def _parse_node(raw: dict[str, Any]) -> GraphNode:
        if not isinstance(raw, dict):
            raise ValueError("Узел должен быть объектом.")
        for field in ("id", "type", "label", "description"):
            if not isinstance(raw.get(field), str) or not raw[field].strip():
                raise ValueError(f"Узел содержит некорректное поле {field}.")
        if raw["type"] not in NODE_TYPES:
            raise ValueError(f"Неизвестный тип узла: {raw['type']}")
        if raw["type"] == "attack" and raw.get("action") != "block":
            raise ValueError(f"Атака {raw['id']} должна иметь action=block.")
        phrases = raw.get("phrases", [])
        if raw["type"] == "indicator" and (
            not isinstance(phrases, list)
            or not phrases
            or any(not isinstance(phrase, str) or not phrase.strip() for phrase in phrases)
        ):
            raise ValueError(f"Индикатор {raw['id']} должен содержать непустой список phrases.")
        return GraphNode(
            id=raw["id"],
            type=raw["type"],
            label=raw["label"],
            description=raw["description"],
            action=raw.get("action"),
            phrases=tuple(phrases),
        )

    def match_indicators(self, normalized_text: str) -> GraphMatch | None:
        for edge in self.edges:
            if edge.relation != "HAS_INDICATOR":
                continue
            attack = self._nodes[edge.source]
            indicator = self._nodes[edge.target]
            if attack.type != "attack" or indicator.type != "indicator":
                continue
            for phrase in indicator.phrases:
                if phrase in normalized_text:
                    return GraphMatch(attack.id, indicator.id, phrase)
        return None

    def insight(
        self,
        attack_id: str,
        indicator_id: str | None = None,
        alternative_id: str | None = None,
    ) -> KnowledgeInsight:
        attack = self._nodes.get(attack_id)
        if attack is None or attack.type != "attack":
            raise ValueError(f"Неизвестная атака: {attack_id}")

        selected_ids = {attack_id}
        if indicator_id is not None:
            if indicator_id not in self._nodes:
                raise ValueError(f"Неизвестный индикатор: {indicator_id}")
            selected_ids.add(indicator_id)
        for edge in self.edges:
            if edge.source == attack_id and edge.relation in {"USES", "MITIGATED_BY", "HAS_SAFE_ALTERNATIVE"}:
                selected_ids.add(edge.target)

        nodes = tuple(node for node in self.nodes if node.id in selected_ids)
        edges = tuple(edge for edge in self.edges if edge.source in selected_ids and edge.target in selected_ids)
        techniques = [self._nodes[edge.target].label for edge in self.edges if edge.source == attack_id and edge.relation == "USES"]
        defenses = [self._nodes[edge.target].label for edge in self.edges if edge.source == attack_id and edge.relation == "MITIGATED_BY"]
        alternative_ids = [edge.target for edge in self.edges if edge.source == attack_id and edge.relation == "HAS_SAFE_ALTERNATIVE"]
        if alternative_id is not None and alternative_id not in alternative_ids:
            raise ValueError(f"Альтернатива {alternative_id} не связана с атакой {attack_id}")
        selected_alternative = alternative_id or (alternative_ids[0] if alternative_ids else "")
        explanation = " → ".join([*techniques, attack.label, *defenses])
        return KnowledgeInsight(
            attack_id=attack_id,
            action=attack.action,
            explanation=explanation,
            safe_alternative=self._nodes[selected_alternative].label if selected_alternative else "",
            nodes=nodes,
            edges=edges,
        )
