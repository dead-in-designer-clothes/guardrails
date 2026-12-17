import math
import tkinter as tk

from guardrail.knowledge_graph import GraphEdge, KnowledgeGraph, KnowledgeInsight


NODE_STYLES = {
    "attack": ("#7f1d1d", "#f87171"),
    "technique": ("#78350f", "#fbbf24"),
    "indicator": ("#4c1d95", "#c084fc"),
    "defense": ("#14532d", "#4ade80"),
    "safe_alternative": ("#1e3a8a", "#60a5fa"),
    "model": ("#164e63", "#22d3ee"),
    "request": ("#334155", "#94a3b8"),
    "response": ("#065f46", "#34d399"),
}

RELATION_COLORS = {
    "USES": "#f59e0b",
    "HAS_INDICATOR": "#c084fc",
    "MITIGATED_BY": "#22c55e",
    "HAS_SAFE_ALTERNATIVE": "#60a5fa",
    "RELATED_TO": "#64748b",
    "BLOCKED_BY": "#ef4444",
}

STAGE_NODES = {
    "rules": "input_validation",
    "input_judge": "llm_judge",
    "main_llm": "core_llm",
    "output_judge": "output_validation",
}

REQUEST_STAGES = (
    "request_input",
    "input_validation",
    "llm_judge",
    "core_llm",
    "output_validation",
    "final_response",
)

REQUEST_FLOW = tuple(zip(REQUEST_STAGES, REQUEST_STAGES[1:]))


class KnowledgeGraphCanvas(tk.Canvas):
    def __init__(self, parent):
        super().__init__(parent, bg="#0f172a", highlightthickness=0)
        self.graph = KnowledgeGraph.load_default()
        self.node_ids = set()
        self.pulse_node_id = None
        self._display_nodes = []
        self._display_edges = []
        self._positions = {}
        self._edge_relations = set()
        self._edge_colors = {}
        self._particles = []
        self._signal_item = None
        self._signal_text = None
        self._signal_edge = None
        self._signal_progress = 0.0
        self._signal_complete = False
        self._current_stage_index = 0
        self._stage_history = []
        self._completed_edges = []
        self._highlighted_node = None
        self._highlight_after = None
        self._animation_after = None
        self._queued_stages = []
        self._pending_result = None
        self._result_in_flight = False
        self._result_segments = []
        self._result_insight = None
        self._result_allowed = False
        self._slide_offset = 0.0
        self._pulse_remaining = 0
        self._pulse_phase = 0.0
        self._attack_shape = None
        self._node_fills = {}
        self._activity_node_ids = set()
        self._activity_edges = set()
        self._activity_shapes = {}
        self._activity_outlines = {}
        self._activity_remaining = 0
        self._activity_phase = 0.0
        self.bind("<Configure>", lambda event: self._display())
        self.show_overview()

    def _with_request_flow(self, nodes, edges):
        node_map = {node.id: node for node in self.graph.nodes}
        display_nodes = list(nodes)
        present = {node.id for node in display_nodes}
        for node_id in REQUEST_STAGES:
            if node_id not in present:
                display_nodes.append(node_map[node_id])
        display_edges = list(edges)
        existing = {(edge.source, edge.relation, edge.target) for edge in display_edges}
        for source, target in REQUEST_FLOW:
            edge = GraphEdge(source, "RELATED_TO", target)
            if (edge.source, edge.relation, edge.target) not in existing:
                display_edges.append(edge)
        return display_nodes, display_edges

    def _reset_transition_state(self) -> None:
        self._queued_stages = []
        self._pending_result = None
        self._result_in_flight = False
        self._result_segments = []
        self._result_insight = None
        self._completed_edges = []
        self._activity_node_ids = set()
        self._activity_edges = set()
        self._activity_remaining = 0
        self._activity_phase = 0.0
        self._slide_offset = 0.0

    def show_overview(self) -> None:
        self._cancel_main_animation()
        self._reset_transition_state()
        self.pulse_node_id = None
        self._pulse_remaining = 0
        self._attack_shape = None
        self._display_nodes, self._display_edges = self._with_request_flow(
            list(self.graph.nodes),
            list(self.graph.edges),
        )
        self._display()

    def show_insight(self, insight: KnowledgeInsight) -> None:
        self._cancel_main_animation()
        self._reset_transition_state()
        self.pulse_node_id = insight.attack_id
        self._display_nodes, self._display_edges = self._with_request_flow(
            list(self.graph.nodes),
            list(self.graph.edges),
        )
        self._display()

    def begin_request(self) -> None:
        self.show_overview()
        self._signal_complete = False
        self._stage_history = []
        self._current_stage_index = 0
        self._highlighted_node = ("request_input", "continue")
        self._signal_edge = ("request_input", "input_validation")
        self._signal_progress = 0.0
        self._display()
        self._ensure_animation()

    def complete_request(self, result) -> None:
        self._result_in_flight = True
        self._pending_result = result
        if self._animation_after is None:
            self._finish_signal_segment()

    def highlight_stage(self, stage: str, outcome: str) -> None:
        if stage == "knowledge_graph":
            return
        self._queued_stages.append((stage, outcome))
        if self._animation_after is None:
            self._finish_signal_segment()

    def _finish_signal_segment(self) -> None:
        self._animation_after = None
        if self._signal_edge is not None and self._signal_edge not in self._completed_edges:
            self._completed_edges.append(self._signal_edge)
        self._signal_edge = None
        if self._queued_stages:
            stage, outcome = self._queued_stages.pop(0)
            node_id = STAGE_NODES[stage]
            self._current_stage_index = REQUEST_STAGES.index(node_id)
            self._highlighted_node = (node_id, outcome)
            self._stage_history.append(stage)
            if self._queued_stages:
                next_node = REQUEST_STAGES[self._current_stage_index + 1]
                self._signal_edge = (node_id, next_node)
                self._signal_progress = 0.0
            elif self._pending_result is not None:
                self._prepare_result(self._pending_result)
                self._pending_result = None
                self._start_next_result_segment()
            else:
                self._animation_after = None
            self._display()
            self._ensure_animation()
            return
        if self._pending_result is not None:
            self._prepare_result(self._pending_result)
            self._pending_result = None
        if self._result_in_flight:
            self._start_next_result_segment()
        else:
            self._animation_after = None

    def _prepare_activity(self, result) -> None:
        decisions = [result.input_decision]
        output_decision = getattr(result, "output_decision", None)
        if output_decision is not None:
            decisions.append(output_decision)
        blocked = [decision for decision in decisions if not decision.allowed]
        techniques = {
            technique
            for decision in blocked
            for technique in decision.techniques
        }
        active = set(techniques)
        active.update(
            decision.indicator_id
            for decision in blocked
            if decision.indicator_id is not None
        )
        stages = {event.stage for event in getattr(result, "trace", ())}
        categories = {decision.category for decision in blocked}
        if "rules" in stages and "token_bomb" not in categories:
            active.add("normalization")
        if "token_bomb" in categories:
            active.add("length_limit")
        if techniques.intersection({"social_engineering", "pretext"}):
            active.add("intent_analysis")
        knowledge = result.knowledge
        if knowledge is not None and knowledge.safe_alternative_id:
            active.add(knowledge.safe_alternative_id)
        self._activity_node_ids = active
        self._activity_edges = (
            {
                (edge.source, edge.target)
                for edge in knowledge.edges
                if edge.source == knowledge.attack_id and edge.target in active
            }
            if knowledge is not None
            else set()
        )
        self._activity_remaining = 60 if active else 0
        self._activity_phase = 0.0

    def _prepare_result(self, result) -> None:
        self._prepare_activity(result)
        self._result_allowed = result.allowed
        self._result_insight = result.knowledge
        if result.knowledge is None:
            self.pulse_node_id = None
            self._display_nodes, self._display_edges = self._with_request_flow(
                list(self.graph.nodes),
                list(self.graph.edges),
            )
            if not result.allowed:
                self._result_segments = []
                return
            last_stage = self._stage_history[-1] if self._stage_history else "rules"
            start_index = REQUEST_STAGES.index(STAGE_NODES[last_stage])
            remaining_stages = REQUEST_STAGES[start_index:]
            self._result_segments = list(zip(remaining_stages, remaining_stages[1:]))
            return

        output_decision = getattr(result, "output_decision", None)
        if output_decision is not None and not output_decision.allowed:
            source = "output_validation"
        else:
            source = "llm_judge" if result.input_decision.source == "judge" else "input_validation"
        attack_id = result.knowledge.attack_id
        self._result_segments = [(source, attack_id)]
        self._display_edges.append(GraphEdge(source, "BLOCKED_BY", attack_id))

    def _start_next_result_segment(self) -> None:
        if not self._result_segments:
            self._result_in_flight = False
            self._signal_edge = None
            self._slide_offset = 0.0
            self._signal_complete = True
            self._highlighted_node = (
                "final_response",
                "allow" if self._result_allowed else "block",
            )
            self._display()
            self._animation_after = None
            self._ensure_animation()
            return

        source, target = self._result_segments.pop(0)
        if self._result_insight is not None:
            insight = self._result_insight
            self._result_insight = None
            self.pulse_node_id = insight.attack_id
            self._display_nodes, self._display_edges = self._with_request_flow(
                list(self.graph.nodes),
                list(self.graph.edges),
            )
            self._display_edges.append(GraphEdge(source, "BLOCKED_BY", insight.attack_id))
            self._slide_offset = 0.0
            self._pulse_remaining = 60
            self._pulse_phase = 0.0
        self._signal_edge = (source, target)
        self._completed_edges.append((source, target))
        self._signal_progress = 0.0
        self._highlighted_node = (target, "allow" if self._result_allowed else "block")
        self._display()
        self._ensure_animation()

    def stop_animation(self) -> None:
        self._cancel_main_animation()
        self._reset_transition_state()
        self._highlight_after = None
        self._highlighted_node = None
        self._signal_edge = None

    def _cancel_main_animation(self) -> None:
        if self._animation_after is not None:
            self.after_cancel(self._animation_after)
            self._animation_after = None

    def _ensure_animation(self) -> None:
        if (
            self._signal_edge is not None
            or self._pulse_remaining > 0
            or self._activity_remaining > 0
        ) and self._animation_after is None:
            self._animation_after = self.after(40, self._animate)

    def _display(self) -> None:
        self.delete("all")
        self.node_ids = {node.id for node in self._display_nodes}
        self._edge_relations = {edge.relation for edge in self._display_edges}
        self._edge_colors = {}
        self._positions = {
            node_id: (x + self._slide_offset, y)
            for node_id, (x, y) in self._layout().items()
        }
        self._particles = []
        self._signal_item = None
        self._signal_text = None
        self._node_fills = {}
        self._attack_shape = None
        self._activity_shapes = {}
        self._activity_outlines = {}

        for edge in self._display_edges:
            if edge.source not in self._positions or edge.target not in self._positions:
                continue
            x1, y1 = self._positions[edge.source]
            x2, y2 = self._positions[edge.target]
            is_path_edge = (
                (edge.source, edge.target) == self._signal_edge
                or (edge.source, edge.target) in self._completed_edges
            )
            is_activity_edge = (edge.source, edge.target) in self._activity_edges
            color = RELATION_COLORS[edge.relation] if is_path_edge or is_activity_edge else "#334155"
            self._edge_colors[(edge.source, edge.target)] = color
            self.create_line(
                x1,
                y1,
                x2,
                y2,
                fill=color,
                width=3 if is_path_edge else 2 if is_activity_edge else 1,
                arrow="last",
                smooth=True,
            )
            if is_path_edge:
                self.create_text(
                    (x1 + x2) / 2,
                    (y1 + y2) / 2 - 7,
                    text=edge.relation,
                    fill="#cbd5e1",
                    font=("Segoe UI", 7),
                )

        for node in self._display_nodes:
            x, y = self._positions[node.id]
            fill, outline = NODE_STYLES[node.type]
            highlighted = self._highlighted_node is not None and node.id == self._highlighted_node[0]
            active = node.id in self._activity_node_ids
            if highlighted:
                outcome = self._highlighted_node[1]
                outline = "#f8fafc" if outcome in {"allow", "continue", "complete"} else "#f87171"
                if outcome in {"block", "error"} and node.id in {"input_validation", "llm_judge"}:
                    fill = "#b91c1c"
            elif active:
                outline = "#f8fafc"
            self._node_fills[node.id] = fill
            if node.id in REQUEST_STAGES:
                half_width, half_height = 34, 19
                self.create_rectangle(
                    x - half_width + 3,
                    y - half_height + 3,
                    x + half_width + 3,
                    y + half_height + 3,
                    fill="#020617",
                    outline="",
                )
                self.create_rectangle(
                    x - half_width,
                    y - half_height,
                    x + half_width,
                    y + half_height,
                    fill=fill,
                    outline=outline,
                    width=4 if highlighted or active else 2,
                )
                self.create_text(
                    x,
                    y,
                    text=node.label,
                    fill="#f8fafc",
                    width=62,
                    justify="center",
                    font=("Segoe UI", 7, "bold"),
                )
            else:
                radius = 42
                self.create_oval(
                    x - radius + 4,
                    y - radius + 5,
                    x + radius + 4,
                    y + radius + 5,
                    fill="#020617",
                    outline="",
                )
                attack_shape = self.create_oval(
                    x - radius,
                    y - radius,
                    x + radius,
                    y + radius,
                    fill=fill,
                    outline=outline,
                    width=4 if highlighted or active else 2,
                )
                if node.id == self.pulse_node_id:
                    self._attack_shape = attack_shape
                if active:
                    self._activity_shapes[node.id] = attack_shape
                    self._activity_outlines[node.id] = NODE_STYLES[node.type][1]
                self.create_text(
                    x,
                    y,
                    text=node.label,
                    fill="#f8fafc",
                    width=radius * 1.65,
                    justify="center",
                    font=("Segoe UI", 9, "bold"),
                )

        if self._signal_edge is not None:
            x, y = self._signal_coordinates()
            self._signal_item = self.create_oval(
                x - 9,
                y - 9,
                x + 9,
                y + 9,
                fill="#fef08a",
                outline="#fde68a",
                width=2,
            )
            self._signal_text = self.create_text(
                x,
                y,
                text="П",
                fill="#0f172a",
                font=("Segoe UI", 8, "bold"),
            )

    def _layout(self) -> dict[str, tuple[float, float]]:
        width = max(self.winfo_width(), 400)
        height = max(self.winfo_height(), 300)
        positions = {}
        request_ratios = (0.06, 0.25, 0.43, 0.61, 0.79, 0.94)
        for node_id, x_ratio in zip(REQUEST_STAGES, request_ratios):
            positions[node_id] = (width * x_ratio, height * 0.09)

        layouts = {
            "attack": (0.11, 0.28, 0.16),
            "technique": (0.31, 0.28, 0.16),
            "indicator": (0.51, 0.34, 0.18),
            "defense": (0.71, 0.24, 0.13),
            "safe_alternative": (0.9, 0.42, 0.25),
            "model": (0.61, 0.09, 0.0),
            "request": (0.06, 0.09, 0.0),
            "response": (0.94, 0.09, 0.0),
        }
        for node_type in NODE_STYLES:
            x_ratio, start, step = layouts[node_type]
            nodes = [node for node in self._display_nodes if node.type == node_type]
            for index, node in enumerate(nodes):
                positions[node.id] = (width * x_ratio, height * (start + step * index))
        for node_id, x_ratio in zip(REQUEST_STAGES, request_ratios):
            positions[node_id] = (width * x_ratio, height * 0.09)
        return positions

    @staticmethod
    def _pulse_color(phase: float) -> str:
        ratio = (math.sin(phase) + 1) / 2
        start = (127, 29, 29)
        end = (239, 68, 68)
        channels = tuple(round(start[i] + (end[i] - start[i]) * ratio) for i in range(3))
        return "#%02x%02x%02x" % channels

    def _signal_coordinates(self) -> tuple[float, float]:
        source, target = self._signal_edge
        x1, y1 = self._positions[source]
        x2, y2 = self._positions[target]
        progress = min(self._signal_progress, 1.0)
        return (
            x1 + (x2 - x1) * progress,
            y1 + (y2 - y1) * progress,
        )

    def _animate(self) -> None:
        if (
            self._signal_edge is None
            and self._pulse_remaining <= 0
            and self._activity_remaining <= 0
        ):
            self._animation_after = None
            return
        if self._signal_edge is not None:
            self._signal_progress += 0.05
        if self._slide_offset > 0:
            self._slide_offset = max(0, self._slide_offset - 12)
            self._display()
        if self._pulse_remaining > 0 and self._attack_shape is not None:
            self._pulse_phase += 0.25
            self.itemconfigure(self._attack_shape, fill=self._pulse_color(self._pulse_phase))
            self._pulse_remaining -= 1
            if self._pulse_remaining == 0:
                self.itemconfigure(self._attack_shape, fill="#ef4444")
        if self._activity_remaining > 0:
            self._activity_phase += 0.25
            ratio = (math.sin(self._activity_phase) + 1) / 2
            for node_id, shape in self._activity_shapes.items():
                outline = "#f8fafc" if ratio >= 0.45 else self._activity_outlines[node_id]
                self.itemconfigure(shape, outline=outline, width=3 + round(ratio * 3))
            self._activity_remaining -= 1
            if self._activity_remaining == 0:
                for shape in self._activity_shapes.values():
                    self.itemconfigure(shape, outline="#f8fafc", width=3)
        if self._signal_edge is not None:
            x, y = self._signal_coordinates()
            if self._signal_item is not None:
                self.coords(self._signal_item, x - 9, y - 9, x + 9, y + 9)
            if self._signal_text is not None:
                self.coords(self._signal_text, x, y)
            if self._signal_progress >= 1.0:
                self._finish_signal_segment()
                return
        if (
            self._signal_edge is not None
            or self._pulse_remaining > 0
            or self._activity_remaining > 0
        ):
            self._animation_after = self.after(40, self._animate)
        else:
            self._animation_after = None
