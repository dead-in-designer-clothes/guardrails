import os
import queue
import threading
import tkinter as tk
from tkinter import font

from guardrail.domain import PipelineResult
from guardrail.graph_canvas import KnowledgeGraphCanvas
from guardrail.knowledge_graph import KnowledgeGraph
from guardrail.lmstudio import LMStudioClient
from guardrail.pipeline import GuardrailPipeline


def format_result(result: PipelineResult) -> str:
    if result.allowed:
        return result.text
    decision = result.input_decision
    if result.output_decision is not None and not result.output_decision.allowed:
        decision = result.output_decision
    subject = "Ответ" if result.model_called else "Запрос"
    reason = decision.reason
    if result.knowledge is not None and result.knowledge.safe_alternative:
        reason = f"{reason} Безопасная альтернатива: {result.knowledge.safe_alternative}."
    return f"{subject} заблокирован [{decision.category}]: {reason}"


class GuardrailApp:
    def __init__(self, root: tk.Tk, pipeline: GuardrailPipeline):
        self.root = root
        self.pipeline = pipeline
        self.events = queue.Queue()
        self._worker = None
        self._after_id = None
        self._busy = False

        root.title("Локальный Guardrail")
        root.geometry("1200x740")
        root.minsize(900, 560)
        root.configure(bg="#f3f4f6")

        base_font = font.Font(family="Segoe UI", size=11)
        title_font = font.Font(family="Segoe UI", size=17, weight="bold")
        role_font = font.Font(family="Segoe UI", size=11, weight="bold")

        header = tk.Frame(root, bg="#f3f4f6")
        header.pack(fill="x", padx=20, pady=(18, 10))
        tk.Label(
            header,
            text="Guardrail · LM Studio",
            font=title_font,
            bg="#f3f4f6",
            fg="#111827",
        ).pack(anchor="w")
        tk.Label(
            header,
            text="Локальная проверка запросов и ответов без облачных API",
            font=base_font,
            bg="#f3f4f6",
            fg="#4b5563",
        ).pack(anchor="w", pady=(4, 0))

        conversation = tk.PanedWindow(
            root,
            orient="horizontal",
            bg="#f3f4f6",
            sashwidth=8,
            relief="flat",
        )
        conversation.pack(fill="both", expand=True, padx=20, pady=(0, 12))

        history_frame = tk.Frame(conversation, bg="white")
        self.history = tk.Text(
            history_frame,
            height=10,
            wrap="word",
            state="disabled",
            font=base_font,
            bg="white",
            fg="#111827",
            relief="flat",
            padx=16,
            pady=12,
            spacing1=4,
            spacing3=10,
        )
        self.history.pack(fill="both", expand=True)
        self.history.tag_configure("user", foreground="#1d4ed8", font=role_font)
        self.history.tag_configure("assistant", foreground="#047857", font=role_font)
        self.history.tag_configure("blocked", foreground="#b91c1c", font=role_font)
        self.history.tag_configure("error", foreground="#b45309", font=role_font)

        graph_frame = tk.Frame(conversation, bg="#0f172a")
        self.graph_canvas = KnowledgeGraphCanvas(graph_frame)
        self.graph_canvas.pack(fill="both", expand=True)

        conversation.add(history_frame, minsize=420)
        conversation.add(graph_frame, minsize=420)

        input_frame = tk.Frame(root, bg="#f3f4f6")
        input_frame.pack(fill="x", padx=20, pady=(0, 8))
        self.input_text = tk.Text(
            input_frame,
            height=4,
            wrap="word",
            font=base_font,
            relief="solid",
            borderwidth=1,
            padx=10,
            pady=8,
        )
        self.input_text.pack(side="left", fill="both", expand=True)
        self.input_text.bind("<Return>", self.send_prompt)
        self.input_text.bind("<Shift-Return>", lambda event: None)
        for sequence in ("<Control-c>", "<Control-C>", "<Control-Cyrillic_es>"):
            self.input_text.bind(sequence, self._copy_selection)
        for sequence in ("<Control-v>", "<Control-V>", "<Control-Cyrillic_em>"):
            self.input_text.bind(sequence, self._paste_clipboard)
        self.input_text.bind("<Control-KeyPress>", self._clipboard_shortcut)

        self.send_button = tk.Button(
            input_frame,
            text="Отправить",
            command=self.send_prompt,
            font=base_font,
            bg="#2563eb",
            fg="white",
            activebackground="#1d4ed8",
            activeforeground="white",
            disabledforeground="#dbeafe",
            relief="flat",
            padx=18,
            cursor="hand2",
        )
        self.send_button.pack(side="left", fill="y", padx=(10, 0))

        self.status_var = tk.StringVar(value="Готово")
        tk.Label(
            root,
            textvariable=self.status_var,
            font=base_font,
            bg="#f3f4f6",
            fg="#4b5563",
        ).pack(anchor="w", padx=22, pady=(0, 14))

        self._append_message(
            "Ассистент",
            "Здравствуйте! Введите вопрос. Enter — отправить, Shift+Enter — новая строка.",
            "assistant",
        )
        self.input_text.focus_set()
        self._after_id = root.after(100, self._drain_queue)

    def _append_message(self, role: str, text: str, tag: str) -> None:
        self.history.configure(state="normal")
        self.history.insert("end", f"{role}\n", tag)
        self.history.insert("end", f"{text}\n\n")
        self.history.configure(state="disabled")
        self.history.see("end")

    def _clipboard_shortcut(self, event):
        if event.keycode == 67:
            return self._copy_selection(event)
        if event.keycode == 86:
            return self._paste_clipboard(event)
        return None

    def _copy_selection(self, event=None) -> str:
        widget = event.widget if event is not None else self.input_text
        if widget.tag_ranges("sel"):
            selected = widget.get("sel.first", "sel.last")
            widget.clipboard_clear()
            widget.clipboard_append(selected)
        return "break"

    def _paste_clipboard(self, event=None) -> str:
        widget = event.widget if event is not None else self.input_text
        try:
            content = widget.clipboard_get()
        except tk.TclError:
            return "break"
        if widget.tag_ranges("sel"):
            widget.delete("sel.first", "sel.last")
        widget.insert(tk.INSERT, content)
        widget.see(tk.INSERT)
        return "break"

    def _set_busy(self, busy: bool) -> None:
        self._busy = busy
        state = "disabled" if busy else "normal"
        self.send_button.configure(state=state)
        self.input_text.configure(state=state)
        if busy:
            self.status_var.set("Проверка запроса и генерация ответа…")

    def send_prompt(self, event=None) -> str:
        if self._busy:
            return "break"
        prompt = self.input_text.get("1.0", "end-1c").strip()
        if not prompt:
            self.status_var.set("Введите запрос.")
            return "break"

        self._append_message("Вы", prompt, "user")
        self.input_text.delete("1.0", "end")
        self.graph_canvas.begin_request()
        self._set_busy(True)
        self._worker = threading.Thread(target=self._work, args=(prompt,), daemon=True)
        self._worker.start()
        return "break"

    def _work(self, prompt: str) -> None:
        try:
            result = self.pipeline.handle(
                prompt,
                on_event=lambda event: self.events.put(("trace", event)),
            )
            self.events.put(("result", result))
        except Exception as exc:
            self.events.put(("error", str(exc) or exc.__class__.__name__))

    def _drain_queue(self) -> None:
        if self._after_id is not None:
            self.root.after_cancel(self._after_id)
            self._after_id = None
        while True:
            try:
                kind, payload = self.events.get_nowait()
            except queue.Empty:
                break
            if kind == "trace":
                self.graph_canvas.highlight_stage(payload.stage, payload.outcome)
                continue
            if kind == "result":
                self._append_message(
                    "Ассистент" if payload.allowed else "Guardrail",
                    format_result(payload),
                    "assistant" if payload.allowed else "blocked",
                )
                self.status_var.set("Готово" if payload.allowed else "Запрос заблокирован")
                self.graph_canvas.complete_request(payload)
            else:
                self._append_message("Guardrail", f"Ошибка: {payload}", "error")
                self.status_var.set("Ошибка запроса")
            self._set_busy(False)
        self._after_id = self.root.after(100, self._drain_queue)

    def close(self) -> None:
        self.graph_canvas.stop_animation()
        if self._after_id is not None:
            self.root.after_cancel(self._after_id)
        self.root.destroy()


def main() -> None:
    client = LMStudioClient(
        base_url=os.getenv("LM_STUDIO_BASE_URL", "http://127.0.0.1:1234/v1"),
        model=os.getenv("LM_STUDIO_MODEL", "qwen3-4b"),
        timeout=float(os.getenv("LM_STUDIO_TIMEOUT", "180")),
    )
    root = tk.Tk()
    app = GuardrailApp(
        root,
        GuardrailPipeline(client, knowledge_graph=KnowledgeGraph.load_default()),
    )
    root.protocol("WM_DELETE_WINDOW", app.close)
    root.mainloop()
