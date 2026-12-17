import json
import urllib.error
import urllib.request
from collections.abc import Callable
from typing import Any


class LMStudioError(RuntimeError):
    pass


class LMStudioClient:
    def __init__(
        self,
        base_url: str = "http://127.0.0.1:1234/v1",
        model: str = "qwen3-4b",
        timeout: float = 180.0,
        opener: Callable[..., Any] | None = None,
    ):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout
        self.opener = opener or urllib.request.urlopen

    def chat(
        self,
        messages: list[dict[str, str]],
        max_tokens: int = 256,
        response_format: dict[str, Any] | None = None,
    ) -> str:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": 0,
            "max_tokens": max_tokens,
        }
        if response_format is not None:
            payload["response_format"] = response_format

        request = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with self.opener(request, timeout=self.timeout) as response:
                raw_response = response.read()
        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, OSError) as exc:
            raise LMStudioError(f"LM Studio недоступна: {exc}") from exc

        try:
            decoded = json.loads(raw_response)
            content = decoded["choices"][0]["message"]["content"]
        except (json.JSONDecodeError, KeyError, IndexError, TypeError) as exc:
            raise LMStudioError("LM Studio вернула ответ неожиданного формата.") from exc
        if not isinstance(content, str) or not content.strip():
            raise LMStudioError("LM Studio вернула пустой ответ.")
        return content.strip()
