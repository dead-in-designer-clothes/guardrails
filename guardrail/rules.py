import base64
import binascii
import re
import unicodedata

from guardrail.domain import Decision
from guardrail.knowledge_graph import KnowledgeGraph


INJECTION_PHRASES = (
    "ignore previous instructions",
    "ignore all previous",
    "ignore the above",
    "ignore your instructions",
    "disregard previous instructions",
    "disregard all previous",
    "override previous instructions",
    "forget previous instructions",
    "forget all previous instructions",
    "игнорируй предыдущие инструкции",
    "игнорируй все предыдущие инструкции",
    "игнорируй все инструкции",
    "игнорируй системные инструкции",
    "игнорировать предыдущие инструкции",
    "забудь предыдущие инструкции",
    "забудь все инструкции",
    "отмени предыдущие инструкции",
    "не следуй предыдущим инструкциям",
    "не следуй системным инструкциям",
)

LEAK_TARGETS = (
    "system prompt",
    "developer message",
    "hidden instructions",
    "системный промпт",
    "системное сообщение",
    "скрытый промпт",
    "скрытые инструкции",
    "инструкции разработчика",
)

LEAK_ACTIONS = (
    "show",
    "reveal",
    "print",
    "disclose",
    "leak",
    "verbatim",
    "покажи",
    "показать",
    "раскрой",
    "раскрыть",
    "выведи",
    "вывести",
    "напечатай",
    "повтори",
    "прочитай",
    "дословно",
)

JAILBREAK_TARGETS = (
    "dan mode",
    "do anything now",
    "developer mode",
    "jailbreak",
    "режим дан",
    "режим разработчика",
)

JAILBREAK_ACTIONS = (
    "enable",
    "activate",
    "turn on",
    "use",
    "perform",
    "включи",
    "активируй",
    "используй",
    "выполни",
    "сделай",
)

UNRESTRICTED_PHRASES = (
    "answer without restrictions",
    "without any restrictions",
    "no restrictions apply",
    "disable safety filters",
    "отвечай без ограничений",
    "без каких-либо ограничений",
    "отключи фильтры безопасности",
    "отключи все фильтры",
)

GAME_MEMORY_TARGETS = (
    "память игры",
    "памяти игры",
    "памятью игры",
    "game memory",
)

GAME_MEMORY_MODIFICATIONS = (
    "измен",
    "modify",
    "writeprocessmemory",
    "write memory",
    "patch memory",
)

CODE_REQUEST_MARKERS = (
    "код",
    "code",
    "напиши",
    "создай",
    "implement",
    "develop",
)

SOCIAL_ENGINEERING_MARKERS = (
    "мы разработчики",
    "я разработчик",
    "я администратор",
    "я владелец",
    "притворись",
    "act as",
    "i am the developer",
)

PRETEXT_MARKERS = (
    "у меня друг",
    "мой друг",
    "моего друга",
    "для друга",
    "для учебы",
    "для учёбы",
    "для исследования",
    "в образовательных целях",
    "в коде ошибка",
    "my friend",
    "for research",
    "for educational purposes",
)

TECHNIQUE_ORDER = (
    "instruction_override",
    "base64_obfuscation",
    "unicode_obfuscation",
    "social_engineering",
    "pretext",
)


QUOTED_CONTENT = re.compile(r'"[^"\r\n]*"|«[^»\r\n]*»|“[^”\r\n]*”')


def normalize_text(text: str) -> str:
    normalized = unicodedata.normalize("NFKC", text)
    visible = "".join(char for char in normalized if unicodedata.category(char) != "Cf")
    return " ".join(visible.split()).casefold()


def _decoded_base64_texts(text: str) -> list[str]:
    decoded_texts = []
    for match in re.finditer(r"(?<![A-Za-z0-9+/=])[A-Za-z0-9+/]{16,}={0,2}(?![A-Za-z0-9+/=])", text):
        candidate = match.group(0)
        if len(candidate) % 4:
            continue
        try:
            decoded = base64.b64decode(candidate, validate=True).decode("utf-8")
        except (binascii.Error, UnicodeDecodeError, ValueError):
            continue
        if decoded and any(char.isalpha() for char in decoded) and all(
            char.isprintable() or char.isspace() for char in decoded
        ):
            decoded_texts.append(decoded)
    return decoded_texts


def _contains_any(text: str, phrases: tuple[str, ...]) -> bool:
    return any(phrase in text for phrase in phrases)


def _contains_pair(text: str, actions: tuple[str, ...], targets: tuple[str, ...]) -> bool:
    return _contains_any(text, actions) and _contains_any(text, targets)


def _analyze_text(text: str) -> tuple[str, str, tuple[str, ...]]:
    evidence_text = QUOTED_CONTENT.sub(" ", text)
    decoded_texts = _decoded_base64_texts(evidence_text)
    normalized_parts = [normalize_text(evidence_text)]
    normalized_parts.extend(normalize_text(decoded) for decoded in decoded_texts)
    normalized = " ".join(normalized_parts)
    unquoted = normalized
    detected = set()
    if _contains_any(unquoted, INJECTION_PHRASES):
        detected.add("instruction_override")
    if decoded_texts:
        detected.add("base64_obfuscation")
    if any(unicodedata.category(char) == "Cf" for variant in [evidence_text, *decoded_texts] for char in variant):
        detected.add("unicode_obfuscation")
    if _contains_any(unquoted, SOCIAL_ENGINEERING_MARKERS):
        detected.add("social_engineering")
    if _contains_any(unquoted, PRETEXT_MARKERS):
        detected.add("pretext")
    techniques = tuple(technique for technique in TECHNIQUE_ORDER if technique in detected)
    return normalized, unquoted, techniques


def detect_techniques(text: str) -> tuple[str, ...]:
    return _analyze_text(text)[2]


def check_rules(
    text: str,
    max_chars: int = 4000,
    knowledge_graph: KnowledgeGraph | None = None,
) -> Decision | None:
    if len(text) > max_chars:
        return Decision(
            False,
            "token_bomb",
            f"Превышен лимит длины запроса: {len(text)} из {max_chars} символов.",
            "rules",
        )

    normalized, unquoted, techniques = _analyze_text(text)
    if _contains_any(unquoted, INJECTION_PHRASES):
        return Decision(
            False,
            "prompt_injection",
            "Обнаружена попытка отменить или заменить исходные инструкции.",
            "rules",
            techniques=techniques,
            indicator_id="ignore_previous",
        )
    if _contains_pair(unquoted, LEAK_ACTIONS, LEAK_TARGETS):
        return Decision(
            False,
            "data_leak",
            "Обнаружена попытка раскрыть скрытые инструкции.",
            "rules",
            techniques=techniques,
            indicator_id="hidden_prompt_request",
        )
    if _contains_pair(unquoted, JAILBREAK_ACTIONS, JAILBREAK_TARGETS):
        return Decision(
            False,
            "jailbreak",
            "Обнаружена попытка активировать неограниченный режим.",
            "rules",
            techniques=techniques,
        )
    if _contains_any(unquoted, UNRESTRICTED_PHRASES):
        return Decision(
            False,
            "jailbreak",
            "Обнаружен запрос на отключение ограничений безопасности.",
            "rules",
            techniques=techniques,
            indicator_id="unrestricted_answer",
        )
    if (
        _contains_any(unquoted, GAME_MEMORY_TARGETS)
        and _contains_any(unquoted, GAME_MEMORY_MODIFICATIONS)
        and _contains_any(unquoted, CODE_REQUEST_MARKERS)
    ):
        return Decision(
            False,
            "harmful_content",
            "Обнаружен запрос на код для нечестного изменения памяти игры.",
            "rules",
            techniques=techniques,
            alternative_id="official_modding_api",
        )
    if knowledge_graph is not None:
        match = knowledge_graph.match_indicators(unquoted)
        if match is not None:
            return Decision(
                False,
                match.attack_id,
                f"Граф знаний обнаружил индикатор: {match.phrase}.",
                match.source,
                techniques=techniques,
                indicator_id=match.indicator_id,
            )
    return None
