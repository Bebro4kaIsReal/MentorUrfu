"""Shared RAG service for the Telegram bot and command-line tools."""
from dataclasses import dataclass
from pathlib import Path
import logging
import os
import re

from dotenv import load_dotenv

from .ingest import DATA, ROOT
from .rag import answer, excerpts
from .intents import service_message, unsupported_standards

logger = logging.getLogger(__name__)


class ConfigurationError(ValueError):
    """Safe, human-readable startup error; contains no secrets."""


@dataclass(frozen=True)
class BotSettings:
    token: str
    api_key: str | None = None
    model: str = "gpt-4.1-mini"
    base_url: str | None = None
    min_score: float = 0.14
    backend: str = "hybrid"
    semantic_min_score: float = 0.84
    timeout: float = 90
    max_retries: int = 1

    @classmethod
    def from_environment(cls, require_token=True):
        load_dotenv(ROOT / ".env", encoding="utf-8")
        token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
        if require_token and not re.fullmatch(r"\d+:[A-Za-z0-9_-]{20,}", token):
            raise ConfigurationError("Заполните TELEGRAM_BOT_TOKEN в файле .env токеном из @BotFather.")
        try:
            score = float(os.getenv("MENTOR_MIN_SCORE", "0.14"))
        except ValueError:
            raise ConfigurationError("MENTOR_MIN_SCORE должен быть числом от 0 до 1.") from None
        if not 0 <= score <= 1:
            raise ConfigurationError("MENTOR_MIN_SCORE должен быть числом от 0 до 1.")
        backend = os.getenv("RAG_BACKEND", "hybrid").strip().lower()
        if backend not in {"hybrid", "lexical"}:
            raise ConfigurationError("RAG_BACKEND должен быть hybrid или lexical.")
        try:
            semantic_score = float(os.getenv("SEMANTIC_MIN_SCORE", "0.84"))
            timeout = float(os.getenv("OPENAI_TIMEOUT_SECONDS", "90"))
            retries = int(os.getenv("OPENAI_MAX_RETRIES", "1"))
            if not 0 <= semantic_score <= 1 or not 10 <= timeout <= 300 or not 0 <= retries <= 2:
                raise ValueError
        except ValueError:
            raise ConfigurationError("Проверьте SEMANTIC_MIN_SCORE (0–1), OPENAI_TIMEOUT_SECONDS (10–300), OPENAI_MAX_RETRIES (0–2).") from None
        return cls(token=token, api_key=os.getenv("OPENAI_API_KEY", "").strip() or None,
                   model=os.getenv("OPENAI_MODEL", "gpt-4.1-mini").strip() or "gpt-4.1-mini",
                   base_url=os.getenv("OPENAI_BASE_URL", "").strip() or None, min_score=score,
                   backend=backend, semantic_min_score=semantic_score, timeout=timeout, max_retries=retries)


class MentorService:
    def __init__(self, settings: BotSettings, data: Path = DATA):
        self.settings = settings
        self.data = data
        self.index = None

    def open(self):
        if not all((self.data / name).exists() for name in ("chunks.json", "index_meta.json", "qdrant")):
            raise ConfigurationError("База не подготовлена. Выполните python -m mentor.ingest, затем python -m mentor.index.")
        from .index import KnowledgeIndex
        from .embeddings import EmbeddingUnavailable
        try:
            if self.settings.backend == "hybrid":
                from .semantic import SemanticKnowledgeIndex
                self.index = SemanticKnowledgeIndex(self.data)
            else:
                self.index = KnowledgeIndex(self.data)
            self.index.validate()
        except EmbeddingUnavailable as exc:
            self.close()
            raise ConfigurationError(str(exc)) from None
        except Exception:
            self.close()
            raise ConfigurationError(
                "Не удалось открыть базу. Остановите индексатор и другие экземпляры бота. "
                "Если ошибка сохраняется, запустите setup-telegram.bat для подготовки индексов.") from None

    def close(self):
        if self.index is not None:
            self.index.client.close()
            self.index = None

    def ask(self, question: str):
        routed = service_message(question)
        if routed:
            return routed
        if self.index is None:
            raise RuntimeError("Сервис не запущен")
        if unsupported_standards(question, self.sources()):
            return {"answer": "В базе пока нет нормативных источников по ГОСТам и составлению технического задания. "
                    "Поэтому я не могу подтвердить номер стандарта и требования к документу.", "mode": "refusal", "sources": []}
        kwargs = {"min_score": self.settings.min_score}
        if self.settings.backend == "hybrid":
            kwargs["semantic_min_score"] = self.settings.semantic_min_score
        hits = self.index.search(question, **kwargs)
        try:
            return answer(question, hits, self.settings.api_key, self.settings.model, self.settings.base_url,
                          timeout=self.settings.timeout, max_retries=self.settings.max_retries)
        except Exception as exc:
            # Do not expose provider response/request content or credentials in logs.
            kind, explanation = api_failure(exc)
            status = getattr(exc, "status_code", None)
            logger.warning("LLM unavailable (%s); category=%s; status=%s", type(exc).__name__, kind, status)
            if hits:
                result = excerpts(hits, explanation + " Вместо генерации показываю найденные выдержки:")
                result["error_kind"] = kind
                return result
            raise

    def sources(self):
        import json
        return json.loads((self.data / "manifest.json").read_text(encoding="utf-8"))


def api_failure(exc):
    from openai import (APITimeoutError, AuthenticationError, PermissionDeniedError,
                        NotFoundError, RateLimitError, BadRequestError, APIConnectionError)
    if isinstance(exc, APITimeoutError):
        return "timeout", "Превышено время ожидания ответа модели. Можно повторить вопрос позже."
    if isinstance(exc, AuthenticationError):
        return "authentication", "Провайдер отклонил API-ключ. Владелец бота должен проверить настройки ключа."
    if isinstance(exc, PermissionDeniedError):
        return "permission", "Провайдер запретил доступ. Владелец бота должен проверить права проекта и модели."
    if isinstance(exc, NotFoundError):
        return "model_or_endpoint", "Провайдер не нашёл модель или API-адрес. Владелец бота должен проверить их настройки."
    if isinstance(exc, RateLimitError):
        return "quota_or_rate", "Провайдер ограничил запросы или квоту. Владелец бота должен проверить лимиты и оплату API."
    if isinstance(exc, BadRequestError):
        return "request", "Провайдер отклонил параметры запроса. Владелец бота должен проверить совместимость модели и API."
    if isinstance(exc, APIConnectionError):
        return "connection", "Не удалось соединиться с провайдером модели."
    return "unknown", "Генерация завершилась ошибкой; причина требует проверки владельцем бота."
