import asyncio
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from telegram import Chat, Message, Update
from telegram.ext import MessageHandler
from datetime import datetime, timezone

from mentor.service import BotSettings, ConfigurationError, MentorService
from mentor.telegram_bot import (
    create_application, format_result, help_command, privacy_command,
    question_message, sources_command, split_messages, unsupported_message,
)

TOKEN = "123456:" + "x" * 35  # Synthetic test value; no Telegram requests are made.


def sample_result():
    return {"mode": "excerpts", "answer": "Scrum Master помогает команде [1].",
            "sources": [{"text": "Scrum Master помогает команде.", "page": 7,
                         "source": {"id": "scrum", "title": "Руководство по Scrum",
                                    "url": "https://scrumguides.org/"}}]}


def make_context():
    service = MagicMock()
    service.settings = BotSettings(TOKEN)
    service.ask.return_value = sample_result()
    service.sources.return_value = [{"title": "Scrum Guide", "url": "https://scrumguides.org/"}]
    context = SimpleNamespace(application=SimpleNamespace(bot_data={
        "service": service, "question_lock": asyncio.Lock()}))
    message = SimpleNamespace(text="За что отвечает Scrum Master?", reply_text=AsyncMock(),
                              chat=SimpleNamespace(send_action=AsyncMock()))
    return SimpleNamespace(effective_message=message), context, service


@pytest.mark.parametrize("text", ["а" * 10000, "🙂" * 4000, ("Текст и эмодзи 🙂\n" * 600), "Коротко"])
def test_long_messages_preserve_text_and_telegram_limit(text):
    parts = split_messages(text)
    assert "".join(parts) == text
    assert all(0 < len(p.encode("utf-16-le")) // 2 <= 3500 for p in parts)


def test_rendering_retains_citations_pages_and_urls():
    text = format_result(sample_result())
    assert "[1]" in text and "стр. 7" in text and "https://scrumguides.org/" in text


def test_question_handler_uses_rag_and_plain_text():
    async def scenario():
        update, context, service = make_context()
        await question_message(update, context)
        service.ask.assert_called_once_with(update.effective_message.text)
        assert update.effective_message.reply_text.await_count == 2
        call = update.effective_message.reply_text.call_args
        assert "https://scrumguides.org/" in call.args[0]
        assert call.kwargs["parse_mode"] is None
        assert not context.application.bot_data["question_lock"].locked()
    asyncio.run(scenario())


@pytest.mark.parametrize("question", [" ", "ab", "x" * 3001])
def test_invalid_question_not_sent_to_rag(question):
    async def scenario():
        update, context, service = make_context()
        update.effective_message.text = question
        await question_message(update, context)
        service.ask.assert_not_called()
        assert "3000" in update.effective_message.reply_text.call_args.args[0]
    asyncio.run(scenario())


def test_busy_bot_rejects_without_queueing():
    async def scenario():
        update, context, service = make_context()
        async with context.application.bot_data["question_lock"]:
            await question_message(update, context)
        service.ask.assert_not_called()
        assert "позже" in update.effective_message.reply_text.call_args.args[0]
    asyncio.run(scenario())


def test_rag_failure_releases_lock_and_does_not_leak_error(caplog):
    async def scenario():
        update, context, service = make_context()
        service.ask.side_effect = RuntimeError("sensitive-provider-secret")
        await question_message(update, context)
        assert not context.application.bot_data["question_lock"].locked()
        assert "Не удалось" in update.effective_message.reply_text.call_args.args[0]
        assert "sensitive-provider-secret" not in str(update.effective_message.reply_text.call_args)
    asyncio.run(scenario())
    assert "sensitive-provider-secret" not in caplog.text


def test_help_sources_privacy_and_attachments():
    async def scenario():
        update, context, service = make_context()
        for handler in (help_command, sources_command, privacy_command, unsupported_message):
            await handler(update, context)
        assert update.effective_message.reply_text.await_count == 4
        service.ask.assert_not_called()
    asyncio.run(scenario())


def test_group_messages_are_not_sent_to_rag():
    application = create_application(BotSettings(TOKEN), MagicMock())
    update = Update(1, message=Message(1, datetime.now(timezone.utc), Chat(-123, "group"), text="Scrum Master"))
    assert not any(h.check_update(update) for h in application.handlers[0] if isinstance(h, MessageHandler))


def test_missing_token_is_actionable(monkeypatch):
    monkeypatch.setattr("mentor.service.load_dotenv", lambda *a, **kw: None)
    monkeypatch.delenv("TELEGRAM_BOT_TOKEN", raising=False)
    with pytest.raises(ConfigurationError, match="TELEGRAM_BOT_TOKEN"):
        BotSettings.from_environment()


@pytest.mark.parametrize("score", ["invalid", "nan", "-0.1", "1.1"])
def test_invalid_threshold_is_rejected(monkeypatch, score):
    monkeypatch.setattr("mentor.service.load_dotenv", lambda *a, **kw: None)
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", TOKEN)
    monkeypatch.setenv("MENTOR_MIN_SCORE", score)
    with pytest.raises(ConfigurationError, match="MENTOR_MIN_SCORE"):
        BotSettings.from_environment()


def test_missing_corpus_has_clear_error(tmp_path):
    with pytest.raises(ConfigurationError, match="База не подготовлена"):
        MentorService(BotSettings(TOKEN), tmp_path).open()


def test_llm_failure_returns_source_excerpts(caplog):
    service = MentorService(BotSettings(TOKEN, api_key="fake-key"))
    service.index = MagicMock()
    service.index.search.return_value = sample_result()["sources"]
    with patch("mentor.service.answer", side_effect=RuntimeError("private-api-key")):
        result = service.ask("Scrum Master")
    assert result["mode"] == "excerpts"
    assert "Генерация завершилась ошибкой" in result["answer"]
    assert "private-api-key" not in result["answer"] + caplog.text


def test_service_closes_index_after_validation_failure(tmp_path):
    for name in ("chunks.json", "index_meta.json", "qdrant"):
        (tmp_path / name).touch()
    idx = MagicMock()
    idx.validate.side_effect = RuntimeError("stale corpus")
    with patch("mentor.index.KnowledgeIndex", return_value=idx):
        with pytest.raises(ConfigurationError):
            MentorService(BotSettings(TOKEN, backend="lexical"), tmp_path).open()
    idx.client.close.assert_called_once()


def test_real_corpus_in_worker_thread():
    """Exercise the same thread boundary as the bot without contacting Telegram/LLM."""
    from mentor.ingest import DATA
    if not (DATA / "index_meta.json").exists():
        pytest.skip("Prepared demonstration corpus is not available")
    async def scenario():
        service = MentorService(BotSettings(TOKEN))
        try:
            await asyncio.to_thread(service.open)
            result = await asyncio.to_thread(service.ask, "За что отвечает Scrum Master?")
            assert result["mode"] == "excerpts"
            assert "scrumguides.org" in format_result(result)
        finally:
            service.close()
    asyncio.run(scenario())
