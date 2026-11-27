import json
from unittest.mock import MagicMock, patch

import httpx
import pytest
from openai import (APITimeoutError, APIConnectionError, AuthenticationError, BadRequestError,
                    NotFoundError, PermissionDeniedError, RateLimitError)

from mentor.ingest import DATA, ROOT
from mentor.intents import service_message
from mentor.quality import check_case
from mentor.rag import answer
from mentor.service import BotSettings, MentorService, api_failure
from mentor.sections import pdf_sections, html_sections


@pytest.mark.parametrize("text", ["Привет!", "Кто ты?", "Привет! Кто ты и с чем можешь помочь?",
                                 "Здравствуйте, представься пожалуйста", "спасибо"])
def test_service_messages_do_not_require_an_index_or_api(text):
    service = MentorService(BotSettings(token="unused"))
    with patch("mentor.service.answer") as llm:
        assert service.ask(text)["mode"] == "service"
        llm.assert_not_called()


def test_greeting_does_not_swallow_question():
    assert service_message("Привет! Чем отличаются Scrum Master и Product Owner?") is None


@pytest.fixture(scope="module")
def hybrid_service():
    from mentor.embeddings import model_directory
    if not (DATA / "semantic_meta.json").exists() or not model_directory().exists():
        pytest.skip("Run python -m mentor.semantic --prepare for real semantic integration tests")
    service = MentorService(BotSettings(token="unused", api_key=None))
    service.open()
    try:
        yield service
    finally:
        service.close()


CASES = json.loads((ROOT / "evaluation/quality_questions.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("case", [c for c in CASES if c["set"] != "exploratory"],
                         ids=[str(c["id"]) for c in CASES if c["set"] != "exploratory"])
def test_semantic_context_and_scope(hybrid_service, case):
    result = hybrid_service.ask(case["question"])
    assert check_case(case, result), [h.get("section") for h in result["sources"]]


def test_both_responsibilities_survive_section_extraction():
    sections = pdf_sections(DATA / "raw/scrum-2020-ru.pdf")
    sm = next(s for s in sections if s["section"] == "Scrum Master")
    po = next(s for s in sections if s["section"] == "Product Owner")
    assert "эффективность Scrum Team" in sm["text"]
    assert "максимизацию ценности" in po["text"]
    assert sm["page"] == 7 and sm["page_end"] == 8
    assert not any("менее 145 страниц" in s["text"] for s in sections)


def test_all_twelve_agile_principles_are_preserved():
    source = next(s for s in json.loads((DATA / "manifest.json").read_text(encoding="utf-8"))
                  if s["id"] == "agile-principles-ru")
    extracted = html_sections(DATA / "raw/agile-principles-ru.html", source)
    assert len(extracted) == 12
    assert any("Работающий продукт" in s["text"] for s in extracted)


def fake_response(content):
    response = MagicMock()
    response.choices[0].message.content = content
    return response


def test_only_cited_sources_are_returned_and_renumbered():
    hits = [{"source": {"title": f"Источник {i}"}, "text": f"Текст {i}", "page": i} for i in (1, 2, 3)]
    with patch("mentor.rag.OpenAI") as client:
        client.return_value.__enter__.return_value.chat.completions.create.return_value = fake_response("Факт [3]. Ещё факт [3].")
        result = answer("Вопрос", hits, "dummy-key", "dummy-model", timeout=120, max_retries=0)
        assert result["answer"] == "Факт [1]. Ещё факт [1]."
        assert result["sources"] == [hits[2]]
        assert client.call_args.kwargs["timeout"] == 120
        assert client.call_args.kwargs["max_retries"] == 0
        request = client.return_value.__enter__.return_value.chat.completions.create.call_args.kwargs
        assert "temperature" not in request


def test_llm_can_refuse_insufficient_context_without_fabricated_citations():
    hits = [{"source": {"title": "Источник"}, "text": "Текст", "page": 1}]
    with patch("mentor.rag.OpenAI") as client:
        client.return_value.__enter__.return_value.chat.completions.create.return_value = fake_response("НЕДОСТАТОЧНО_КОНТЕКСТА")
        result = answer("Вопрос", hits, "dummy-key", "dummy-model")
        assert result["mode"] == "refusal" and not result["sources"]


def error_for(error_type, status=None):
    request = httpx.Request("POST", "https://example.invalid/v1/chat/completions")
    if status is None:
        return error_type(request=request)
    return error_type("SECRET-MUST-NOT-LEAK", response=httpx.Response(status, request=request), body={})


@pytest.mark.parametrize("exc,kind", [
    (error_for(APITimeoutError), "timeout"), (error_for(APIConnectionError), "connection"),
    (error_for(AuthenticationError, 401), "authentication"), (error_for(PermissionDeniedError, 403), "permission"),
    (error_for(NotFoundError, 404), "model_or_endpoint"), (error_for(RateLimitError, 429), "quota_or_rate"),
    (error_for(BadRequestError, 400), "request")])
def test_api_error_categories_preserve_excerpts_and_hide_secrets(exc, kind, caplog):
    service = MentorService(BotSettings(token="unused", backend="lexical"))
    service.index = MagicMock()
    service.index.search.return_value = [{"text": "Подтверждённый фрагмент", "page": 1,
                                          "source": {"title": "Источник"}}]
    with patch("mentor.service.answer", side_effect=exc):
        result = service.ask("Scrum")
    assert result["mode"] == "excerpts" and result["error_kind"] == kind
    assert "Подтверждённый фрагмент" in result["answer"]
    assert "SECRET-MUST-NOT-LEAK" not in result["answer"] + caplog.text


def test_offline_model_load_does_not_download(hybrid_service):
    from mentor.embeddings import E5Encoder
    with patch("huggingface_hub.snapshot_download", side_effect=AssertionError("network download forbidden")):
        encoder = E5Encoder()
        vector = encoder.query("Как организовать учебный проект?")
        assert vector.shape == (384,)
        assert abs(float((vector ** 2).sum()) - 1) < 1e-4
