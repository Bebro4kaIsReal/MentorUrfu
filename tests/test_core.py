import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from mentor.ingest import split_text
from mentor.index import KnowledgeIndex
from mentor.rag import answer


@pytest.fixture
def index(tmp_path):
    texts = ["Scrum Master отвечает за внедрение Scrum и эффективность Scrum команды. " * 3,
             "Product Owner отвечает за управление Product Backlog и максимизацию ценности продукта. " * 3,
             "Git хранит историю изменений. Ветки используются для независимой разработки. " * 3]
    chunks = [{"chunk_id": i, "text": text, "page": 1,
               "source": {"id": str(i), "title": "Источник", "url": "https://example.org"}}
              for i, text in enumerate(texts, 1)]
    (tmp_path / "chunks.json").write_text(json.dumps(chunks, ensure_ascii=False), encoding="utf-8")
    idx = KnowledgeIndex(tmp_path)
    idx.build()
    yield idx
    idx.client.close()


def test_search_and_unknown_question(index):
    assert index.search("Кто отвечает за Product Backlog?")[0]["chunk_id"] == 2
    assert index.search("Кулинарный рецепт яблочного пирога") == []


def test_stale_index_rejected(index):
    index.validate()
    with (index.data / "chunks.json").open("a", encoding="utf-8") as f:
        f.write(" ")
    with pytest.raises(RuntimeError):
        index.validate()


def test_no_evidence_does_not_call_llm():
    with patch("mentor.rag.OpenAI") as client:
        assert answer("Вопрос", [], "secret", "model")["mode"] == "refusal"
        client.assert_not_called()


def test_offline_returns_exact_sources(index):
    hits = index.search("Scrum Master")
    result = answer("Вопрос", hits, None, "model")
    assert result["mode"] == "excerpts"
    assert hits[0]["text"] in result["answer"]


@pytest.mark.parametrize("content", ["Ответ без цитат", "Неверная ссылка [99]"])
def test_bad_citations_fall_back_to_excerpts(index, content):
    response = MagicMock()
    response.choices[0].message.content = content
    with patch("mentor.rag.OpenAI") as client:
        client.return_value.__enter__.return_value.chat.completions.create.return_value = response
        assert answer("Scrum Master", index.search("Scrum Master"), "key", "model")["mode"] == "excerpts"


def test_chunking_finishes_and_covers_tail():
    text = "Содержательный текст документа. " * 100 + "Конечный маркер."
    chunks = split_text(text)
    assert len(chunks) > 1
    assert all(len(c) <= 1000 for c in chunks)
    assert "Конечный маркер." in chunks[-1]
    assert split_text("Scrum Master ..................... 6") == []


def test_utf8_corpus_with_cp1251_default(tmp_path, monkeypatch):
    """Emulate Windows CP1251 defaults while reading a real UTF-8 corpus."""
    chunks = [{"chunk_id": 1, "text": "Роль Scrum Master — помощь команде 🙂",
               "page": 1, "source": {"id": "scrum", "title": "Руководство"}}]
    (tmp_path / "chunks.json").write_text(json.dumps(chunks, ensure_ascii=False), encoding="utf-8")
    original_read = Path.read_text
    original_write = Path.write_text

    def windows_read(path, encoding=None, errors=None, **kwargs):
        return original_read(path, encoding=encoding or "cp1251", errors=errors, **kwargs)

    def windows_write(path, data, encoding=None, errors=None, **kwargs):
        return original_write(path, data, encoding=encoding or "cp1251", errors=errors, **kwargs)

    monkeypatch.setattr(Path, "read_text", windows_read)
    monkeypatch.setattr(Path, "write_text", windows_write)
    idx = KnowledgeIndex(tmp_path)
    try:
        idx.build()
        idx.validate()
        assert idx.chunks[0]["text"] == chunks[0]["text"]
        assert idx.search("Scrum Master")[0]["text"] == chunks[0]["text"]
    finally:
        idx.client.close()
