import json

import pytest

from mentor.index import KnowledgeIndex
from mentor.ingest import DATA, ROOT
from mentor.lexical import LexicalSearch, terms


@pytest.fixture(scope="module")
def corpus():
    if not (DATA / "index_meta.json").exists():
        pytest.skip("Prepared corpus is not available")
    index = KnowledgeIndex()
    try:
        index.validate()
        yield index
    finally:
        index.client.close()


CASES = json.loads((ROOT / "evaluation/questions.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("case", CASES, ids=[c["question"] for c in CASES])
def test_real_corpus_regressions(corpus, case):
    hits = corpus.search(case["question"])
    if case["source"] is None:
        assert hits == []
    else:
        assert case["source"] in {hit["source"]["id"] for hit in hits}
        if case.get("contains"):
            assert any(case["contains"] in hit["text"] for hit in hits)


def test_scrum_definition_ranks_before_roles_and_foreword(corpus):
    first = corpus.search("Что такое scrum?")[0]
    assert "Scrum — легкий фреймворк" in first["text"]
    assert first["page"] == 4


def test_agile_manifesto_is_not_language_navigation(corpus):
    hits = corpus.search("что такое agile")
    manifesto = [h for h in hits if h["source"]["id"] == "agile-manifesto-ru"]
    assert manifesto
    assert "Люди и взаимодействие" in manifesto[0]["text"]
    assert "Yoruba" not in manifesto[0]["text"]


def test_russian_forms_and_transliterated_names():
    assert terms("Что такое скрам?") == terms("Scrum")
    assert terms("изменению требований") == terms("изменение требования")
    assert terms("скрам-мастера") == terms("Scrum Master")


def test_known_term_does_not_override_unknown_request():
    search = LexicalSearch([{"text": "Определение Scrum\nScrum помогает командам создавать ценность."}])
    assert search.search("Что такое Scrum?")
    assert search.search("Что такое Scrum и как приготовить яблочный пирог?") == []
    assert search.search("Что такое?") == []
