"""Small deterministic routes for service messages; substantive questions continue to RAG."""
import re

INTRO = ("Привет! Я ИИ-ментор студенческих проектов. Помогаю разобраться с Scrum, Agile и работой с ветками Git "
         "по проверенным материалам и показываю источники.\n\n"
         "Например: «Чем отличаются Scrum Master и Product Owner?» или «Как Agile относится к изменениям требований?»\n\n"
         "Материалов по ГОСТам и составлению технического задания в базе пока нет. "
         "Каждый вопрос рассматривается отдельно, без памяти диалога. Список источников — /sources.")


def service_message(question):
    text = re.sub(r"[!?.,;:]+", " ", question.casefold())
    text = re.sub(r"\s+", " ", text).strip()
    remainder = re.sub(r"^(привет(?:ствую)?|здравствуй(?:те)?|добрый (?:день|вечер)|доброе утро|hello|hi)\b\s*", "", text)
    remainder = re.sub(r"\s+пожалуйста$", "", remainder)
    if remainder != text and not remainder:
        return {"answer": INTRO, "mode": "service", "sources": []}
    if re.fullmatch(r"(?:кто ты(?: такой| такая)?|что ты умеешь|чем (?:ты )?можешь помочь|кто ты и с чем можешь помочь|расскажи о себе|представься|представьтесь)", remainder):
        return {"answer": INTRO, "mode": "service", "sources": []}
    if text in {"спасибо", "благодарю", "спасибо большое"}:
        return {"answer": "Пожалуйста! Можете задать следующий вопрос по работе над проектом.", "mode": "service", "sources": []}
    return None


def unsupported_standards(question, sources):
    requested = re.search(r"\bгост\b|\biso\s*\d+|техническ\w+\s+задан\w*|\bтз\b", question.casefold())
    return bool(requested and not any(s.get("topic") in {"Standards", "Documentation"} for s in sources))
