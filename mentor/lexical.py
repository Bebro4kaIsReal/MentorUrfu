"""Conservative BM25 fallback for short questions and Russian inflections."""
from collections import Counter
import math
import re
from threading import local

import snowballstemmer

# Function/question words are excluded only from lexical matching, never from source text.
STOP_WORDS = set("""а без бы был была были было быть в вам вас ваш ваша ваши ваше во вот вы где да для до его ее если есть еще же за зачем здесь и из или им их к как какая какие какой какого какова когда кто ли либо мне мной могут может мы на над надо нам нас наш наша не него нет ни но о об один она они оно от по под после почему при про с со так такая такие такой там те тем то того тоже только тот ту ты у уже чем через что чтобы это эта эти этот я такое расскажи расскажите объясни объясните пожалуйста подробно простыми словами относится означает значит the a an is are what how does do of to in on for and or please explain tell me about""".split())
ALIASES = {"скрам": "scrum", "эджайл": "agile", "аджайл": "agile", "гит": "git", "спринт": "sprint", "мастер": "master"}
STOP_WORDS.update({"роль", "роли", "обязанности"})
STEMMERS = local()


def terms(text: str) -> list[str]:
    # Snowball stemmers keep mutable state; use separate instances in each worker thread.
    if not hasattr(STEMMERS, "ru"):
        STEMMERS.ru = snowballstemmer.stemmer("russian")
        STEMMERS.en = snowballstemmer.stemmer("english")
    result = []
    text = re.sub(r"definition\s+of\s+done", "определение готовности", text, flags=re.IGNORECASE)
    for token in re.findall(r"[a-zа-яё0-9]+", text.casefold().replace("ё", "е")):
        if token in STOP_WORDS or len(token) < 2:
            continue
        if re.search("[а-я]", token):
            token = STEMMERS.ru.stemWord(token)
        token = ALIASES.get(token, token)
        result.append(STEMMERS.en.stemWord(token) if re.fullmatch("[a-z]+", token) else token)
    return result


class LexicalSearch:
    def __init__(self, chunks):
        self.chunks = chunks
        self.counts = [Counter(terms(c.get("section", "") + "\n" + c["text"])) for c in chunks]
        self.lengths = [sum(c.values()) for c in self.counts]
        self.average = sum(self.lengths) / max(len(chunks), 1) or 1
        self.df = Counter(t for count in self.counts for t in count)

    def search(self, question, limit=4):
        query = set(terms(question))
        if not query:
            return []
        # Count missing terms too: adding a known topic to an unrelated request is insufficient.
        definition = bool(re.search(r"\b(что такое|что значит|what is|определение)\b", question.casefold()))
        candidates = []
        for i, count in enumerate(self.counts):
            coverage = len(query & count.keys()) / len(query)
            if coverage < 0.75:
                continue
            score = 0.0
            for term in query:
                frequency = count[term]
                if not frequency:
                    continue
                idf = math.log(1 + (len(self.chunks) - self.df[term] + 0.5) / (self.df[term] + 0.5))
                score += idf * frequency * 2.5 / (frequency + 1.5 * (0.25 + 0.75 * self.lengths[i] / self.average))
            text = self.chunks[i].get("section", "") + "\n" + self.chunks[i]["text"]
            # Prefer an actual definition heading when a definition is requested.
            heading = re.search(r"^\s*определение[^\S\n]+([^\n]+)", text.casefold(), re.MULTILINE)
            is_definition = bool(definition and heading and query.issubset(set(terms(heading.group(1)))))
            candidates.append({**self.chunks[i], "score": round(score, 4),
                               "retrieval_method": "bm25", "term_coverage": coverage,
                               "definition_match": is_definition})
        ranked = sorted(candidates, key=lambda c: (c["definition_match"], c["score"]), reverse=True)
        # Do not let short paragraphs from one source crowd out a complementary document.
        if definition and len(query) <= 2:
            first, remaining, seen = [], [], set()
            for candidate in ranked:
                source = candidate.get("source", {}).get("id", "")
                if source not in seen:
                    first.append(candidate)
                    seen.add(source)
                else:
                    remaining.append(candidate)
            ranked = first + remaining
        return ranked[:limit]
