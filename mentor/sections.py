"""Extract traceable logical sections from cached official documents."""
import json
import re
from pathlib import Path

from bs4 import BeautifulSoup
from pypdf import PdfReader

from .ingest import DATA, ROOT

SCHEMA = 2
HEADINGS = set("""Определение Scrum|Теория Scrum|Прозрачность|Инспекция|Адаптация|Ценности Scrum|Scrum Team|Developers|Product Owner|Scrum Master|События Scrum|Sprint|Sprint Planning|Daily Scrum|Sprint Review|Sprint Retrospective|Артефакты Scrum|Product Backlog|Приверженность: Product Goal|Sprint Backlog|Приверженность: Sprint Goal|Increment|Приверженность: Определение готовности|Заключение""".split("|"))


def chunk_sentences(text, size=1300):
    """Keep sentences intact where possible; never truncate source text."""
    sentences = re.split(r"(?<=[.!?;])\s+|\n\s*\n", text.strip())
    result, current = [], ""
    for sentence in sentences:
        if not sentence:
            continue
        while len(sentence) > size:
            if current:
                result.append(current)
                current = ""
            end = sentence.rfind(" ", 0, size)
            if end < size // 2:
                end = size
            result.append(sentence[:end].strip())
            sentence = sentence[end:].strip()
        if current and len(current) + len(sentence) + 1 > size:
            result.append(current)
            current = ""
        current = (current + "\n" + sentence).strip()
    if current:
        result.append(current)
    return result


def pdf_sections(path):
    reader = PdfReader(path)
    sections, title, lines, first, last = [], None, [], None, None

    def flush():
        if title and lines:
            sections.append({"section": title, "text": re.sub(r"[ \t]+", " ", "\n".join(lines)).strip(),
                             "page": first, "page_end": last})

    # Physical PDF pages 4–14 contain the framework; exclude cover, TOC, credits and change log.
    for number in range(4, min(len(reader.pages), 14) + 1):
        for raw_line in (reader.pages[number - 1].extract_text() or "").splitlines():
            line = raw_line.strip()
            if line in {"Благодарности", "Люди"}:
                flush()
                return sections
            if line in HEADINGS:
                flush()
                title, lines, first, last = line, [], number, number
            elif title and not re.fullmatch(r"\d+", line):
                lines.append(line)
                if line:
                    last = number
    flush()
    return sections


def html_sections(path, source):
    soup = BeautifulSoup(Path(path).read_bytes(), "html.parser")
    for tag in soup(["script", "style", "nav", "header", "footer"]):
        tag.decompose()
    for selector in source.get("exclude_selectors", []):
        for tag in soup.select(selector):
            tag.decompose()
    body = soup.select_one(source["selector"]) if source.get("selector") else soup.body
    if body is None:
        raise ValueError("Основной текст HTML не найден")
    if source["id"] == "agile-principles-ru":
        paragraphs = [p.get_text(" ", strip=True) for p in body.find_all("p")]
        # Retain full paragraphs rather than fragments across individual principles.
        return [{"section": source["title"], "text": p, "page": None, "page_end": None}
                for p in paragraphs if len(p) >= 25 and "Вернуться к манифесту" not in p]
    if source["id"] == "progit-branches-ru":
        output, title, parts = [], source["title"], []
        for tag in body.find_all(["h2", "h3", "p", "pre"]):
            if tag.name in {"h2", "h3"}:
                if parts:
                    output.append({"section": title, "text": "\n\n".join(parts), "page": None, "page_end": None})
                title, parts = tag.get_text(" ", strip=True), []
            else:
                parts.append(tag.get_text(" ", strip=True))
        if parts:
            output.append({"section": title, "text": "\n\n".join(parts), "page": None, "page_end": None})
        return output
    return [{"section": source["title"], "text": body.get_text(" ", strip=True), "page": None, "page_end": None}]


def rebuild_sections(data=DATA):
    """Re-extract stored copies; preserve their actual download dates and byte digests."""
    manifest = json.loads((data / "manifest.json").read_text(encoding="utf-8"))
    sections, chunks = [], []
    for source in manifest:
        path = data / "raw" / f'{source["id"]}.{source["format"]}'
        extracted = pdf_sections(path) if source["format"] == "pdf" else html_sections(path, source)
        if not extracted:
            raise ValueError(f'Пустой источник: {source["id"]}')
        count = 0
        for i, section in enumerate(extracted):
            section_id = f'{source["id"]}:{i}'
            meta = {k: v for k, v in source.items() if k != "chunks"}
            record = {**section, "section_id": section_id, "source": meta}
            sections.append(record)
            for part in chunk_sentences(section["text"]):
                chunks.append({**record, "text": part, "chunk_id": len(chunks) + 1})
                count += 1
        source["chunks"] = count
    (data / "sections.json").write_text(json.dumps(sections, ensure_ascii=False, indent=2), encoding="utf-8")
    (data / "chunks.json").write_text(json.dumps(chunks, ensure_ascii=False, indent=2), encoding="utf-8")
    (data / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    (data / "corpus_meta.json").write_text(json.dumps({"schema": SCHEMA, "sections": len(sections), "chunks": len(chunks)}), encoding="utf-8")
    print(f"Подготовлено {len(sections)} разделов, {len(chunks)} фрагментов.", flush=True)


if __name__ == "__main__":
    rebuild_sections()
