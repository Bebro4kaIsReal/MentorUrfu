"""Download registered sources and create traceable chunks. Run before starting server."""
import hashlib
import json
import re
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path

import httpx
from bs4 import BeautifulSoup
from pypdf import PdfReader

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"


def split_text(text: str, size: int = 1000, overlap: int = 180) -> list[str]:
    # Exclude table-of-contents dotted leaders, which otherwise pollute retrieval.
    text = "\n".join(line for line in text.splitlines() if not re.search(r"\.{5,}", line))
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    chunks, start = [], 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            boundary = text.rfind(" ", start + size // 2, end)
            if boundary > start:
                end = boundary
        part = text[start:end].strip()
        if len(part) >= 60:
            chunks.append(part)
        if end == len(text):
            break
        next_start = max(start + 1, end - overlap)
        boundary = re.search(r"\s", text[next_start:end])
        start = next_start + boundary.end() if boundary else next_start
    return chunks


def ingest():
    DATA.mkdir(exist_ok=True)
    raw = DATA / "raw"
    raw.mkdir(exist_ok=True)
    documents, chunks = [], []
    for source in json.loads((ROOT / "sources.json").read_text(encoding="utf-8")):
        response = httpx.get(source["url"], follow_redirects=True, timeout=60)
        response.raise_for_status()
        content = response.content
        (raw / f'{source["id"]}.{source["format"]}').write_bytes(content)
        meta = {**source, "retrieved_at": datetime.now(timezone.utc).isoformat(),
                "sha256": hashlib.sha256(content).hexdigest()}
        if source["format"] == "pdf":
            pages = [(i + 1, page.extract_text() or "") for i, page in enumerate(PdfReader(BytesIO(content)).pages)]
        else:
            soup = BeautifulSoup(content, "html.parser")
            for tag in soup(["script", "style", "nav", "header", "footer"]):
                tag.decompose()
            for selector in source.get("exclude_selectors", []):
                for tag in soup.select(selector):
                    tag.decompose()
            body = soup.select_one(source["selector"]) if source.get("selector") else soup.body
            if body is None:
                raise ValueError(f'Не найден основной текст: {source["id"]}')
            pages = [(None, body.get_text("\n", strip=True))]
        count = 0
        for page, text in pages:
            for fragment in split_text(text, size=source.get("chunk_size", 1000)):
                chunks.append({"chunk_id": len(chunks) + 1, "text": fragment,
                               "page": page, "source": meta})
                count += 1
        if not count:
            raise ValueError(f'Пустой документ: {source["id"]}')
        documents.append({**meta, "chunks": count})
        print(f'{source["id"]}: {count} фрагментов')
    # Publish a complete corpus only after every source has been processed.
    (DATA / "chunks.json").write_text(json.dumps(chunks, ensure_ascii=False, indent=2), encoding="utf-8")
    (DATA / "manifest.json").write_text(json.dumps(documents, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Сохранено: {len(chunks)} фрагментов. Теперь python -m mentor.index")


if __name__ == "__main__":
    ingest()
