"""E5 + lexical fusion, section context and explicit corpus/model provenance."""
import argparse
import hashlib
import json
import re
from pathlib import Path

from qdrant_client import models

from .embeddings import E5Encoder, MODEL, REVISION, DIMENSION, prepare_model
from .index import KnowledgeIndex
from .ingest import DATA
from .lexical import terms

COLLECTION = "e5_sections_v1"


def normalize_glossary(text):
    """Align Russian names with the bilingual names used in the source; no answer templates."""
    substitutions = [
        (r"\bскрам[- ]мастер\w*\b", "Scrum Master"),
        (r"\bвладел(?:ец|ьц\w*)\s+продукта\b", "Product Owner"),
        (r"\bобзор\w*\s+спринт\w*\b", "Sprint Review"),
        (r"\bретроспектив\w*(?:\s+спринт\w*)?\b", "Sprint Retrospective"),
        (r"\bб[эе]клог\w*\b", "Product Backlog"),
        (r"\bскрам\w*\b", "Scrum"),
        (r"\b[эа]джайл\w*\b", "Agile"),
    ]
    for pattern, replacement in substitutions:
        text = re.sub(pattern, replacement, text, flags=re.IGNORECASE)
    return text


class SemanticKnowledgeIndex(KnowledgeIndex):
    def __init__(self, data=DATA, encoder=None):
        super().__init__(data)
        try:
            self.encoder = encoder or E5Encoder(data)
            self.sections = {s["section_id"]: s for s in json.loads((data / "sections.json").read_text(encoding="utf-8"))}
        except Exception:
            self.client.close()
            raise

    def semantic_fingerprint(self):
        return hashlib.sha256((self.data / "sections.json").read_bytes()).hexdigest()

    def build_semantic(self):
        if self.client.collection_exists(COLLECTION):
            self.client.delete_collection(COLLECTION)
        self.client.create_collection(COLLECTION, vectors_config=models.VectorParams(size=DIMENSION, distance=models.Distance.COSINE))
        for start in range(0, len(self.chunks), 8):
            batch = self.chunks[start:start + 8]
            vectors = self.encoder.passages([c.get("section", "") + "\n" + c["text"] for c in batch])
            self.client.upsert(COLLECTION, [models.PointStruct(id=c["chunk_id"], vector=v.tolist(), payload=c)
                for c, v in zip(batch, vectors)])
        (self.data / "semantic_meta.json").write_text(json.dumps({"model": MODEL, "revision": REVISION,
            "dimension": DIMENSION, "corpus_hash": self.fingerprint(), "sections_hash": self.semantic_fingerprint(),
            "prefixes": {"query": "query: ", "document": "passage: "}}), encoding="utf-8")

    def validate(self):
        super().validate()
        meta = json.loads((self.data / "semantic_meta.json").read_text(encoding="utf-8"))
        if (meta["model"] != MODEL or meta["revision"] != REVISION or meta["corpus_hash"] != self.fingerprint()
                or meta["sections_hash"] != self.semantic_fingerprint() or not self.client.collection_exists(COLLECTION)):
            raise RuntimeError("Семантический индекс устарел. Выполните python -m mentor.semantic --prepare.")

    def search(self, question, limit=4, min_score=0.14, semantic_min_score=0.84):
        retrieval_question = normalize_glossary(question)
        vector = self.encoder.query(retrieval_question).tolist()
        points = self.client.query_points(COLLECTION, query=vector, limit=16).points
        if not points or points[0].score < semantic_min_score:
            return []
        semantic = [{**p.payload, "semantic_score": p.score} for p in points
                    if p.score >= max(semantic_min_score - 0.035, points[0].score - 0.065)]
        lexical = self.lexical.search(retrieval_question, limit=8)
        # Reciprocal rank fusion; the semantic gate above also applies to lexical candidates.
        scores, records = {}, {}
        for ranking in (semantic, lexical):
            for rank, hit in enumerate(ranking):
                key = hit.get("section_id", str(hit["chunk_id"]))
                scores[key] = scores.get(key, 0) + 1 / (60 + rank + 1)
                records.setdefault(key, hit)
        order = sorted(scores, key=scores.get, reverse=True)
        # Ensure both sides of named role/event comparisons enter the context.
        named = [s for s in self.sections.values() if s["section"].casefold() in retrieval_question.casefold()
                 and s["section"] in {"Scrum Master", "Product Owner", "Sprint Review", "Sprint Retrospective"}]
        if len(named) >= 2:
            for section in reversed(named):
                key = section["section_id"]
                if key in order:
                    order.remove(key)
                order.insert(0, key)
                records.setdefault(key, section)
        result = []
        semantic_scores = {h.get("section_id"): h["semantic_score"] for h in semantic}
        for key in order[:limit]:
            source = self.sections.get(key, records[key])
            # Whole role/event sections fit the budget, preserving cross-page responsibilities.
            result.append({**source, "text": source["text"][:6500], "score": round(semantic_scores.get(key, 0), 4),
                           "retrieval_method": "e5_bm25", "section_id": key})
        return result


def prepare(data=DATA):
    if not (data / "sections.json").exists():
        from .sections import rebuild_sections
        rebuild_sections(data)
    prepare_model(data)
    index = SemanticKnowledgeIndex(data)
    try:
        index.build()
        index.build_semantic()
        index.validate()
        print(f"Готово: {len(index.sections)} разделов, {len(index.chunks)} векторов E5 ({DIMENSION}).", flush=True)
    finally:
        index.client.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepare", action="store_true", help="Скачать модель и подготовить индекс")
    args = parser.parse_args()
    if args.prepare:
        prepare()
    else:
        parser.print_help()
