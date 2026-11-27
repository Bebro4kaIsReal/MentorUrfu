"""Reproducible lexical vector baseline in embedded Qdrant."""
import json
import re
from pathlib import Path

import numpy as np
from qdrant_client import QdrantClient, models
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion

from .ingest import DATA
from .lexical import LexicalSearch

COLLECTION = "knowledge"


def make_vectorizer():
    # Character ngrams tolerate Russian inflections; words improve precise matches.
    return FeatureUnion([
        ("word", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)),
        ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)),
    ], transformer_weights={"word": 1.0, "char": 0.7})


class KnowledgeIndex:
    def __init__(self, data: Path = DATA):
        self.data = data
        self.chunks = json.loads((data / "chunks.json").read_text(encoding="utf-8"))
        self.vectorizer = make_vectorizer()
        self.matrix = self.vectorizer.fit_transform([c["text"] for c in self.chunks])
        self.lexical = LexicalSearch(self.chunks)
        self.client = QdrantClient(path=str(data / "qdrant"))

    def build(self):
        if self.client.collection_exists(COLLECTION):
            self.client.delete_collection(COLLECTION)
        self.client.create_collection(COLLECTION, vectors_config=models.VectorParams(
            size=self.matrix.shape[1], distance=models.Distance.COSINE))
        for start in range(0, len(self.chunks), 32):
            points = [models.PointStruct(id=c["chunk_id"], vector=self.matrix[i].toarray()[0].tolist(), payload=c)
                      for i, c in enumerate(self.chunks[start:start + 32], start)]
            self.client.upsert(COLLECTION, points)
        (self.data / "index_meta.json").write_text(json.dumps({
            "dimension": self.matrix.shape[1], "chunks": len(self.chunks),
            "corpus_hash": self.fingerprint(), "embedding": "TF-IDF word + char baseline"}), encoding="utf-8")

    def fingerprint(self):
        import hashlib
        return hashlib.sha256((self.data / "chunks.json").read_bytes()).hexdigest()

    def validate(self):
        meta = json.loads((self.data / "index_meta.json").read_text(encoding="utf-8"))
        if meta["corpus_hash"] != self.fingerprint() or meta["dimension"] != self.matrix.shape[1]:
            raise RuntimeError("База изменена: выполните python -m mentor.index")

    def search(self, question: str, limit: int = 4, min_score: float = 0.14):
        # Short definition questions are diluted by cosine normalization on long fragments.
        lexical = self.lexical.search(question, limit)
        if re.search(r"\b(что такое|что значит|what is|определение)\b", question.casefold()):
            return lexical
        vector = self.vectorizer.transform([question]).toarray()[0]
        if not np.any(vector):
            return lexical
        points = self.client.query_points(COLLECTION, query=vector.tolist(), limit=limit,
                                          score_threshold=min_score).points
        if points:
            return [{**p.payload, "score": round(p.score, 4), "retrieval_method": "tfidf"} for p in points]
        return lexical


if __name__ == "__main__":
    index = KnowledgeIndex()
    try:
        index.build()
        print(f"Qdrant: {len(index.chunks)} фрагментов, {index.matrix.shape[1]} измерений")
    finally:
        index.client.close()
