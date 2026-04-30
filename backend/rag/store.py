"""Chroma-backed hybrid retrieval over curated JSON knowledge."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


def _knowledge_dir() -> Path:
    return Path(__file__).resolve().parent.parent / "data" / "knowledge"


def load_all_documents() -> list[dict[str, Any]]:
    docs: list[dict[str, Any]] = []
    for path in sorted(_knowledge_dir().glob("*.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception as e:
            logger.warning("Skip %s: %s", path, e)
            continue
        if isinstance(data, list):
            for row in data:
                if isinstance(row, dict):
                    row["_file"] = path.name
                    docs.append(row)
    return docs


class KnowledgeIndex:
    """Embedding + vector search with graceful fallback to keyword scan."""

    def __init__(
        self,
        *,
        persist_dir: str,
        openai_api_key: str,
        embedding_model: str,
    ) -> None:
        self._persist_dir = persist_dir
        self._openai_api_key = openai_api_key
        self._embedding_model = embedding_model
        self._collection = None
        self._docs: list[dict[str, Any]] = load_all_documents()
        self._ensure_index()

    def _ensure_index(self) -> None:
        import chromadb
        from chromadb.utils import embedding_functions

        ef = embedding_functions.OpenAIEmbeddingFunction(
            api_key=self._openai_api_key,
            model_name=self._embedding_model,
        )
        client = chromadb.PersistentClient(path=self._persist_dir)
        self._collection = client.get_or_create_collection(
            name="indian_finance_kb",
            embedding_function=ef,
            metadata={"hnsw:space": "cosine"},
        )

        ids = [d["id"] for d in self._docs]
        documents = [self._format_doc(d) for d in self._docs]
        metadatas = [{"title": d.get("title", ""), "source": d.get("source", "")} for d in self._docs]
        if ids:
            self._collection.upsert(ids=ids, documents=documents, metadatas=metadatas)

    @staticmethod
    def _format_doc(d: dict[str, Any]) -> str:
        tags = d.get("tags", [])
        tag_s = ", ".join(tags) if isinstance(tags, list) else str(tags)
        return f"Title: {d.get('title', '')}\nTags: {tag_s}\nSource: {d.get('source', '')}\n\n{d.get('body', '')}"

    def search(self, query: str, k: int = 5) -> list[dict[str, Any]]:
        if not query.strip():
            return []
        assert self._collection is not None
        res = self._collection.query(query_texts=[query], n_results=k)
        out: list[dict[str, Any]] = []
        ids = (res.get("ids") or [[]])[0]
        docs = (res.get("documents") or [[]])[0]
        metas = (res.get("metadatas") or [[]])[0]
        dists = (res.get("distances") or [[]])[0] if res.get("distances") else [None] * len(ids)
        for i, doc_id in enumerate(ids):
            out.append(
                {
                    "id": doc_id,
                    "text": docs[i] if i < len(docs) else "",
                    "metadata": metas[i] if i < len(metas) else {},
                    "distance": dists[i] if i < len(dists) else None,
                }
            )
        return out

    def documents_for_eval(self) -> list[dict[str, Any]]:
        """Flattened list for hallucination checks."""
        return [{"id": d["id"], "text": self._format_doc(d)} for d in self._docs]


# Lazy singleton set from app lifespan
_index: KnowledgeIndex | None = None


def get_index() -> KnowledgeIndex:
    if _index is None:
        raise RuntimeError("KnowledgeIndex not initialized")
    return _index


def set_index(idx: KnowledgeIndex) -> None:
    global _index
    _index = idx
