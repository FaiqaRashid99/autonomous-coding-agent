"""
Long-term memory: a persistent vector store of code patterns, past
decisions, and project-specific knowledge that survives across sessions and
tasks.

Backed by ChromaDB (local, on-disk persistence). Falls back to a simple
in-process TF-ish keyword store if chromadb is unavailable, so the rest of
the system still runs in constrained environments.
"""
from __future__ import annotations

import time
import uuid
from typing import Any

from app.config import settings

try:
    import chromadb
    from chromadb.config import Settings as ChromaSettings
    _CHROMA_AVAILABLE = True
except ImportError:  # pragma: no cover - exercised only when chromadb isn't installed
    _CHROMA_AVAILABLE = False


class LongTermMemory:
    """Vector-backed store of durable project knowledge.

    Each entry: {id, text, category, metadata, ts}
    """

    def __init__(self, persist_dir: str | None = None, collection_name: str | None = None):
        self.persist_dir = persist_dir or settings.chroma_persist_dir
        self.collection_name = collection_name or settings.long_term_memory_collection
        self._fallback_store: list[dict[str, Any]] = []

        if _CHROMA_AVAILABLE:
            try:
                self._client = chromadb.PersistentClient(
                    path=self.persist_dir,
                    settings=ChromaSettings(anonymized_telemetry=False),
                )
                self._collection = self._client.get_or_create_collection(self.collection_name)
            except Exception:
                # Persistent client or collection creation failed (e.g. no network access to
                # fetch the default embedding model) — fall back to the in-memory keyword store.
                self._client = None
                self._collection = None
        else:
            self._client = None
            self._collection = None

    def add(self, text: str, category: str = "general", metadata: dict | None = None) -> str:
        doc_id = str(uuid.uuid4())
        meta = {"category": category, "ts": time.time(), **(metadata or {})}

        if self._collection is not None:
            try:
                self._collection.add(documents=[text], metadatas=[meta], ids=[doc_id])
                return doc_id
            except Exception:
                # Embedding model unavailable (offline/sandboxed environment) or other
                # backend failure — degrade gracefully to the in-memory fallback rather
                # than losing the memory write entirely.
                self._collection = None

        self._fallback_store.append({"id": doc_id, "text": text, "metadata": meta})
        return doc_id

    def query(self, query_text: str, k: int = 5, category: str | None = None) -> list[dict]:
        if self._collection is not None:
            try:
                where = {"category": category} if category else None
                res = self._collection.query(query_texts=[query_text], n_results=k, where=where)
                out = []
                docs = res.get("documents", [[]])[0]
                metas = res.get("metadatas", [[]])[0]
                dists = res.get("distances", [[]])[0] if res.get("distances") else [None] * len(docs)
                for doc, meta, dist in zip(docs, metas, dists):
                    out.append({"text": doc, "metadata": meta, "distance": dist})
                return out
            except Exception:
                self._collection = None

        # Fallback: naive keyword overlap scoring.
        scored = []
        q_terms = set(query_text.lower().split())
        for entry in self._fallback_store:
            if category and entry["metadata"].get("category") != category:
                continue
            terms = set(entry["text"].lower().split())
            overlap = len(q_terms & terms)
            if overlap:
                scored.append((overlap, entry))
        scored.sort(key=lambda t: t[0], reverse=True)
        return [{"text": e["text"], "metadata": e["metadata"], "distance": None} for _, e in scored[:k]]

    def count(self) -> int:
        if self._collection is not None:
            return self._collection.count()
        return len(self._fallback_store)
