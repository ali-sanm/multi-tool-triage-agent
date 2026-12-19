"""
Week 3: Policy Knowledge Base (Chunking, Embedding Cache, and Cosine Search)

- Reads .txt policy documents from policies/
- Splits documents into focused word chunks via chunk_text()
- Embeds chunks once with Gemini (gemini-embedding-001) and caches vectors in
  policy_embeddings_cache.json keyed by a SHA-256 hash of the chunk
- Exposes search_policy_docs(query, top_k=3) using cosine similarity
"""

import hashlib
import json
import math
from pathlib import Path
from typing import Any

from google import genai

EMBEDDING_MODEL = "gemini-embedding-001"


def chunk_text(
    text: str,
    max_words: int = 90,
    overlap_words: int = 15,
) -> list[str]:
    """Split text into overlapping word chunks of at most max_words."""
    words = text.split()
    if not words:
        return []
    if len(words) <= max_words:
        return [" ".join(words)]

    chunks: list[str] = []
    step = max(1, max_words - overlap_words)
    for start in range(0, len(words), step):
        chunk_words = words[start : start + max_words]
        chunks.append(" ".join(chunk_words))
        if start + max_words >= len(words):
            break
    return chunks


def cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    """Compute cosine similarity between two equal-length float vectors."""
    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


def _hash_chunk(text: str) -> str:
    payload = f"{EMBEDDING_MODEL}::{text}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


class PolicyKnowledgeBase:
    """Manages chunking, cached embeddings, and semantic search over policy docs."""

    def __init__(
        self,
        client: genai.Client,
        policies_dir: str | Path = "policies",
        cache_path: str | Path = "policy_embeddings_cache.json",
    ) -> None:
        self.client = client
        self.policies_dir = Path(policies_dir)
        self.cache_path = Path(cache_path)
        self.chunks: list[dict[str, Any]] = []
        self._build_or_load_index()

    def _load_cache(self) -> dict[str, list[float]]:
        if not self.cache_path.exists():
            return {}
        try:
            data = json.loads(self.cache_path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return data
        except json.JSONDecodeError:
            pass
        return {}

    def _save_cache(self, cache: dict[str, list[float]]) -> None:
        self.cache_path.write_text(
            json.dumps(cache, indent=2),
            encoding="utf-8",
        )

    def _embed_texts(self, texts: list[str]) -> list[list[float]]:
        response = self.client.models.embed_content(
            model=EMBEDDING_MODEL,
            contents=texts,
        )
        return [list(emb.values) for emb in response.embeddings]

    def _build_or_load_index(self) -> None:
        policy_files = sorted(self.policies_dir.glob("*.txt"))
        if not policy_files:
            raise FileNotFoundError(
                f"No .txt policy files found in '{self.policies_dir}'."
            )

        cache = self._load_cache()
        pending_indices: list[int] = []
        pending_texts: list[str] = []
        cache_hits = 0

        for path in policy_files:
            raw_text = path.read_text(encoding="utf-8")
            for idx, chunk in enumerate(chunk_text(raw_text)):
                chunk_hash = _hash_chunk(chunk)
                record: dict[str, Any] = {
                    "chunk_id": f"{path.name}#chunk-{idx}",
                    "source_file": path.name,
                    "chunk_hash": chunk_hash,
                    "text": chunk,
                    "embedding": cache.get(chunk_hash),
                }
                if record["embedding"] is None:
                    pending_indices.append(len(self.chunks))
                    pending_texts.append(chunk)
                else:
                    cache_hits += 1
                self.chunks.append(record)

        if pending_texts:
            new_vectors = self._embed_texts(pending_texts)
            for chunk_idx, vector in zip(pending_indices, new_vectors):
                self.chunks[chunk_idx]["embedding"] = vector
                cache[self.chunks[chunk_idx]["chunk_hash"]] = vector
            self._save_cache(cache)

        print(
            f"[RAG Index] Loaded {cache_hits} cached chunk(s), "
            f"embedded {len(pending_texts)} new chunk(s) "
            f"(total: {len(self.chunks)} chunks from {len(policy_files)} files)."
        )

    def search_policy_docs(self, query: str, top_k: int = 3) -> dict[str, Any]:
        """Search company policy documents for chunks relevant to the query."""
        query_vec = self._embed_texts([query])[0]
        scored: list[tuple[float, dict[str, Any]]] = []
        for chunk in self.chunks:
            score = cosine_similarity(query_vec, chunk["embedding"])
            scored.append((score, chunk))

        scored.sort(key=lambda item: item[0], reverse=True)
        top_results = [
            {
                "chunk_id": chunk["chunk_id"],
                "source_file": chunk["source_file"],
                "score": round(score, 4),
                "text": chunk["text"],
            }
            for score, chunk in scored[: max(1, top_k)]
        ]
        return {
            "query": query,
            "top_k": top_k,
            "results": top_results,
        }
