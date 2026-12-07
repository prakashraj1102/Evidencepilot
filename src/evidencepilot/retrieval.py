"""Reusable dense + BM25 + RRF retrieval for EvidencePilot.

Uses the reviewed JSONL corpus and existing local Qdrant collection.
Evaluation sets and relevance labels are deliberately not loaded.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import torch
from qdrant_client import QdrantClient
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CORPUS = PROJECT_ROOT / "data" / "baseline" / "indexable_chunks_reviewed.jsonl"
DEFAULT_QDRANT_PATH = PROJECT_ROOT / "data" / "qdrant_evidencepilot"
DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_COLLECTION = "evidencepilot_research_v1"
DEFAULT_RRF_K = 60
TOKEN_PATTERN = re.compile(r"[a-z0-9]+(?:[-'][a-z0-9]+)*", re.IGNORECASE)


def tokenize(text: str) -> list[str]:
    """Use the same token pattern as the hybrid retrieval experiment."""
    return TOKEN_PATTERN.findall(text.lower())


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(f"Required corpus file not found: {path}")
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON in {path}, line {line_number}: {exc}"
                ) from exc
            if not isinstance(row, dict):
                raise ValueError(f"Expected a JSON object at {path}:{line_number}")
            rows.append(row)
    return rows


class HybridRetriever:
    """Loads embedding, BM25 and Qdrant resources once for repeated queries."""

    def __init__(
        self,
        corpus_path: Path = DEFAULT_CORPUS,
        qdrant_path: Path = DEFAULT_QDRANT_PATH,
        model_name: str = DEFAULT_MODEL,
        collection_name: str = DEFAULT_COLLECTION,
        rrf_k: int = DEFAULT_RRF_K,
        bm25_k1: float = 1.5,
        bm25_b: float = 0.75,
        device: str | None = None,
    ) -> None:
        if rrf_k <= 0:
            raise ValueError("rrf_k must be positive.")

        self.collection_name = collection_name
        self.rrf_k = rrf_k
        self._closed = False

        records = read_jsonl(Path(corpus_path))
        self.corpus_by_id: dict[str, dict[str, Any]] = {}
        self.corpus_records: list[dict[str, Any]] = []

        for line_no, row in enumerate(records, start=1):
            chunk_id = row.get("chunk_id")
            text = row.get("text")
            if not isinstance(chunk_id, str) or not chunk_id.strip():
                raise ValueError(f"Invalid chunk_id in corpus row {line_no}.")
            if chunk_id in self.corpus_by_id:
                raise ValueError(f"Duplicate chunk_id in corpus: {chunk_id}")
            if not isinstance(text, str) or not text.strip():
                raise ValueError(f"Chunk {chunk_id} has empty text.")
            self.corpus_by_id[chunk_id] = row
            self.corpus_records.append(row)

        if not self.corpus_records:
            raise ValueError("Reviewed corpus is empty.")

        tokenized = [tokenize(row["text"]) for row in self.corpus_records]
        empty_docs = sum(not tokens for tokens in tokenized)
        if empty_docs:
            raise ValueError(
                f"{empty_docs} corpus chunks contain no BM25 tokens."
            )
        self.bm25 = BM25Okapi(tokenized, k1=bm25_k1, b=bm25_b)

        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA requested, but PyTorch CUDA is unavailable.")
        self.device = device

        print(f"Loading embedding model: {model_name} (device={device})")
        self.embedding_model = SentenceTransformer(model_name, device=device)
        if hasattr(self.embedding_model, "get_embedding_dimension"):
            self.embedding_dimension = int(
                self.embedding_model.get_embedding_dimension()
            )
        else:
            self.embedding_dimension = int(
                self.embedding_model.get_sentence_embedding_dimension()
            )

        local_path = Path(qdrant_path).resolve()
        if not local_path.exists():
            raise FileNotFoundError(f"Qdrant storage directory not found: {local_path}")
        self.qdrant = QdrantClient(path=str(local_path))
        try:
            self._validate_index()
        except Exception:
            self.qdrant.close()
            self._closed = True
            raise

        print(
            "Hybrid retriever ready | "
            f"corpus_chunks={len(self.corpus_records)} | "
            f"qdrant_points={self.indexed_count} | "
            f"embedding_dim={self.embedding_dimension} | rrf_k={self.rrf_k}"
        )

    def _validate_index(self) -> None:
        if not self.qdrant.collection_exists(self.collection_name):
            raise ValueError(f"Qdrant collection not found: {self.collection_name}")

        info = self.qdrant.get_collection(self.collection_name)
        vector_config = info.config.params.vectors
        if isinstance(vector_config, dict):
            raise ValueError("Expected Qdrant default unnamed vector, found named vectors.")

        collection_dim = int(vector_config.size)
        if collection_dim != self.embedding_dimension:
            raise ValueError(
                f"Embedding dimension mismatch: model={self.embedding_dimension}, "
                f"collection={collection_dim}."
            )

        self.indexed_count = int(
            self.qdrant.count(self.collection_name, exact=True).count
        )
        payload_ids: set[str] = set()
        offset = None
        while True:
            points, offset = self.qdrant.scroll(
                collection_name=self.collection_name,
                limit=256,
                offset=offset,
                with_payload=True,
                with_vectors=False,
            )
            for point in points:
                payload = point.payload or {}
                raw_id = payload.get("chunk_id")
                if raw_id is None:
                    raise ValueError(f"Qdrant point {point.id} has no chunk_id.")
                chunk_id = str(raw_id)
                if chunk_id in payload_ids:
                    raise ValueError(f"Duplicate Qdrant chunk_id: {chunk_id}")
                payload_ids.add(chunk_id)
            if offset is None:
                break

        corpus_ids = set(self.corpus_by_id)
        if self.indexed_count != len(payload_ids):
            raise ValueError("Qdrant point count differs from unique payload chunk IDs.")
        if payload_ids != corpus_ids:
            missing = sorted(corpus_ids - payload_ids)
            extra = sorted(payload_ids - corpus_ids)
            raise ValueError(
                "Reviewed corpus and Qdrant IDs differ. "
                f"Missing from Qdrant: {missing[:10]}; extra in Qdrant: {extra[:10]}."
            )

    def _dense_search(self, query: str, candidate_k: int) -> list[dict[str, Any]]:
        vectors = self.embedding_model.encode(
            [query],
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        if (
            not isinstance(vectors, np.ndarray)
            or vectors.shape != (1, self.embedding_dimension)
            or not np.isfinite(vectors).all()
        ):
            raise RuntimeError(f"Invalid query embedding shape/values: {getattr(vectors, 'shape', None)}")

        result = self.qdrant.query_points(
            collection_name=self.collection_name,
            query=vectors[0].astype(float).tolist(),
            limit=candidate_k,
            with_payload=True,
        )

        ranked = []
        seen = set()
        for rank, point in enumerate(result.points, start=1):
            payload = point.payload or {}
            chunk_id = str(payload.get("chunk_id", "")).strip()
            if not chunk_id:
                raise ValueError("Dense result has no chunk_id.")
            if chunk_id in seen:
                raise ValueError(f"Duplicate dense result: {chunk_id}")
            if chunk_id not in self.corpus_by_id:
                raise ValueError(f"Dense result absent from reviewed corpus: {chunk_id}")
            seen.add(chunk_id)
            source = self.corpus_by_id[chunk_id]
            ranked.append({
                "rank": rank,
                "chunk_id": chunk_id,
                "score": float(point.score),
                "page_start": source.get("page_start"),
                "page_end": source.get("page_end"),
                "section_title": source.get("section_title"),
                "text_preview": str(source["text"])[:350],
            })
        if not ranked:
            raise RuntimeError("Dense retrieval returned no results.")
        return ranked

    def _bm25_search(self, query: str, candidate_k: int) -> list[dict[str, Any]]:
        tokens = tokenize(query)
        if not tokens:
            raise ValueError("Query contains no searchable words for BM25.")
        scores = self.bm25.get_scores(tokens)
        if len(scores) != len(self.corpus_records):
            raise RuntimeError("BM25 score count differs from corpus size.")

        order = sorted(
            range(len(self.corpus_records)),
            key=lambda i: (-float(scores[i]), str(self.corpus_records[i]["chunk_id"])),
        )[:candidate_k]
        output = []
        for rank, index in enumerate(order, start=1):
            row = self.corpus_records[index]
            output.append({
                "rank": rank,
                "chunk_id": str(row["chunk_id"]),
                "score": float(scores[index]),
                "page_start": row.get("page_start"),
                "page_end": row.get("page_end"),
                "section_title": row.get("section_title"),
                "text_preview": str(row["text"])[:350],
            })
        return output

    def _fuse(
        self,
        dense: list[dict[str, Any]],
        lexical: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        fused: dict[str, dict[str, Any]] = {}
        for method, ranked_rows in (("dense", dense), ("bm25", lexical)):
            for item in ranked_rows:
                chunk_id = item["chunk_id"]
                source = self.corpus_by_id[chunk_id]
                row = fused.setdefault(chunk_id, {
                    "chunk_id": chunk_id,
                    "rrf_score": 0.0,
                    "dense_rank": None,
                    "bm25_rank": None,
                    "dense_score": None,
                    "bm25_score": None,
                })
                rank = int(item["rank"])
                row[f"{method}_rank"] = rank
                row[f"{method}_score"] = float(item["score"])
                row["rrf_score"] += 1.0 / (self.rrf_k + rank)

        ranked = sorted(
            fused.values(),
            key=lambda row: (-float(row["rrf_score"]), str(row["chunk_id"])),
        )
        output = []
        for rank, item in enumerate(ranked, start=1):
            chunk_id = item["chunk_id"]
            source = self.corpus_by_id[chunk_id]
            row = dict(source)
            row.update(item)
            row["rank"] = rank
            # Keep source corpus metadata authoritative.
            row["text"] = source["text"]
            output.append(row)
        return output

    def retrieve(self, query: str, candidate_k: int = 20) -> list[dict[str, Any]]:
        """Return top RRF candidates with full source text and metadata."""
        if self._closed:
            raise RuntimeError("HybridRetriever is closed.")
        if not isinstance(query, str) or not query.strip():
            raise ValueError("Query must be a non-empty string.")
        if candidate_k < 1:
            raise ValueError("candidate_k must be at least 1.")

        query = query.strip()
        dense = self._dense_search(query, candidate_k)
        lexical = self._bm25_search(query, candidate_k)
        return self._fuse(dense, lexical)[:candidate_k]

    def close(self) -> None:
        if not self._closed:
            self.qdrant.close()
            self._closed = True

    def __enter__(self) -> "HybridRetriever":
        if self._closed:
            raise RuntimeError("HybridRetriever is closed.")
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.close()
