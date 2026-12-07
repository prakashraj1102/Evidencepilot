"""Reusable orchestration layer for the EvidencePilot application."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from .retrieval import HybridRetriever
from .reranking import CrossEncoderReranker
from .context import ContextAssembler
from .generation import (
    StructuredResearchAnswer,
    generate_structured_answer,
)


class EvidencePilotPipeline:
    """Own reusable retrieval, reranking, context and optional generation components.

    Construct one instance per running application process/session and reuse it
    for multiple questions. The embedding model, BM25 index, Qdrant client and
    cross-encoder are not reloaded for each query.
    """

    def __init__(
        self,
        project_root: str | Path,
        device: str = "auto",
        corpus_path: str | Path | None = None,
        qdrant_path: str | Path | None = None,
        embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2",
        collection_name: str = "evidencepilot_research_v1",
        reranker_model: str = "cross-encoder/ms-marco-MiniLM-L6-v2",
        generation_model: str = "gemini-3.6-flash",
    ) -> None:
        self.project_root = Path(project_root).expanduser().resolve()

        corpus_path = (
            Path(corpus_path)
            if corpus_path is not None
            else self.project_root / "data" / "baseline"
                 / "indexable_chunks_reviewed.jsonl"
        )
        qdrant_path = (
            Path(qdrant_path)
            if qdrant_path is not None
            else self.project_root / "data" / "qdrant_evidencepilot"
        )

        if not corpus_path.is_absolute():
            corpus_path = self.project_root / corpus_path
        if not qdrant_path.is_absolute():
            qdrant_path = self.project_root / qdrant_path

        self.corpus_path = corpus_path.resolve()
        self.qdrant_path = qdrant_path.resolve()

        hybrid_device = None if device == "auto" else device

        self.retriever = HybridRetriever(
            corpus_path=self.corpus_path,
            qdrant_path=self.qdrant_path,
            model_name=embedding_model,
            collection_name=collection_name,
            device=hybrid_device,
        )

        try:
            self.reranker = CrossEncoderReranker(
                model_name=reranker_model,
                device=device,
            )
            self.context_assembler = ContextAssembler(
                corpus_path=self.corpus_path,
                model_id=generation_model,
            )
        except Exception:
            self.retriever.close()
            raise

        self.generation_model = generation_model
        self._closed = False

    def retrieve_and_assemble(
        self,
        query: str,
        candidate_k: int = 20,
        top_k: int = 5,
        max_estimated_tokens: int = 6000,
        question_id: str = "LIVE",
    ) -> dict[str, Any]:
        """Run hybrid retrieval, cross-encoder reranking and context assembly."""
        if self._closed:
            raise RuntimeError("EvidencePilotPipeline is closed.")
        if not isinstance(query, str) or not query.strip():
            raise ValueError("Query must be a non-empty string.")
        if candidate_k < 1:
            raise ValueError("candidate_k must be positive.")
        if top_k < 1 or top_k > candidate_k:
            raise ValueError("top_k must be between 1 and candidate_k.")

        query = query.strip()
        hybrid_candidates = self.retriever.retrieve(
            query,
            candidate_k=candidate_k,
        )
        reranked_candidates = self.reranker.rerank(
            query,
            hybrid_candidates,
            candidate_k=candidate_k,
        )
        context_package = self.context_assembler.assemble(
            query=query,
            reranked_candidates=reranked_candidates,
            top_k=top_k,
            max_estimated_tokens=max_estimated_tokens,
            question_id=question_id,
        )

        return {
            "query": query,
            "hybrid_candidates": hybrid_candidates,
            "reranked_candidates": reranked_candidates,
            "context_package": context_package,
        }

    def generate(
        self,
        context_package: dict[str, Any],
        timeout_seconds: float = 60.0,
    ) -> tuple[StructuredResearchAnswer, list[str], list[str]]:
        """Generate a schema-constrained answer; this method calls Gemini."""
        if self._closed:
            raise RuntimeError("EvidencePilotPipeline is closed.")
        return generate_structured_answer(
            context_package,
            timeout_seconds=timeout_seconds,
        )

    def close(self) -> None:
        """Close local vector storage and release model references."""
        if self._closed:
            return
        self.reranker.close()
        self.retriever.close()
        self._closed = True

    def __enter__(self) -> "EvidencePilotPipeline":
        if self._closed:
            raise RuntimeError("EvidencePilotPipeline is closed.")
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.close()
