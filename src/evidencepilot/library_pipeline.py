"""End-to-end retrieval/context/generation pipeline for uploaded research papers."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from .context import ContextAssembler
from .generation import StructuredResearchAnswer, generate_structured_answer
from .library_retrieval import LibraryHybridRetriever
from .reranking import CrossEncoderReranker


class LibraryEvidencePilotPipeline:
    """Search only approved documents in the user's indexed research library."""

    def __init__(
        self,
        project_root: str | Path,
        workspace_id: str = "local_default",
        device: str = "auto",
        generation_model: str = "gemini-3.6-flash",
    ) -> None:
        self.retriever = LibraryHybridRetriever(
            project_root=project_root,
            workspace_id=workspace_id,
            device=device,
        )
        try:
            self.reranker = CrossEncoderReranker(
                model_name="cross-encoder/ms-marco-MiniLM-L6-v2",
                device=device,
            )
            self.context_assembler = ContextAssembler(
                corpus_path=self.retriever.corpus_path,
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
        if self._closed:
            raise RuntimeError("LibraryEvidencePilotPipeline is closed.")
        if not isinstance(query, str) or not query.strip():
            raise ValueError("Query must be a non-empty string.")
        if candidate_k < 1 or top_k < 1 or top_k > candidate_k:
            raise ValueError("Require candidate_k >= 1 and 1 <= top_k <= candidate_k.")
        hybrid = self.retriever.retrieve(query, candidate_k=candidate_k)
        reranked = self.reranker.rerank(query, hybrid, candidate_k=candidate_k)
        package = self.context_assembler.assemble(
            query=query,
            reranked_candidates=reranked,
            top_k=top_k,
            max_estimated_tokens=max_estimated_tokens,
            question_id=question_id,
        )
        return {
            "query": query.strip(),
            "hybrid_candidates": hybrid,
            "reranked_candidates": reranked,
            "context_package": package,
        }

    def generate(
        self, context_package: dict[str, Any], timeout_seconds: float = 60.0
    ) -> tuple[StructuredResearchAnswer, list[str], list[str]]:
        if self._closed:
            raise RuntimeError("LibraryEvidencePilotPipeline is closed.")
        return generate_structured_answer(context_package, timeout_seconds=timeout_seconds)

    def close(self) -> None:
        if self._closed:
            return
        self.reranker.close()
        self.retriever.close()
        self._closed = True
