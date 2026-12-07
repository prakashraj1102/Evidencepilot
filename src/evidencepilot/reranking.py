"""Reusable cross-encoder reranking for EvidencePilot."""
from __future__ import annotations

import math
from typing import Any


DEFAULT_MODEL = "cross-encoder/ms-marco-MiniLM-L6-v2"


class CrossEncoderReranker:
    """Load one cross-encoder and reuse it to rerank query/candidate pairs."""

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL,
        device: str = "auto",
        batch_size: int = 16,
    ) -> None:
        if batch_size < 1:
            raise ValueError("batch_size must be positive.")

        try:
            import torch
            from sentence_transformers import CrossEncoder
        except ImportError as exc:
            raise RuntimeError(
                "CrossEncoder reranking requires torch and sentence-transformers "
                "in the active EvidencePilot virtual environment."
            ) from exc

        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        elif device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is unavailable.")

        self.model_name = model_name
        self.device = device
        self.batch_size = batch_size
        self._closed = False

        print(
            f"Loading cross-encoder: {model_name} "
            f"(device={device}, batch_size={batch_size})"
        )
        self.model = CrossEncoder(model_name, device=device)

    def rerank(
        self,
        query: str,
        candidates: list[dict[str, Any]],
        candidate_k: int = 20,
    ) -> list[dict[str, Any]]:
        """Score query/passage pairs and return candidates in reranked order.

        The input candidates should contain authoritative full passage text and
        source metadata, as returned by EvidencePilot HybridRetriever.
        """
        if self._closed:
            raise RuntimeError("CrossEncoderReranker is closed.")
        if not isinstance(query, str) or not query.strip():
            raise ValueError("Query must be a non-empty string.")
        if candidate_k < 1:
            raise ValueError("candidate_k must be positive.")
        if not isinstance(candidates, list) or not candidates:
            raise ValueError("At least one retrieval candidate is required.")

        selected = candidates[:candidate_k]
        seen_ids: set[str] = set()
        pairs: list[tuple[str, str]] = []

        for index, item in enumerate(selected, start=1):
            if not isinstance(item, dict):
                raise ValueError(f"Candidate {index} is not an object.")
            chunk_id = item.get("chunk_id")
            text = item.get("text")
            if not isinstance(chunk_id, str) or not chunk_id:
                raise ValueError(f"Candidate {index} has an invalid chunk_id.")
            if chunk_id in seen_ids:
                raise ValueError(f"Duplicate candidate chunk_id: {chunk_id}")
            if not isinstance(text, str) or not text.strip():
                raise ValueError(f"Candidate {chunk_id} has no full passage text.")
            seen_ids.add(chunk_id)
            pairs.append((query.strip(), text))

        scores = self.model.predict(
            pairs,
            batch_size=self.batch_size,
            show_progress_bar=False,
        )

        score_values = [float(score) for score in scores]
        if len(score_values) != len(selected):
            raise RuntimeError(
                f"Cross-encoder returned {len(score_values)} scores "
                f"for {len(selected)} candidates."
            )
        if not all(math.isfinite(score) for score in score_values):
            raise ValueError("Cross-encoder produced a non-finite relevance score.")

        ranked: list[dict[str, Any]] = []
        for hybrid_rank, (candidate, score) in enumerate(
            zip(selected, score_values), start=1
        ):
            result = dict(candidate)
            result["hybrid_rank"] = int(candidate.get("rank", hybrid_rank))
            result["cross_encoder_score"] = score
            result["score_type"] = "raw_cross_encoder_logit_not_probability"
            ranked.append(result)

        # Stable deterministic tie-breaking: original hybrid rank, then chunk ID.
        ranked.sort(
            key=lambda item: (
                -float(item["cross_encoder_score"]),
                int(item["hybrid_rank"]),
                str(item["chunk_id"]),
            )
        )

        for reranker_rank, item in enumerate(ranked, start=1):
            item["reranker_rank"] = reranker_rank
            item["model_id"] = self.model_name

        return ranked

    def close(self) -> None:
        """Release the model reference. PyTorch manages underlying memory."""
        self.model = None
        self._closed = True

    def __enter__(self) -> "CrossEncoderReranker":
        if self._closed:
            raise RuntimeError("CrossEncoderReranker is closed.")
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.close()
