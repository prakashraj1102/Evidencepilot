"""Create or verify the optional baseline Qdrant collection for EvidencePilot.

This script may be run even when the local Qdrant directory already exists
for the uploaded research library. It only creates the baseline collection;
it never deletes or overwrites an existing collection.
"""
from __future__ import annotations

import json
import uuid
from pathlib import Path
from typing import Any

import numpy as np
from qdrant_client import QdrantClient, models
from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).resolve().parents[1]
CORPUS = ROOT / "data" / "baseline" / "indexable_chunks_reviewed.jsonl"
DB = ROOT / "data" / "qdrant_evidencepilot"
COLLECTION = "evidencepilot_research_v1"
MODEL = "sentence-transformers/all-MiniLM-L6-v2"
VECTOR_SIZE = 384


def load_corpus() -> list[dict[str, Any]]:
    if not CORPUS.is_file():
        raise FileNotFoundError(
            f"Baseline corpus not found: {CORPUS}\n"
            "Obtain an authorized copy and place it at this path."
        )

    rows: list[dict[str, Any]] = []
    with CORPUS.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON on line {line_number}: {exc}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"Expected a JSON object on line {line_number}.")
            rows.append(row)

    chunk_ids = [row.get("chunk_id") for row in rows]
    if not rows or any(not isinstance(value, str) or not value.strip() for value in chunk_ids):
        raise ValueError("Corpus is empty or contains a missing/invalid chunk_id.")
    if len(chunk_ids) != len(set(chunk_ids)):
        raise ValueError("Corpus contains duplicate chunk IDs.")
    if any(not isinstance(row.get("text"), str) or not row["text"].strip() for row in rows):
        raise ValueError("Corpus contains empty or invalid text.")
    return rows


def read_collection_chunk_ids(client: QdrantClient) -> set[str]:
    ids: set[str] = set()
    offset = None
    while True:
        points, offset = client.scroll(
            collection_name=COLLECTION,
            limit=256,
            offset=offset,
            with_payload=True,
            with_vectors=False,
        )
        for point in points:
            chunk_id = (point.payload or {}).get("chunk_id")
            if not isinstance(chunk_id, str) or not chunk_id.strip():
                raise RuntimeError(f"Qdrant point {point.id} has no valid chunk_id payload.")
            if chunk_id in ids:
                raise RuntimeError(f"Duplicate chunk_id in Qdrant collection: {chunk_id}")
            ids.add(chunk_id)
        if offset is None:
            break
    return ids


def verify_existing_collection(client: QdrantClient, expected_ids: set[str]) -> bool:
    """Return True if the existing collection exactly matches this corpus."""
    info = client.get_collection(COLLECTION)
    vector_config = info.config.params.vectors
    if isinstance(vector_config, dict) or int(vector_config.size) != VECTOR_SIZE:
        raise RuntimeError(
            f"Collection {COLLECTION} exists but does not use the expected "
            f"unnamed {VECTOR_SIZE}-dimension vector. No changes were made."
        )

    actual_ids = read_collection_chunk_ids(client)
    point_count = int(client.count(COLLECTION, exact=True).count)
    if point_count != len(actual_ids) or actual_ids != expected_ids:
        missing = sorted(expected_ids - actual_ids)
        extra = sorted(actual_ids - expected_ids)
        raise RuntimeError(
            f"Collection {COLLECTION} already exists but does not match the baseline corpus. "
            "It was left unchanged. "
            f"Missing IDs: {missing[:5]}; extra IDs: {extra[:5]}. "
            "Back up the Qdrant data and review the collection before making changes."
        )
    return True


def main() -> None:
    rows = load_corpus()
    expected_ids = {row["chunk_id"] for row in rows}
    print(f"Validated {len(rows)} baseline chunks.")

    DB.parent.mkdir(parents=True, exist_ok=True)
    client = QdrantClient(path=str(DB))
    created_collection = False
    try:
        if client.collection_exists(COLLECTION):
            verify_existing_collection(client, expected_ids)
            print(f"Already initialized: {len(rows)} baseline points verified.")
            print(f"Collection: {COLLECTION}")
            print(f"Database: {DB}")
            return

        print(f"Loading embedding model: {MODEL} (CPU)")
        model = SentenceTransformer(MODEL, device="cpu")
        vectors = model.encode(
            [row["text"] for row in rows],
            batch_size=32,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=True,
        )
        if vectors.shape != (len(rows), VECTOR_SIZE) or not np.isfinite(vectors).all():
            raise ValueError(f"Invalid embedding output: {vectors.shape}")

        client.create_collection(
            collection_name=COLLECTION,
            vectors_config=models.VectorParams(
                size=VECTOR_SIZE,
                distance=models.Distance.COSINE,
            ),
        )
        created_collection = True

        points = [
            models.PointStruct(
                id=str(uuid.uuid5(uuid.NAMESPACE_URL, row["chunk_id"])),
                vector=vector.tolist(),
                payload={"chunk_id": row["chunk_id"]},
            )
            for row, vector in zip(rows, vectors)
        ]
        client.upsert(collection_name=COLLECTION, points=points, wait=True)

        verify_existing_collection(client, expected_ids)
        print(f"SUCCESS: {len(rows)} baseline points indexed and verified.")
        print(f"Collection: {COLLECTION}")
        print(f"Database: {DB}")
    except Exception:
        # If this run created the collection but failed to finish, remove only
        # that new incomplete collection. Existing user-library data is untouched.
        if created_collection and client.collection_exists(COLLECTION):
            client.delete_collection(COLLECTION)
        raise
    finally:
        client.close()


if __name__ == "__main__":
    main()
