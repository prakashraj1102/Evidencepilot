import json
import uuid
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient, models

ROOT = Path(__file__).resolve().parents[1]
CORPUS = ROOT / "data/baseline/indexable_chunks_reviewed.jsonl"
DB = ROOT / "data/qdrant_evidencepilot"
COLLECTION = "evidencepilot_research_v1"
MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def main():
    if DB.exists():
        raise RuntimeError(f"Qdrant directory already exists: {DB}")

    with CORPUS.open(encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]

    ids = [row.get("chunk_id") for row in rows]

    if not rows or len(ids) != len(set(ids)):
        raise ValueError("Corpus is empty or contains duplicate chunk IDs.")

    if any(not isinstance(row.get("text"), str) or not row["text"].strip()
           for row in rows):
        raise ValueError("Corpus contains empty or invalid text.")

    print(f"Validated {len(rows)} baseline chunks.")

    model = SentenceTransformer(MODEL, device="cpu")
    vectors = model.encode(
        [row["text"] for row in rows],
        batch_size=32,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=True,
    )

    if vectors.shape != (len(rows), 384) or not np.isfinite(vectors).all():
        raise ValueError(f"Invalid embedding output: {vectors.shape}")

    client = QdrantClient(path=str(DB))

    try:
        client.create_collection(
            collection_name=COLLECTION,
            vectors_config=models.VectorParams(
                size=384,
                distance=models.Distance.COSINE,
            ),
        )

        points = []
        for row, vector in zip(rows, vectors):
            chunk_id = row["chunk_id"]
            points.append(models.PointStruct(
                id=str(uuid.uuid5(uuid.NAMESPACE_URL, chunk_id)),
                vector=vector.tolist(),
                payload={"chunk_id": chunk_id},
            ))

        client.upsert(
            collection_name=COLLECTION,
            points=points,
            wait=True,
        )

        count = client.count(COLLECTION, exact=True).count
        if count != len(rows):
            raise RuntimeError(f"Expected {len(rows)} points, found {count}")

        print(f"SUCCESS: {count} baseline points indexed.")
        print(f"Collection: {COLLECTION}")
        print(f"Database: {DB}")

    finally:
        client.close()


if __name__ == "__main__":
    main()
