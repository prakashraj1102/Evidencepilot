"""Auditable embedding and Qdrant indexing for human-approved research PDFs.

This service consumes only finalized review snapshots. It preserves the original
PDF, extraction/preparation/review files, and the existing baseline collection.
BM25 source/token snapshots are persisted as JSONL; BM25Okapi is rebuilt in
memory by the retrieval service rather than serialized with unsafe pickle.
"""
from __future__ import annotations

import hashlib
import json
import re
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import numpy as np

from evidencepilot.document_registry import DocumentRegistry, RegistryIntegrityError

DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_QDRANT_PATH = Path("data/qdrant_evidencepilot")
DEFAULT_COLLECTION = "evidencepilot_user_library_v1"
DEFAULT_BATCH_SIZE = 32
UUID_NAMESPACE = uuid.UUID("05fd87e5-0d9e-4e8e-b6df-9d14ffce0037")
TOKEN_PATTERN = re.compile(r"[a-z0-9]+(?:[-'][a-z0-9]+)*", re.IGNORECASE)


class IndexingError(RuntimeError):
    """Raised when an approved document cannot safely be indexed."""


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _canonical(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _read_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise IndexingError(f"Could not read JSON file {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise IndexingError(f"Expected a JSON object in {path}.")
    return value


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    try:
        with path.open("r", encoding="utf-8") as handle:
            for line_no, line in enumerate(handle, 1):
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise IndexingError(
                        f"Invalid JSONL in {path.name}, line {line_no}: {exc}"
                    ) from exc
                if not isinstance(row, dict):
                    raise IndexingError(
                        f"Expected a JSON object in {path.name}, line {line_no}."
                    )
                rows.append(row)
    except OSError as exc:
        raise IndexingError(f"Could not read JSONL file {path}: {exc}") from exc
    return rows


def _write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        handle.flush()
    temporary.replace(path)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def tokenize_bm25(text: str) -> list[str]:
    """Keep exactly the lexical token pattern used by EvidencePilot retrieval."""
    return TOKEN_PATTERN.findall(text.lower())


def point_uuid(workspace_id: str, document_id: str, chunk_id: str) -> str:
    return str(uuid.uuid5(UUID_NAMESPACE, f"{workspace_id}:{document_id}:{chunk_id}"))


def _point_payload(row: dict[str, Any], workspace_id: str, review_run_id: str) -> dict[str, Any]:
    keys = (
        "chunk_id", "document_id", "document_title", "source_filename",
        "source_stored_filename", "source_sha256", "text", "token_count_exact",
        "tokenizer_model", "token_limit", "page_start", "page_end",
        "section_path", "section_title", "content_types", "original_record_id",
        "original_chunk_id_local", "split_part_index", "split_part_count",
        "generated_kind", "short_chunk_warning", "human_review", "automatic_review",
    )
    payload = {key: row[key] for key in keys if key in row and row[key] is not None}
    review_metadata = row.get("automatic_review") or row.get("human_review") or {}
    payload.update({
        "workspace_id": workspace_id,
        "review_run_id": review_run_id,
        "review_mode": "automatic" if row.get("automatic_review") else "human",
        "automatic_review_policy_id": review_metadata.get("policy_id"),
        "physical_page_reference": {
            "page_start": row.get("page_start"),
            "page_end": row.get("page_end"),
        },
    })
    return payload


class DocumentIndexingService:
    """Validate, embed and index one finalized review snapshot.

    `index_document(..., apply=False)` performs provenance/tokenizer validation
    only. Set `apply=True` to create embeddings and write to the dedicated user
    library Qdrant collection.
    """

    def __init__(
        self,
        project_root: str | Path,
        workspace_id: str = "local_default",
        model_name: str = DEFAULT_MODEL,
        qdrant_path: str | Path = DEFAULT_QDRANT_PATH,
        collection_name: str = DEFAULT_COLLECTION,
        device: str = "auto",
        model_loader: Callable[..., Any] | None = None,
        qdrant_client_factory: Callable[..., Any] | None = None,
        qdrant_models: Any | None = None,
    ) -> None:
        self.project_root = Path(project_root).expanduser().resolve()
        self.workspace_id = workspace_id
        self.model_name = model_name
        self.qdrant_path = (self.project_root / Path(qdrant_path)).resolve() if not Path(qdrant_path).is_absolute() else Path(qdrant_path).resolve()
        self.collection_name = collection_name
        self.device = device
        self.model_loader = model_loader
        self.qdrant_client_factory = qdrant_client_factory
        self.qdrant_models = qdrant_models
        self.registry = DocumentRegistry(project_root=self.project_root, workspace_id=workspace_id)
        self.workspace_root = self.registry.workspace_root
        self.reviews_root = self.workspace_root / "reviews"
        self.indexes_root = self.workspace_root / "indexes"
        self.database_path = self.registry.database_path
        self._initialize_schema()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.database_path, timeout=30)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        connection.execute("PRAGMA busy_timeout = 30000")
        return connection

    @contextmanager
    def _connection(self):
        connection = self._connect()
        try:
            yield connection
            connection.commit()
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()

    def _initialize_schema(self) -> None:
        with self._connection() as connection:
            connection.execute("PRAGMA journal_mode = WAL")
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS document_index_runs (
                    index_run_id TEXT PRIMARY KEY,
                    workspace_id TEXT NOT NULL,
                    document_id TEXT NOT NULL,
                    source_sha256 TEXT NOT NULL CHECK(length(source_sha256) = 64),
                    review_run_id TEXT NOT NULL,
                    status TEXT NOT NULL CHECK(status IN ('running','completed','failed')),
                    embedding_model TEXT NOT NULL,
                    embedding_dimension INTEGER,
                    qdrant_collection TEXT NOT NULL,
                    qdrant_path TEXT NOT NULL,
                    approved_chunk_count INTEGER,
                    qdrant_point_count_for_document INTEGER,
                    bm25_corpus_relpath TEXT,
                    bm25_tokens_relpath TEXT,
                    output_relpath TEXT NOT NULL,
                    started_at_utc TEXT NOT NULL,
                    completed_at_utc TEXT,
                    error_type TEXT,
                    error_message TEXT,
                    FOREIGN KEY(workspace_id, document_id)
                        REFERENCES documents(workspace_id, document_id) ON DELETE RESTRICT,
                    FOREIGN KEY(review_run_id)
                        REFERENCES document_chunk_review_snapshots(review_run_id) ON DELETE RESTRICT
                );
                CREATE INDEX IF NOT EXISTS idx_document_index_runs_document
                    ON document_index_runs(workspace_id, document_id, started_at_utc DESC);
                """
            )

    def _resolve_workspace_path(self, relpath: str, expected_root: Path) -> Path:
        path = (self.project_root / relpath).resolve()
        allowed = expected_root.resolve()
        if not path.is_relative_to(allowed):
            raise IndexingError(f"Registered path escapes its expected workspace directory: {relpath}")
        if not path.is_file():
            raise IndexingError(f"Expected file does not exist: {path}")
        return path

    def _get_document(self, document_id: str) -> dict[str, Any]:
        records = [r for r in self.registry.list_documents(limit=5000) if r["document_id"] == document_id]
        if not records:
            raise KeyError(f"Document not found in workspace {self.workspace_id}: {document_id}")
        return records[0]

    def _load_review_snapshot(
        self, document_id: str, review_run_id: str | None = None
    ) -> dict[str, Any]:
        document = self._get_document(document_id)
        with self._connection() as connection:
            if review_run_id:
                row = connection.execute(
                    "SELECT * FROM document_chunk_review_snapshots "
                    "WHERE workspace_id=? AND document_id=? AND review_run_id=?",
                    (self.workspace_id, document_id, review_run_id),
                ).fetchone()
            else:
                row = connection.execute(
                    "SELECT * FROM document_chunk_review_snapshots "
                    "WHERE workspace_id=? AND document_id=? AND status='completed' "
                    "ORDER BY completed_at_utc DESC LIMIT 1",
                    (self.workspace_id, document_id),
                ).fetchone()
            if row is None:
                raise IndexingError("No finalized review snapshot was found for this document.")
            snapshot = dict(row)
            prep_row = connection.execute(
                "SELECT * FROM document_preparation_runs WHERE workspace_id=? AND document_id=? AND preparation_run_id=?",
                (self.workspace_id, document_id, snapshot["preparation_run_id"]),
            ).fetchone()
        if snapshot["status"] != "completed":
            raise IndexingError(
                f"Review snapshot {snapshot['review_run_id']} is not active (status={snapshot['status']})."
            )
        if prep_row is None or prep_row["status"] not in {"completed", "completed_with_warnings"}:
            raise IndexingError("The review snapshot does not reference a successful preparation run.")
        preparation = dict(prep_row)
        review_dir = self._resolve_workspace_path(snapshot["output_relpath"] + "/review_manifest.json", self.reviews_root)
        manifest = _read_json(review_dir)
        review_mode = str(manifest.get("review_mode") or "human")
        review_complete = (
            manifest.get("human_review_complete") is True
            if review_mode == "human"
            else manifest.get("automatic_review_complete") is True
        )
        if manifest.get("status") != "completed" or review_mode not in {"human", "automatic"} or not review_complete:
            raise IndexingError("Review manifest is not a completed, recognized human or automatic review.")
        if review_mode == "automatic" and not manifest.get("automatic_review_policy_id"):
            raise IndexingError("Automatic review manifest is missing its quality-policy identifier.")
        if manifest.get("approved_chunks_are_only_embedding_eligible_records") is not True:
            raise IndexingError("Review manifest does not certify the approved-only indexing policy.")
        identity = {
            "workspace_id": self.workspace_id,
            "document_id": document_id,
            "source_sha256": document["source_sha256"],
            "preparation_run_id": snapshot["preparation_run_id"],
            "review_run_id": snapshot["review_run_id"],
        }
        for key, expected in identity.items():
            if manifest.get(key) != expected:
                raise IndexingError(f"Review manifest {key} does not match the registry/review snapshot.")
        if snapshot["source_sha256"] != document["source_sha256"]:
            raise IndexingError("Review snapshot source SHA-256 differs from the registered document.")
        if preparation.get("document_id") != document_id or preparation.get("source_sha256") != document["source_sha256"]:
            raise IndexingError("Preparation run identity/hash differs from the registered document.")
        outputs = manifest.get("outputs") or {}
        approved_rel = outputs.get("approved_chunks_jsonl")
        quarantined_rel = outputs.get("quarantined_chunks_jsonl")
        prep_quarantine_rel = outputs.get("preparation_quarantined_chunks_jsonl")
        if not approved_rel or not quarantined_rel or not prep_quarantine_rel:
            raise IndexingError("Review manifest is missing required output paths.")
        approved_path = self._resolve_workspace_path(approved_rel, self.reviews_root)
        quarantined_path = self._resolve_workspace_path(quarantined_rel, self.reviews_root)
        prep_quarantine_path = self._resolve_workspace_path(prep_quarantine_rel, self.reviews_root)
        approved_rows = _read_jsonl(approved_path)
        quarantined_rows = _read_jsonl(quarantined_path)
        prep_quarantined_rows = _read_jsonl(prep_quarantine_path)
        if len(approved_rows) != int(manifest.get("approved_chunk_count", -1)):
            raise IndexingError("Approved JSONL count differs from the review manifest.")
        if len(quarantined_rows) != int(manifest.get("quarantined_chunk_count", -1)):
            raise IndexingError("Quarantined JSONL count differs from the review manifest.")
        if len(approved_rows) + len(quarantined_rows) != int(manifest.get("prepared_candidate_count", -1)):
            raise IndexingError("Approved and quarantined counts do not cover all prepared candidates.")
        if len(prep_quarantined_rows) != int(manifest.get("preparation_stage_quarantined_chunk_count", -1)):
            raise IndexingError("Preparation-stage quarantine count differs from the review manifest.")
        if snapshot["approved_chunk_count"] != len(approved_rows) or snapshot["quarantined_chunk_count"] != len(quarantined_rows):
            raise IndexingError("SQLite review snapshot counts do not match the finalized JSONL files.")

        preparation_output = self._resolve_workspace_path(preparation["indexable_jsonl_relpath"], self.workspace_root)
        metadata_path = self._resolve_workspace_path(preparation["metadata_json_relpath"], self.workspace_root)
        prepared_rows = _read_jsonl(preparation_output)
        metadata = _read_json(metadata_path)
        if metadata.get("document_id") != document_id or metadata.get("source_sha256") != document["source_sha256"]:
            raise IndexingError("Preparation metadata document/hash does not match the registry.")
        if int(metadata.get("source_page_count", -1)) != int(document["page_count"]):
            raise IndexingError("Preparation metadata page count differs from the registered PDF.")
        prepared_by_id = {str(row.get("chunk_id")): row for row in prepared_rows}
        if len(prepared_by_id) != len(prepared_rows):
            raise IndexingError("Preparation output contains duplicate chunk IDs.")
        approved_ids: set[str] = set()
        for row in approved_rows:
            chunk_id = str(row.get("chunk_id") or "")
            if not chunk_id or chunk_id in approved_ids:
                raise IndexingError("Approved output contains a missing or duplicate chunk ID.")
            approved_ids.add(chunk_id)
            review_field = "automatic_review" if review_mode == "automatic" else "human_review"
            review = row.get(review_field) or {}
            if review.get("decision") != "approved" or not review.get("decision_id") or not review.get("reviewer"):
                raise IndexingError(f"Chunk {chunk_id} is not explicitly marked approved in its {review_mode} review metadata.")
            if review_mode == "automatic" and review.get("policy_id") != manifest.get("automatic_review_policy_id"):
                raise IndexingError(f"Chunk {chunk_id} has an automatic review policy mismatch.")
            original = prepared_by_id.get(chunk_id)
            if original is None:
                raise IndexingError(f"Approved chunk {chunk_id} is absent from preparation output.")
            candidate = dict(row)
            candidate.pop("human_review", None)
            candidate.pop("automatic_review", None)
            if _canonical(candidate) != _canonical(original):
                raise IndexingError(f"Approved chunk {chunk_id} differs from the prepared source record.")
            if row.get("document_id") != document_id or row.get("source_sha256") != document["source_sha256"]:
                raise IndexingError(f"Approved chunk {chunk_id} has mismatched document/hash provenance.")
        quarantined_ids: set[str] = set()
        for row in quarantined_rows:
            chunk_id = str(row.get("chunk_id") or "")
            review_field = "automatic_review" if review_mode == "automatic" else "human_review"
            review = row.get(review_field) or {}
            if not chunk_id or chunk_id in quarantined_ids or chunk_id in approved_ids:
                raise IndexingError("Quarantined output contains a missing, duplicate or overlapping chunk ID.")
            quarantined_ids.add(chunk_id)
            if review.get("decision") != "quarantined" or not review.get("decision_id") or not review.get("reviewer"):
                raise IndexingError("Quarantined output includes a chunk without a valid review quarantine decision.")
            if review_mode == "automatic" and review.get("policy_id") != manifest.get("automatic_review_policy_id"):
                raise IndexingError(f"Chunk {chunk_id} has an automatic review policy mismatch.")
            original = prepared_by_id.get(chunk_id)
            if original is None:
                raise IndexingError(f"Quarantined chunk {chunk_id} is absent from preparation output.")
            candidate = dict(row)
            candidate.pop("human_review", None)
            candidate.pop("automatic_review", None)
            candidate.pop("human_quarantine_reason", None)
            candidate.pop("automatic_quarantine_reason", None)
            if _canonical(candidate) != _canonical(original):
                raise IndexingError(f"Quarantined chunk {chunk_id} differs from the prepared source record.")
        if approved_ids | quarantined_ids != set(prepared_by_id):
            raise IndexingError("Approved and quarantined review outputs do not account for every prepared candidate.")

        # Verify the exact source file again immediately before index preparation.
        stored_pdf = (self.project_root / document["storage_relpath"]).resolve()
        if not stored_pdf.is_relative_to(self.registry.documents_dir.resolve()):
            raise RegistryIntegrityError("Registered PDF path escapes the workspace documents directory.")
        if not stored_pdf.is_file() or sha256_file(stored_pdf) != document["source_sha256"]:
            raise RegistryIntegrityError("Original PDF is missing or its SHA-256 no longer matches the registry.")

        return {
            "document": document,
            "snapshot": snapshot,
            "preparation": preparation,
            "manifest": manifest,
            "approved_rows": approved_rows,
            "quarantined_rows": quarantined_rows,
            "preparation_quarantined_rows": prep_quarantined_rows,
            "metadata": metadata,
            "approved_path": approved_path,
            "review_dir": review_dir.parent,
        }

    def _load_model(self):
        if self.model_loader:
            return self.model_loader(self.model_name, device=self._resolve_device())
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise IndexingError(
                "sentence-transformers is required. Activate .venv and install project requirements."
            ) from exc
        return SentenceTransformer(self.model_name, device=self._resolve_device())

    def _resolve_device(self) -> str:
        if self.device not in {"auto", "cpu", "cuda"}:
            raise ValueError("device must be auto, cpu or cuda.")
        if self.device == "cpu":
            return "cpu"
        try:
            import torch
        except ImportError:
            if self.device == "cuda":
                raise IndexingError("CUDA was requested but PyTorch is unavailable.")
            return "cpu"
        if self.device == "cuda":
            if not torch.cuda.is_available():
                raise IndexingError("CUDA was requested, but PyTorch CUDA is unavailable.")
            return "cuda"
        return "cuda" if torch.cuda.is_available() else "cpu"

    @staticmethod
    def _build_bm25_token_rows(bundle: dict[str, Any]) -> list[dict[str, Any]]:
        """Fail fast if any approved passage cannot enter the BM25 corpus."""
        token_rows: list[dict[str, Any]] = []
        for row in bundle["approved_rows"]:
            tokens = tokenize_bm25(str(row.get("text") or ""))
            if not tokens:
                raise IndexingError(
                    f"Approved chunk {row.get('chunk_id')} has no BM25 tokens. "
                    "Quarantine the passage through the review service before indexing."
                )
            token_rows.append({"chunk_id": row["chunk_id"], "tokens": tokens})
        return token_rows

    def _validate_with_model(self, bundle: dict[str, Any], model: Any) -> dict[str, Any]:
        rows = bundle["approved_rows"]
        if not rows:
            raise IndexingError("There are no approved chunks to index.")
        metadata = bundle["metadata"]
        expected_model = metadata.get("preprocessing_model")
        if expected_model and expected_model != self.model_name:
            raise IndexingError(
                f"Model mismatch: chunks were prepared with {expected_model}, requested {self.model_name}."
            )
        model_max = int(model.max_seq_length)
        target = int(metadata.get("target_tokens", 210))
        if target > model_max:
            raise IndexingError(f"Preparation target {target} exceeds model maximum {model_max}.")
        dimension = int(model.get_sentence_embedding_dimension())
        token_counts: list[int] = []
        page_refs: set[int] = set()
        for row in rows:
            text = str(row.get("text") or "")
            if not text.strip():
                raise IndexingError(f"Approved chunk {row.get('chunk_id')} contains blank text.")
            encoded = model.tokenizer.encode(text, add_special_tokens=True, truncation=False)
            actual = len(encoded)
            if actual != int(row.get("token_count_exact", -1)):
                raise IndexingError(
                    f"Stored token count for {row['chunk_id']} is {row.get('token_count_exact')}; actual count is {actual}."
                )
            if actual > target or actual > model_max:
                raise IndexingError(
                    f"Chunk {row['chunk_id']} has {actual} tokens; target/model maximum is {target}/{model_max}."
                )
            start = int(row.get("page_start", 0))
            end = int(row.get("page_end", 0))
            if start < 1 or end < start or end > int(metadata.get("source_page_count", end)):
                raise IndexingError(f"Invalid physical page range on chunk {row['chunk_id']}.")
            token_counts.append(actual)
            page_refs.update(range(start, end + 1))
        return {
            "approved_chunk_count": len(rows),
            "embedding_model": self.model_name,
            "embedding_dimension": dimension,
            "model_max_seq_length": model_max,
            "target_tokens": target,
            "token_min": min(token_counts),
            "token_max": max(token_counts),
            "token_mean": round(float(np.mean(token_counts)), 2),
            "pages_represented": sorted(page_refs),
        }

    def validate(self, document_id: str, review_run_id: str | None = None) -> dict[str, Any]:
        """Run source/review validation and exact tokenizer checks without writes."""
        bundle = self._load_review_snapshot(document_id, review_run_id)
        self._build_bm25_token_rows(bundle)
        model = self._load_model()
        stats = self._validate_with_model(bundle, model)
        return {
            "status": "validated_no_index_writes",
            "workspace_id": self.workspace_id,
            "document_id": document_id,
            "review_run_id": bundle["snapshot"]["review_run_id"],
            "source_filename": bundle["document"]["original_filename"],
            "approved_chunk_count": stats["approved_chunk_count"],
            "quarantined_chunk_count": len(bundle["quarantined_rows"]),
            "preparation_quarantined_chunk_count": len(bundle["preparation_quarantined_rows"]),
            "pre_index_validation": stats,
            "qdrant_collection": self.collection_name,
            "qdrant_path": str(self.qdrant_path),
            "no_embeddings_or_qdrant_writes_performed": True,
        }

    def _load_qdrant(self):
        if self.qdrant_client_factory and self.qdrant_models:
            return self.qdrant_client_factory(path=str(self.qdrant_path)), self.qdrant_models
        try:
            from qdrant_client import QdrantClient, models
        except ImportError as exc:
            raise IndexingError("qdrant-client is required. Install project requirements in .venv.") from exc
        factory = self.qdrant_client_factory or QdrantClient
        qmodels = self.qdrant_models or models
        self.qdrant_path.mkdir(parents=True, exist_ok=True)
        return factory(path=str(self.qdrant_path)), qmodels

    def _scroll_document_points(self, client: Any, limit: int = 256) -> list[Any]:
        points: list[Any] = []
        offset = None
        while True:
            batch, offset = client.scroll(
                collection_name=self.collection_name,
                limit=limit,
                offset=offset,
                with_payload=True,
                with_vectors=False,
            )
            points.extend(batch)
            if offset is None:
                break
        return points

    def index_document(
        self,
        document_id: str,
        review_run_id: str | None = None,
        *,
        apply: bool = False,
        batch_size: int = DEFAULT_BATCH_SIZE,
    ) -> dict[str, Any]:
        if batch_size < 1:
            raise ValueError("batch_size must be at least 1.")
        bundle = self._load_review_snapshot(document_id, review_run_id)
        token_rows = self._build_bm25_token_rows(bundle)
        model = self._load_model()
        stats = self._validate_with_model(bundle, model)
        if not apply:
            return {
                "status": "validated_no_index_writes",
                "workspace_id": self.workspace_id,
                "document_id": document_id,
                "review_run_id": bundle["snapshot"]["review_run_id"],
                "source_filename": bundle["document"]["original_filename"],
                "approved_chunk_count": stats["approved_chunk_count"],
                "quarantined_chunk_count": len(bundle["quarantined_rows"]),
                "preparation_quarantined_chunk_count": len(bundle["preparation_quarantined_rows"]),
                "pre_index_validation": stats,
                "qdrant_collection": self.collection_name,
                "qdrant_path": str(self.qdrant_path),
                "no_embeddings_or_qdrant_writes_performed": True,
            }

        # Build all embeddings before creating/updating the target Qdrant collection.
        rows = bundle["approved_rows"]
        texts = [str(row["text"]) for row in rows]
        vectors = model.encode(
            texts,
            batch_size=batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=True,
        )
        if not isinstance(vectors, np.ndarray):
            vectors = np.asarray(vectors)
        expected_shape = (len(rows), stats["embedding_dimension"])
        if vectors.shape != expected_shape:
            raise IndexingError(f"Embedding matrix shape {vectors.shape} does not match {expected_shape}.")
        if not np.isfinite(vectors).all():
            raise IndexingError("Embedding matrix contains non-finite values.")
        norms = np.linalg.norm(vectors, axis=1)
        if np.any(norms <= 0) or not np.allclose(norms, 1.0, atol=1e-3):
            raise IndexingError("Expected non-zero L2-normalized embeddings; norm validation failed.")

        # The BM25 token rows were validated before loading/encoding with the
        # embedding model. Reuse that exact tokenization for the persisted snapshot.
        try:
            from rank_bm25 import BM25Okapi
        except ImportError as exc:
            raise IndexingError("rank-bm25 is required to build the BM25 snapshot. Install project requirements.") from exc
        bm25 = BM25Okapi([item["tokens"] for item in token_rows], k1=1.5, b=0.75)
        bm25_smoke_query = tokenize_bm25(str(bundle["metadata"].get("document_title") or rows[0]["text"][:100]))
        bm25_scores = bm25.get_scores(bm25_smoke_query or token_rows[0]["tokens"][:5])
        if len(bm25_scores) != len(rows) or not np.isfinite(np.asarray(bm25_scores, dtype=float)).all():
            raise IndexingError("BM25 smoke test returned invalid score count or values.")

        index_run_id = "index_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ") + "_" + uuid.uuid4().hex[:8]
        output_dir = self.indexes_root / document_id / index_run_id
        output_dir.mkdir(parents=True, exist_ok=False)
        output_relpath = output_dir.relative_to(self.project_root).as_posix()
        bm25_corpus_path = output_dir / "bm25_corpus.jsonl"
        bm25_tokens_path = output_dir / "bm25_tokens.jsonl"
        _write_jsonl(bm25_corpus_path, rows)
        _write_jsonl(bm25_tokens_path, token_rows)
        started_at = _utc_now()
        with self._connection() as connection:
            connection.execute(
                """INSERT INTO document_index_runs (
                    index_run_id, workspace_id, document_id, source_sha256, review_run_id,
                    status, embedding_model, qdrant_collection, qdrant_path,
                    bm25_corpus_relpath, bm25_tokens_relpath, output_relpath, started_at_utc
                ) VALUES (?, ?, ?, ?, ?, 'running', ?, ?, ?, ?, ?, ?, ?)""",
                (
                    index_run_id, self.workspace_id, document_id, bundle["document"]["source_sha256"],
                    bundle["snapshot"]["review_run_id"], self.model_name, self.collection_name,
                    str(self.qdrant_path), bm25_corpus_path.relative_to(self.project_root).as_posix(),
                    bm25_tokens_path.relative_to(self.project_root).as_posix(), output_relpath, started_at,
                ),
            )

        report: dict[str, Any] = {
            "schema_version": "1.0",
            "index_run_id": index_run_id,
            "workspace_id": self.workspace_id,
            "document_id": document_id,
            "document_title": bundle["metadata"].get("document_title"),
            "source_filename": bundle["document"]["original_filename"],
            "source_sha256": bundle["document"]["source_sha256"],
            "review_run_id": bundle["snapshot"]["review_run_id"],
            "review_mode": bundle["manifest"].get("review_mode", "human"),
            "automatic_review_policy_id": bundle["manifest"].get("automatic_review_policy_id"),
            "preparation_run_id": bundle["snapshot"]["preparation_run_id"],
            "embedding_model": self.model_name,
            "embedding_dimension": stats["embedding_dimension"],
            "qdrant_collection": self.collection_name,
            "qdrant_path": str(self.qdrant_path),
            "approved_chunk_count": len(rows),
            "quarantined_chunk_count": len(bundle["quarantined_rows"]),
            "preparation_quarantined_chunk_count": len(bundle["preparation_quarantined_rows"]),
            "pre_index_validation": stats,
            "embedding_validation": {
                "shape": list(vectors.shape),
                "all_finite": True,
                "l2_normalized": True,
            },
            "bm25": {
                "implementation": "rank_bm25.BM25Okapi",
                "token_pattern": TOKEN_PATTERN.pattern,
                "k1": 1.5,
                "b": 0.75,
                "corpus_documents": len(rows),
                "tokenized_corpus_snapshot": bm25_tokens_path.relative_to(self.project_root).as_posix(),
                "rebuildable_corpus_snapshot": bm25_corpus_path.relative_to(self.project_root).as_posix(),
                "smoke_test_score_count": len(bm25_scores),
                "serialization_policy": "JSONL source/tokens only; BM25Okapi is rebuilt in memory, no pickle used",
            },
            "qdrant_before": None,
            "qdrant_after_for_document": None,
            "stale_points_removed": 0,
            "status": "started",
        }
        _write_json(output_dir / "indexing_report.json", report)
        client = None
        try:
            client, qmodels = self._load_qdrant()
            if client.collection_exists(self.collection_name):
                info = client.get_collection(self.collection_name)
                vector_config = info.config.params.vectors
                if isinstance(vector_config, dict):
                    raise IndexingError("Target Qdrant collection uses named vectors; expected one unnamed vector.")
                if int(vector_config.size) != stats["embedding_dimension"]:
                    raise IndexingError(
                        f"Target collection dimension {vector_config.size} does not match model dimension {stats['embedding_dimension']}."
                    )
                distance = getattr(vector_config, "distance", None)
                if distance is not None and str(distance).casefold() not in {"cosine", "distance.cosine"}:
                    raise IndexingError(f"Target collection distance must be cosine, found {distance!r}.")
            else:
                client.create_collection(
                    collection_name=self.collection_name,
                    vectors_config=qmodels.VectorParams(
                        size=stats["embedding_dimension"],
                        distance=qmodels.Distance.COSINE,
                    ),
                )

            existing_points = self._scroll_document_points(client)
            for point in existing_points:
                payload = point.payload or {}
                if not payload.get("workspace_id") or not payload.get("document_id") or not payload.get("chunk_id"):
                    raise IndexingError("The user-library collection contains a point with incomplete workspace/document/chunk metadata.")
            current_doc_points = [
                point for point in existing_points
                if (point.payload or {}).get("workspace_id") == self.workspace_id
                and (point.payload or {}).get("document_id") == document_id
            ]
            report["qdrant_before"] = len(current_doc_points)
            points = []
            for row, vector in zip(rows, vectors):
                points.append(qmodels.PointStruct(
                    id=point_uuid(self.workspace_id, document_id, str(row["chunk_id"])),
                    vector=np.asarray(vector, dtype=float).tolist(),
                    payload=_point_payload(row, self.workspace_id, bundle["snapshot"]["review_run_id"]),
                ))
            client.upsert(collection_name=self.collection_name, points=points, wait=True)

            expected_ids = {str(row["chunk_id"]) for row in rows}
            # Remove stale chunks for this document only, after successful upsert.
            refreshed = self._scroll_document_points(client)
            stale_point_ids = []
            for point in refreshed:
                payload = point.payload or {}
                if payload.get("workspace_id") == self.workspace_id and payload.get("document_id") == document_id:
                    if str(payload.get("chunk_id")) not in expected_ids:
                        stale_point_ids.append(point.id)
            if stale_point_ids:
                client.delete(
                    collection_name=self.collection_name,
                    points_selector=qmodels.PointIdsList(points=stale_point_ids),
                    wait=True,
                )
                report["stale_points_removed"] = len(stale_point_ids)

            verified = self._scroll_document_points(client)
            actual_doc_points = [
                point for point in verified
                if (point.payload or {}).get("workspace_id") == self.workspace_id
                and (point.payload or {}).get("document_id") == document_id
            ]
            actual_ids = {str((point.payload or {}).get("chunk_id")) for point in actual_doc_points}
            if actual_ids != expected_ids or len(actual_doc_points) != len(expected_ids):
                raise IndexingError(
                    f"Qdrant verification mismatch. Expected {len(expected_ids)} chunks, found {len(actual_doc_points)}."
                )
            report["qdrant_after_for_document"] = len(actual_doc_points)
            report["qdrant_point_ids_verified"] = True

            # Exercise the collection's actual dense-search path using the first
            # approved chunk vector. This is a technical smoke test, not a
            # relevance evaluation.
            dense_smoke = client.query_points(
                collection_name=self.collection_name,
                query=np.asarray(vectors[0], dtype=float).tolist(),
                limit=min(5, max(1, client.count(self.collection_name, exact=True).count)),
                with_payload=True,
            )
            if not dense_smoke.points:
                raise IndexingError("Qdrant dense-search smoke test returned no points after indexing.")
            report["dense_search_smoke_test"] = {
                "status": "PASS",
                "query_source": "embedding of first approved chunk",
                "result_count": len(dense_smoke.points),
                "top_result_chunk_id": (dense_smoke.points[0].payload or {}).get("chunk_id"),
                "note": "Technical search-path check only; not a retrieval relevance evaluation.",
            }
            report["bm25_corpus_sha256"] = sha256_file(bm25_corpus_path)
            report["bm25_tokens_sha256"] = sha256_file(bm25_tokens_path)
            report["completed_at_utc"] = _utc_now()
            report["status"] = "PASS_INDEXED_APPROVED_RESEARCH_DOCUMENT"
            report["limitations"] = [
                "The baseline collection evidencepilot_research_v1 was not modified.",
                ("The review snapshot was produced by a deterministic automatic quality policy; it is not human review or scientific validation." if bundle["manifest"].get("review_mode") == "automatic" else "The review snapshot contains human review decisions; this does not prove scientific correctness."),
                "Only chunks present in the finalized approved_chunks.jsonl were indexed.",
                "Quarantined review chunks and preparation-stage quarantined chunks were not embedded or indexed.",
                "BM25 source and token snapshots are persisted as JSONL; BM25Okapi is rebuilt in memory at retrieval startup.",
                "Retrieval relevance for this document has not yet been measured with a full relevance-labeled evaluation set; that is part of M2.",
            ]
            _write_json(output_dir / "indexing_report.json", report)
            manifest = {
                "schema_version": "1.0",
                "index_run_id": index_run_id,
                "workspace_id": self.workspace_id,
                "document_id": document_id,
                "source_sha256": bundle["document"]["source_sha256"],
                "review_run_id": bundle["snapshot"]["review_run_id"],
                "review_mode": bundle["manifest"].get("review_mode", "human"),
                "automatic_review_policy_id": bundle["manifest"].get("automatic_review_policy_id"),
                "qdrant_collection": self.collection_name,
                "qdrant_path": str(self.qdrant_path),
                "embedding_model": self.model_name,
                "embedding_dimension": stats["embedding_dimension"],
                "approved_chunk_count": len(rows),
                "qdrant_point_count_for_document": len(actual_doc_points),
                "bm25_corpus_relpath": bm25_corpus_path.relative_to(self.project_root).as_posix(),
                "bm25_tokens_relpath": bm25_tokens_path.relative_to(self.project_root).as_posix(),
                "report_relpath": (output_dir / "indexing_report.json").relative_to(self.project_root).as_posix(),
                "status": "completed",
                "completed_at_utc": report["completed_at_utc"],
            }
            _write_json(output_dir / "index_manifest.json", manifest)
            with self._connection() as connection:
                connection.execute(
                    """UPDATE document_index_runs SET status='completed', completed_at_utc=?,
                       embedding_dimension=?, approved_chunk_count=?, qdrant_point_count_for_document=?
                       WHERE index_run_id=? AND workspace_id=?""",
                    (
                        report["completed_at_utc"], stats["embedding_dimension"], len(rows),
                        len(actual_doc_points), index_run_id, self.workspace_id,
                    ),
                )
            current_status = bundle["document"]["status"]
            if current_status != "indexed":
                self.registry.update_status(
                    document_id,
                    "indexed",
                    details={"index_run_id": index_run_id, "collection": self.collection_name},
                )
            return {
                "status": report["status"],
                "index_run_id": index_run_id,
                "document_id": document_id,
                "review_run_id": bundle["snapshot"]["review_run_id"],
                "approved_chunk_count": len(rows),
                "qdrant_point_count_for_document": len(actual_doc_points),
                "stale_points_removed": report["stale_points_removed"],
                "collection": self.collection_name,
                "output_relpath": output_relpath,
                "report_path": str(output_dir / "indexing_report.json"),
                "manifest_path": str(output_dir / "index_manifest.json"),
            }
        except Exception as exc:
            report["status"] = "FAILED"
            report["error_type"] = type(exc).__name__
            report["error"] = str(exc)
            report["completed_at_utc"] = _utc_now()
            _write_json(output_dir / "indexing_report.json", report)
            with self._connection() as connection:
                connection.execute(
                    """UPDATE document_index_runs SET status='failed', completed_at_utc=?,
                       error_type=?, error_message=? WHERE index_run_id=? AND workspace_id=?""",
                    (report["completed_at_utc"], type(exc).__name__, str(exc), index_run_id, self.workspace_id),
                )
            raise
        finally:
            if client is not None:
                client.close()

    def list_index_runs(self, document_id: str | None = None) -> list[dict[str, Any]]:
        query = "SELECT * FROM document_index_runs WHERE workspace_id=?"
        params: list[Any] = [self.workspace_id]
        if document_id is not None:
            query += " AND document_id=?"
            params.append(document_id)
        query += " ORDER BY started_at_utc DESC"
        with self._connection() as connection:
            return [dict(row) for row in connection.execute(query, params).fetchall()]
