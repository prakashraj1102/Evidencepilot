"""Hybrid retrieval over the indexed, human-approved user research library.

The baseline collection and its corpus remain separate. This retriever discovers
latest completed M1.4 index runs, rebuilds BM25 from their JSONL snapshots,
validates the workspace's Qdrant chunk IDs, and fuses dense + lexical ranks.
"""
from __future__ import annotations

import hashlib
import json
import re
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Any, Callable

import numpy as np

from .document_registry import DocumentRegistry

DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_COLLECTION = "evidencepilot_user_library_v1"
DEFAULT_QDRANT_PATH = Path("data/qdrant_evidencepilot")
DEFAULT_RRF_K = 60
TOKEN_PATTERN = re.compile(r"[a-z0-9]+(?:[-'][a-z0-9]+)*", re.IGNORECASE)


class LibraryRetrievalError(RuntimeError):
    """Raised when the indexed user-library corpus cannot be safely searched."""


def tokenize(text: str) -> list[str]:
    return TOKEN_PATTERN.findall(str(text).lower())


def _read_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise LibraryRetrievalError(f"Could not read {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise LibraryRetrievalError(f"Expected a JSON object: {path}")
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
                    raise LibraryRetrievalError(
                        f"Invalid JSONL at {path}:{line_no}: {exc}"
                    ) from exc
                if not isinstance(row, dict):
                    raise LibraryRetrievalError(f"Expected object at {path}:{line_no}")
                rows.append(row)
    except OSError as exc:
        raise LibraryRetrievalError(f"Could not read {path}: {exc}") from exc
    return rows


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def library_index_signature(
    project_root: str | Path, workspace_id: str = "local_default"
) -> str:
    """Return a cache key that changes when completed index manifests change."""
    root = Path(project_root).expanduser().resolve()
    index_root = root / "data" / "workspaces" / workspace_id / "indexes"
    entries: list[str] = []
    if index_root.exists():
        for path in sorted(index_root.glob("*/*/index_manifest.json")):
            try:
                stat = path.stat()
                entries.append(f"{path.relative_to(root).as_posix()}:{stat.st_size}:{stat.st_mtime_ns}")
            except OSError:
                continue
    return hashlib.sha256("\n".join(entries).encode("utf-8")).hexdigest()


class LibraryHybridRetriever:
    """Dense + BM25 + RRF retrieval over all latest completed user-library indexes."""

    def __init__(
        self,
        project_root: str | Path,
        workspace_id: str = "local_default",
        qdrant_path: str | Path = DEFAULT_QDRANT_PATH,
        collection_name: str = DEFAULT_COLLECTION,
        model_name: str = DEFAULT_MODEL,
        device: str = "auto",
        rrf_k: int = DEFAULT_RRF_K,
        bm25_k1: float = 1.5,
        bm25_b: float = 0.75,
        model_loader: Callable[..., Any] | None = None,
        qdrant_client_factory: Callable[..., Any] | None = None,
        bm25_factory: Callable[..., Any] | None = None,
        qdrant_models: Any | None = None,
    ) -> None:
        if rrf_k < 1:
            raise ValueError("rrf_k must be positive.")
        self.project_root = Path(project_root).expanduser().resolve()
        self.workspace_id = workspace_id
        self.collection_name = collection_name
        self.rrf_k = rrf_k
        self._closed = False
        self.registry = DocumentRegistry(self.project_root, workspace_id=workspace_id)
        self.workspace_root = self.registry.workspace_root
        self.indexes_root = self.workspace_root / "indexes"
        self.database_path = self.registry.database_path
        self.corpus_path = self._build_active_corpus_snapshot()
        records = _read_jsonl(self.corpus_path)
        self.corpus_records: list[dict[str, Any]] = []
        self.corpus_by_id: dict[str, dict[str, Any]] = {}
        for line_no, row in enumerate(records, 1):
            chunk_id = row.get("chunk_id")
            text = row.get("text")
            if not isinstance(chunk_id, str) or not chunk_id.strip():
                raise LibraryRetrievalError(f"Invalid chunk_id in active corpus row {line_no}.")
            if chunk_id in self.corpus_by_id:
                raise LibraryRetrievalError(f"Duplicate chunk_id across active indexes: {chunk_id}")
            if not isinstance(text, str) or not text.strip():
                raise LibraryRetrievalError(f"Empty text in active corpus chunk {chunk_id}.")
            self.corpus_by_id[chunk_id] = row
            self.corpus_records.append(row)
        if not self.corpus_records:
            raise LibraryRetrievalError(
                "No approved, completed user-library index runs were found. Index a document first."
            )

        tokenized = [tokenize(row["text"]) for row in self.corpus_records]
        if any(not tokens for tokens in tokenized):
            raise LibraryRetrievalError("At least one active chunk contains no BM25 tokens.")
        if bm25_factory is None:
            try:
                from rank_bm25 import BM25Okapi
            except ImportError as exc:
                raise RuntimeError("Install rank-bm25 in the EvidencePilot environment.") from exc
            bm25_factory = BM25Okapi
        self.bm25 = bm25_factory(tokenized, k1=bm25_k1, b=bm25_b)

        try:
            import torch
        except ImportError as exc:
            raise RuntimeError("PyTorch is required for embedding-model device selection.") from exc
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        elif device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested, but PyTorch CUDA is unavailable.")
        self.device = device
        if model_loader is None:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as exc:
                raise RuntimeError("Install sentence-transformers in the EvidencePilot environment.") from exc
            loader = SentenceTransformer
        else:
            loader = model_loader
        self.embedding_model = loader(model_name, device=device)
        self.embedding_dimension = int(
            self.embedding_model.get_embedding_dimension()
            if hasattr(self.embedding_model, "get_embedding_dimension")
            else self.embedding_model.get_sentence_embedding_dimension()
        )

        raw_qdrant_path = Path(qdrant_path)
        self.qdrant_path = (
            raw_qdrant_path.resolve()
            if raw_qdrant_path.is_absolute()
            else (self.project_root / raw_qdrant_path).resolve()
        )
        if not self.qdrant_path.is_dir():
            raise FileNotFoundError(f"Qdrant storage directory not found: {self.qdrant_path}")
        if qdrant_client_factory is None or qdrant_models is None:
            try:
                from qdrant_client import QdrantClient as _QdrantClient, models as _qdrant_models
            except ImportError as exc:
                raise RuntimeError("Install qdrant-client in the EvidencePilot environment.") from exc
            factory = qdrant_client_factory or _QdrantClient
            self.qdrant_models = qdrant_models or _qdrant_models
        else:
            factory = qdrant_client_factory
            self.qdrant_models = qdrant_models
        self.qdrant = factory(path=str(self.qdrant_path))
        try:
            self._validate_qdrant_index()
        except Exception:
            self.qdrant.close()
            self._closed = True
            raise

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.database_path, timeout=30)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        connection.execute("PRAGMA busy_timeout = 30000")
        return connection

    def _build_active_corpus_snapshot(self) -> Path:
        """Load latest completed run per document and aggregate its approved corpus."""
        if not self.database_path.is_file():
            raise LibraryRetrievalError("Document registry database does not exist.")
        with closing(self._connect()) as connection:
            rows = connection.execute(
                """SELECT * FROM document_index_runs
                   WHERE workspace_id = ? AND status = 'completed' AND qdrant_collection = ?
                   ORDER BY started_at_utc DESC""",
                (self.workspace_id, self.collection_name),
            ).fetchall()
        latest: dict[str, dict[str, Any]] = {}
        for row in rows:
            item = dict(row)
            latest.setdefault(str(item["document_id"]), item)
        if not latest:
            raise LibraryRetrievalError(
                f"No completed index runs found for collection {self.collection_name}."
            )

        docs = {str(row["document_id"]): row for row in self.registry.list_documents(limit=5000)}
        aggregated: list[dict[str, Any]] = []
        index_sources: list[dict[str, Any]] = []
        for document_id, run in sorted(latest.items()):
            document = docs.get(document_id)
            if document is None:
                raise LibraryRetrievalError(f"Indexed document {document_id} is absent from the registry.")
            if document.get("source_sha256") != run.get("source_sha256"):
                raise LibraryRetrievalError(f"Source hash differs between registry and index run for {document_id}.")
            if not self.registry.verify_original(document_id):
                raise LibraryRetrievalError(f"Original PDF integrity check failed for {document_id}.")

            output_dir = (self.project_root / str(run["output_relpath"])).resolve()
            if not output_dir.is_relative_to(self.indexes_root.resolve()):
                raise LibraryRetrievalError("Index run output path escapes the workspace indexes folder.")
            manifest_path = output_dir / "index_manifest.json"
            manifest = _read_json(manifest_path)
            expected = {
                "index_run_id": run["index_run_id"],
                "workspace_id": self.workspace_id,
                "document_id": document_id,
                "source_sha256": run["source_sha256"],
                "qdrant_collection": self.collection_name,
                "status": "completed",
            }
            for key, value in expected.items():
                if manifest.get(key) != value:
                    raise LibraryRetrievalError(f"Index manifest {key} mismatch for document {document_id}.")
            if int(manifest.get("approved_chunk_count", -1)) != int(run.get("approved_chunk_count") or -2):
                raise LibraryRetrievalError(f"Index manifest approved chunk count mismatch for {document_id}.")
            if int(manifest.get("qdrant_point_count_for_document", -1)) != int(run.get("qdrant_point_count_for_document") or -2):
                raise LibraryRetrievalError(f"Index manifest Qdrant point count mismatch for {document_id}.")

            corpus_relpath = str(run.get("bm25_corpus_relpath") or manifest.get("bm25_corpus_relpath") or "")
            corpus_path = (self.project_root / corpus_relpath).resolve()
            if not corpus_path.is_relative_to(self.indexes_root.resolve()) or not corpus_path.is_file():
                raise LibraryRetrievalError(f"BM25 corpus snapshot is missing or outside indexes: {corpus_relpath}")

            report_relpath = str(manifest.get("report_relpath") or "")
            report_path = (self.project_root / report_relpath).resolve()
            if not report_path.is_relative_to(self.indexes_root.resolve()) or not report_path.is_file():
                raise LibraryRetrievalError(f"Indexing report is missing or outside indexes for {document_id}.")
            indexing_report = _read_json(report_path)
            if indexing_report.get("index_run_id") != run["index_run_id"]:
                raise LibraryRetrievalError(f"Indexing report run ID mismatch for document {document_id}.")
            if indexing_report.get("status") != "PASS_INDEXED_APPROVED_RESEARCH_DOCUMENT":
                raise LibraryRetrievalError(f"Indexing report does not record a successful index for {document_id}.")
            if indexing_report.get("bm25_corpus_sha256") != _sha256(corpus_path):
                raise LibraryRetrievalError(f"BM25 corpus snapshot hash verification failed for {document_id}.")

            tokens_relpath = str(run.get("bm25_tokens_relpath") or manifest.get("bm25_tokens_relpath") or "")
            tokens_path = (self.project_root / tokens_relpath).resolve()
            if not tokens_path.is_relative_to(self.indexes_root.resolve()) or not tokens_path.is_file():
                raise LibraryRetrievalError(f"BM25 token snapshot is missing or outside indexes for {document_id}.")
            if indexing_report.get("bm25_tokens_sha256") != _sha256(tokens_path):
                raise LibraryRetrievalError(f"BM25 token snapshot hash verification failed for {document_id}.")

            rows_for_doc = _read_jsonl(corpus_path)
            if len(rows_for_doc) != int(run.get("approved_chunk_count") or -1):
                raise LibraryRetrievalError(f"BM25 snapshot count mismatch for document {document_id}.")
            for row in rows_for_doc:
                if row.get("document_id") != document_id or row.get("source_sha256") != run["source_sha256"]:
                    raise LibraryRetrievalError(f"BM25 snapshot provenance mismatch for document {document_id}.")
                if not isinstance(row.get("page_start"), int) or not isinstance(row.get("page_end"), int):
                    raise LibraryRetrievalError(f"Chunk {row.get('chunk_id')} has invalid page provenance.")
                aggregated.append(row)
            index_sources.append({
                "document_id": document_id,
                "index_run_id": run["index_run_id"],
                "source_sha256": run["source_sha256"],
                "approved_chunk_count": len(rows_for_doc),
                "bm25_corpus_relpath": corpus_relpath,
            })

        cache_dir = self.workspace_root / "retrieval_cache"
        cache_dir.mkdir(parents=True, exist_ok=True)
        snapshot_path = cache_dir / "library_corpus.jsonl"
        temp_path = snapshot_path.with_suffix(".jsonl.tmp")
        with temp_path.open("w", encoding="utf-8") as handle:
            for row in aggregated:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        temp_path.replace(snapshot_path)
        snapshot_manifest = {
            "schema_version": "1.0",
            "workspace_id": self.workspace_id,
            "collection": self.collection_name,
            "chunk_count": len(aggregated),
            "documents": index_sources,
            "corpus_sha256": _sha256(snapshot_path),
        }
        manifest_path = cache_dir / "library_corpus_manifest.json"
        manifest_tmp = manifest_path.with_suffix(".json.tmp")
        manifest_tmp.write_text(json.dumps(snapshot_manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        manifest_tmp.replace(manifest_path)
        return snapshot_path

    def _workspace_filter(self):
        return self.qdrant_models.Filter(
            must=[
                self.qdrant_models.FieldCondition(
                    key="workspace_id",
                    match=self.qdrant_models.MatchValue(value=self.workspace_id),
                )
            ]
        )

    def _validate_qdrant_index(self) -> None:
        if not self.qdrant.collection_exists(self.collection_name):
            raise LibraryRetrievalError(f"Qdrant collection not found: {self.collection_name}")
        info = self.qdrant.get_collection(self.collection_name)
        vectors = info.config.params.vectors
        if isinstance(vectors, dict):
            raise LibraryRetrievalError("Expected an unnamed/default Qdrant vector configuration.")
        if int(vectors.size) != self.embedding_dimension:
            raise LibraryRetrievalError(
                f"Collection dimension {vectors.size} differs from embedding model dimension {self.embedding_dimension}."
            )

        actual_ids: set[str] = set()
        offset = None
        workspace_filter = self._workspace_filter()
        while True:
            points, offset = self.qdrant.scroll(
                collection_name=self.collection_name,
                scroll_filter=workspace_filter,
                limit=256,
                offset=offset,
                with_payload=True,
                with_vectors=False,
            )
            for point in points:
                payload = point.payload or {}
                chunk_id = str(payload.get("chunk_id") or "")
                if not chunk_id:
                    raise LibraryRetrievalError(f"Qdrant point {point.id} has no chunk_id.")
                if chunk_id in actual_ids:
                    raise LibraryRetrievalError(f"Duplicate Qdrant chunk ID: {chunk_id}")
                source = self.corpus_by_id.get(chunk_id)
                if source is None:
                    raise LibraryRetrievalError(f"Qdrant contains an unexpected chunk ID: {chunk_id}")
                for field in ("document_id", "source_sha256", "text", "page_start", "page_end"):
                    if payload.get(field) != source.get(field):
                        raise LibraryRetrievalError(
                            f"Qdrant payload {field} mismatch for chunk {chunk_id}."
                        )
                if payload.get("workspace_id") != self.workspace_id:
                    raise LibraryRetrievalError(f"Qdrant point {chunk_id} has an unexpected workspace ID.")
                actual_ids.add(chunk_id)
            if offset is None:
                break
        expected_ids = set(self.corpus_by_id)
        if actual_ids != expected_ids:
            missing = sorted(expected_ids - actual_ids)
            unexpected = sorted(actual_ids - expected_ids)
            raise LibraryRetrievalError(
                "Active JSONL corpus and workspace Qdrant points differ. "
                f"Missing in Qdrant: {missing[:8]}; unexpected in Qdrant: {unexpected[:8]}"
            )
        self.indexed_count = len(actual_ids)

    def _dense_search(self, query: str, candidate_k: int) -> list[dict[str, Any]]:
        vector = self.embedding_model.encode(
            [query], normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False
        )
        if not isinstance(vector, np.ndarray) or vector.shape != (1, self.embedding_dimension) or not np.isfinite(vector).all():
            raise LibraryRetrievalError(f"Invalid query embedding shape/values: {getattr(vector, 'shape', None)}")
        response = self.qdrant.query_points(
            collection_name=self.collection_name,
            query=vector[0].astype(float).tolist(),
            query_filter=self._workspace_filter(),
            limit=min(candidate_k, len(self.corpus_records)),
            with_payload=True,
        )
        ranked: list[dict[str, Any]] = []
        seen: set[str] = set()
        for rank, point in enumerate(response.points, 1):
            payload = point.payload or {}
            chunk_id = str(payload.get("chunk_id") or "")
            if not chunk_id or chunk_id not in self.corpus_by_id:
                raise LibraryRetrievalError(f"Dense result references an unknown chunk ID: {chunk_id!r}")
            if chunk_id in seen:
                raise LibraryRetrievalError(f"Duplicate dense retrieval result: {chunk_id}")
            seen.add(chunk_id)
            source = self.corpus_by_id[chunk_id]
            ranked.append({
                "rank": rank,
                "chunk_id": chunk_id,
                "score": float(point.score),
                "page_start": source["page_start"],
                "page_end": source["page_end"],
                "section_title": source.get("section_title"),
                "text_preview": str(source["text"])[:350],
            })
        if not ranked:
            raise LibraryRetrievalError("Dense search returned no user-library results.")
        return ranked

    def _bm25_search(self, query: str, candidate_k: int) -> list[dict[str, Any]]:
        tokens = tokenize(query)
        if not tokens:
            raise ValueError("Query contains no searchable terms for BM25.")
        scores = self.bm25.get_scores(tokens)
        if len(scores) != len(self.corpus_records):
            raise LibraryRetrievalError("BM25 score count differs from active corpus size.")
        order = sorted(
            range(len(self.corpus_records)),
            key=lambda index: (-float(scores[index]), str(self.corpus_records[index]["chunk_id"])),
        )[: min(candidate_k, len(self.corpus_records))]
        output: list[dict[str, Any]] = []
        for rank, index in enumerate(order, 1):
            row = self.corpus_records[index]
            output.append({
                "rank": rank,
                "chunk_id": str(row["chunk_id"]),
                "score": float(scores[index]),
                "page_start": row["page_start"],
                "page_end": row["page_end"],
                "section_title": row.get("section_title"),
                "text_preview": str(row["text"])[:350],
            })
        return output

    def _fuse(self, dense: list[dict[str, Any]], lexical: list[dict[str, Any]]) -> list[dict[str, Any]]:
        fused: dict[str, dict[str, Any]] = {}
        for method, rows in (("dense", dense), ("bm25", lexical)):
            for item in rows:
                chunk_id = item["chunk_id"]
                row = fused.setdefault(chunk_id, {
                    "chunk_id": chunk_id, "rrf_score": 0.0,
                    "dense_rank": None, "bm25_rank": None,
                    "dense_score": None, "bm25_score": None,
                })
                row[f"{method}_rank"] = int(item["rank"])
                row[f"{method}_score"] = float(item["score"])
                row["rrf_score"] += 1.0 / (self.rrf_k + int(item["rank"]))
        ranked = sorted(fused.values(), key=lambda row: (-float(row["rrf_score"]), str(row["chunk_id"])))
        output: list[dict[str, Any]] = []
        for rank, item in enumerate(ranked, 1):
            source = self.corpus_by_id[item["chunk_id"]]
            candidate = dict(source)
            candidate.update(item)
            candidate["rank"] = rank
            output.append(candidate)
        return output

    def retrieve(self, query: str, candidate_k: int = 20) -> list[dict[str, Any]]:
        if self._closed:
            raise RuntimeError("LibraryHybridRetriever is closed.")
        if not isinstance(query, str) or not query.strip():
            raise ValueError("Query must be a non-empty string.")
        if candidate_k < 1:
            raise ValueError("candidate_k must be positive.")
        dense = self._dense_search(query.strip(), candidate_k)
        lexical = self._bm25_search(query.strip(), candidate_k)
        return self._fuse(dense, lexical)[:candidate_k]

    def close(self) -> None:
        if not self._closed:
            self.qdrant.close()
            self.embedding_model = None
            self._closed = True

    def __enter__(self):
        if self._closed:
            raise RuntimeError("LibraryHybridRetriever is closed.")
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()
