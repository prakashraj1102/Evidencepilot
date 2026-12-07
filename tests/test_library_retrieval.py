from __future__ import annotations

import hashlib
import json
import sqlite3
import tempfile
import unittest
from pathlib import Path
from contextlib import closing
from types import SimpleNamespace

from evidencepilot.document_registry import DocumentRegistry
from evidencepilot.library_retrieval import LibraryHybridRetriever, LibraryRetrievalError, library_index_signature


class FakeBM25:
    def __init__(self, corpus, k1=1.5, b=0.75):
        self.corpus = corpus

    def get_scores(self, query_tokens):
        wanted = set(query_tokens)
        return [float(sum(1 for token in doc if token in wanted)) for doc in self.corpus]


class FakeEmbeddingModel:
    def __init__(self, model_name, device="cpu"):
        self.model_name = model_name
        self.device = device

    def get_embedding_dimension(self):
        return 384

    def encode(self, texts, **kwargs):
        import numpy as np
        return np.ones((len(texts), 384), dtype=np.float32)


class FakeModels:
    class MatchValue:
        def __init__(self, value): self.value = value

    class FieldCondition:
        def __init__(self, key, match): self.key, self.match = key, match

    class Filter:
        def __init__(self, must): self.must = must


class FakeQdrant:
    def __init__(self, payload_rows):
        self.payload_rows = payload_rows
        self.closed = False
        self.last_query_filter = None

    def collection_exists(self, name):
        return True

    def get_collection(self, name):
        return SimpleNamespace(config=SimpleNamespace(params=SimpleNamespace(vectors=SimpleNamespace(size=384))))

    def scroll(self, collection_name, scroll_filter, limit, offset, with_payload, with_vectors):
        points = [SimpleNamespace(id=f"p{i}", payload=row) for i, row in enumerate(self.payload_rows)]
        return points, None

    def query_points(self, collection_name, query, query_filter, limit, with_payload):
        self.last_query_filter = query_filter
        points = [
            SimpleNamespace(id=f"p{i}", payload=row, score=1.0 - (i * 0.01))
            for i, row in enumerate(self.payload_rows[:limit])
        ]
        return SimpleNamespace(points=points)

    def close(self):
        self.closed = True


class LibraryRetrievalTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.workspace = "local_default"
        self.registry = DocumentRegistry(self.root, workspace_id=self.workspace)
        self.doc_id = "doc-123"
        self.content = b"test-only original pdf bytes"
        self.sha = hashlib.sha256(self.content).hexdigest()
        stored_name = f"{self.sha}.pdf"
        stored_path = self.registry.documents_dir / stored_name
        stored_path.parent.mkdir(parents=True, exist_ok=True)
        stored_path.write_bytes(self.content)
        storage_relpath = stored_path.relative_to(self.root).as_posix()
        with closing(sqlite3.connect(self.registry.database_path)) as conn:
            conn.execute(
                """INSERT INTO documents (
                    document_id, workspace_id, original_filename, stored_filename,
                    source_sha256, file_size_bytes, mime_type, page_count,
                    pages_with_little_or_no_text, storage_relpath, status, uploaded_at_utc,
                    validation_warnings_json
                ) VALUES (?, ?, ?, ?, ?, ?, 'application/pdf', 2, 0, ?, 'indexed',
                          '2026-12-06T00:00:00+00:00', '[]')""",
                (self.doc_id, self.workspace, "paper.pdf", stored_name, self.sha,
                 len(self.content), storage_relpath),
            )
            conn.commit()
            conn.execute(
                """CREATE TABLE document_index_runs (
                    index_run_id TEXT PRIMARY KEY, workspace_id TEXT, document_id TEXT,
                    source_sha256 TEXT, review_run_id TEXT, status TEXT,
                    embedding_model TEXT, embedding_dimension INTEGER,
                    qdrant_collection TEXT, qdrant_path TEXT,
                    approved_chunk_count INTEGER, qdrant_point_count_for_document INTEGER,
                    bm25_corpus_relpath TEXT, bm25_tokens_relpath TEXT,
                    output_relpath TEXT, started_at_utc TEXT, completed_at_utc TEXT
                )"""
            )
            conn.commit()
        self.rows = [
            {
                "chunk_id": "chunk-1", "document_id": self.doc_id,
                "document_title": "Test Paper", "source_filename": "paper.pdf",
                "source_sha256": self.sha, "text": "Cross encoder reranking scores query passage pairs.",
                "page_start": 1, "page_end": 1, "section_title": "Method",
            },
            {
                "chunk_id": "chunk-2", "document_id": self.doc_id,
                "document_title": "Test Paper", "source_filename": "paper.pdf",
                "source_sha256": self.sha, "text": "BM25 ranks exact keyword matching research passages.",
                "page_start": 2, "page_end": 2, "section_title": "Retrieval",
            },
        ]
        index_dir = self.registry.workspace_root / "indexes" / self.doc_id / "index-run-1"
        index_dir.mkdir(parents=True, exist_ok=True)
        self.corpus_path = index_dir / "bm25_corpus.jsonl"
        self.corpus_path.write_text("".join(json.dumps(row) + "\n" for row in self.rows), encoding="utf-8")
        self.tokens_path = index_dir / "bm25_tokens.jsonl"
        self.tokens_path.write_text("[]\n", encoding="utf-8")
        self.report_path = index_dir / "indexing_report.json"
        self.report_path.write_text(json.dumps({
            "index_run_id": "index-run-1",
            "status": "PASS_INDEXED_APPROVED_RESEARCH_DOCUMENT",
            "bm25_corpus_sha256": hashlib.sha256(self.corpus_path.read_bytes()).hexdigest(),
            "bm25_tokens_sha256": hashlib.sha256(self.tokens_path.read_bytes()).hexdigest(),
        }), encoding="utf-8")
        manifest = {
            "index_run_id": "index-run-1", "workspace_id": self.workspace,
            "document_id": self.doc_id, "source_sha256": self.sha,
            "qdrant_collection": "evidencepilot_user_library_v1", "status": "completed",
            "bm25_corpus_relpath": self.corpus_path.relative_to(self.root).as_posix(),
            "bm25_tokens_relpath": self.tokens_path.relative_to(self.root).as_posix(),
            "report_relpath": self.report_path.relative_to(self.root).as_posix(),
            "approved_chunk_count": 2, "qdrant_point_count_for_document": 2,
        }
        (index_dir / "index_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        with closing(sqlite3.connect(self.registry.database_path)) as conn:
            conn.execute(
                """INSERT INTO document_index_runs (
                    index_run_id, workspace_id, document_id, source_sha256, review_run_id,
                    status, embedding_model, embedding_dimension, qdrant_collection,
                    qdrant_path, approved_chunk_count, qdrant_point_count_for_document,
                    bm25_corpus_relpath, bm25_tokens_relpath, output_relpath, started_at_utc
                ) VALUES (?, ?, ?, ?, 'review-1', 'completed', 'model', 384,
                          'evidencepilot_user_library_v1', 'local', 2, 2, ?, '', ?, '2026-12-06')""",
                ("index-run-1", self.workspace, self.doc_id, self.sha,
                 self.corpus_path.relative_to(self.root).as_posix(),
                 index_dir.relative_to(self.root).as_posix()),
            )
            conn.commit()
        self.qdrant = FakeQdrant([
            {**row, "workspace_id": self.workspace} for row in self.rows
        ])
        self.qdrant_dir = self.root / "data" / "qdrant_evidencepilot"
        self.qdrant_dir.mkdir(parents=True, exist_ok=True)

    def tearDown(self):
        self.temp.cleanup()

    def make_retriever(self, payloads=None):
        qdrant = self.qdrant if payloads is None else FakeQdrant(payloads)
        return LibraryHybridRetriever(
            project_root=self.root,
            workspace_id=self.workspace,
            qdrant_path=self.qdrant_dir,
            model_loader=FakeEmbeddingModel,
            qdrant_client_factory=lambda **kwargs: qdrant,
            bm25_factory=FakeBM25,
            qdrant_models=FakeModels,
        )

    def test_builds_active_corpus_from_latest_completed_index(self):
        retriever = self.make_retriever()
        try:
            self.assertEqual(len(retriever.corpus_records), 2)
            self.assertEqual(retriever.indexed_count, 2)
            self.assertTrue(retriever.corpus_path.is_file())
        finally:
            retriever.close()

    def test_hybrid_retrieval_preserves_page_and_source_provenance(self):
        retriever = self.make_retriever()
        try:
            results = retriever.retrieve("cross encoder query passage", candidate_k=2)
            self.assertEqual(len(results), 2)
            self.assertEqual(results[0]["document_id"], self.doc_id)
            self.assertIn(results[0]["page_start"], (1, 2))
            self.assertIn("rrf_score", results[0])
            self.assertIn("source_sha256", results[0])
        finally:
            retriever.close()

    def test_rejects_qdrant_chunk_set_that_differs_from_active_corpus(self):
        altered_payloads = [{**self.rows[0], "workspace_id": self.workspace}]
        with self.assertRaises(LibraryRetrievalError):
            self.make_retriever(payloads=altered_payloads)

    def test_rejects_modified_registered_original_pdf(self):
        stored = self.registry.documents_dir / f"{self.sha}.pdf"
        stored.write_bytes(b"altered bytes")
        with self.assertRaises(LibraryRetrievalError):
            self.make_retriever()

    def test_rejects_manifest_source_hash_mismatch(self):
        index_dir = self.registry.workspace_root / "indexes" / self.doc_id / "index-run-1"
        manifest_path = index_dir / "index_manifest.json"
        manifest = json.loads(manifest_path.read_text())
        manifest["source_sha256"] = "0" * 64
        manifest_path.write_text(json.dumps(manifest))
        with self.assertRaises(LibraryRetrievalError):
            self.make_retriever()

    def test_signature_changes_when_index_manifest_changes(self):
        before = library_index_signature(self.root)
        index_dir = self.registry.workspace_root / "indexes" / self.doc_id / "index-run-1"
        manifest_path = index_dir / "index_manifest.json"
        manifest_path.write_text(manifest_path.read_text() + " ")
        after = library_index_signature(self.root)
        self.assertNotEqual(before, after)

    def test_rejects_collection_with_no_active_index_runs(self):
        with closing(sqlite3.connect(self.registry.database_path)) as conn:
            conn.execute("UPDATE document_index_runs SET status='failed'")
            conn.commit()
        with self.assertRaises(LibraryRetrievalError):
            self.make_retriever()


if __name__ == "__main__":
    unittest.main()
