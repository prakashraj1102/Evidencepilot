from __future__ import annotations

import copy
import json
import sqlite3
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pymupdf

SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))

from evidencepilot.document_registry import DocumentRegistry  # noqa: E402
from evidencepilot.document_indexing import DocumentIndexingService, IndexingError  # noqa: E402


class FakeTokenizer:
    def encode(self, text, add_special_tokens=True, truncation=False):
        words = text.split()
        return ([101] if add_special_tokens else []) + list(range(len(words))) + ([102] if add_special_tokens else [])


class FakeModel:
    max_seq_length = 64
    tokenizer = FakeTokenizer()

    def get_sentence_embedding_dimension(self):
        return 8

    def encode(self, texts, **kwargs):
        output = []
        for _ in texts:
            vector = np.zeros(8, dtype=np.float32)
            vector[0] = 1.0
            output.append(vector)
        return np.vstack(output)


class FakePointStruct:
    def __init__(self, id, vector, payload):
        self.id = id
        self.vector = vector
        self.payload = payload


class FakeVectorParams:
    def __init__(self, size, distance):
        self.size = size
        self.distance = distance


class FakePointIdsList:
    def __init__(self, points):
        self.points = points


class FakeModels:
    class Distance:
        COSINE = "Cosine"

    VectorParams = FakeVectorParams
    PointStruct = FakePointStruct
    PointIdsList = FakePointIdsList


class FakeQdrant:
    def __init__(self, path=None):
        self.collections = {}
        self.closed = False

    def collection_exists(self, name):
        return name in self.collections

    def create_collection(self, collection_name, vectors_config):
        self.collections[collection_name] = {"dimension": vectors_config.size, "points": {}}

    def get_collection(self, collection_name):
        collection = self.collections[collection_name]
        return types.SimpleNamespace(
            config=types.SimpleNamespace(
                params=types.SimpleNamespace(
                    vectors=types.SimpleNamespace(size=collection["dimension"])
                )
            )
        )

    def scroll(self, collection_name, limit=256, offset=None, **kwargs):
        values = list(self.collections[collection_name]["points"].values())
        return values[:limit], None

    def upsert(self, collection_name, points, wait=True):
        store = self.collections[collection_name]["points"]
        for point in points:
            store[point.id] = point

    def delete(self, collection_name, points_selector, wait=True):
        store = self.collections[collection_name]["points"]
        for point_id in points_selector.points:
            store.pop(point_id, None)

    def count(self, collection_name, exact=True):
        return types.SimpleNamespace(count=len(self.collections[collection_name]["points"]))

    def query_points(self, collection_name, query, limit, with_payload=True):
        store = self.collections[collection_name]["points"]
        ranked = sorted(
            store.values(),
            key=lambda point: -float(np.dot(np.asarray(point.vector), np.asarray(query))),
        )[:limit]
        return types.SimpleNamespace(points=ranked)

    def close(self):
        self.closed = True


class FakeBM25:
    def __init__(self, corpus, k1=1.5, b=0.75):
        self.corpus = corpus

    def get_scores(self, query):
        return np.zeros(len(self.corpus), dtype=float)


class DocumentIndexingTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.workspace_id = "local_default"
        self.registry = DocumentRegistry(self.root, self.workspace_id)

        pdf = pymupdf.open()
        page = pdf.new_page()
        page.insert_text((72, 72), "A small research paper for testing provenance.")
        pdf_bytes = pdf.tobytes()
        pdf.close()
        registered = self.registry.register_pdf(pdf_bytes, "test_research.pdf")
        self.document = registered["document"]
        self.document_id = self.document["document_id"]
        self.source_hash = self.document["source_sha256"]

        self.preparation_run_id = "prepare_test_001"
        self.review_run_id = "review_test_001"
        self.chunk_a = {
            "chunk_id": "chunk_a",
            "document_id": self.document_id,
            "document_title": "Test Research Paper",
            "source_filename": "test_research.pdf",
            "source_sha256": self.source_hash,
            "text": "A small research paper for testing provenance.",
            "token_count_exact": 9,
            "tokenizer_model": "sentence-transformers/all-MiniLM-L6-v2",
            "token_limit": 64,
            "page_start": 1,
            "page_end": 1,
            "section_path": ["Introduction"],
            "section_title": "Introduction",
            "content_types": ["paragraph"],
            "indexing_status": "approved_for_embedding_pending_final_review",
            "short_chunk_warning": False,
        }
        self.chunk_b = {
            **self.chunk_a,
            "chunk_id": "chunk_b",
            "text": "This second passage is quarantined during human review.",
            "token_count_exact": 10,
        }
        self.prep_dir = self.root / "data" / "workspaces" / self.workspace_id / "preparations" / self.document_id / self.preparation_run_id
        self.review_dir = self.root / "data" / "workspaces" / self.workspace_id / "reviews" / self.document_id / self.review_run_id
        self.prep_dir.mkdir(parents=True)
        self.review_dir.mkdir(parents=True)
        self.prepared_path = self.prep_dir / "indexable_chunks.jsonl"
        self.metadata_path = self.prep_dir / "document_metadata.json"
        self._write_jsonl(self.prepared_path, [self.chunk_a, self.chunk_b])
        self.metadata_path.write_text(json.dumps({
            "document_id": self.document_id,
            "document_title": "Test Research Paper",
            "source_filename": "test_research.pdf",
            "source_sha256": self.source_hash,
            "source_page_count": 1,
            "preprocessing_model": "sentence-transformers/all-MiniLM-L6-v2",
            "model_max_seq_length": 64,
            "target_tokens": 32,
        }), encoding="utf-8")

        self.approved_a = copy.deepcopy(self.chunk_a)
        self.approved_a["human_review"] = {
            "decision": "approved", "decision_id": "decision_001", "reviewer": "test_reviewer"
        }
        self.quarantined_b = copy.deepcopy(self.chunk_b)
        self.quarantined_b["human_review"] = {
            "decision": "quarantined", "decision_id": "decision_002", "reviewer": "test_reviewer"
        }
        self.quarantined_b["human_quarantine_reason"] = "not_research_evidence"
        self.approved_path = self.review_dir / "approved_chunks.jsonl"
        self.quarantined_path = self.review_dir / "quarantined_chunks.jsonl"
        self.prep_quarantined_path = self.review_dir / "preparation_quarantined_chunks.jsonl"
        self._write_jsonl(self.approved_path, [self.approved_a])
        self._write_jsonl(self.quarantined_path, [self.quarantined_b])
        self._write_jsonl(self.prep_quarantined_path, [])
        self.manifest_path = self.review_dir / "review_manifest.json"
        outputs = {
            "approved_chunks_jsonl": self.approved_path.relative_to(self.root).as_posix(),
            "quarantined_chunks_jsonl": self.quarantined_path.relative_to(self.root).as_posix(),
            "preparation_quarantined_chunks_jsonl": self.prep_quarantined_path.relative_to(self.root).as_posix(),
        }
        self.manifest_path.write_text(json.dumps({
            "schema_version": "1.0",
            "review_run_id": self.review_run_id,
            "workspace_id": self.workspace_id,
            "document_id": self.document_id,
            "source_sha256": self.source_hash,
            "preparation_run_id": self.preparation_run_id,
            "status": "completed",
            "human_review_complete": True,
            "approved_chunks_are_only_embedding_eligible_records": True,
            "prepared_candidate_count": 2,
            "approved_chunk_count": 1,
            "quarantined_chunk_count": 1,
            "preparation_stage_quarantined_chunk_count": 0,
            "outputs": outputs,
        }), encoding="utf-8")

        self._seed_database()
        self.fake_qdrant = FakeQdrant()
        self.service = DocumentIndexingService(
            self.root,
            workspace_id=self.workspace_id,
            qdrant_path=Path("data/qdrant_evidencepilot"),
            model_loader=lambda name, device: FakeModel(),
            qdrant_client_factory=lambda path: self.fake_qdrant,
            qdrant_models=FakeModels,
            device="cpu",
        )

    def tearDown(self):
        self.temp.cleanup()

    @staticmethod
    def _write_jsonl(path, rows):
        with path.open("w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row) + "\n")

    def _seed_database(self):
        connection = sqlite3.connect(self.registry.database_path)
        connection.execute("PRAGMA foreign_keys=ON")
        connection.executescript("""
            CREATE TABLE document_extraction_runs (
                extraction_run_id TEXT PRIMARY KEY
            );
            CREATE TABLE document_preparation_runs (
                preparation_run_id TEXT PRIMARY KEY,
                workspace_id TEXT NOT NULL,
                document_id TEXT NOT NULL,
                extraction_run_id TEXT NOT NULL,
                source_sha256 TEXT NOT NULL,
                status TEXT NOT NULL,
                indexable_jsonl_relpath TEXT NOT NULL,
                metadata_json_relpath TEXT NOT NULL,
                output_relpath TEXT NOT NULL
            );
            CREATE TABLE document_chunk_review_snapshots (
                review_run_id TEXT PRIMARY KEY,
                workspace_id TEXT NOT NULL,
                document_id TEXT NOT NULL,
                preparation_run_id TEXT NOT NULL,
                source_sha256 TEXT NOT NULL,
                status TEXT NOT NULL,
                output_relpath TEXT NOT NULL,
                approved_chunk_count INTEGER NOT NULL,
                quarantined_chunk_count INTEGER NOT NULL,
                completed_at_utc TEXT NOT NULL
            );
        """)
        connection.execute(
            "INSERT INTO document_extraction_runs VALUES (?)", ("extract_test_001",)
        )
        connection.execute(
            """INSERT INTO document_preparation_runs VALUES (?,?,?,?,?,?,?,?,?)""",
            (
                self.preparation_run_id, self.workspace_id, self.document_id,
                "extract_test_001", self.source_hash, "completed",
                self.prepared_path.relative_to(self.root).as_posix(),
                self.metadata_path.relative_to(self.root).as_posix(),
                self.prep_dir.relative_to(self.root).as_posix(),
            ),
        )
        connection.execute(
            """INSERT INTO document_chunk_review_snapshots VALUES (?,?,?,?,?,?,?,?,?,?)""",
            (
                self.review_run_id, self.workspace_id, self.document_id,
                self.preparation_run_id, self.source_hash, "completed",
                self.review_dir.relative_to(self.root).as_posix(), 1, 1,
                "2026-12-06T00:00:00+00:00",
            ),
        )
        connection.commit()
        connection.close()

    def test_dry_run_validates_review_and_creates_no_qdrant_collection(self):
        result = self.service.index_document(self.document_id)
        self.assertEqual(result["status"], "validated_no_index_writes")
        self.assertEqual(result["approved_chunk_count"], 1)
        self.assertEqual(result["quarantined_chunk_count"], 1)
        self.assertFalse(self.fake_qdrant.collections)
        self.assertTrue(result["no_embeddings_or_qdrant_writes_performed"])

    def test_apply_indexes_only_explicitly_approved_chunks(self):
        with patch.dict(sys.modules, {"rank_bm25": types.SimpleNamespace(BM25Okapi=FakeBM25)}):
            result = self.service.index_document(self.document_id, apply=True)
        self.assertEqual(result["status"], "PASS_INDEXED_APPROVED_RESEARCH_DOCUMENT")
        points = self.fake_qdrant.collections["evidencepilot_user_library_v1"]["points"]
        self.assertEqual(len(points), 1)
        point = next(iter(points.values()))
        self.assertEqual(point.payload["chunk_id"], "chunk_a")
        self.assertEqual(point.payload["workspace_id"], self.workspace_id)
        self.assertTrue((self.root / result["output_relpath"] / "bm25_corpus.jsonl").is_file())
        self.assertTrue((self.root / result["output_relpath"] / "bm25_tokens.jsonl").is_file())


    def test_apply_accepts_explicit_automatic_review_metadata_without_claiming_human_review(self):
        self.approved_a.pop("human_review", None)
        self.approved_a["automatic_review"] = {
            "decision": "approved", "decision_id": "auto_decision_001",
            "reviewer": "evidencepilot:auto_quality_policy_v1",
            "policy_id": "evidencepilot_auto_quality_v1",
        }
        self.quarantined_b.pop("human_review", None)
        self.quarantined_b["automatic_review"] = {
            "decision": "quarantined", "decision_id": "auto_decision_002",
            "reviewer": "evidencepilot:auto_quality_policy_v1",
            "policy_id": "evidencepilot_auto_quality_v1",
        }
        self._write_jsonl(self.approved_path, [self.approved_a])
        self._write_jsonl(self.quarantined_path, [self.quarantined_b])
        manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        manifest["review_mode"] = "automatic"
        manifest["review_complete"] = True
        manifest["human_review_complete"] = False
        manifest["automatic_review_complete"] = True
        manifest["automatic_review_policy_id"] = "evidencepilot_auto_quality_v1"
        self.manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
        with patch.dict(sys.modules, {"rank_bm25": types.SimpleNamespace(BM25Okapi=FakeBM25)}):
            result = self.service.index_document(self.document_id, apply=True)
        self.assertEqual(result["status"], "PASS_INDEXED_APPROVED_RESEARCH_DOCUMENT")
        points = self.fake_qdrant.collections["evidencepilot_user_library_v1"]["points"]
        self.assertEqual(len(points), 1)
        indexed = next(iter(points.values())).payload
        self.assertEqual(indexed["chunk_id"], "chunk_a")

    def test_repeat_index_is_idempotent(self):
        with patch.dict(sys.modules, {"rank_bm25": types.SimpleNamespace(BM25Okapi=FakeBM25)}):
            first = self.service.index_document(self.document_id, apply=True)
            second = self.service.index_document(self.document_id, apply=True)
        self.assertEqual(first["approved_chunk_count"], 1)
        self.assertEqual(second["qdrant_point_count_for_document"], 1)
        self.assertEqual(len(self.fake_qdrant.collections["evidencepilot_user_library_v1"]["points"]), 1)


    def test_baseline_collection_is_not_touched(self):
        sentinel = FakePointStruct(
            id="baseline-point", vector=[1.0] + [0.0] * 7,
            payload={"chunk_id": "baseline_chunk", "document_id": "baseline_doc"},
        )
        self.fake_qdrant.collections["evidencepilot_research_v1"] = {
            "dimension": 384, "points": {"baseline-point": sentinel}
        }
        with patch.dict(sys.modules, {"rank_bm25": types.SimpleNamespace(BM25Okapi=FakeBM25)}):
            self.service.index_document(self.document_id, apply=True)
        self.assertIn("baseline-point", self.fake_qdrant.collections["evidencepilot_research_v1"]["points"])
        self.assertEqual(len(self.fake_qdrant.collections["evidencepilot_research_v1"]["points"]), 1)

    def test_stale_points_for_same_document_are_removed_after_upsert(self):
        stale = FakePointStruct(
            id="stale-point", vector=[1.0] + [0.0] * 7,
            payload={"workspace_id": self.workspace_id, "document_id": self.document_id, "chunk_id": "old_chunk"},
        )
        self.fake_qdrant.collections["evidencepilot_user_library_v1"] = {
            "dimension": 8, "points": {"stale-point": stale}
        }
        with patch.dict(sys.modules, {"rank_bm25": types.SimpleNamespace(BM25Okapi=FakeBM25)}):
            result = self.service.index_document(self.document_id, apply=True)
        points = self.fake_qdrant.collections["evidencepilot_user_library_v1"]["points"]
        self.assertEqual(result["stale_points_removed"], 1)
        self.assertEqual({p.payload["chunk_id"] for p in points.values()}, {"chunk_a"})

    def test_bm25_empty_approved_chunk_is_rejected_before_embedding_model_load(self):
        separator = "|" + ("-" * 106) + "|" + ("-" * 66)
        bad_prepared = copy.deepcopy(self.chunk_a)
        bad_prepared["text"] = separator
        bad_prepared["token_count_exact"] = 208
        bad_approved = copy.deepcopy(bad_prepared)
        bad_approved["human_review"] = self.approved_a["human_review"]
        self._write_jsonl(self.prepared_path, [bad_prepared, self.chunk_b])
        self._write_jsonl(self.approved_path, [bad_approved])

        model_loads = []
        self.service.model_loader = lambda name, device: model_loads.append((name, device)) or FakeModel()

        with self.assertRaisesRegex(IndexingError, "has no BM25 tokens"):
            self.service.index_document(self.document_id, apply=True)
        self.assertEqual(model_loads, [], "BM25 indexability must fail before loading/encoding the embedding model.")
        self.assertEqual(self.fake_qdrant.collections, {})

    def test_rejects_tampered_approved_chunk(self):
        tampered = copy.deepcopy(self.approved_a)
        tampered["text"] = "Text changed after review."
        self._write_jsonl(self.approved_path, [tampered])
        with self.assertRaises(IndexingError):
            self.service.index_document(self.document_id)

    def test_rejects_modified_original_pdf(self):
        stored = self.root / self.document["storage_relpath"]
        stored.write_bytes(b"changed")
        with self.assertRaises(Exception):
            self.service.index_document(self.document_id)

    def test_rejects_superseded_review_snapshot(self):
        connection = sqlite3.connect(self.registry.database_path)
        connection.execute(
            "UPDATE document_chunk_review_snapshots SET status='superseded' WHERE review_run_id=?",
            (self.review_run_id,),
        )
        connection.commit()
        connection.close()
        with self.assertRaises(IndexingError):
            self.service.index_document(self.document_id)

    def test_rejects_model_token_count_mismatch(self):
        altered = copy.deepcopy(self.chunk_a)
        altered["token_count_exact"] = 2
        self._write_jsonl(self.prepared_path, [altered, self.chunk_b])
        approved = copy.deepcopy(altered)
        approved["human_review"] = self.approved_a["human_review"]
        self._write_jsonl(self.approved_path, [approved])
        # Set the manifest/snapshot counts remain one approved and one quarantined.
        with self.assertRaises(IndexingError):
            self.service.index_document(self.document_id)


if __name__ == "__main__":
    unittest.main()
