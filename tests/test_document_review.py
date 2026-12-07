from __future__ import annotations

import json
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path

import pymupdf

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC = PROJECT_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from evidencepilot.document_registry import DocumentRegistry, RegistryIntegrityError
from evidencepilot.document_review import DocumentChunkReviewService, ReviewError


class DocumentChunkReviewTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.registry = DocumentRegistry(self.root)
        self.pdf_bytes, self.page_text = self._make_pdf()
        registration = self.registry.register_pdf(self.pdf_bytes, "review_test_paper.pdf")
        self.document = registration["document"]
        self.document_id = self.document["document_id"]
        self.extraction_run_id = "extract_test_001"
        self.preparation_run_id = "prepare_test_001"
        self.prep_dir = (
            self.root / "data/workspaces/local_default/preparations"
            / self.document_id / self.preparation_run_id
        )
        self.extraction_dir = (
            self.root / "data/workspaces/local_default/extractions"
            / self.document_id / self.extraction_run_id
        )
        self._write_run_fixtures()
        self.service = DocumentChunkReviewService(self.root)

    def tearDown(self):
        self.temp.cleanup()

    @staticmethod
    def _make_pdf():
        document = pymupdf.open()
        page = document.new_page()
        page.insert_text(
            (72, 72),
            "EvidencePilot reviews prepared research chunks. "
            "Approved passages become searchable evidence.",
        )
        text = page.get_text("text", sort=True).strip()
        payload = document.tobytes()
        document.close()
        return payload, text

    @staticmethod
    def _write_json(path: Path, data: dict):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")

    @staticmethod
    def _write_jsonl(path: Path, rows: list[dict]):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
            encoding="utf-8",
        )

    def _write_run_fixtures(self):
        self.extraction_dir.mkdir(parents=True)
        self.prep_dir.mkdir(parents=True)
        sha = self.document["source_sha256"]
        sentence_a = "EvidencePilot reviews prepared research chunks."
        sentence_b = "Approved passages become searchable evidence."
        start_a = self.page_text.index(sentence_a)
        start_b = self.page_text.index(sentence_b)
        source_chunk_id = "source-chunk-001"

        page_record = {
            "document_id": self.document_id,
            "source_sha256": sha,
            "page_number_physical": 1,
            "normalized_text": self.page_text,
            "raw_text": self.page_text,
            "char_count": len(self.page_text),
        }
        self._write_jsonl(self.extraction_dir / "pages.jsonl", [page_record])
        self._write_jsonl(self.extraction_dir / "chunks.jsonl", [])
        self._write_json(
            self.extraction_dir / "extraction_report.json",
            {"document_id": self.document_id, "source_sha256": sha, "page_count": 1},
        )
        self._write_json(
            self.extraction_dir / "extraction_manifest.json",
            {
                "document_id": self.document_id,
                "extraction_run_id": self.extraction_run_id,
                "source": {"source_sha256": sha},
                "status": "completed",
                "page_count": 1,
            },
        )

        candidates = [
            {
                "chunk_id": "prepared-001",
                "document_id": self.document_id,
                "document_title": "Review Test Paper",
                "source_filename": self.document["original_filename"],
                "source_sha256": sha,
                "source_extraction_run_id": self.extraction_run_id,
                "original_record_id": source_chunk_id,
                "original_chunk_id_local": source_chunk_id,
                "split_part_index": 1,
                "split_part_count": 2,
                "text": sentence_a,
                "token_count_exact": 10,
                "tokenizer_model": "test-tokenizer",
                "token_limit": 256,
                "page_start": 1,
                "page_end": 1,
                "page_number_physical": 1,
                "start_char_on_page": start_a,
                "end_char_on_page": start_a + len(sentence_a),
                "source_chunk_start_char_on_page": 0,
                "source_chunk_end_char_on_page": len(self.page_text),
                "section_path": [],
                "section_title": None,
                "content_types": ["text"],
                "ocr_used": False,
                "generated_kind": "text",
                "indexing_status": "pending_manual_review",
                "short_chunk_warning": False,
            },
            {
                "chunk_id": "prepared-002",
                "document_id": self.document_id,
                "document_title": "Review Test Paper",
                "source_filename": self.document["original_filename"],
                "source_sha256": sha,
                "source_extraction_run_id": self.extraction_run_id,
                "original_record_id": source_chunk_id,
                "original_chunk_id_local": source_chunk_id,
                "split_part_index": 2,
                "split_part_count": 2,
                "text": sentence_b,
                "token_count_exact": 11,
                "tokenizer_model": "test-tokenizer",
                "token_limit": 256,
                "page_start": 1,
                "page_end": 1,
                "page_number_physical": 1,
                "start_char_on_page": start_b,
                "end_char_on_page": start_b + len(sentence_b),
                "source_chunk_start_char_on_page": 0,
                "source_chunk_end_char_on_page": len(self.page_text),
                "section_path": [],
                "section_title": None,
                "content_types": ["text"],
                "ocr_used": False,
                "generated_kind": "text",
                "indexing_status": "pending_manual_review",
                "short_chunk_warning": False,
            },
        ]
        self._write_jsonl(self.prep_dir / "indexable_chunks.jsonl", candidates)
        preparation_quarantined = [{
            "document_id": self.document_id,
            "source_sha256": sha,
            "page_number_physical": 1,
            "text": "Auto-quarantined preparation record.",
            "quarantine_reason": "test_preparation_quarantine",
        }]
        self._write_jsonl(self.prep_dir / "quarantined_chunks.jsonl", preparation_quarantined)
        metadata = {
            "document_id": self.document_id,
            "document_title": "Review Test Paper",
            "source_filename": self.document["original_filename"],
            "source_sha256": sha,
            "target_tokens": 210,
            "model_max_seq_length": 256,
        }
        report = {
            "document_id": self.document_id,
            "source_sha256": sha,
            "preparation_run_id": self.preparation_run_id,
            "indexable_chunk_count": len(candidates),
            "quarantined_chunk_count": 1,
        }
        manifest = {
            "document_id": self.document_id,
            "preparation_run_id": self.preparation_run_id,
            "source_sha256": sha,
            "extraction_run_id": self.extraction_run_id,
            "status": "completed",
        }
        self._write_json(self.prep_dir / "document_metadata.json", metadata)
        self._write_json(self.prep_dir / "validation_report.json", report)
        self._write_json(self.prep_dir / "preparation_manifest.json", manifest)

        extraction_rel = self.extraction_dir.relative_to(self.root).as_posix()
        prep_rel = self.prep_dir.relative_to(self.root).as_posix()
        pages_rel = (self.extraction_dir / "pages.jsonl").relative_to(self.root).as_posix()
        chunks_rel = (self.extraction_dir / "chunks.jsonl").relative_to(self.root).as_posix()
        with sqlite3.connect(self.registry.database_path) as connection:
            connection.execute(
                """CREATE TABLE document_extraction_runs (
                    extraction_run_id TEXT PRIMARY KEY, workspace_id TEXT NOT NULL,
                    document_id TEXT NOT NULL, source_sha256 TEXT NOT NULL,
                    status TEXT NOT NULL, config_json TEXT NOT NULL, started_at_utc TEXT NOT NULL,
                    completed_at_utc TEXT, output_relpath TEXT NOT NULL,
                    pages_jsonl_relpath TEXT, chunks_jsonl_relpath TEXT, report_json_relpath TEXT,
                    page_count INTEGER, chunk_count INTEGER, total_extracted_characters INTEGER,
                    pages_flagged_json TEXT NOT NULL DEFAULT '[]', error_type TEXT, error_message TEXT,
                    FOREIGN KEY(workspace_id, document_id) REFERENCES documents(workspace_id, document_id)
                )"""
            )
            connection.execute(
                """CREATE TABLE document_preparation_runs (
                    preparation_run_id TEXT PRIMARY KEY, workspace_id TEXT NOT NULL,
                    document_id TEXT NOT NULL, extraction_run_id TEXT NOT NULL, source_sha256 TEXT NOT NULL,
                    status TEXT NOT NULL, config_json TEXT NOT NULL, started_at_utc TEXT NOT NULL,
                    completed_at_utc TEXT, output_relpath TEXT NOT NULL,
                    indexable_jsonl_relpath TEXT, quarantined_jsonl_relpath TEXT,
                    metadata_json_relpath TEXT, report_json_relpath TEXT,
                    input_chunk_count INTEGER, indexable_chunk_count INTEGER,
                    quarantined_chunk_count INTEGER, error_type TEXT, error_message TEXT,
                    FOREIGN KEY(workspace_id, document_id) REFERENCES documents(workspace_id, document_id),
                    FOREIGN KEY(extraction_run_id) REFERENCES document_extraction_runs(extraction_run_id)
                )"""
            )
            connection.execute(
                """INSERT INTO document_extraction_runs (
                    extraction_run_id, workspace_id, document_id, source_sha256, status,
                    config_json, started_at_utc, completed_at_utc, output_relpath,
                    pages_jsonl_relpath, chunks_jsonl_relpath, report_json_relpath,
                    page_count, chunk_count, total_extracted_characters, pages_flagged_json
                ) VALUES (?, 'local_default', ?, ?, 'completed', '{}', '2026-01-01T00:00:00Z',
                          '2026-01-01T00:00:01Z', ?, ?, ?, ?, 1, 0, ?, '[]')""",
                (
                    self.extraction_run_id, self.document_id, sha, extraction_rel,
                    pages_rel, chunks_rel, (self.extraction_dir / "extraction_report.json").relative_to(self.root).as_posix(),
                    len(self.page_text),
                ),
            )
            connection.execute(
                """INSERT INTO document_preparation_runs (
                    preparation_run_id, workspace_id, document_id, extraction_run_id,
                    source_sha256, status, config_json, started_at_utc, completed_at_utc,
                    output_relpath, indexable_jsonl_relpath, quarantined_jsonl_relpath,
                    metadata_json_relpath, report_json_relpath, input_chunk_count,
                    indexable_chunk_count, quarantined_chunk_count
                ) VALUES (?, 'local_default', ?, ?, ?, 'completed', '{}',
                          '2026-01-01T00:00:02Z', '2026-01-01T00:00:03Z', ?, ?, ?, ?, ?, 1, 2, 0)""",
                (
                    self.preparation_run_id, self.document_id, self.extraction_run_id, sha,
                    prep_rel,
                    (self.prep_dir / "indexable_chunks.jsonl").relative_to(self.root).as_posix(),
                    (self.prep_dir / "quarantined_chunks.jsonl").relative_to(self.root).as_posix(),
                    (self.prep_dir / "document_metadata.json").relative_to(self.root).as_posix(),
                    (self.prep_dir / "validation_report.json").relative_to(self.root).as_posix(),
                ),
            )

    def test_loads_all_chunks_as_pending_and_shows_source_page_excerpt(self):
        bundle = self.service.get_review_bundle(self.preparation_run_id)
        self.assertEqual(bundle["counts"], {"approved": 0, "quarantined": 0, "pending": 2})
        self.assertIn("Approved passages", bundle["items"][1]["source_page_excerpt"])
        self.assertEqual(len(bundle["preparation_quarantined"]), 1)

    def test_quarantine_requires_a_reason(self):
        with self.assertRaises(ValueError):
            self.service.record_decision(self.preparation_run_id, "prepared-001", "quarantined")

    def test_approve_and_quarantine_are_persisted(self):
        self.service.record_decision(self.preparation_run_id, "prepared-001", "approved")
        bundle = self.service.record_decision(
            self.preparation_run_id,
            "prepared-002",
            "quarantined",
            reason_code="malformed_or_uninterpretable_table",
            notes="Synthetic test reason.",
        )
        self.assertEqual(bundle["counts"], {"approved": 1, "quarantined": 1, "pending": 0})

    def test_reset_to_pending_appends_a_new_decision(self):
        self.service.record_decision(self.preparation_run_id, "prepared-001", "approved")
        bundle = self.service.record_decision(self.preparation_run_id, "prepared-001", "pending")
        self.assertEqual(bundle["counts"]["pending"], 2)
        with sqlite3.connect(self.registry.database_path) as connection:
            count = connection.execute(
                "SELECT COUNT(*) FROM document_chunk_review_decisions WHERE preparation_run_id = ?",
                (self.preparation_run_id,),
            ).fetchone()[0]
        self.assertEqual(count, 2)

    def test_finalize_refuses_pending_chunks(self):
        with self.assertRaises(ReviewError):
            self.service.finalize_review(self.preparation_run_id)

    def test_finalized_snapshot_contains_only_approved_chunks(self):
        self.service.record_decision(self.preparation_run_id, "prepared-001", "approved")
        self.service.record_decision(
            self.preparation_run_id, "prepared-002", "quarantined",
            reason_code="not_research_evidence", notes="Not suitable for retrieval.",
        )
        result = self.service.finalize_review(self.preparation_run_id)
        output = self.root / result["output_relpath"]
        approved = (output / "approved_chunks.jsonl").read_text(encoding="utf-8").strip().splitlines()
        quarantined = (output / "quarantined_chunks.jsonl").read_text(encoding="utf-8").strip().splitlines()
        self.assertEqual(len(approved), 1)
        self.assertEqual(len(quarantined), 1)
        self.assertEqual(json.loads(approved[0])["chunk_id"], "prepared-001")
        self.assertTrue((output / "review_decisions.jsonl").is_file())
        self.assertTrue((output / "preparation_quarantined_chunks.jsonl").is_file())
        self.assertTrue((output / "review_manifest.json").is_file())

    def test_new_decision_supersedes_previous_final_snapshot(self):
        self.service.record_decision(self.preparation_run_id, "prepared-001", "approved")
        self.service.record_decision(self.preparation_run_id, "prepared-002", "approved")
        result = self.service.finalize_review(self.preparation_run_id)
        self.service.record_decision(
            self.preparation_run_id, "prepared-002", "quarantined",
            reason_code="other", notes="Changed after review.",
        )
        snapshots = self.service.list_snapshots(self.preparation_run_id)
        self.assertEqual(snapshots[0]["review_run_id"], result["review_run_id"])
        self.assertEqual(snapshots[0]["status"], "superseded")

    def test_rejects_chunk_text_that_does_not_match_page_offsets(self):
        path = self.prep_dir / "indexable_chunks.jsonl"
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        rows[0]["text"] = "This text does not match the source PDF page."
        self._write_jsonl(path, rows)
        with self.assertRaises(ReviewError):
            self.service.get_review_bundle(self.preparation_run_id)

    def test_rejects_original_pdf_hash_change(self):
        stored = self.root / self.document["storage_relpath"]
        stored.write_bytes(b"altered source")
        with self.assertRaises(RegistryIntegrityError):
            self.service.get_review_bundle(self.preparation_run_id)


if __name__ == "__main__":
    unittest.main()
