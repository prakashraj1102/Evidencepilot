from __future__ import annotations

import hashlib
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

from evidencepilot.document_registry import DocumentRegistry
from evidencepilot.document_preparation import (
    DocumentPreparationService,
    PreparationError,
    _collapse_whitespace_with_map,
    _find_part_span,
)


class FakeTokenizer:
    """Deterministic whitespace tokenizer; reserves two special tokens."""

    def encode(self, text: str, add_special_tokens: bool = True, truncation: bool = False):
        values = str(text).split()
        return (["[CLS]"] + values + ["[SEP]"]) if add_special_tokens else values


class DocumentPreparationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        (self.root / "workers").mkdir()
        self._write_test_splitter(self.root / "workers" / "prepare_indexable_chunks.py")
        self.registry = DocumentRegistry(self.root)
        self.database_path = self.registry.database_path
        self.pdf_bytes = self._make_pdf()
        registration = self.registry.register_pdf(self.pdf_bytes, "test_research_paper.pdf")
        self.document = registration["document"]
        self.document_id = self.document["document_id"]
        self.service = DocumentPreparationService(self.root)
        self.extraction_run_id, self.page_text, self.source_chunks = self._make_extraction()

    def tearDown(self):
        self.temp.cleanup()

    @staticmethod
    def _write_test_splitter(path: Path):
        # Mirrors the public helper contract in workers/prepare_indexable_chunks.py.
        path.write_text(
            '''\nimport re\ndef count_tokens(tokenizer, text):\n    return len(tokenizer.encode(text, add_special_tokens=True, truncation=False))\n\ndef split_text_to_target(text, tokenizer, target_tokens):\n    words = text.split()\n    max_words = target_tokens - 2\n    if max_words < 1:\n        raise ValueError("target too small")\n    parts = []\n    current = []\n    for word in words:\n        if len(current) >= max_words:\n            parts.append(" ".join(current))\n            current = []\n        current.append(word)\n    if current:\n        parts.append(" ".join(current))\n    return parts\n''',
            encoding="utf-8",
        )

    @staticmethod
    def _make_pdf() -> bytes:
        document = pymupdf.open()
        page = document.new_page()
        page.insert_text((72, 72), "EvidencePilot test document")
        data = document.tobytes()
        document.close()
        return data

    def _make_extraction(self, duplicate_second_page: bool = False):
        page_text = (
            "Research evidence retrieval combines a language model with an external "
            "document collection. The retrieval component finds passages relevant to "
            "a user question and supplies those passages as context for answer generation. "
            "This process can improve access to specific evidence and support source inspection."
        )
        pages = [{
            "document_id": self.document_id,
            "source_filename": self.document["original_filename"],
            "source_sha256": self.document["source_sha256"],
            "page_index_zero_based": 0,
            "page_number_physical": 1,
            "raw_text": page_text,
            "normalized_text": page_text,
            "char_count": len(page_text),
        }]
        chunks = [{
            "chunk_id": "source-chunk-001",
            "document_id": self.document_id,
            "source_filename": self.document["original_filename"],
            "source_sha256": self.document["source_sha256"],
            "page_number_physical": 1,
            "printed_page_number": None,
            "section": None,
            "chunk_index_on_page": 0,
            "start_char_on_page": 0,
            "end_char_on_page": len(page_text),
            "char_count": len(page_text),
            "chunking_method": "boundary_aware_character_window",
            "chunk_size_chars": 1200,
            "overlap_chars": 180,
            "text": page_text,
        }]
        if duplicate_second_page:
            pages.append({
                **pages[0],
                "page_index_zero_based": 1,
                "page_number_physical": 2,
            })
            chunks.append({
                **chunks[0],
                "chunk_id": "source-chunk-002",
                "page_number_physical": 2,
                "chunk_index_on_page": 0,
            })
        run_id = "extract_test_run"
        output_dir = self.root / "data/workspaces/local_default/extractions" / self.document_id / run_id
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "pages.jsonl").write_text(
            "".join(json.dumps(row) + "\n" for row in pages), encoding="utf-8"
        )
        (output_dir / "chunks.jsonl").write_text(
            "".join(json.dumps(row) + "\n" for row in chunks), encoding="utf-8"
        )
        report = {
            "document_id": self.document_id,
            "source_sha256": self.document["source_sha256"],
            "page_count": len(pages),
            "chunk_count": len(chunks),
            "pages_flagged_for_review": [],
            "extractor": "PyMuPDF",
        }
        (output_dir / "extraction_report.json").write_text(json.dumps(report), encoding="utf-8")
        manifest = {
            "document_id": self.document_id,
            "extraction_run_id": run_id,
            "source": {"source_sha256": self.document["source_sha256"]},
            "status": "completed",
            "page_count": len(pages),
            "chunk_count": len(chunks),
        }
        (output_dir / "extraction_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

        connection = sqlite3.connect(self.database_path)
        try:
            connection.execute(
                """CREATE TABLE IF NOT EXISTS document_extraction_runs (
                    extraction_run_id TEXT PRIMARY KEY,
                    workspace_id TEXT NOT NULL,
                    document_id TEXT NOT NULL,
                    source_sha256 TEXT NOT NULL,
                    status TEXT NOT NULL,
                    config_json TEXT NOT NULL,
                    started_at_utc TEXT NOT NULL,
                    completed_at_utc TEXT,
                    output_relpath TEXT NOT NULL,
                    pages_jsonl_relpath TEXT,
                    chunks_jsonl_relpath TEXT,
                    report_json_relpath TEXT,
                    page_count INTEGER,
                    chunk_count INTEGER,
                    total_extracted_characters INTEGER,
                    pages_flagged_json TEXT NOT NULL DEFAULT '[]',
                    error_type TEXT,
                    error_message TEXT
                )"""
            )
            relative = output_dir.relative_to(self.root).as_posix()
            connection.execute(
                """INSERT INTO document_extraction_runs (
                    extraction_run_id, workspace_id, document_id, source_sha256,
                    status, config_json, started_at_utc, completed_at_utc, output_relpath,
                    pages_jsonl_relpath, chunks_jsonl_relpath, report_json_relpath,
                    page_count, chunk_count, pages_flagged_json
                ) VALUES (?, ?, ?, ?, 'completed', '{}', '2026-12-06T00:00:00Z',
                    '2026-12-06T00:01:00Z', ?, ?, ?, ?, ?, ?, '[]')""",
                (
                    run_id, "local_default", self.document_id, self.document["source_sha256"],
                    relative,
                    (output_dir / "pages.jsonl").relative_to(self.root).as_posix(),
                    (output_dir / "chunks.jsonl").relative_to(self.root).as_posix(),
                    (output_dir / "extraction_report.json").relative_to(self.root).as_posix(),
                    len(pages), len(chunks),
                ),
            )
            connection.commit()
        finally:
            connection.close()
        return run_id, page_text, chunks

    def test_whitespace_mapping_preserves_source_offsets(self):
        source = "alpha\n  beta   gamma"
        normalized, starts, ends = _collapse_whitespace_with_map(source)
        self.assertEqual(normalized, "alpha beta gamma")
        span = _find_part_span(source, "beta gamma")
        self.assertIsNotNone(span)
        self.assertEqual(source[span[0]:span[1]], "beta   gamma")
        self.assertEqual(len(starts), len(normalized))
        self.assertEqual(len(ends), len(normalized))

        multiline = "first part\n\nsecond   part\nthird part"
        first = _find_part_span(multiline, "first part")
        second = _find_part_span(multiline, "second part", first[1])
        third = _find_part_span(multiline, "third part", second[1])
        self.assertEqual(multiline[first[0]:first[1]], "first part")
        self.assertEqual(multiline[second[0]:second[1]], "second   part")
        self.assertEqual(multiline[third[0]:third[1]], "third part")

    def test_prepares_token_safe_chunks_with_exact_page_provenance(self):
        result = self.service.prepare_document(
            self.document_id,
            extraction_run_id=self.extraction_run_id,
            target_tokens=16,
            tokenizer=FakeTokenizer(),
            model_max_seq_length=64,
        )
        self.assertFalse(result["already_prepared"])
        chunks = result["indexable_chunks"]
        self.assertGreater(len(chunks), 1)
        for chunk in chunks:
            self.assertLessEqual(chunk["token_count_exact"], 16)
            self.assertEqual(chunk["page_start"], 1)
            self.assertEqual(chunk["page_end"], 1)
            self.assertEqual(
                self.page_text[chunk["start_char_on_page"]:chunk["end_char_on_page"]],
                chunk["text"],
            )
            self.assertEqual(chunk["indexing_status"], "pending_manual_review")
        self.assertFalse(result["report"]["qdrant_indexing_performed"])
        self.assertFalse(result["report"]["bm25_index_updated"])

    def test_reuses_matching_successful_preparation(self):
        first = self.service.prepare_document(
            self.document_id, extraction_run_id=self.extraction_run_id,
            target_tokens=16, tokenizer=FakeTokenizer(), model_max_seq_length=64,
        )
        second = self.service.prepare_document(
            self.document_id, extraction_run_id=self.extraction_run_id,
            target_tokens=16, tokenizer=FakeTokenizer(), model_max_seq_length=64,
        )
        self.assertTrue(second["already_prepared"])
        self.assertEqual(first["run"]["preparation_run_id"], second["run"]["preparation_run_id"])

    def test_force_creates_new_auditable_preparation_run(self):
        first = self.service.prepare_document(
            self.document_id, extraction_run_id=self.extraction_run_id,
            target_tokens=16, tokenizer=FakeTokenizer(), model_max_seq_length=64,
        )
        second = self.service.prepare_document(
            self.document_id, extraction_run_id=self.extraction_run_id,
            target_tokens=16, tokenizer=FakeTokenizer(), model_max_seq_length=64, force=True,
        )
        self.assertNotEqual(first["run"]["preparation_run_id"], second["run"]["preparation_run_id"])
        self.assertEqual(len(self.service.list_preparations(self.document_id)), 2)

    def test_refuses_target_above_model_maximum(self):
        with self.assertRaisesRegex(ValueError, "cannot exceed"):
            self.service.prepare_document(
                self.document_id, extraction_run_id=self.extraction_run_id,
                target_tokens=80, tokenizer=FakeTokenizer(), model_max_seq_length=64,
            )

    def test_refuses_invalid_tiny_target(self):
        with self.assertRaisesRegex(ValueError, "at least 16"):
            self.service.prepare_document(
                self.document_id, extraction_run_id=self.extraction_run_id,
                target_tokens=8, tokenizer=FakeTokenizer(), model_max_seq_length=64,
            )

    def test_detects_original_file_hash_change(self):
        original = self.root / self.document["storage_relpath"]
        original.write_bytes(b"changed")
        with self.assertRaisesRegex(Exception, "SHA-256"):
            self.service.prepare_document(
                self.document_id, extraction_run_id=self.extraction_run_id,
                target_tokens=16, tokenizer=FakeTokenizer(), model_max_seq_length=64,
            )

    def test_rejects_chunk_text_that_does_not_match_page_offsets(self):
        chunks_path = self.root / "data/workspaces/local_default/extractions" / self.document_id / self.extraction_run_id / "chunks.jsonl"
        rows = [json.loads(line) for line in chunks_path.read_text(encoding="utf-8").splitlines()]
        rows[0]["text"] = "fabricated text"
        chunks_path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
        with self.assertRaisesRegex(PreparationError, "does not match its recorded page character offsets"):
            self.service.prepare_document(
                self.document_id, extraction_run_id=self.extraction_run_id,
                target_tokens=16, tokenizer=FakeTokenizer(), model_max_seq_length=64,
            )

    def test_quarantines_exact_normalized_duplicates(self):
        # Create a registered two-page PDF because the registry's page count is authoritative.
        document = pymupdf.open()
        for _ in range(2):
            page = document.new_page()
            page.insert_text((72, 72), "EvidencePilot test page")
        pdf_bytes = document.tobytes()
        document.close()
        duplicate_registry = DocumentRegistry(self.root, workspace_id="duplicate_workspace")
        registered = duplicate_registry.register_pdf(pdf_bytes, "duplicate_paper.pdf")["document"]
        self.assertEqual(registered["page_count"], 2)

        # Build a second workspace's extraction using the same DB and valid schema.
        duplicate_service = DocumentPreparationService(
            self.root, workspace_id="duplicate_workspace"
        )
        duplicate_document_id = registered["document_id"]
        text = "The same evidence passage appears on both pages for duplicate detection."
        pages = [
            {
                "document_id": duplicate_document_id,
                "source_sha256": registered["source_sha256"],
                "page_number_physical": page_no,
                "normalized_text": text,
                "char_count": len(text),
            }
            for page_no in (1, 2)
        ]
        chunks = [
            {
                "chunk_id": f"duplicate-chunk-{page_no}",
                "document_id": duplicate_document_id,
                "source_sha256": registered["source_sha256"],
                "page_number_physical": page_no,
                "start_char_on_page": 0,
                "end_char_on_page": len(text),
                "text": text,
            }
            for page_no in (1, 2)
        ]
        run_id = "extract_duplicate_test"
        output_dir = self.root / "data/workspaces/duplicate_workspace/extractions" / duplicate_document_id / run_id
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "pages.jsonl").write_text("".join(json.dumps(x) + "\n" for x in pages), encoding="utf-8")
        (output_dir / "chunks.jsonl").write_text("".join(json.dumps(x) + "\n" for x in chunks), encoding="utf-8")
        report = {"document_id": duplicate_document_id, "source_sha256": registered["source_sha256"], "page_count": 2, "chunk_count": 2, "pages_flagged_for_review": []}
        (output_dir / "extraction_report.json").write_text(json.dumps(report), encoding="utf-8")
        manifest = {
            "document_id": duplicate_document_id,
            "extraction_run_id": run_id,
            "source": {"source_sha256": registered["source_sha256"]},
            "status": "completed",
            "page_count": 2,
            "chunk_count": 2,
        }
        (output_dir / "extraction_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        connection = sqlite3.connect(duplicate_registry.database_path)
        try:
            connection.execute(
                """CREATE TABLE IF NOT EXISTS document_extraction_runs (
                    extraction_run_id TEXT PRIMARY KEY, workspace_id TEXT NOT NULL,
                    document_id TEXT NOT NULL, source_sha256 TEXT NOT NULL, status TEXT NOT NULL,
                    config_json TEXT NOT NULL, started_at_utc TEXT NOT NULL, completed_at_utc TEXT,
                    output_relpath TEXT NOT NULL, pages_jsonl_relpath TEXT, chunks_jsonl_relpath TEXT,
                    report_json_relpath TEXT, page_count INTEGER, chunk_count INTEGER,
                    total_extracted_characters INTEGER, pages_flagged_json TEXT NOT NULL DEFAULT '[]',
                    error_type TEXT, error_message TEXT)"""
            )
            rel = output_dir.relative_to(self.root).as_posix()
            connection.execute(
                """INSERT INTO document_extraction_runs VALUES (
                    ?, ?, ?, ?, 'completed', '{}', '2026-12-06T00:00:00Z',
                    '2026-12-06T00:01:00Z', ?, ?, ?, ?, 2, 2, 0, '[]', NULL, NULL)""",
                (run_id, "duplicate_workspace", duplicate_document_id, registered["source_sha256"], rel,
                 (output_dir / "pages.jsonl").relative_to(self.root).as_posix(),
                 (output_dir / "chunks.jsonl").relative_to(self.root).as_posix(),
                 (output_dir / "extraction_report.json").relative_to(self.root).as_posix()),
            )
            connection.commit()
        finally:
            connection.close()
        # Ensure the duplicate workspace has its own splitter fixture.
        (self.root / "workers" / "prepare_indexable_chunks.py").write_text(
            (self.root / "workers" / "prepare_indexable_chunks.py").read_text(encoding="utf-8"),
            encoding="utf-8",
        )
        result = duplicate_service.prepare_document(
            duplicate_document_id, extraction_run_id=run_id,
            target_tokens=64, tokenizer=FakeTokenizer(), model_max_seq_length=128,
        )
        self.assertEqual(len(result["indexable_chunks"]), 1)
        self.assertEqual(len(result["quarantined_chunks"]), 1)
        self.assertEqual(
            result["quarantined_chunks"][0]["quarantine_reason"],
            "duplicate_exact_normalized_text",
        )

    def test_output_and_audit_record_exist(self):
        result = self.service.prepare_document(
            self.document_id, extraction_run_id=self.extraction_run_id,
            target_tokens=16, tokenizer=FakeTokenizer(), model_max_seq_length=64,
        )
        run = result["run"]
        for field in ("indexable_jsonl_relpath", "quarantined_jsonl_relpath", "metadata_json_relpath", "report_json_relpath"):
            self.assertTrue((self.root / run[field]).is_file())
        self.assertIn(run["status"], {"completed", "completed_with_warnings"})


if __name__ == "__main__":
    unittest.main(verbosity=2)
