from __future__ import annotations

import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path

import pymupdf

from evidencepilot.document_registry import DocumentRegistry, RegistryIntegrityError
from evidencepilot.document_extraction import DocumentExtractionService


def make_pdf(text: str | None = "EvidencePilot extraction test paper.") -> bytes:
    document = pymupdf.open()
    page = document.new_page()
    if text:
        page.insert_text((72, 72), text)
    payload = document.tobytes()
    document.close()
    return payload


def write_stub_processor(project_root: Path) -> None:
    workers = project_root / "workers"
    workers.mkdir(parents=True, exist_ok=True)
    script = r'''from __future__ import annotations
import hashlib, json
from pathlib import Path
import pymupdf

def process_pdf(pdf_path: Path, output_dir: Path, chunk_size: int, overlap: int, min_page_chars: int):
    digest = hashlib.sha256(pdf_path.read_bytes()).hexdigest()
    document_id = digest[:20]
    pages = []
    chunks = []
    total_chars = 0
    flagged = []
    with pymupdf.open(pdf_path) as doc:
        for i, page in enumerate(doc):
            raw = page.get_text("text", sort=True)
            normalized = raw.strip()
            total_chars += len(normalized)
            if len(normalized) < min_page_chars:
                flagged.append(i + 1)
            pages.append({
                "document_id": document_id, "source_filename": pdf_path.name,
                "source_sha256": digest, "page_index_zero_based": i,
                "page_number_physical": i + 1, "printed_page_number": None,
                "raw_text": raw, "normalized_text": normalized,
                "char_count": len(normalized),
            })
            if normalized:
                chunks.append({
                    "chunk_id": hashlib.sha256(f"{document_id}|{i+1}|0|{normalized}".encode()).hexdigest()[:24],
                    "document_id": document_id, "source_filename": pdf_path.name,
                    "source_sha256": digest, "page_number_physical": i + 1,
                    "printed_page_number": None, "section": None,
                    "chunk_index_on_page": 0, "start_char_on_page": 0,
                    "end_char_on_page": len(normalized), "char_count": len(normalized),
                    "chunking_method": "test_stub", "chunk_size_chars": chunk_size,
                    "overlap_chars": overlap, "text": normalized,
                })
        page_count = len(doc)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "pages.jsonl").write_text("".join(json.dumps(x)+"\n" for x in pages), encoding="utf-8")
    (output_dir / "chunks.jsonl").write_text("".join(json.dumps(x)+"\n" for x in chunks), encoding="utf-8")
    report = {
        "document_id": document_id, "source_filename": pdf_path.name,
        "source_path_at_processing": str(pdf_path), "source_sha256": digest,
        "page_count": page_count, "total_extracted_characters": total_chars,
        "pages_flagged_for_review": flagged, "chunk_count": len(chunks),
        "outputs": {"pages_jsonl": str(output_dir / "pages.jsonl"), "chunks_jsonl": str(output_dir / "chunks.jsonl")},
    }
    (output_dir / "extraction_report.json").write_text(json.dumps(report), encoding="utf-8")
    return report
'''
    (workers / "process_research_pdf.py").write_text(script, encoding="utf-8")


class DocumentExtractionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)
        self.registry = DocumentRegistry(self.root, max_file_size_mb=2)
        write_stub_processor(self.root)
        # Force a fresh import of the temporary test processor.
        sys.modules.pop("evidencepilot_existing_pdf_processor", None)
        self.service = DocumentExtractionService(self.root)

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def register(self, text: str | None = "EvidencePilot extraction test paper.") -> dict:
        return self.registry.register_pdf(make_pdf(text), "original_research_paper.pdf")["document"]

    def test_extracts_page_aware_outputs_and_preserves_original(self) -> None:
        record = self.register()
        original_path = self.root / record["storage_relpath"]
        original_bytes = original_path.read_bytes()

        result = self.service.extract_document(record["document_id"])
        run = result["run"]
        self.assertFalse(result["already_extracted"])
        self.assertEqual(run["status"], "completed")
        self.assertEqual(run["page_count"], 1)
        self.assertEqual(run["chunk_count"], 1)
        self.assertTrue(self.registry.verify_original(record["document_id"]))
        self.assertEqual(original_path.read_bytes(), original_bytes)

        pages_path = self.root / run["pages_jsonl_relpath"]
        chunks_path = self.root / run["chunks_jsonl_relpath"]
        page_row = json.loads(pages_path.read_text(encoding="utf-8").splitlines()[0])
        chunk_row = json.loads(chunks_path.read_text(encoding="utf-8").splitlines()[0])
        self.assertEqual(page_row["source_filename"], "original_research_paper.pdf")
        self.assertTrue(page_row["source_stored_filename"].endswith(".pdf"))
        self.assertEqual(chunk_row["page_number_physical"], 1)
        self.assertEqual(chunk_row["source_sha256"], record["source_sha256"])

    def test_scanned_pdf_is_completed_with_review_warning(self) -> None:
        record = self.register(text=None)
        result = self.service.extract_document(record["document_id"])
        run = result["run"]
        self.assertEqual(run["status"], "completed_with_warnings")
        self.assertEqual(run["pages_flagged_for_review"], [1])
        self.assertEqual(run["chunk_count"], 0)

    def test_same_hash_and_config_reuses_previous_successful_run(self) -> None:
        record = self.register()
        first = self.service.extract_document(record["document_id"])
        second = self.service.extract_document(record["document_id"])
        self.assertFalse(first["already_extracted"])
        self.assertTrue(second["already_extracted"])
        self.assertEqual(first["run"]["extraction_run_id"], second["run"]["extraction_run_id"])
        self.assertEqual(len(self.service.list_extractions(record["document_id"])), 1)

    def test_force_creates_a_new_auditable_run(self) -> None:
        record = self.register()
        first = self.service.extract_document(record["document_id"])
        second = self.service.extract_document(record["document_id"], force=True)
        self.assertNotEqual(first["run"]["extraction_run_id"], second["run"]["extraction_run_id"])
        self.assertEqual(len(self.service.list_extractions(record["document_id"])), 2)

    def test_refuses_to_extract_if_original_file_hash_changed(self) -> None:
        record = self.register()
        stored = self.root / record["storage_relpath"]
        stored.write_bytes(b"tampered")
        with self.assertRaises(RegistryIntegrityError):
            self.service.extract_document(record["document_id"])

    def test_reuse_still_verifies_original_integrity(self) -> None:
        record = self.register()
        self.service.extract_document(record["document_id"])
        stored = self.root / record["storage_relpath"]
        stored.write_bytes(b"tampered after extraction")
        with self.assertRaises(RegistryIntegrityError):
            self.service.extract_document(record["document_id"])

    def test_invalid_chunk_configuration_is_rejected(self) -> None:
        record = self.register()
        with self.assertRaises(ValueError):
            self.service.extract_document(record["document_id"], chunk_size=100, overlap=100)

    def test_missing_registered_document_is_rejected(self) -> None:
        with self.assertRaises(KeyError):
            self.service.extract_document("does_not_exist")


if __name__ == "__main__":
    unittest.main(verbosity=2)
