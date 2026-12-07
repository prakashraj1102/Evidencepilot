from __future__ import annotations

import hashlib
import tempfile
import unittest
from pathlib import Path

import pymupdf

from evidencepilot.document_registry import (
    DocumentRegistry,
    PDFValidationError,
    RegistryIntegrityError,
)


def make_pdf(text: str | None = "A small EvidencePilot registry test PDF.") -> bytes:
    document = pymupdf.open()
    page = document.new_page()
    if text:
        page.insert_text((72, 72), text)
    payload = document.tobytes()
    document.close()
    return payload


class DocumentRegistryTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)
        self.registry = DocumentRegistry(self.root, max_file_size_mb=1)

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def test_registers_valid_pdf_and_preserves_original_bytes(self) -> None:
        payload = make_pdf()
        result = self.registry.register_pdf(payload, "causal_paper.pdf")

        self.assertFalse(result["is_duplicate"])
        record = result["document"]
        self.assertEqual(record["status"], "validated")
        self.assertEqual(record["page_count"], 1)
        self.assertEqual(record["source_sha256"], hashlib.sha256(payload).hexdigest())
        self.assertEqual(record["document_id"], record["source_sha256"][:20])
        stored = self.root / record["storage_relpath"]
        self.assertEqual(stored.read_bytes(), payload)
        self.assertTrue(self.registry.verify_original(record["document_id"]))

    def test_exact_duplicate_reuses_existing_document(self) -> None:
        payload = make_pdf()
        first = self.registry.register_pdf(payload, "paper_a.pdf")
        second = self.registry.register_pdf(payload, "renamed_copy.pdf")

        self.assertFalse(first["is_duplicate"])
        self.assertTrue(second["is_duplicate"])
        self.assertEqual(first["document"]["document_id"], second["document"]["document_id"])
        self.assertEqual(len(self.registry.list_documents()), 1)

    def test_valid_image_only_pdf_is_accepted_and_flagged(self) -> None:
        result = self.registry.register_pdf(make_pdf(text=None), "scanned.pdf")
        record = result["document"]
        self.assertEqual(record["pages_with_little_or_no_text"], 1)
        self.assertTrue(result["warnings"])
        self.assertEqual(record["status"], "validated")

    def test_rejects_wrong_extension(self) -> None:
        with self.assertRaises(PDFValidationError):
            self.registry.register_pdf(make_pdf(), "paper.txt")

    def test_rejects_wrong_signature(self) -> None:
        with self.assertRaises(PDFValidationError):
            self.registry.register_pdf(b"not a PDF", "paper.pdf")

    def test_rejects_invalid_pdf_even_if_header_exists(self) -> None:
        with self.assertRaises(PDFValidationError):
            self.registry.register_pdf(b"%PDF-1.7\nnot a real PDF", "broken.pdf")

    def test_rejects_empty_file(self) -> None:
        with self.assertRaises(PDFValidationError):
            self.registry.register_pdf(b"", "empty.pdf")

    def test_rejects_file_over_size_limit(self) -> None:
        with self.assertRaises(PDFValidationError):
            self.registry.register_pdf(make_pdf() + (b"x" * (1024 * 1024)), "large.pdf")

    def test_filename_is_display_only_and_path_is_safe(self) -> None:
        payload = make_pdf()
        result = self.registry.register_pdf(payload, "../../outside/paper.pdf")
        record = result["document"]
        self.assertEqual(record["original_filename"], "paper.pdf")
        self.assertTrue((self.root / record["storage_relpath"]).is_relative_to(self.root))
        self.assertFalse((self.root.parent / "outside").exists())

    def test_status_update_adds_audit_event(self) -> None:
        result = self.registry.register_pdf(make_pdf(), "paper.pdf")
        document_id = result["document"]["document_id"]
        self.registry.update_status(document_id, "processing", {"stage": "extraction"})
        self.assertEqual(self.registry.list_documents()[0]["status"], "processing")
        with self.registry._connect() as connection:
            event_types = [
                row[0]
                for row in connection.execute(
                    "SELECT event_type FROM document_events WHERE document_id = ?",
                    (document_id,),
                )
            ]
        self.assertIn("status_changed_to_processing", event_types)

    def test_corrupt_content_addressed_file_is_not_overwritten(self) -> None:
        payload = make_pdf()
        result = self.registry.register_pdf(payload, "paper.pdf")
        path = self.root / result["document"]["storage_relpath"]
        path.write_bytes(b"corrupted")
        with self.assertRaises(RegistryIntegrityError):
            self.registry.register_pdf(payload, "paper.pdf")
        self.assertEqual(path.read_bytes(), b"corrupted")


if __name__ == "__main__":
    unittest.main(verbosity=2)
