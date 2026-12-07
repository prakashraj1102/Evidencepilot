from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import pymupdf

import sys
PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC = PROJECT_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from evidencepilot.pymupdf_docling_verifier import (  # noqa: E402
    HybridVerificationError,
    verify_docling_extraction,
)


def make_pdf(text: str | None) -> bytes:
    document = pymupdf.open()
    page = document.new_page()
    if text:
        page.insert_text((72, 72), text)
    payload = document.tobytes()
    document.close()
    return payload


class PyMuPDFDoclingVerifierTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.pdf_path = self.root / "source.pdf"
        self.pdf_path.write_bytes(make_pdf(
            "Retrieval systems combine dense representations with lexical retrieval. "
            "Independent verification preserves source provenance and page geometry."
        ))
        self.digest = hashlib.sha256(self.pdf_path.read_bytes()).hexdigest()

    def tearDown(self) -> None:
        self.temp.cleanup()

    def test_writes_additive_comparison_and_original_page_render(self) -> None:
        with pymupdf.open(self.pdf_path) as document:
            reference_text = document[0].get_text("text", sort=True).strip()
        page = {
            "page_number_physical": 1,
            "normalized_text": "# Retrieval systems\n\n" + reference_text,
            "layout_elements": [{"element_id": "#/pictures/0", "label": "picture"}],
        }
        output = self.root / "verification"
        report = verify_docling_extraction(
            pdf_path=self.pdf_path,
            pages=[page],
            output_dir=output,
            expected_sha256=self.digest,
            max_render_pages=2,
        )

        self.assertEqual(report["physical_page_count"], 1)
        self.assertEqual(report["pages_cross_checked"], 1)
        self.assertEqual(report["rendered_reference_pages"], [1])
        self.assertTrue((output / "verification_report.json").is_file())
        self.assertTrue((output / "page_verification.jsonl").is_file())
        self.assertTrue((output / "reference_pages" / "page_001.png").is_file())

        row = json.loads((output / "page_verification.jsonl").read_text().splitlines()[0])
        self.assertIn("pymupdf_reference_text", row)
        self.assertIn("pymupdf_text_blocks", row)
        self.assertEqual(row["physical_page"], 1)

    def test_rejects_source_hash_mismatch(self) -> None:
        output = self.root / "verification"
        with self.assertRaises(HybridVerificationError):
            verify_docling_extraction(
                pdf_path=self.pdf_path,
                pages=[{"page_number_physical": 1, "normalized_text": "text"}],
                output_dir=output,
                expected_sha256="0" * 64,
            )
        self.assertFalse(output.exists())

    def test_flags_docling_page_with_missing_text(self) -> None:
        output = self.root / "verification"
        report = verify_docling_extraction(
            pdf_path=self.pdf_path,
            pages=[{"page_number_physical": 1, "normalized_text": ""}],
            output_dir=output,
            expected_sha256=self.digest,
        )
        self.assertEqual(report["pages_needing_visual_review"], [1])
        row = json.loads((output / "page_verification.jsonl").read_text().splitlines()[0])
        self.assertIn("docling_text_missing_vs_native_pdf_text", row["flags"])

    def test_refuses_to_overwrite_existing_verification_directory(self) -> None:
        output = self.root / "verification"
        output.mkdir()
        with self.assertRaises(FileExistsError):
            verify_docling_extraction(
                pdf_path=self.pdf_path,
                pages=[{"page_number_physical": 1, "normalized_text": "text"}],
                output_dir=output,
                expected_sha256=self.digest,
            )


if __name__ == "__main__":
    unittest.main(verbosity=2)
