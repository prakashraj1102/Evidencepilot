from __future__ import annotations

import hashlib
import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pymupdf

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC = PROJECT_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from evidencepilot.document_extraction import (  # noqa: E402
    DocumentExtractionService,
    ExtractionError,
)
from evidencepilot.document_registry import DocumentRegistry  # noqa: E402


WORKER_PATH = PROJECT_ROOT / "workers" / "process_research_pdf_docling.py"
SPEC = importlib.util.spec_from_file_location("docling_extraction_worker", WORKER_PATH)
if SPEC is None or SPEC.loader is None:
    raise RuntimeError("Could not load Docling extraction worker helpers.")
worker = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(worker)


def make_pdf() -> bytes:
    document = pymupdf.open()
    page = document.new_page()
    page.insert_text((72, 72), "EvidencePilot Docling adapter integration test.")
    payload = document.tobytes()
    document.close()
    return payload


class DoclingWorkerHelperTests(unittest.TestCase):
    def test_boundary_aware_chunks_preserve_exact_page_offsets(self) -> None:
        page_text = (
            "A research paper contains a structured table.\n\n"
            "The table preserves the relation between questions, passages, "
            "and the retrieval scores produced by the model. "
        )
        page_text = worker.normalize_whitespace(page_text)
        chunks = worker.split_page_text(page_text, chunk_size=65, overlap=12)
        self.assertGreater(len(chunks), 1)
        for chunk in chunks:
            self.assertEqual(
                page_text[chunk["start_char"]:chunk["end_char"]],
                chunk["text"],
            )
            self.assertEqual(chunk["char_count"], len(chunk["text"]))

    def test_whitespace_policy_preserves_markdown_structure(self) -> None:
        value = "# Heading\r\n\r\n| A | B |\r\n|---|---|\r\n| 1 | 2 |\r\n\r\n\r\nText"
        normalized = worker.normalize_whitespace(value)
        self.assertIn("# Heading\n\n", normalized)
        self.assertIn("| A | B |", normalized)
        self.assertIn("| 1 | 2 |", normalized)
        self.assertNotIn("\r", normalized)
        self.assertNotIn("\n\n\n", normalized)


class DoclingExtractionServiceTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.registry = DocumentRegistry(self.root, max_file_size_mb=2)
        self.document = self.registry.register_pdf(
            make_pdf(), "docling_adapter_test.pdf"
        )["document"]
        worker_path = self.root / "workers" / "process_research_pdf_docling.py"
        worker_path.parent.mkdir(parents=True, exist_ok=True)
        worker_path.write_text("# test worker placeholder\n", encoding="utf-8")
        self.service = DocumentExtractionService(
            self.root,
            parser_backend="docling",
            docling_python=sys.executable,
            docling_threads=2,
        )

    def tearDown(self) -> None:
        self.temp.cleanup()

    def _fake_successful_worker(self, command, **kwargs):
        def arg(name: str) -> str:
            return command[command.index(name) + 1]

        pdf_path = Path(arg("--pdf"))
        output_dir = Path(arg("--output-dir"))
        expected_pages = int(arg("--expected-page-count"))
        digest = hashlib.sha256(pdf_path.read_bytes()).hexdigest()
        document_id = digest[:20]
        page_text = "# Docling heading\n\nStructured extraction test passage with page provenance."
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "docling").mkdir(exist_ok=True)
        (output_dir / "markdown").mkdir(exist_ok=True)
        (output_dir / "tables").mkdir(exist_ok=True)
        (output_dir / "element_crops").mkdir(exist_ok=True)
        (output_dir / "docling" / "docling_document.json").write_text(
            '{"schema_name":"DoclingDocument"}', encoding="utf-8"
        )
        (output_dir / "structured_elements.jsonl").write_text(
            json.dumps({"element_id": "#/texts/0", "label": "text"}) + "\n",
            encoding="utf-8",
        )
        (output_dir / "markdown" / "page_001.md").write_text(
            page_text, encoding="utf-8"
        )
        (output_dir / "element_crops" / "page_001_picture_001.png").write_bytes(b"fake-image")

        page_row = {
            "document_id": document_id,
            "source_filename": pdf_path.name,
            "source_sha256": digest,
            "page_index_zero_based": 0,
            "page_number_physical": 1,
            "printed_page_number": None,
            "raw_text": page_text,
            "normalized_text": page_text,
            "char_count": len(page_text),
            "extractor": "Docling",
            "raw_text_format": "Docling Markdown",
            "structured_document_json": "docling/docling_document.json",
            "element_ids": ["#/texts/0"],
            "element_labels": ["text", "picture"],
            "layout_elements": [{
                "element_id": "#/pictures/0",
                "label": "picture",
                "page_numbers_physical": [1],
                "picture_image": "element_crops/page_001_picture_001.png",
            }],
            "markdown_relpath": "markdown/page_001.md",
        }
        chunk_id = hashlib.sha256(
            f"{document_id}|1|0|{page_text}".encode("utf-8")
        ).hexdigest()[:24]
        chunk_row = {
            "chunk_id": chunk_id,
            "document_id": document_id,
            "source_filename": pdf_path.name,
            "source_sha256": digest,
            "page_number_physical": 1,
            "printed_page_number": None,
            "section": None,
            "chunk_index_on_page": 0,
            "start_char_on_page": 0,
            "end_char_on_page": len(page_text),
            "char_count": len(page_text),
            "chunking_method": "boundary_aware_character_window_v1_docling_markdown",
            "chunk_size_chars": 1200,
            "overlap_chars": 180,
            "text": page_text,
            "extractor": "Docling",
            "structured_document_json": "docling/docling_document.json",
            "element_ids_on_page": ["#/texts/0"],
        }
        (output_dir / "pages.jsonl").write_text(
            json.dumps(page_row, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        (output_dir / "chunks.jsonl").write_text(
            json.dumps(chunk_row, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        report = {
            "document_id": document_id,
            "source_filename": pdf_path.name,
            "source_sha256": digest,
            "page_count": expected_pages,
            "total_extracted_characters": len(page_text),
            "page_count_with_little_or_no_text": 0,
            "pages_flagged_for_review": [],
            "chunk_count": 1,
            "extractor": "Docling",
            "docling_version": "2.156.0",
            "warnings": [],
            "layout_extraction": {"table_item_count": 0, "picture_item_count": 1},
            "outputs": {
                "structured_document_json": "docling/docling_document.json",
                "structured_elements_jsonl": "structured_elements.jsonl",
                "markdown_directory": "markdown",
                "element_crops_directory": "element_crops",
            },
        }
        (output_dir / "extraction_report.json").write_text(
            json.dumps(report, ensure_ascii=False), encoding="utf-8"
        )
        return subprocess.CompletedProcess(command, 0, stdout="PASS", stderr="")

    def test_docling_backend_preserves_contract_and_sidecar_paths(self) -> None:
        self.assertEqual(self.service.parser_backend, "docling")
        self.assertIsNone(self.service._process_pdf)

        with patch(
            "evidencepilot.document_extraction.subprocess.run",
            side_effect=self._fake_successful_worker,
        ):
            result = self.service.extract_document(self.document["document_id"])

        run = result["run"]
        self.assertEqual(run["status"], "completed")
        self.assertEqual(run["page_count"], 1)
        self.assertEqual(run["chunk_count"], 1)
        self.assertEqual(run["config"]["parser_backend"], "docling")

        extraction_dir = self.root / run["output_relpath"]
        pages = [json.loads(line) for line in (extraction_dir / "pages.jsonl").read_text().splitlines()]
        chunks = [json.loads(line) for line in (extraction_dir / "chunks.jsonl").read_text().splitlines()]
        page = pages[0]
        chunk = chunks[0]

        self.assertEqual(page["source_filename"], "docling_adapter_test.pdf")
        self.assertEqual(page["page_number_physical"], 1)
        self.assertEqual(page["normalized_text"][chunk["start_char_on_page"]:chunk["end_char_on_page"]], chunk["text"])
        self.assertTrue((self.root / page["markdown_relpath"]).is_file())
        self.assertTrue((self.root / page["structured_document_json"]).is_file())
        crop_path = page["layout_elements"][0]["picture_image"]
        self.assertTrue((self.root / crop_path).is_file())

        extraction_report = json.loads(
            (extraction_dir / "extraction_report.json").read_text(encoding="utf-8")
        )
        self.assertTrue(
            (self.root / extraction_report["outputs"]["structured_document_json"]).is_file()
        )
        self.assertEqual(extraction_report["hybrid_verification"]["backend"], "PyMuPDF")
        self.assertFalse(extraction_report["hybrid_verification"]["text_merge_performed"])
        verification_path = self.root / extraction_report["outputs"]["pymupdf_verification_report"]
        self.assertTrue(verification_path.is_file())
        self.assertIn("pymupdf_verification", page)
        self.assertTrue((self.root / page["pymupdf_reference_render"]).is_file())
        self.assertTrue(self.registry.verify_original(self.document["document_id"]))

    def test_docling_python_symlink_is_not_resolved_out_of_venv(self) -> None:
        venv_python = self.root / "fake-venv" / "bin" / "python"
        venv_python.parent.mkdir(parents=True)
        venv_python.symlink_to(sys.executable)
        service = DocumentExtractionService(
            self.root,
            parser_backend="docling",
            docling_python=venv_python,
        )
        self.assertTrue(service.docling_python.is_symlink())
        self.assertEqual(service.docling_python, venv_python.absolute())

    def test_docling_worker_failure_does_not_fall_back_to_pymupdf(self) -> None:
        def failed_worker(command, **kwargs):
            return subprocess.CompletedProcess(
                command, 2, stdout="", stderr="synthetic Docling worker failure"
            )

        with patch(
            "evidencepilot.document_extraction.subprocess.run",
            side_effect=failed_worker,
        ):
            with self.assertRaisesRegex(ExtractionError, "synthetic Docling worker failure"):
                self.service.extract_document(self.document["document_id"])

        runs = self.service.list_extractions(self.document["document_id"])
        self.assertEqual(runs[0]["status"], "failed")
        self.assertIsNone(self.service._process_pdf)


if __name__ == "__main__":
    unittest.main(verbosity=2)
