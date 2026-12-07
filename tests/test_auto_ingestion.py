from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pymupdf

SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))

from evidencepilot.auto_ingestion import (  # noqa: E402
    AUTO_POLICY_ID,
    AUTO_REVIEWER,
    AutoIngestionService,
    classify_chunks_for_auto_review,
)
from evidencepilot.document_registry import DocumentRegistry  # noqa: E402


class FakeTokenizer:
    def encode(self, text, add_special_tokens=True, truncation=False):
        return ([101] if add_special_tokens else []) + text.split() + ([102] if add_special_tokens else [])


class FakeModel:
    tokenizer = FakeTokenizer()
    max_seq_length = 256
    device = "cpu"

    def to(self, device):
        self.device = device
        return self


class FakeExtraction:
    def extract_document(self, document_id):
        return {
            "already_extracted": False,
            "run": {
                "extraction_run_id": "extract_fake",
                "document_id": document_id,
                "status": "completed",
                "page_count": 1,
                "chunk_count": 4,
                "pages_flagged_for_review": [],
            },
        }


class FakePreparation:
    def prepare_document(self, document_id, extraction_run_id, target_tokens, tokenizer, model_max_seq_length):
        self.kwargs = {
            "document_id": document_id,
            "extraction_run_id": extraction_run_id,
            "target_tokens": target_tokens,
            "model_max_seq_length": model_max_seq_length,
        }
        return {
            "already_prepared": False,
            "run": {
                "preparation_run_id": "prepare_fake",
                "document_id": document_id,
                "status": "completed",
                "input_chunk_count": 4,
                "indexable_chunk_count": 4,
                "quarantined_chunk_count": 0,
            },
        }


class FakeReview:
    def __init__(self, document_id):
        self.document_id = document_id
        self.decisions = []
        self.finalize_kwargs = None
        self.items = [
            {"chunk": {"chunk_id": "clean1", "text": "A complete research paragraph explaining retrieval and evidence. This sentence contains useful context.", "token_count_exact": 25, "page_start": 1}, "current_decision": "pending", "current_review": None},
            {"chunk": {"chunk_id": "table1", "text": "Header       Value       Score       Method\nA             1.00        0.80        Dense\nB             0.75        0.66        Sparse", "token_count_exact": 24, "page_start": 1}, "current_decision": "pending", "current_review": None},
            {"chunk": {"chunk_id": "short1", "text": "Table 2", "token_count_exact": 8, "page_start": 1}, "current_decision": "pending", "current_review": None},
            {"chunk": {"chunk_id": "dangling1", "text": "The approach improves recall.\nThe", "token_count_exact": 12, "page_start": 1}, "current_decision": "pending", "current_review": None},
        ]
        self.latest_snapshot = None

    def get_review_bundle(self, preparation_run_id):
        return {
            "items": self.items,
            "counts": {
                "approved": sum(i["current_decision"] == "approved" for i in self.items),
                "quarantined": sum(i["current_decision"] == "quarantined" for i in self.items),
                "pending": sum(i["current_decision"] == "pending" for i in self.items),
            },
            "latest_snapshot": self.latest_snapshot,
        }

    def record_decision(self, preparation_run_id, chunk_id, decision, *, reason_code=None, notes="", reviewer="local_user"):
        self.decisions.append({
            "chunk_id": chunk_id,
            "decision": decision,
            "reason_code": reason_code,
            "notes": notes,
            "reviewer": reviewer,
        })
        item = next(x for x in self.items if x["chunk"]["chunk_id"] == chunk_id)
        item["current_decision"] = decision
        item["current_review"] = {"reviewer": reviewer, "decision": decision}

    def finalize_review(self, preparation_run_id, *, review_mode="human", policy_id=None):
        self.finalize_kwargs = {"review_mode": review_mode, "policy_id": policy_id}
        approved = sum(x["current_decision"] == "approved" for x in self.items)
        quarantined = sum(x["current_decision"] == "quarantined" for x in self.items)
        return {
            "review_run_id": "review_fake",
            "approved_chunk_count": approved,
            "quarantined_chunk_count": quarantined,
        }


class FakeIndexing:
    def __init__(self, registry):
        self.registry = registry
        self.calls = []

    def list_index_runs(self, document_id=None):
        return []

    def index_document(self, document_id, review_run_id, *, apply, batch_size):
        self.calls.append((document_id, review_run_id, apply, batch_size))
        self.registry.update_status(document_id, "indexed", {"test": True})
        return {
            "status": "PASS_INDEXED_APPROVED_RESEARCH_DOCUMENT",
            "index_run_id": "index_fake",
            "approved_chunk_count": 1,
            "qdrant_point_count_for_document": 1,
            "collection": "evidencepilot_user_library_v1",
        }


class AutoIngestionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.registry = DocumentRegistry(self.root)
        pdf = pymupdf.open()
        page = pdf.new_page()
        page.insert_text((72, 72), "One page research test paper.")
        data = pdf.tobytes()
        pdf.close()
        self.registration = self.registry.register_pdf(data, "autotest.pdf")
        self.document = self.registration["document"]
        self.extraction = FakeExtraction()
        self.preparation = FakePreparation()
        self.review = FakeReview(self.document["document_id"])
        self.indexing = FakeIndexing(self.registry)
        self.service = AutoIngestionService(
            self.root,
            registry=self.registry,
            extraction_service=self.extraction,
            preparation_service=self.preparation,
            review_service=self.review,
            indexing_service=self.indexing,
            model_loader=lambda name, device: FakeModel(),
        )

    def tearDown(self):
        self.temp.cleanup()

    @staticmethod
    def _pdf_bytes():
        pdf = pymupdf.open()
        page = pdf.new_page()
        page.insert_text((72, 72), "Small content.")
        data = pdf.tobytes()
        pdf.close()
        return data

    def test_auto_policy_quarantines_obvious_content_risks(self):
        items = [
            {"chunk": {"chunk_id": "ok", "text": "A well-formed passage about evidence retrieval, methods, and evaluation with clear complete sentences.", "token_count_exact": 25, "page_start": 1}},
            {"chunk": {"chunk_id": "table", "text": "K       Method       P@K       MRR@K\n1       Hybrid       0.8       0.7\n3       Reranked     0.9       0.8", "token_count_exact": 30, "page_start": 1}},
            {"chunk": {"chunk_id": "footer", "text": "EvidencePilot | Lesson 07 | 3", "token_count_exact": 10, "page_start": 3}},
            {"chunk": {"chunk_id": "dangling", "text": "The explanation is useful.\nThe", "token_count_exact": 20, "page_start": 2}},
        ]
        result = classify_chunks_for_auto_review(items)
        self.assertEqual(result["ok"]["decision"], "approved")
        self.assertEqual(result["table"]["reason_code"], "malformed_or_uninterpretable_table")
        self.assertEqual(result["footer"]["reason_code"], "page_header_footer")
        self.assertEqual(result["dangling"]["reason_code"], "extraction_artifact_or_corrupted_text")

    def test_auto_policy_quarantines_separator_with_many_transformer_tokens_but_zero_bm25_tokens(self):
        separator = "|" + ("-" * 106) + "|" + ("-" * 66)
        items = [{
            "chunk": {
                "chunk_id": "separator_only",
                "text": separator,
                "token_count_exact": 208,
                "page_start": 8,
            }
        }]
        result = classify_chunks_for_auto_review(items)
        self.assertEqual(result["separator_only"]["decision"], "quarantined")
        self.assertEqual(
            result["separator_only"]["reason_code"],
            "extraction_artifact_or_corrupted_text",
        )
        self.assertIn("production BM25 tokenizer", result["separator_only"]["notes"])

    def test_auto_policy_keeps_searchable_mathematical_text_eligible(self):
        items = [{
            "chunk": {
                "chunk_id": "math_text",
                "text": "The objective uses loss L = -log p(y|x) + lambda times theta. Retrieval ranks passages by score(q, d).",
                "token_count_exact": 35,
                "page_start": 4,
            }
        }]
        result = classify_chunks_for_auto_review(items)
        self.assertEqual(result["math_text"]["decision"], "approved")

    def test_existing_automatic_snapshot_is_corrected_before_indexing(self):
        # Simulate the exact failure mode: an old completed automatic snapshot
        # approved a separator-only chunk. Reprocessing must append a correction
        # and index only the remaining approved content without re-extraction.
        self.review.items.append({
            "chunk": {
                "chunk_id": "separator_old_snapshot",
                "text": "|" + ("-" * 106) + "|" + ("-" * 66),
                "token_count_exact": 208,
                "page_start": 8,
            },
            "current_decision": "approved",
            "current_review": {"reviewer": AUTO_REVIEWER, "decision": "approved"},
        })
        for item in self.review.items[:]:
            if item["chunk"]["chunk_id"] in {"clean1", "separator_old_snapshot"}:
                item["current_decision"] = "approved"
                item["current_review"] = {"reviewer": AUTO_REVIEWER, "decision": "approved"}
            else:
                item["current_decision"] = "quarantined"
                item["current_review"] = {"reviewer": AUTO_REVIEWER, "decision": "quarantined"}
        review_dir = self.registry.workspace_root / "reviews" / self.document["document_id"] / "review_old"
        review_dir.mkdir(parents=True, exist_ok=True)
        manifest_path = review_dir / "review_manifest.json"
        manifest_path.write_text(
            json.dumps({
                "review_mode": "automatic",
                "automatic_review_policy_id": AUTO_POLICY_ID,
            }),
            encoding="utf-8",
        )
        self.review.latest_snapshot = {
            "status": "completed",
            "review_run_id": "review_old",
            "approved_chunk_count": 2,
            "quarantined_chunk_count": 3,
            "output_relpath": manifest_path.parent.relative_to(self.root).as_posix(),
        }

        result = self.service.process_document(self.document["document_id"])

        self.assertEqual(result["status"], "completed_with_warnings")
        self.assertIn("separator_old_snapshot", result["review"]["bm25_indexability_quarantined_chunk_ids"])
        correction = [row for row in self.review.decisions if row["chunk_id"] == "separator_old_snapshot"]
        self.assertEqual(len(correction), 1)
        self.assertEqual(correction[0]["decision"], "quarantined")
        self.assertEqual(correction[0]["reason_code"], "extraction_artifact_or_corrupted_text")
        self.assertEqual(len(self.indexing.calls), 1)
        self.assertEqual(self.indexing.calls[0][0], self.document["document_id"])

    def test_one_call_runs_all_stages_and_records_automatic_not_human_review(self):
        seen = []
        result = self.service.process_document(self.document["document_id"], callback=lambda *args: seen.append(args))
        self.assertEqual(result["status"], "completed_with_warnings")
        self.assertEqual(result["review"]["approved_chunk_count"], 1)
        self.assertEqual(result["review"]["quarantined_chunk_count"], 3)
        self.assertEqual(self.review.finalize_kwargs["review_mode"], "automatic")
        self.assertEqual(self.review.finalize_kwargs["policy_id"], AUTO_POLICY_ID)
        self.assertTrue(all(row["reviewer"] == AUTO_REVIEWER for row in self.review.decisions))
        self.assertEqual(len(self.indexing.calls), 1)
        self.assertTrue(any(item[0] == "indexing" for item in seen))
        self.assertEqual(self.registry.list_documents()[0]["status"], "indexed")

    def _install_docling_extraction_report(self, *, visual_pages=None, blocking_pages=None, include_verification=True):
        visual_pages = list(visual_pages or [])
        blocking_pages = list(blocking_pages or [])
        run_dir = self.registry.workspace_root / "extractions" / self.document["document_id"] / "extract_docling_test"
        run_dir.mkdir(parents=True, exist_ok=True)
        report_path = run_dir / "extraction_report.json"
        report = {
            "document_id": self.document["document_id"],
            "source_sha256": self.document["source_sha256"],
        }
        if include_verification:
            report["hybrid_verification"] = {
                "backend": "PyMuPDF",
                "pages_cross_checked": 2,
                "pages_needing_visual_review": visual_pages,
                "pages_blocking_indexing_pending_manual_check": blocking_pages,
                "status": "completed_with_review_flags" if visual_pages else "completed_no_threshold_alerts",
            }
        report_path.write_text(json.dumps(report), encoding="utf-8")
        relative_report = report_path.relative_to(self.root).as_posix()

        class DoclingFakeExtraction:
            def extract_document(_self, document_id):
                return {
                    "already_extracted": False,
                    "run": {
                        "extraction_run_id": "extract_docling_test",
                        "document_id": document_id,
                        "status": "completed",
                        "page_count": 2,
                        "chunk_count": 4,
                        "pages_flagged_for_review": visual_pages,
                        "config": {"parser_backend": "docling"},
                        "report_json_relpath": relative_report,
                    },
                }

        self.service.extraction = DoclingFakeExtraction()

    def test_docling_blocking_hybrid_pages_pause_before_preparation_and_indexing(self):
        self._install_docling_extraction_report(visual_pages=[2], blocking_pages=[2])
        result = self.service.process_document(self.document["document_id"])

        self.assertEqual(result["status"], "awaiting_manual_review")
        self.assertEqual(result["stages"]["hybrid_verification"]["status"], "requires_manual_review")
        self.assertEqual(result["stages"]["hybrid_verification"]["pages_blocking_indexing_pending_manual_check"], [2])
        self.assertFalse(hasattr(self.preparation, "kwargs"))
        self.assertEqual(self.review.decisions, [])
        self.assertEqual(self.indexing.calls, [])
        self.assertEqual(self.registry.list_documents()[0]["status"], "validated")

    def test_docling_visual_review_warning_without_blocking_pages_can_continue(self):
        self._install_docling_extraction_report(visual_pages=[2], blocking_pages=[])
        result = self.service.process_document(self.document["document_id"])

        self.assertEqual(result["status"], "completed_with_warnings")
        self.assertEqual(result["stages"]["hybrid_verification"]["status"], "completed_with_warnings")
        self.assertEqual(result["stages"]["hybrid_verification"]["pages_needing_visual_review"], [2])
        self.assertEqual(len(self.indexing.calls), 1)

    def test_docling_missing_pymupdf_verification_fails_closed(self):
        self._install_docling_extraction_report(include_verification=False)
        with self.assertRaisesRegex(Exception, "no valid PyMuPDF independent-verification summary"):
            self.service.process_document(self.document["document_id"])
        self.assertFalse(hasattr(self.preparation, "kwargs"))
        self.assertEqual(self.indexing.calls, [])
        self.assertEqual(self.registry.list_documents()[0]["status"], "failed")

    def test_preexisting_human_decision_is_not_overwritten(self):
        self.review.items[0]["current_decision"] = "approved"
        self.review.items[0]["current_review"] = {"reviewer": "local_user", "decision": "approved"}
        result = self.service.process_document(self.document["document_id"])
        self.assertEqual(result["status"], "awaiting_manual_review")
        self.assertEqual(self.review.decisions, [])
        self.assertEqual(self.indexing.calls, [])
        self.assertEqual(self.registry.list_documents()[0]["status"], "validated")

    def test_original_integrity_is_checked_before_processing(self):
        path = self.root / self.document["storage_relpath"]
        path.write_bytes(b"modified")
        with self.assertRaises(Exception):
            self.service.process_document(self.document["document_id"])
        self.assertEqual(self.indexing.calls, [])

    def test_concurrent_ingestion_for_same_document_is_rejected(self):
        self.service._create_run(self.document)
        with self.assertRaisesRegex(Exception, "already has an ingestion run in progress"):
            self.service._create_run(self.document)

    def test_auto_ingestion_run_is_persisted(self):
        self.service.process_document(self.document["document_id"])
        runs = self.service.list_auto_runs(self.document["document_id"])
        self.assertEqual(len(runs), 1)
        self.assertEqual(runs[0]["status"], "completed_with_warnings")
        self.assertIn("extraction", runs[0]["stages"])
        self.assertTrue((self.root / runs[0]["report_relpath"]).is_file())


if __name__ == "__main__":
    unittest.main()
