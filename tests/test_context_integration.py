from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from evidencepilot.context import ContextAssembler


class LibraryContextIntegrationTests(unittest.TestCase):
    def test_library_corpus_snapshot_is_accepted_by_existing_context_assembler(self):
        source = {
            "chunk_id": "chunk-library-1",
            "document_id": "doc-library-1",
            "document_title": "A Test Research Paper",
            "source_filename": "test-paper.pdf",
            "source_sha256": "a" * 64,
            "page_start": 3,
            "page_end": 3,
            "section_title": "Method",
            "section_path": ["Method"],
            "text": "A cross-encoder jointly scores a query and candidate passage.",
        }
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "library_corpus.jsonl"
            path.write_text(json.dumps(source) + "\n", encoding="utf-8")
            assembler = ContextAssembler(corpus_path=path)
            candidate = {
                **source,
                "rank": 1,
                "reranker_rank": 1,
                "cross_encoder_score": 4.2,
                "score_type": "raw_cross_encoder_logit_not_probability",
                "rrf_score": 0.03,
            }
            package = assembler.assemble(
                query="How does a cross-encoder score passages?",
                reranked_candidates=[candidate],
                top_k=1,
                max_estimated_tokens=1000,
                question_id="M1_5_TEST",
            )
            self.assertEqual(package["selected_source_count"], 1)
            source_out = package["sources"][0]
            self.assertEqual(source_out["source_filename"], "test-paper.pdf")
            self.assertEqual(source_out["page_start"], 3)
            self.assertEqual(source_out["source_sha256"], "a" * 64)
            self.assertEqual(source_out["source_id"], "S1")


if __name__ == "__main__":
    unittest.main()
