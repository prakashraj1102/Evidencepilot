from __future__ import annotations

import sys
import json
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pymupdf

SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))

from evidencepilot.auto_ingestion import AutoIngestionService  # noqa: E402
from evidencepilot.document_registry import DocumentRegistry  # noqa: E402


class TinyTokenizer:
    def encode(self, text, add_special_tokens=True, truncation=False):
        ids = list(range(len(text.split())))
        return ([101] + ids + [102]) if add_special_tokens else ids


class TinyModel:
    tokenizer = TinyTokenizer()
    max_seq_length = 256
    device = "cpu"

    def get_sentence_embedding_dimension(self):
        return 8

    def encode(self, texts, **kwargs):
        matrix = []
        for text in texts:
            vec = np.zeros(8, dtype=np.float32)
            vec[0] = 1.0
            matrix.append(vec)
        return np.vstack(matrix)

    def to(self, device):
        self.device = device
        return self


class FakePointStruct:
    def __init__(self, id, vector, payload):
        self.id, self.vector, self.payload = id, vector, payload


class FakeVectorParams:
    def __init__(self, size, distance):
        self.size, self.distance = size, distance


class FakePointIdsList:
    def __init__(self, points):
        self.points = points


class FakeQdrantModels:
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
        return types.SimpleNamespace(config=types.SimpleNamespace(params=types.SimpleNamespace(
            vectors=types.SimpleNamespace(size=self.collections[collection_name]["dimension"], distance="Cosine")
        )))

    def scroll(self, collection_name, limit=256, offset=None, **kwargs):
        points = list(self.collections[collection_name]["points"].values())
        return points, None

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
        values = list(self.collections[collection_name]["points"].values())
        return types.SimpleNamespace(points=values[:limit])

    def close(self):
        self.closed = True


class FakeBM25:
    def __init__(self, corpus, k1=1.5, b=0.75):
        self.corpus = corpus

    def get_scores(self, query):
        return np.zeros(len(self.corpus), dtype=float)


class AutoIngestionEndToEndTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        fake_torch = types.SimpleNamespace(cuda=types.SimpleNamespace(is_available=lambda: False))
        self.torch_patch = patch.dict(sys.modules, {"torch": fake_torch})
        self.torch_patch.start()
        self.addCleanup(self.torch_patch.stop)
        workers = self.root / "workers"
        workers.mkdir()
        # Use deterministic test adapters for the project's established processor
        # and splitter APIs. This makes the integration test self-contained.
        (workers / "process_research_pdf.py").write_text(r'''from __future__ import annotations
import hashlib, json, re
from pathlib import Path
import pymupdf

def _write_jsonl(path, rows):
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")

def _normal(text):
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    return re.sub(r"\n{3,}", "\n\n", "\n".join(line.rstrip() for line in text.split("\n")).strip())

def process_pdf(pdf_path, output_dir, chunk_size, overlap, min_page_chars):
    pdf_path = Path(pdf_path)
    digest = hashlib.sha256(pdf_path.read_bytes()).hexdigest()
    document_id = digest[:20]
    pages, chunks = [], []
    with pymupdf.open(pdf_path) as pdf:
        for index, page in enumerate(pdf):
            raw = page.get_text("text", sort=True)
            text = _normal(raw)
            page_number = index + 1
            pages.append({"document_id": document_id, "source_filename": pdf_path.name,
                "source_sha256": digest, "page_index_zero_based": index,
                "page_number_physical": page_number, "raw_text": raw,
                "normalized_text": text, "char_count": len(text)})
            if text:
                chunk_id = hashlib.sha256(f"{document_id}|{page_number}|0|{text}".encode("utf-8")).hexdigest()[:24]
                chunks.append({"chunk_id": chunk_id, "document_id": document_id,
                    "source_filename": pdf_path.name, "source_sha256": digest,
                    "page_number_physical": page_number, "printed_page_number": None,
                    "chunk_index_on_page": 0, "start_char_on_page": 0,
                    "end_char_on_page": len(text), "char_count": len(text),
                    "chunking_method": "test_adapter", "chunk_size_chars": chunk_size,
                    "overlap_chars": overlap, "text": text})
        page_count = len(pdf)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    _write_jsonl(output_dir / "pages.jsonl", pages)
    _write_jsonl(output_dir / "chunks.jsonl", chunks)
    report = {"document_id": document_id, "source_filename": pdf_path.name,
        "source_sha256": digest, "page_count": page_count,
        "total_extracted_characters": sum(item["char_count"] for item in pages),
        "page_count_with_little_or_no_text": 0, "pages_flagged_for_review": [],
        "chunk_count": len(chunks), "extractor": "PyMuPDF test adapter",
        "pymupdf_version": "test", "outputs": {}}
    (output_dir / "extraction_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
''', encoding="utf-8")
        (workers / "prepare_indexable_chunks.py").write_text(r'''def count_tokens(tokenizer, text):
    return len(tokenizer.encode(text, add_special_tokens=True, truncation=False))

def split_text_to_target(text, tokenizer, target_tokens):
    if count_tokens(tokenizer, text) <= target_tokens:
        return [text.strip()] if text.strip() else []
    parts, current = [], []
    for word in text.split():
        candidate = " ".join(current + [word])
        if current and count_tokens(tokenizer, candidate) > target_tokens:
            parts.append(" ".join(current))
            current = [word]
        else:
            current.append(word)
    if current:
        parts.append(" ".join(current))
    return parts
''', encoding="utf-8")
        self.registry = DocumentRegistry(self.root)
        pdf = pymupdf.open()
        page = pdf.new_page()
        page.insert_textbox(pymupdf.Rect(50, 50, 540, 720), (
            "Retrieval systems combine dense semantic search and lexical search to discover evidence. "
            "A reranking stage scores candidate passages with the query to improve the ordering of evidence. "
            "Researchers should inspect evaluation metrics and preserve document page provenance. "
            "Careful source tracking makes each retrieved passage traceable to its original research document."
        ), fontsize=11)
        self.pdf_bytes = pdf.tobytes()
        pdf.close()
        self.fake_qdrant = FakeQdrant()
        self.service = AutoIngestionService(
            self.root,
            workspace_id="local_default",
            device="cpu",
            registry=self.registry,
            model_loader=lambda name, device: TinyModel(),
        )
        self.service.indexing.qdrant_client_factory = lambda path: self.fake_qdrant
        self.service.indexing.qdrant_models = FakeQdrantModels

    def tearDown(self):
        self.temp.cleanup()

    @staticmethod
    def make_pdf(text):
        pdf = pymupdf.open()
        page = pdf.new_page()
        page.insert_textbox(pymupdf.Rect(50, 50, 540, 720), text, fontsize=11)
        data = pdf.tobytes()
        pdf.close()
        return data

    def test_upload_to_registered_extracted_prepared_auto_reviewed_and_indexed(self):
        with patch.dict(sys.modules, {"rank_bm25": types.SimpleNamespace(BM25Okapi=FakeBM25)}):
            result = self.service.ingest_pdf(self.pdf_bytes, "single_go_test.pdf")
        self.assertIn(result["status"], {"completed", "completed_with_warnings"}, result)
        self.assertEqual(self.registry.list_documents()[0]["original_filename"], "single_go_test.pdf")
        self.assertGreaterEqual(result["review"]["approved_chunk_count"], 1)
        self.assertEqual(result["index"]["qdrant_point_count_for_document"], result["review"]["approved_chunk_count"])
        self.assertTrue(self.fake_qdrant.collection_exists("evidencepilot_user_library_v1"))
        points = self.fake_qdrant.collections["evidencepilot_user_library_v1"]["points"]
        self.assertEqual(len(points), result["review"]["approved_chunk_count"])
        doc = self.registry.list_documents()[0]
        self.assertEqual(doc["status"], "indexed")
        auto_runs = self.service.list_auto_runs(doc["document_id"])
        self.assertEqual(auto_runs[0]["status"], result["status"])
        self.assertTrue((self.root / auto_runs[0]["report_relpath"]).is_file())
        review_snapshot = self.service.review.list_snapshots(result["preparation_run_id"])
        self.assertEqual(len(review_snapshot), 1)
        review_manifest_path = self.root / review_snapshot[0]["output_relpath"] / "review_manifest.json"
        review_manifest = json.loads(review_manifest_path.read_text(encoding="utf-8"))
        self.assertEqual(review_manifest["review_mode"], "automatic")
        self.assertFalse(review_manifest["human_review_complete"])
        self.assertTrue(review_manifest["automatic_review_complete"])
        quarantine_path = self.root / review_manifest["outputs"]["quarantined_chunks_jsonl"]
        if quarantine_path.read_text(encoding="utf-8").strip():
            quarantined = [json.loads(line) for line in quarantine_path.read_text(encoding="utf-8").splitlines() if line.strip()]
            self.assertTrue(all("automatic_quarantine_reason" in row for row in quarantined))
            self.assertTrue(all("human_quarantine_reason" not in row for row in quarantined))
        self.assertEqual(result["index"]["status"], "PASS_INDEXED_APPROVED_RESEARCH_DOCUMENT")

    def test_multiple_uploaded_papers_share_library_collection_without_overwrite(self):
        second_pdf = self.make_pdf(
            "Dense retrieval encodes passages and questions as vectors. "
            "Lexical retrieval uses exact token overlap to find candidate passages. "
            "Hybrid retrieval can combine these rankings to improve evidence discovery. "
            "Researchers should compare retrieval quality using measured relevance metrics."
        )
        with patch.dict(sys.modules, {"rank_bm25": types.SimpleNamespace(BM25Okapi=FakeBM25)}):
            first = self.service.ingest_pdf(self.pdf_bytes, "first_paper.pdf")
            second = self.service.ingest_pdf(second_pdf, "second_paper.pdf")
        self.assertIn(first["status"], {"completed", "completed_with_warnings"})
        self.assertIn(second["status"], {"completed", "completed_with_warnings"})
        docs = self.registry.list_documents()
        self.assertEqual(len(docs), 2)
        self.assertTrue(all(doc["status"] == "indexed" for doc in docs))
        collection = self.fake_qdrant.collections["evidencepilot_user_library_v1"]
        payload_docs = {point.payload["document_id"] for point in collection["points"].values()}
        self.assertEqual(payload_docs, {doc["document_id"] for doc in docs})
        self.assertEqual(
            len(collection["points"]),
            first["index"]["approved_chunk_count"] + second["index"]["approved_chunk_count"],
        )

    def test_duplicate_pdf_is_not_reembedded_or_reindexed(self):
        with patch.dict(sys.modules, {"rank_bm25": types.SimpleNamespace(BM25Okapi=FakeBM25)}):
            first = self.service.ingest_pdf(self.pdf_bytes, "single_go_test.pdf")
            second = self.service.ingest_pdf(self.pdf_bytes, "renamed_same_bytes.pdf")
        self.assertNotEqual(first["status"], "failed")
        self.assertEqual(second["status"], "already_indexed")
        self.assertTrue(second["already_indexed"])


if __name__ == "__main__":
    unittest.main()
