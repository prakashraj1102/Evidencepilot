"""One-click, auditable PDF ingestion for EvidencePilot M1.6.

Automatic decisions are deterministic policy decisions, not human review. Content
that trips a conservative rule is quarantined; only policy-approved candidates
are indexed. All existing stage outputs and append-only review rows are retained.
"""
from __future__ import annotations

import json
import re
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from .document_registry import DocumentRegistry
from .document_extraction import DocumentExtractionService
from .document_preparation import DocumentPreparationService
from .document_review import DocumentChunkReviewService
from .document_indexing import DocumentIndexingService, tokenize_bm25

DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
AUTO_POLICY_ID = "evidencepilot_auto_quality_v1"
AUTO_REVIEWER = "evidencepilot:auto_quality_policy_v1"

StageCallback = Callable[[str, str, dict[str, Any]], None]


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            if not line.strip():
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ValueError(f"Expected JSON object at {path}:{line_no}.")
            rows.append(value)
    return rows


def _word_set(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", text.casefold()))


def _strip_footer_lines(text: str) -> str:
    lines = []
    for line in text.splitlines():
        if re.match(r"^\s*EvidencePilot\s*\|", line, re.IGNORECASE):
            continue
        lines.append(line)
    return "\n".join(lines).strip()


def classify_chunks_for_auto_review(items: list[dict[str, Any]]) -> dict[str, dict[str, str]]:
    """Apply conservative, explainable checks to prepared candidates.

    The checks identify obvious extraction artefacts, table-like flattened
    blocks, very short fragments, and footer-only records. This is not semantic
    judgement and does not prove that an approved passage is scientifically
    correct or useful.
    """
    decisions: dict[str, dict[str, str]] = {}
    chunks = [item["chunk"] for item in items]

    for index, chunk in enumerate(chunks):
        chunk_id = str(chunk["chunk_id"])
        text = str(chunk.get("text") or "").strip()
        token_count = int(chunk.get("token_count_exact") or 0)
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        non_footer_text = _strip_footer_lines(text)
        has_footer = len(non_footer_text) < len(text)
        reason: str | None = None
        note = "Passed deterministic provenance, text and structure checks under the automatic quality policy."

        # A flattened table with repeated multi-column rows is too ambiguous to
        # index as prose. Do not guess the meaning of column/value alignment.
        aligned_table_lines = 0
        for line in lines:
            cells = re.split(r"\s{2,}", line.strip())
            if len(cells) >= 4:
                aligned_table_lines += 1
        if aligned_table_lines >= 2:
            reason = "malformed_or_uninterpretable_table"
            note = (
                f"Automatic policy detected {aligned_table_lines} multi-column aligned lines. "
                "The PDF extractor does not preserve verified table row/column structure."
            )

        # Enforce the exact lexical tokenizer used by production BM25 before
        # approving a passage. SentenceTransformer token counts alone do not
        # establish that a chunk is searchable in the hybrid index.
        if reason is None and not tokenize_bm25(text):
            reason = "extraction_artifact_or_corrupted_text"
            note = (
                "The prepared passage contains no lexical tokens under EvidencePilot's "
                "production BM25 tokenizer. It is preserved in quarantine because it "
                "cannot participate in the hybrid lexical index."
            )

        # A footer by itself has no useful passage context.
        if reason is None and has_footer and len(_word_set(non_footer_text)) < 10:
            reason = "page_header_footer"
            note = "The chunk contains only a repeated document/page footer and no substantive passage text."

        # Very short fragments are ambiguous; retain them in quarantine for
        # later manual recovery rather than silently embedding them.
        if reason is None and token_count < 20:
            reason = "not_research_evidence"
            note = (
                f"The prepared chunk has only {token_count} tokenizer tokens. "
                "Automatic policy quarantines very short fragments because they may be labels, headers or isolated artefacts."
            )

        # A chunk ending with a standalone function/article word is likely cut
        # in the middle of a sentence at a page or extraction boundary.
        if reason is None and re.search(
            r"(?:^|\n)\s*(?:the|a|an|this|these|those|and|or|but|of|to|for|with|by|because)\s*$",
            text,
            re.IGNORECASE,
        ):
            reason = "extraction_artifact_or_corrupted_text"
            note = "The passage ends with a standalone dangling word and appears to be cut off mid-sentence."

        # If a chunk has a footer and its remaining words are almost entirely
        # contained in another chunk on the same page, quarantine the redundant
        # footer-bearing copy. Require a high containment threshold to avoid
        # suppressing ordinary overlapping chunks.
        if reason is None and has_footer:
            own_words = _word_set(non_footer_text)
            page = int(chunk.get("page_start") or 0)
            for other_index, other in enumerate(chunks):
                if other_index == index or int(other.get("page_start") or 0) != page:
                    continue
                other_words = _word_set(_strip_footer_lines(str(other.get("text") or "")))
                if len(own_words) >= 10 and len(other_words) >= len(own_words):
                    containment = len(own_words & other_words) / max(1, len(own_words))
                    if containment >= 0.95:
                        reason = "duplicated_or_redundant"
                        note = (
                            "The non-footer text is at least 95% contained in another passage on the same page; "
                            "the footer-bearing copy is treated as redundant."
                        )
                        break

        if reason is None:
            decisions[chunk_id] = {"decision": "approved", "reason_code": "", "notes": note}
        else:
            decisions[chunk_id] = {"decision": "quarantined", "reason_code": reason, "notes": note}
    return decisions


class AutoIngestionError(RuntimeError):
    """Raised when the automatic upload-to-index pipeline cannot safely finish."""


class AutoIngestionService:
    """Coordinate the existing M1.1–M1.5 services behind one upload action."""

    def __init__(
        self,
        project_root: str | Path,
        workspace_id: str = "local_default",
        model_name: str = DEFAULT_MODEL,
        qdrant_collection: str = "evidencepilot_user_library_v1",
        qdrant_path: str | Path = "data/qdrant_evidencepilot",
        device: str = "auto",
        *,
        registry: DocumentRegistry | None = None,
        extraction_service: DocumentExtractionService | None = None,
        preparation_service: DocumentPreparationService | None = None,
        review_service: DocumentChunkReviewService | None = None,
        indexing_service: DocumentIndexingService | None = None,
        model_loader: Callable[..., Any] | None = None,
    ) -> None:
        self.project_root = Path(project_root).expanduser().resolve()
        self.workspace_id = workspace_id
        self.model_name = model_name
        self.device = device
        self.registry = registry or DocumentRegistry(self.project_root, workspace_id=workspace_id)
        self.extraction = extraction_service or DocumentExtractionService(
            self.project_root, workspace_id=workspace_id
        )
        self.preparation = preparation_service or DocumentPreparationService(
            self.project_root, workspace_id=workspace_id, model_name=model_name
        )
        self.review = review_service or DocumentChunkReviewService(
            self.project_root, workspace_id=workspace_id
        )
        self._model = None
        self._model_loader_override = model_loader
        self.indexing = indexing_service or DocumentIndexingService(
            self.project_root,
            workspace_id=workspace_id,
            model_name=model_name,
            qdrant_path=qdrant_path,
            collection_name=qdrant_collection,
            device=device,
            model_loader=self._shared_model_loader,
        )
        self.workspace_root = self.registry.workspace_root
        self.auto_root = self.workspace_root / "auto_ingestion"
        self.database_path = self.registry.database_path
        self._initialize_schema()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.database_path, timeout=30)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        connection.execute("PRAGMA busy_timeout = 30000")
        return connection

    @contextmanager
    def _connection(self):
        connection = self._connect()
        try:
            yield connection
            connection.commit()
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()

    def _initialize_schema(self) -> None:
        with self._connection() as connection:
            connection.execute("PRAGMA journal_mode = WAL")
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS document_auto_ingestion_runs (
                    auto_run_id TEXT PRIMARY KEY,
                    workspace_id TEXT NOT NULL,
                    document_id TEXT NOT NULL,
                    source_sha256 TEXT NOT NULL CHECK(length(source_sha256) = 64),
                    status TEXT NOT NULL CHECK(status IN (
                        'running', 'completed', 'completed_with_warnings',
                        'quarantined', 'failed', 'awaiting_manual_review'
                    )),
                    mode TEXT NOT NULL,
                    policy_id TEXT NOT NULL,
                    stages_json TEXT NOT NULL DEFAULT '{}',
                    started_at_utc TEXT NOT NULL,
                    completed_at_utc TEXT,
                    report_relpath TEXT,
                    error_type TEXT,
                    error_message TEXT,
                    FOREIGN KEY(workspace_id, document_id)
                        REFERENCES documents(workspace_id, document_id) ON DELETE RESTRICT
                );
                CREATE INDEX IF NOT EXISTS idx_auto_ingestion_document
                    ON document_auto_ingestion_runs(workspace_id, document_id, started_at_utc DESC);
                """
            )

    def _shared_model_loader(self, model_name: str, device: str = "cpu"):
        if model_name != self.model_name:
            raise AutoIngestionError(f"Unexpected embedding model requested: {model_name}")
        if self._model_loader_override is not None:
            if self._model is None:
                self._model = self._model_loader_override(model_name, device=device)
            return self._model
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as exc:
                raise AutoIngestionError("sentence-transformers is required in the active .venv.") from exc
            self._model = SentenceTransformer(model_name, device=device)
        else:
            current_device = str(getattr(self._model, "device", device))
            if current_device != device and hasattr(self._model, "to"):
                self._model.to(device)
        return self._model

    def _get_model(self):
        try:
            import torch
            resolved = "cuda" if self.device == "auto" and torch.cuda.is_available() else self.device
            if resolved == "auto":
                resolved = "cpu"
            if resolved == "cuda" and not torch.cuda.is_available():
                raise AutoIngestionError("CUDA requested but PyTorch CUDA is unavailable.")
        except ImportError:
            if self.device == "cuda":
                raise AutoIngestionError("CUDA requested but PyTorch is unavailable.")
            resolved = "cpu"
        return self._shared_model_loader(self.model_name, device=resolved)

    def _create_run(self, document: dict[str, Any]) -> str:
        auto_run_id = "auto_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ") + "_" + uuid.uuid4().hex[:8]
        with self._connection() as connection:
            # Serialize the in-flight check and insertion so two Streamlit
            # sessions cannot concurrently review/index the same document.
            connection.execute("BEGIN IMMEDIATE")
            active = connection.execute(
                """SELECT auto_run_id, started_at_utc FROM document_auto_ingestion_runs
                   WHERE workspace_id=? AND document_id=? AND status='running'
                   ORDER BY started_at_utc DESC LIMIT 1""",
                (self.workspace_id, document["document_id"]),
            ).fetchone()
            if active is not None:
                raise AutoIngestionError(
                    f"This document already has an ingestion run in progress ({active['auto_run_id']}). "
                    "Do not start a second run for the same PDF. Check the existing run before retrying."
                )
            connection.execute(
                """INSERT INTO document_auto_ingestion_runs (
                    auto_run_id, workspace_id, document_id, source_sha256, status,
                    mode, policy_id, stages_json, started_at_utc
                ) VALUES (?, ?, ?, ?, 'running', 'automatic', ?, '{}', ?)""",
                (auto_run_id, self.workspace_id, document["document_id"], document["source_sha256"], AUTO_POLICY_ID, _utc_now()),
            )
        return auto_run_id

    def _stage(
        self,
        auto_run_id: str,
        name: str,
        status: str,
        details: dict[str, Any] | None = None,
        callback: StageCallback | None = None,
    ) -> None:
        with self._connection() as connection:
            row = connection.execute(
                "SELECT stages_json FROM document_auto_ingestion_runs WHERE auto_run_id=? AND workspace_id=?",
                (auto_run_id, self.workspace_id),
            ).fetchone()
            if row is None:
                raise AutoIngestionError(f"Auto-ingestion run not found: {auto_run_id}")
            stages = json.loads(row["stages_json"] or "{}")
            stages[name] = {"status": status, "updated_at_utc": _utc_now(), "details": details or {}}
            connection.execute(
                "UPDATE document_auto_ingestion_runs SET stages_json=? WHERE auto_run_id=? AND workspace_id=?",
                (json.dumps(stages, ensure_ascii=False, sort_keys=True), auto_run_id, self.workspace_id),
            )
        if callback:
            callback(name, status, details or {})

    def _finish(
        self,
        auto_run_id: str,
        status: str,
        report: dict[str, Any],
        error: Exception | None = None,
    ) -> dict[str, Any]:
        report["status"] = status
        report["completed_at_utc"] = _utc_now()
        output_dir = self.auto_root / report["document_id"] / auto_run_id
        output_dir.mkdir(parents=True, exist_ok=True)
        report_path = output_dir / "auto_ingestion_report.json"
        temporary = report_path.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        temporary.replace(report_path)
        with self._connection() as connection:
            connection.execute(
                """UPDATE document_auto_ingestion_runs SET status=?, completed_at_utc=?,
                   report_relpath=?, error_type=?, error_message=? WHERE auto_run_id=? AND workspace_id=?""",
                (
                    status, report["completed_at_utc"], report_path.relative_to(self.project_root).as_posix(),
                    type(error).__name__ if error else None, str(error)[:2000] if error else None,
                    auto_run_id, self.workspace_id,
                ),
            )
        report["report_path"] = str(report_path)
        return report

    def _latest_completed_index(self, document_id: str) -> dict[str, Any] | None:
        for row in self.indexing.list_index_runs(document_id):
            if row.get("status") == "completed" and row.get("source_sha256"):
                return row
        return None

    def _load_hybrid_verification(self, extraction_run: dict[str, Any]) -> dict[str, Any] | None:
        """Load and validate the PyMuPDF cross-check for Docling extraction.

        A Docling run is not allowed into preparation/indexing unless its saved
        report contains a complete PyMuPDF verification summary. Legacy
        PyMuPDF runs have no hybrid report and retain their existing behavior.
        """
        config = extraction_run.get("config") or {}
        if str(config.get("parser_backend") or "").casefold() != "docling":
            return None

        report_relpath = extraction_run.get("report_json_relpath")
        if not report_relpath:
            raise AutoIngestionError(
                "Docling extraction is missing its extraction report; refusing to continue."
            )
        report_path = (self.project_root / str(report_relpath)).resolve()
        extractions_root = (self.workspace_root / "extractions").resolve()
        if not report_path.is_relative_to(extractions_root) or not report_path.is_file():
            raise AutoIngestionError(
                "Docling extraction report is missing or outside the workspace extraction directory."
            )
        try:
            extraction_report = json.loads(report_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise AutoIngestionError(
                f"Could not read Docling extraction report: {type(exc).__name__}: {exc}"
            ) from exc

        verification = extraction_report.get("hybrid_verification")
        if not isinstance(verification, dict) or verification.get("backend") != "PyMuPDF":
            raise AutoIngestionError(
                "Docling extraction has no valid PyMuPDF independent-verification summary; refusing to index."
            )
        expected_pages = int(extraction_run.get("page_count") or 0)
        checked_pages = int(verification.get("pages_cross_checked") or 0)
        if expected_pages < 1 or checked_pages != expected_pages:
            raise AutoIngestionError(
                "PyMuPDF did not cross-check every physical page in the Docling extraction. "
                f"Expected {expected_pages}, checked {checked_pages}."
            )
        return verification

    def ingest_pdf(
        self,
        data: bytes,
        original_filename: str,
        *,
        callback: StageCallback | None = None,
    ) -> dict[str, Any]:
        """Register, process, auto-review and index one PDF in one call."""
        registration = self.registry.register_pdf(data=data, original_filename=original_filename)
        document = registration["document"]
        document_id = document["document_id"]
        if registration["is_duplicate"]:
            existing_index = self._latest_completed_index(document_id)
            if existing_index and document.get("status") == "indexed":
                result = {
                    "status": "already_indexed",
                    "already_registered": True,
                    "already_indexed": True,
                    "document": document,
                    "index_run_id": existing_index.get("index_run_id"),
                    "approved_chunk_count": existing_index.get("approved_chunk_count"),
                    "qdrant_point_count_for_document": existing_index.get("qdrant_point_count_for_document"),
                    "warnings": registration.get("warnings", []),
                }
                if callback:
                    callback("complete", "reused", {"message": "This exact PDF is already indexed."})
                return result
        return self.process_document(document_id, registration=registration, callback=callback)

    def process_document(
        self,
        document_id: str,
        *,
        registration: dict[str, Any] | None = None,
        callback: StageCallback | None = None,
    ) -> dict[str, Any]:
        """Resume or run every stage for an already registered document."""
        document = next((x for x in self.registry.list_documents(limit=5000) if x["document_id"] == document_id), None)
        if document is None:
            raise KeyError(f"Document not found in workspace: {document_id}")
        if not self.registry.verify_original(document_id):
            raise AutoIngestionError("Original PDF is missing or does not match its registered SHA-256.")
        previous_index = self._latest_completed_index(document_id)
        if previous_index and document.get("status") == "indexed":
            return {
                "status": "already_indexed",
                "already_registered": True,
                "already_indexed": True,
                "document": document,
                "index_run_id": previous_index.get("index_run_id"),
                "approved_chunk_count": previous_index.get("approved_chunk_count"),
                "qdrant_point_count_for_document": previous_index.get("qdrant_point_count_for_document"),
            }

        auto_run_id = self._create_run(document)
        report: dict[str, Any] = {
            "schema_version": "1.0",
            "auto_run_id": auto_run_id,
            "workspace_id": self.workspace_id,
            "document_id": document_id,
            "source_filename": document["original_filename"],
            "source_sha256": document["source_sha256"],
            "page_count": document["page_count"],
            "mode": "automatic",
            "automatic_quality_policy_id": AUTO_POLICY_ID,
            "stages": {},
            "warnings": [],
        }
        self.registry.update_status(document_id, "processing", {"auto_run_id": auto_run_id})
        try:
            self._stage(auto_run_id, "pdf_integrity", "passed", {"sha256_verified": True}, callback)

            self._stage(auto_run_id, "extraction", "running", {"message": "Extracting pages and page-aware chunks."}, callback)
            extraction_result = self.extraction.extract_document(document_id)
            extraction_run = extraction_result["run"]
            report["extraction_run_id"] = extraction_run["extraction_run_id"]
            report["stages"]["extraction"] = {
                "status": extraction_run["status"],
                "already_extracted": extraction_result.get("already_extracted", False),
                "page_count": extraction_run.get("page_count"),
                "chunk_count": extraction_run.get("chunk_count"),
                "pages_flagged_for_review": extraction_run.get("pages_flagged_for_review", []),
            }
            if extraction_run.get("pages_flagged_for_review"):
                report["warnings"].append(
                    "Some pages contain little or no extractable text. The text on those pages may be incomplete; OCR was not run."
                )
            self._stage(auto_run_id, "extraction", extraction_run["status"], report["stages"]["extraction"], callback)

            hybrid_verification = self._load_hybrid_verification(extraction_run)
            if hybrid_verification is not None:
                blocking_pages = sorted({
                    int(page) for page in
                    hybrid_verification.get("pages_blocking_indexing_pending_manual_check", [])
                })
                visual_pages = sorted({
                    int(page) for page in
                    hybrid_verification.get("pages_needing_visual_review", [])
                })
                verification_details = {
                    "backend": "PyMuPDF",
                    "pages_cross_checked": int(hybrid_verification["pages_cross_checked"]),
                    "pages_needing_visual_review": visual_pages,
                    "pages_blocking_indexing_pending_manual_check": blocking_pages,
                    "source_report_status": hybrid_verification.get("status"),
                    "text_merge_performed": False,
                }
                if blocking_pages:
                    message = (
                        "Docling/PyMuPDF verification found blocking page discrepancies on "
                        + ", ".join(map(str, blocking_pages))
                        + ". The document is preserved for manual review and was not prepared or indexed."
                    )
                    report["stages"]["hybrid_verification"] = {
                        "status": "requires_manual_review",
                        **verification_details,
                    }
                    report["message"] = message
                    self._stage(
                        auto_run_id,
                        "hybrid_verification",
                        "requires_manual_review",
                        verification_details,
                        callback,
                    )
                    result = self._finish(
                        auto_run_id,
                        "awaiting_manual_review",
                        {**report, "review_run_id": None},
                    )
                    self.registry.update_status(
                        document_id,
                        "validated",
                        {
                            "auto_run_id": auto_run_id,
                            "reason": "PyMuPDF hybrid verification found blocking pages; manual inspection is required.",
                            "blocking_pages": blocking_pages,
                        },
                    )
                    return result

                verification_status = "completed_with_warnings" if visual_pages else "completed"
                report["stages"]["hybrid_verification"] = {
                    "status": verification_status,
                    **verification_details,
                }
                self._stage(
                    auto_run_id,
                    "hybrid_verification",
                    verification_status,
                    verification_details,
                    callback,
                )

            self._stage(auto_run_id, "preparation", "running", {"message": "Checking provenance and preparing tokenizer-safe chunks."}, callback)
            model = self._get_model()
            preparation_result = self.preparation.prepare_document(
                document_id,
                extraction_run_id=extraction_run["extraction_run_id"],
                target_tokens=210,
                tokenizer=model.tokenizer,
                model_max_seq_length=int(model.max_seq_length),
            )
            preparation_run = preparation_result["run"]
            report["preparation_run_id"] = preparation_run["preparation_run_id"]
            report["stages"]["preparation"] = {
                "status": preparation_run["status"],
                "already_prepared": preparation_result.get("already_prepared", False),
                "input_chunk_count": preparation_run.get("input_chunk_count"),
                "indexable_chunk_count": preparation_run.get("indexable_chunk_count"),
                "quarantined_chunk_count": preparation_run.get("quarantined_chunk_count"),
            }
            if preparation_run.get("status") == "completed_with_warnings":
                report["warnings"].append("Chunk preparation completed with warnings; see its validation report.")
            self._stage(auto_run_id, "preparation", preparation_run["status"], report["stages"]["preparation"], callback)

            self._stage(auto_run_id, "automatic_review", "running", {"policy_id": AUTO_POLICY_ID}, callback)
            bundle = self.review.get_review_bundle(preparation_run["preparation_run_id"])
            active_snapshot = bundle.get("latest_snapshot")
            review_run_id: str | None = None
            review_mode = "automatic"
            if active_snapshot and active_snapshot.get("status") == "completed":
                review_run_id = str(active_snapshot["review_run_id"])
                review_mode = self._read_review_mode(active_snapshot)
                review_result = {
                    "review_run_id": review_run_id,
                    "review_mode": review_mode,
                    "approved_chunk_count": active_snapshot["approved_chunk_count"],
                    "quarantined_chunk_count": active_snapshot["quarantined_chunk_count"],
                    "reused_existing_snapshot": True,
                }
            else:
                # Never overwrite or silently reinterpret decisions made under a
                # different reviewer. Mixed/manual decisions require the advanced
                # review interface rather than automatic finalization.
                current_reviews = [item["current_review"] for item in bundle["items"] if item.get("current_review")]
                foreign_reviewers = sorted({str(x.get("reviewer")) for x in current_reviews if x.get("reviewer") != AUTO_REVIEWER})
                if foreign_reviewers:
                    self._stage(
                        auto_run_id, "automatic_review", "requires_manual_review",
                        {"foreign_reviewers": foreign_reviewers, "pending": bundle["counts"]["pending"]}, callback,
                    )
                    result = self._finish(auto_run_id, "awaiting_manual_review", {
                        **report,
                        "message": "Existing human or independently recorded review decisions were found. Automatic mode did not overwrite them; use the advanced manual review workflow.",
                        "review_run_id": None,
                    })
                    self.registry.update_status(document_id, "validated", {"auto_run_id": auto_run_id, "reason": "manual review required; existing decisions were preserved"})
                    return result

                policy_decisions = classify_chunks_for_auto_review(bundle["items"])
                decisions_by_reason: dict[str, int] = {}
                for item in bundle["items"]:
                    chunk_id = str(item["chunk"]["chunk_id"])
                    if item["current_decision"] != "pending":
                        continue
                    decision = policy_decisions[chunk_id]
                    reason = decision["reason_code"]
                    decisions_by_reason[reason or "approved"] = decisions_by_reason.get(reason or "approved", 0) + 1
                    self.review.record_decision(
                        preparation_run["preparation_run_id"],
                        chunk_id,
                        decision["decision"],
                        reason_code=reason or None,
                        notes=decision["notes"],
                        reviewer=AUTO_REVIEWER,
                    )
                finalized = self.review.finalize_review(
                    preparation_run["preparation_run_id"],
                    review_mode="automatic",
                    policy_id=AUTO_POLICY_ID,
                )
                review_run_id = finalized["review_run_id"]
                review_result = {
                    "review_run_id": review_run_id,
                    "review_mode": "automatic",
                    "approved_chunk_count": finalized["approved_chunk_count"],
                    "quarantined_chunk_count": finalized["quarantined_chunk_count"],
                    "reused_existing_snapshot": False,
                    "new_decisions_by_reason": decisions_by_reason,
                }
            # Defense in depth: old completed automatic-review snapshots may have
            # been created before the BM25 indexability rule existed. Re-check the
            # exact approved set immediately before indexing and append a new
            # quarantine decision rather than mutating historical decisions.
            latest_review_bundle = self.review.get_review_bundle(
                preparation_run["preparation_run_id"]
            )
            bm25_unindexable = [
                item for item in latest_review_bundle["items"]
                if item.get("current_decision") == "approved"
                and not tokenize_bm25(str(item["chunk"].get("text") or ""))
            ]
            if bm25_unindexable:
                if review_mode != "automatic":
                    blocked_ids = [str(item["chunk"]["chunk_id"]) for item in bm25_unindexable]
                    details = {
                        "reason": "approved_chunks_without_bm25_tokens",
                        "chunk_ids": blocked_ids,
                        "count": len(blocked_ids),
                        "action": "manual_review_required; no indexing performed",
                    }
                    self._stage(
                        auto_run_id, "automatic_review", "requires_manual_review", details, callback
                    )
                    result = self._finish(
                        auto_run_id,
                        "awaiting_manual_review",
                        {
                            **report,
                            "message": (
                                "The active human-reviewed snapshot contains approved passages "
                                "with no BM25 tokens. Existing human decisions were preserved; "
                                "indexing was stopped for manual review."
                            ),
                            "review_run_id": review_run_id,
                            "bm25_indexability_blocked_chunk_ids": blocked_ids,
                        },
                    )
                    self.registry.update_status(
                        document_id,
                        "validated",
                        {
                            "auto_run_id": auto_run_id,
                            "reason": "Approved human-reviewed chunks without BM25 tokens require manual review.",
                            "chunk_ids": blocked_ids,
                        },
                    )
                    return result

                prior_review_run_id = review_run_id
                corrected_ids: list[str] = []
                for item in bm25_unindexable:
                    chunk_id = str(item["chunk"]["chunk_id"])
                    self.review.record_decision(
                        preparation_run["preparation_run_id"],
                        chunk_id,
                        "quarantined",
                        reason_code="extraction_artifact_or_corrupted_text",
                        notes=(
                            "Superseding automatic-review correction: this prepared passage "
                            "contains no tokens under EvidencePilot's production BM25 tokenizer "
                            "and cannot be indexed in the hybrid library. The original decision "
                            "is retained in append-only review history."
                        ),
                        reviewer=AUTO_REVIEWER,
                    )
                    corrected_ids.append(chunk_id)

                corrected_review = self.review.finalize_review(
                    preparation_run["preparation_run_id"],
                    review_mode="automatic",
                    policy_id=AUTO_POLICY_ID,
                )
                review_run_id = corrected_review["review_run_id"]
                review_result = {
                    **review_result,
                    "review_run_id": review_run_id,
                    "approved_chunk_count": corrected_review["approved_chunk_count"],
                    "quarantined_chunk_count": corrected_review["quarantined_chunk_count"],
                    "reused_existing_snapshot": False,
                    "superseded_review_run_id": prior_review_run_id,
                    "bm25_indexability_quarantined_chunk_ids": corrected_ids,
                }
                report["warnings"].append(
                    f"Automatic review quarantined {len(corrected_ids)} approved passage(s) "
                    "that had no tokens under the production BM25 tokenizer."
                )

            report["review_run_id"] = review_run_id
            report["review"] = review_result
            self._stage(auto_run_id, "automatic_review", "completed", review_result, callback)

            if int(review_result["approved_chunk_count"]) < 1:
                self.registry.update_status(document_id, "quarantined", {"auto_run_id": auto_run_id, "reason": "No chunks passed automatic quality policy."})
                return self._finish(auto_run_id, "quarantined", report)

            self._stage(auto_run_id, "indexing", "running", {"message": "Generating embeddings and indexing approved chunks."}, callback)
            index_result = self.indexing.index_document(
                document_id,
                review_run_id,
                apply=True,
                batch_size=32,
            )
            report["index"] = index_result
            self._stage(auto_run_id, "indexing", "completed", index_result, callback)
            if not self.registry.verify_original(document_id):
                raise AutoIngestionError("Original PDF integrity changed during automatic ingestion.")
            status = "completed_with_warnings" if report["warnings"] or review_result["quarantined_chunk_count"] else "completed"
            return self._finish(auto_run_id, status, report)

        except Exception as exc:
            try:
                self._stage(auto_run_id, "failed", "failed", {"error_type": type(exc).__name__, "error": str(exc)[:1000]}, callback)
            except Exception:
                pass
            try:
                self.registry.update_status(document_id, "failed", {"auto_run_id": auto_run_id, "error_type": type(exc).__name__, "error": str(exc)[:1000]})
            except Exception:
                pass
            failed = self._finish(auto_run_id, "failed", report, error=exc)
            failed["error"] = f"{type(exc).__name__}: {exc}"
            raise AutoIngestionError(f"Automatic ingestion failed for {document['original_filename']}: {type(exc).__name__}: {exc}") from exc

    def _read_review_mode(self, snapshot: dict[str, Any]) -> str:
        manifest_path = (self.project_root / snapshot["output_relpath"] / "review_manifest.json").resolve()
        reviews_root = (self.workspace_root / "reviews").resolve()
        if not manifest_path.is_relative_to(reviews_root) or not manifest_path.is_file():
            raise AutoIngestionError("The active review manifest is missing or outside the review workspace.")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        return str(manifest.get("review_mode") or "human")

    def list_library_documents(self) -> list[dict[str, Any]]:
        documents = self.registry.list_documents(limit=5000)
        with self._connection() as connection:
            auto_rows = connection.execute(
                "SELECT * FROM document_auto_ingestion_runs WHERE workspace_id=? ORDER BY started_at_utc DESC",
                (self.workspace_id,),
            ).fetchall()
        latest_auto: dict[str, dict[str, Any]] = {}
        for row in auto_rows:
            latest_auto.setdefault(str(row["document_id"]), dict(row))
        latest_indexes: dict[str, dict[str, Any]] = {}
        for row in self.indexing.list_index_runs():
            latest_indexes.setdefault(str(row["document_id"]), row)
        result = []
        for doc in documents:
            item = dict(doc)
            auto = latest_auto.get(str(doc["document_id"]))
            if auto:
                item["auto_ingestion_status"] = auto["status"]
                item["auto_ingestion_run_id"] = auto["auto_run_id"]
                item["auto_ingestion_stages"] = json.loads(auto["stages_json"] or "{}")
            else:
                item["auto_ingestion_status"] = None
                item["auto_ingestion_run_id"] = None
                item["auto_ingestion_stages"] = {}
            index = latest_indexes.get(str(doc["document_id"]))
            item["indexed_chunks"] = index.get("approved_chunk_count") if index and index.get("status") == "completed" else None
            result.append(item)
        return result

    def list_auto_runs(self, document_id: str | None = None) -> list[dict[str, Any]]:
        query = "SELECT * FROM document_auto_ingestion_runs WHERE workspace_id=?"
        params: list[Any] = [self.workspace_id]
        if document_id:
            query += " AND document_id=?"
            params.append(document_id)
        query += " ORDER BY started_at_utc DESC"
        with self._connection() as connection:
            rows = connection.execute(query, params).fetchall()
        return [
            {**dict(row), "stages": json.loads(row["stages_json"] or "{}")}
            for row in rows
        ]
