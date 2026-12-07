"""Auditable extraction service for PDFs already registered in EvidencePilot.

This module reuses the existing experiments/process_research_pdf.py implementation.
It does not create embeddings, update BM25, or write to Qdrant.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import sqlite3
import subprocess
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from evidencepilot.document_registry import DocumentRegistry, RegistryIntegrityError
from evidencepilot.pymupdf_docling_verifier import (
    VERIFICATION_SCHEMA_VERSION,
    verify_docling_extraction,
)


class ExtractionError(RuntimeError):
    """Raised when a registered PDF cannot be safely extracted or audited."""


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _sha256_path(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file_obj:
        for block in iter(lambda: file_obj.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as file_obj:
        for line_number, line in enumerate(file_obj, 1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ExtractionError(
                    f"Invalid JSON in {path.name}, line {line_number}: {exc}"
                ) from exc
            if not isinstance(value, dict):
                raise ExtractionError(
                    f"Expected a JSON object in {path.name}, line {line_number}."
                )
            rows.append(value)
    return rows


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as file_obj:
        for row in rows:
            file_obj.write(json.dumps(row, ensure_ascii=False) + "\n")
        file_obj.flush()
    temporary.replace(path)


class DocumentExtractionService:
    """Extract a registered PDF through a selectable, auditable parser backend.

    ``pymupdf`` remains the compatibility backend. ``docling`` runs through a
    dedicated worker interpreter so Docling's large dependency set stays out
    of EvidencePilot's primary .venv. The original PDF is never rewritten.
    """

    DOCLING_RUNTIME_PINS = {
        "docling-slim": "2.156.0",
        "docling-core": "2.109.0",
        "docling-parse": "7.28.0",
        "docling-ibm-models": "4.0.5",
    }
    DOCLING_VERSION_PIN = DOCLING_RUNTIME_PINS["docling-slim"]
    DOCLING_ADAPTER_SCHEMA_VERSION = "1.0"
    HYBRID_VERIFICATION_SCHEMA_VERSION = VERIFICATION_SCHEMA_VERSION

    def __init__(
        self,
        project_root: str | Path,
        workspace_id: str = "local_default",
        max_file_size_mb: int = 50,
        *,
        parser_backend: str | None = None,
        docling_python: str | Path | None = None,
        docling_threads: int = 4,
        docling_timeout_seconds: int = 3600,
    ) -> None:
        self.project_root = Path(project_root).expanduser().resolve()
        self.workspace_id = workspace_id
        self.registry = DocumentRegistry(
            project_root=self.project_root,
            workspace_id=workspace_id,
            max_file_size_mb=max_file_size_mb,
        )
        self.workspace_root = self.registry.workspace_root
        self.extractions_root = self.workspace_root / "extractions"
        self.database_path = self.registry.database_path
        self.processor_path = self.project_root / "workers" / "process_research_pdf.py"
        self.docling_worker_path = self.project_root / "workers" / "process_research_pdf_docling.py"
        selected_backend = parser_backend or os.environ.get("EVIDENCEPILOT_PDF_PARSER", "pymupdf")
        self.parser_backend = selected_backend.strip().casefold()
        if self.parser_backend not in {"pymupdf", "docling"}:
            raise ValueError("parser_backend must be either 'pymupdf' or 'docling'.")

        python_setting = docling_python or os.environ.get("EVIDENCEPILOT_DOCLING_PYTHON")
        python_path = (
            Path(python_setting).expanduser()
            if python_setting
            else self.project_root.parent / ".venv-docling" / "bin" / "python"
        )
        if not python_path.is_absolute():
            python_path = self.project_root / python_path
        # Do not resolve this path: .venv/bin/python is commonly a symlink,
        # and resolving it can bypass the venv's pyvenv.cfg/site-packages.
        self.docling_python = Path(os.path.abspath(python_path))
        if not 1 <= int(docling_threads) <= 8:
            raise ValueError("docling_threads must be between 1 and 8.")
        if int(docling_timeout_seconds) < 60:
            raise ValueError("docling_timeout_seconds must be at least 60.")
        self.docling_threads = int(docling_threads)
        self.docling_timeout_seconds = int(docling_timeout_seconds)

        self._initialize_schema()
        self._process_pdf = (
            self._load_existing_processor()
            if self.parser_backend == "pymupdf"
            else None
        )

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
                CREATE TABLE IF NOT EXISTS document_extraction_runs (
                    extraction_run_id TEXT PRIMARY KEY,
                    workspace_id TEXT NOT NULL,
                    document_id TEXT NOT NULL,
                    source_sha256 TEXT NOT NULL CHECK(length(source_sha256) = 64),
                    status TEXT NOT NULL CHECK(
                        status IN ('running', 'completed', 'completed_with_warnings', 'failed')
                    ),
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
                    error_message TEXT,
                    FOREIGN KEY(workspace_id, document_id)
                        REFERENCES documents(workspace_id, document_id)
                        ON DELETE RESTRICT
                );

                CREATE INDEX IF NOT EXISTS idx_extraction_runs_document
                    ON document_extraction_runs(workspace_id, document_id, started_at_utc DESC);
                """
            )

    def _load_existing_processor(self):
        if not self.processor_path.is_file():
            raise FileNotFoundError(
                "The existing PDF processor was not found at "
                f"{self.processor_path}. Restore workers/process_research_pdf.py first."
            )
        spec = importlib.util.spec_from_file_location(
            "evidencepilot_existing_pdf_processor", self.processor_path
        )
        if spec is None or spec.loader is None:
            raise ExtractionError("Could not load the existing PDF extraction module.")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        processor = getattr(module, "process_pdf", None)
        if not callable(processor):
            raise ExtractionError(
                "The existing PDF processor does not expose a callable process_pdf()."
            )
        return processor

    def _run_docling_processor(
        self,
        *,
        pdf_path: Path,
        output_dir: Path,
        expected_page_count: int,
        chunk_size: int,
        overlap: int,
        min_page_chars: int,
    ) -> dict[str, Any]:
        """Run the pinned Docling adapter outside the primary application venv."""
        if not self.docling_python.is_file():
            raise ExtractionError(
                "Docling's isolated Python interpreter was not found at "
                f"{self.docling_python}. Create .venv-docling and install "
                f"docling-slim[standard]=={self.DOCLING_VERSION_PIN}."
            )
        if not self.docling_worker_path.is_file():
            raise FileNotFoundError(
                "The Docling extraction worker is missing: "
                f"{self.docling_worker_path}"
            )

        command = [
            str(self.docling_python),
            str(self.docling_worker_path),
            "--pdf", str(pdf_path),
            "--output-dir", str(output_dir),
            "--expected-page-count", str(expected_page_count),
            "--chunk-size", str(chunk_size),
            "--overlap", str(overlap),
            "--min-page-chars", str(min_page_chars),
            "--threads", str(self.docling_threads),
        ]
        environment = os.environ.copy()
        environment["OMP_NUM_THREADS"] = str(self.docling_threads)
        environment["MKL_NUM_THREADS"] = str(self.docling_threads)
        environment["OPENBLAS_NUM_THREADS"] = str(self.docling_threads)
        environment["PYTHONUNBUFFERED"] = "1"

        try:
            completed = subprocess.run(
                command,
                cwd=self.project_root,
                env=environment,
                capture_output=True,
                text=True,
                timeout=self.docling_timeout_seconds,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            raise ExtractionError(
                f"Docling extraction exceeded the {self.docling_timeout_seconds}-second timeout."
            ) from exc
        except OSError as exc:
            raise ExtractionError(
                f"Could not start the Docling worker: {type(exc).__name__}: {exc}"
            ) from exc

        if completed.returncode != 0:
            diagnostic = "\n".join(
                part.strip() for part in (completed.stdout, completed.stderr) if part.strip()
            )
            raise ExtractionError(
                "Docling extraction worker failed with exit code "
                f"{completed.returncode}. Diagnostics: {diagnostic[-6000:]}"
            )

        report_path = output_dir / "extraction_report.json"
        if not report_path.is_file():
            raise ExtractionError(
                "Docling worker exited successfully but did not create extraction_report.json."
            )
        try:
            report = json.loads(report_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ExtractionError("Docling worker created an invalid extraction report.") from exc
        if not isinstance(report, dict):
            raise ExtractionError("Docling extraction report must be a JSON object.")
        return report

    def _get_document(self, document_id: str) -> dict[str, Any]:
        for record in self.registry.list_documents(limit=5000):
            if record["document_id"] == document_id:
                return record
        raise KeyError(f"Document not found in workspace {self.workspace_id}: {document_id}")

    def _record_event(
        self, document_id: str, event_type: str, details: dict[str, Any]
    ) -> None:
        with self._connection() as connection:
            connection.execute(
                """INSERT INTO document_events
                   (document_id, workspace_id, event_type, event_at_utc, details_json)
                   VALUES (?, ?, ?, ?, ?)""",
                (
                    document_id,
                    self.workspace_id,
                    event_type,
                    _utc_now(),
                    json.dumps(details, ensure_ascii=False, sort_keys=True),
                ),
            )

    @staticmethod
    def _run_to_dict(row: sqlite3.Row) -> dict[str, Any]:
        result = dict(row)
        result["config"] = json.loads(result.pop("config_json"))
        result["pages_flagged_for_review"] = json.loads(
            result.pop("pages_flagged_json") or "[]"
        )
        return result

    def list_extractions(self, document_id: str | None = None) -> list[dict[str, Any]]:
        query = (
            "SELECT * FROM document_extraction_runs WHERE workspace_id = ?"
        )
        parameters: list[Any] = [self.workspace_id]
        if document_id is not None:
            query += " AND document_id = ?"
            parameters.append(document_id)
        query += " ORDER BY started_at_utc DESC"
        with self._connection() as connection:
            rows = connection.execute(query, parameters).fetchall()
        return [self._run_to_dict(row) for row in rows]

    def extract_document(
        self,
        document_id: str,
        *,
        chunk_size: int = 1200,
        overlap: int = 180,
        min_page_chars: int = 20,
        force: bool = False,
    ) -> dict[str, Any]:
        """Extract a registered PDF, reusing a matching successful run by default."""
        if chunk_size <= 0:
            raise ValueError("chunk_size must be greater than zero.")
        if overlap < 0 or overlap >= chunk_size:
            raise ValueError("overlap must be >= 0 and smaller than chunk_size.")
        if min_page_chars < 0:
            raise ValueError("min_page_chars cannot be negative.")

        document = self._get_document(document_id)
        source_hash = document["source_sha256"]
        config = {
            "chunk_size_chars": int(chunk_size),
            "overlap_chars": int(overlap),
            "min_page_chars_warning_threshold": int(min_page_chars),
            "extractor": (
                "PyMuPDF via workers/process_research_pdf.py"
                if self.parser_backend == "pymupdf"
                else f"Docling {self.DOCLING_VERSION_PIN} via workers/process_research_pdf_docling.py"
            ),
        }
        if self.parser_backend == "docling":
            if not self.docling_worker_path.is_file():
                raise FileNotFoundError(
                    f"Docling extraction worker not found: {self.docling_worker_path}"
                )
            config.update({
                "parser_backend": "docling",
                "docling_version": self.DOCLING_VERSION_PIN,
                "docling_runtime_versions": self.DOCLING_RUNTIME_PINS,
                "docling_adapter_schema_version": self.DOCLING_ADAPTER_SCHEMA_VERSION,
                "docling_worker_sha256": _sha256_path(self.docling_worker_path),
                "docling_python": str(self.docling_python),
                "docling_threads": self.docling_threads,
                "ocr_enabled": False,
                "tableformer_mode": "ACCURATE",
                "remote_services_enabled": False,
                "hybrid_verification_backend": "PyMuPDF",
                "hybrid_verification_schema_version": self.HYBRID_VERIFICATION_SCHEMA_VERSION,
                "hybrid_verification_render_dpi": 144,
                "hybrid_verification_max_render_pages": 32,
            })
        config_json = json.dumps(config, ensure_ascii=False, sort_keys=True)

        # Verify the original even when a previous matching extraction can be reused.
        stored_path = (self.project_root / document["storage_relpath"]).resolve()
        allowed_root = self.registry.documents_dir.resolve()
        if not stored_path.is_relative_to(allowed_root):
            raise RegistryIntegrityError(
                "The registered PDF storage path escapes the workspace documents folder."
            )
        if not stored_path.is_file() or not self.registry.verify_original(document_id):
            raise RegistryIntegrityError(
                "The stored original PDF is missing or its SHA-256 no longer matches the registry."
            )
        if _sha256_path(stored_path) != source_hash:
            raise RegistryIntegrityError("Original PDF integrity verification failed.")

        if not force:
            for previous in self.list_extractions(document_id):
                if (
                    previous["source_sha256"] == source_hash
                    and previous["config"] == config
                    and previous["status"] in {"completed", "completed_with_warnings"}
                ):
                    self._record_event(
                        document_id,
                        "pdf_extraction_existing_run_reused",
                        {
                            "extraction_run_id": previous["extraction_run_id"],
                            "config": config,
                        },
                    )
                    return {"already_extracted": True, "run": previous}

        started_at = _utc_now()
        run_id = "extract_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ") + "_" + uuid.uuid4().hex[:8]
        output_dir = self.extractions_root / document_id / run_id
        output_relpath = output_dir.relative_to(self.project_root).as_posix()
        output_dir.mkdir(parents=True, exist_ok=False)

        with self._connection() as connection:
            connection.execute(
                """INSERT INTO document_extraction_runs (
                    extraction_run_id, workspace_id, document_id, source_sha256,
                    status, config_json, started_at_utc, output_relpath
                ) VALUES (?, ?, ?, ?, 'running', ?, ?, ?)""",
                (
                    run_id, self.workspace_id, document_id, source_hash,
                    config_json, started_at, output_relpath,
                ),
            )
        self._record_event(
            document_id,
            "pdf_extraction_started",
            {"extraction_run_id": run_id, "config": config},
        )

        try:
            if self.parser_backend == "docling":
                report = self._run_docling_processor(
                    pdf_path=stored_path,
                    output_dir=output_dir,
                    expected_page_count=int(document["page_count"]),
                    chunk_size=chunk_size,
                    overlap=overlap,
                    min_page_chars=min_page_chars,
                )
            else:
                assert self._process_pdf is not None
                report = self._process_pdf(
                    pdf_path=stored_path,
                    output_dir=output_dir,
                    chunk_size=chunk_size,
                    overlap=overlap,
                    min_page_chars=min_page_chars,
                )

            pages_path = output_dir / "pages.jsonl"
            chunks_path = output_dir / "chunks.jsonl"
            report_path = output_dir / "extraction_report.json"
            for required_path in (pages_path, chunks_path, report_path):
                if not required_path.is_file():
                    raise ExtractionError(
                        f"The existing PDF processor did not create {required_path.name}."
                    )

            pages = _read_jsonl(pages_path)
            chunks = _read_jsonl(chunks_path)
            saved_report = json.loads(report_path.read_text(encoding="utf-8"))

            if saved_report.get("document_id") != document_id or saved_report.get("source_sha256") != source_hash:
                raise ExtractionError("The saved extraction report does not match the registered source.")
            if report.get("document_id") != document_id:
                raise ExtractionError("Extracted document_id does not match the registry.")
            if report.get("source_sha256") != source_hash:
                raise ExtractionError("Extracted source SHA-256 does not match the registry.")
            if int(report.get("page_count", -1)) != int(document["page_count"]):
                raise ExtractionError("Extracted page count does not match the registered PDF.")
            if len(pages) != int(document["page_count"]):
                raise ExtractionError("Page JSONL row count does not match the registered page count.")

            valid_pages = set(range(1, int(document["page_count"]) + 1))
            seen_pages: list[int] = []
            page_char_counts: dict[int, int] = {}
            page_texts: dict[int, str] = {}
            for page_row in pages:
                if page_row.get("document_id") != document_id:
                    raise ExtractionError("A page row has an unexpected document_id.")
                if page_row.get("source_sha256") != source_hash:
                    raise ExtractionError("A page row has an unexpected source SHA-256.")
                page_num = int(page_row.get("page_number_physical", 0))
                if page_num not in valid_pages:
                    raise ExtractionError(f"Invalid physical page number in page row: {page_num}.")
                seen_pages.append(page_num)
                normalized_page_text = str(page_row.get("normalized_text") or "")
                recorded_char_count = int(page_row.get("char_count", -1))
                if recorded_char_count != len(normalized_page_text):
                    raise ExtractionError(
                        f"Page {page_num} character count does not match normalized_text."
                    )
                page_char_counts[page_num] = len(normalized_page_text)
                page_texts[page_num] = normalized_page_text
                page_row["source_stored_filename"] = document["stored_filename"]
                page_row["source_filename"] = document["original_filename"]
                # Sidecar references in parser-produced page records are relative
                # to the extraction run directory. Keep them portable within the
                # workspace by prefixing the registered extraction path.
                for path_key in ("structured_document_json", "markdown_relpath"):
                    relative_value = page_row.get(path_key)
                    if relative_value:
                        relative_path = Path(str(relative_value))
                        if relative_path.is_absolute() or ".." in relative_path.parts:
                            raise ExtractionError(
                                f"Page sidecar path escapes extraction output: {relative_value}"
                            )
                        page_row[path_key] = (Path(output_relpath) / relative_path).as_posix()
                for element in page_row.get("layout_elements", []):
                    for path_key in ("table_csv", "crop_image", "picture_image"):
                        relative_value = element.get(path_key)
                        if relative_value:
                            relative_path = Path(str(relative_value))
                            if relative_path.is_absolute() or ".." in relative_path.parts:
                                raise ExtractionError(
                                    f"Layout element path escapes extraction output: {relative_value}"
                                )
                            element[path_key] = (Path(output_relpath) / relative_path).as_posix()

            if sorted(seen_pages) != sorted(valid_pages):
                raise ExtractionError("Page JSONL must contain exactly one record for each physical PDF page.")

            for chunk_row in chunks:
                if chunk_row.get("document_id") != document_id:
                    raise ExtractionError("A chunk row has an unexpected document_id.")
                if chunk_row.get("source_sha256") != source_hash:
                    raise ExtractionError("A chunk row has an unexpected source SHA-256.")
                page_num = int(chunk_row.get("page_number_physical", 0))
                if page_num not in valid_pages:
                    raise ExtractionError(f"Invalid physical page number in chunk row: {page_num}.")
                if not str(chunk_row.get("text", "")).strip():
                    raise ExtractionError("An extracted chunk contains empty text.")
                start_char = int(chunk_row.get("start_char_on_page", -1))
                end_char = int(chunk_row.get("end_char_on_page", -1))
                if start_char < 0 or end_char <= start_char or end_char > page_char_counts[page_num]:
                    raise ExtractionError(f"Invalid character offsets for chunk on page {page_num}.")
                if page_texts[page_num][start_char:end_char] != str(chunk_row["text"]):
                    raise ExtractionError(
                        f"Chunk text does not match its normalized page offsets on page {page_num}."
                    )
                chunk_row["source_stored_filename"] = document["stored_filename"]
                chunk_row["source_filename"] = document["original_filename"]
                relative_value = chunk_row.get("structured_document_json")
                if relative_value:
                    relative_path = Path(str(relative_value))
                    if relative_path.is_absolute() or ".." in relative_path.parts:
                        raise ExtractionError(
                            f"Chunk sidecar path escapes extraction output: {relative_value}"
                        )
                    chunk_row["structured_document_json"] = (
                        Path(output_relpath) / relative_path
                    ).as_posix()

            hybrid_verification: dict[str, Any] | None = None
            if self.parser_backend == "docling":
                verification_dir = output_dir / "pymupdf_verification"
                try:
                    hybrid_verification = verify_docling_extraction(
                        pdf_path=stored_path,
                        pages=pages,
                        output_dir=verification_dir,
                        expected_sha256=source_hash,
                        render_dpi=144,
                        max_render_pages=32,
                    )
                except Exception as exc:
                    raise ExtractionError(
                        "PyMuPDF-assisted Docling verification failed: "
                        f"{type(exc).__name__}: {exc}"
                    ) from exc

                verification_rows = _read_jsonl(
                    verification_dir / "page_verification.jsonl"
                )
                verification_by_page = {
                    int(row["physical_page"]): row for row in verification_rows
                }
                for page_row in pages:
                    page_no = int(page_row["page_number_physical"])
                    verification_row = verification_by_page[page_no]
                    page_row["pymupdf_verification"] = {
                        "status": verification_row["status"],
                        "severity": verification_row["severity"],
                        "docling_token_recall_vs_pymupdf": verification_row["docling_token_recall_vs_pymupdf"],
                        "docling_token_precision_vs_pymupdf": verification_row["docling_token_precision_vs_pymupdf"],
                        "flags": verification_row["flags"],
                        "text_block_count": verification_row["pymupdf_text_block_count"],
                    }
                    render_path = verification_row.get("pymupdf_reference_render")
                    if render_path:
                        page_row["pymupdf_reference_render"] = (
                            Path(output_relpath) / "pymupdf_verification" / render_path
                        ).as_posix()

                report["hybrid_verification"] = {
                    "backend": "PyMuPDF",
                    "schema_version": self.HYBRID_VERIFICATION_SCHEMA_VERSION,
                    "mode": hybrid_verification["verification_mode"],
                    "pages_cross_checked": hybrid_verification["pages_cross_checked"],
                    "pages_needing_visual_review": hybrid_verification["pages_needing_visual_review"],
                    "pages_blocking_indexing_pending_manual_check": hybrid_verification["pages_blocking_indexing_pending_manual_check"],
                    "pages_with_structural_elements": hybrid_verification["pages_with_structural_elements"],
                    "aggregate_docling_token_recall_vs_pymupdf": hybrid_verification["aggregate_docling_token_recall_vs_pymupdf"],
                    "status": hybrid_verification["status"],
                    "text_merge_performed": False,
                }
                report.setdefault("outputs", {})[
                    "pymupdf_verification_report"
                ] = "pymupdf_verification/verification_report.json"
                report["outputs"][
                    "pymupdf_page_verification_jsonl"
                ] = "pymupdf_verification/page_verification.jsonl"
                if hybrid_verification["rendered_reference_pages"]:
                    report["outputs"][
                        "pymupdf_reference_pages_directory"
                    ] = "pymupdf_verification/reference_pages"
                if hybrid_verification["pages_needing_visual_review"]:
                    warning = (
                        "PyMuPDF independent cross-check flagged physical pages for visual review: "
                        + ", ".join(map(str, hybrid_verification["pages_needing_visual_review"]))
                    )
                    report.setdefault("warnings", []).append(warning)

            # Keep uploaded filename as the human-facing source name while
            # preserving the actual content-addressed stored filename separately.
            _write_jsonl(pages_path, pages)
            _write_jsonl(chunks_path, chunks)

            flagged_pages = sorted(set(report.get("pages_flagged_for_review", [])) | set(
                hybrid_verification["pages_needing_visual_review"] if hybrid_verification else []
            ))
            report["pages_flagged_for_review"] = flagged_pages
            report.update(
                {
                    "workspace_id": self.workspace_id,
                    "extraction_run_id": run_id,
                    "source_filename": document["original_filename"],
                    "source_original_filename": document["original_filename"],
                    "source_stored_filename": document["stored_filename"],
                    "source_storage_relpath": document["storage_relpath"],
                    "source_sha256": source_hash,
                    "document_id": document_id,
                    "extraction_config": config,
                    "provenance_policy": (
                        "Original uploaded PDF is stored unchanged. Page and chunk records "
                        "retain the original upload filename, content SHA-256, document ID, "
                        "and physical PDF page number."
                    ),
                }
            )
            parser_outputs: dict[str, str] = {}
            for key, value in dict(report.get("outputs") or {}).items():
                candidate = Path(str(value))
                if candidate.is_absolute():
                    try:
                        relative = candidate.resolve().relative_to(output_dir.resolve())
                    except ValueError as exc:
                        raise ExtractionError(
                            f"Parser output path escapes its extraction directory: {value}"
                        ) from exc
                else:
                    relative = candidate
                if ".." in relative.parts:
                    raise ExtractionError(
                        f"Parser output path escapes its extraction directory: {value}"
                    )
                parser_outputs[key] = (Path(output_relpath) / relative).as_posix()
            report["outputs"] = {
                **parser_outputs,
                "pages_jsonl": pages_path.relative_to(self.project_root).as_posix(),
                "chunks_jsonl": chunks_path.relative_to(self.project_root).as_posix(),
                "extraction_report_json": report_path.relative_to(self.project_root).as_posix(),
            }
            report_path.write_text(
                json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )

            if not self.registry.verify_original(document_id):
                raise RegistryIntegrityError(
                    "Original PDF integrity changed during extraction; inspect the stored file."
                )

            manifest = {
                "schema_version": "1.0",
                "extraction_run_id": run_id,
                "workspace_id": self.workspace_id,
                "document_id": document_id,
                "source": {
                    "original_filename": document["original_filename"],
                    "stored_filename": document["stored_filename"],
                    "source_sha256": source_hash,
                    "storage_relpath": document["storage_relpath"],
                    "original_integrity_verified_before_and_after": True,
                },
                "config": config,
                "status": (
                    "completed_with_warnings"
                    if flagged_pages or report.get("warnings")
                    else "completed"
                ),
                "page_count": len(pages),
                "chunk_count": len(chunks),
                "total_extracted_characters": int(report.get("total_extracted_characters", 0)),
                "pages_flagged_for_review": flagged_pages,
                "outputs": report["outputs"],
                "started_at_utc": started_at,
                "completed_at_utc": _utc_now(),
                "limitations": [
                    "No OCR was performed; low-text pages are flagged for review.",
                    "Parser output and layout classifications require visual verification; no semantic rewriting was performed.",
                    "Chunk boundaries do not cross physical PDF page boundaries.",
                    "Structured layout artifacts are preserved separately; M1.3 currently prepares the page Markdown text as retrieval chunks.",
                    "PyMuPDF independently cross-checks Docling text and supplies original-page visual evidence; parser outputs are not automatically merged.",
                    "Extraction does not imply review, embedding, or search indexing.",
                ],
            }
            manifest_path = output_dir / "extraction_manifest.json"
            manifest_path.write_text(
                json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )

            status = manifest["status"]
            completed_at = manifest["completed_at_utc"]
            with self._connection() as connection:
                connection.execute(
                    """UPDATE document_extraction_runs SET
                        status = ?, completed_at_utc = ?,
                        pages_jsonl_relpath = ?, chunks_jsonl_relpath = ?,
                        report_json_relpath = ?, page_count = ?, chunk_count = ?,
                        total_extracted_characters = ?, pages_flagged_json = ?
                       WHERE extraction_run_id = ? AND workspace_id = ?""",
                    (
                        status, completed_at,
                        pages_path.relative_to(self.project_root).as_posix(),
                        chunks_path.relative_to(self.project_root).as_posix(),
                        report_path.relative_to(self.project_root).as_posix(),
                        len(pages), len(chunks),
                        int(report.get("total_extracted_characters", 0)),
                        json.dumps(flagged_pages), run_id, self.workspace_id,
                    ),
                )
            self._record_event(
                document_id,
                "pdf_extraction_completed",
                {
                    "extraction_run_id": run_id,
                    "status": status,
                    "page_count": len(pages),
                    "chunk_count": len(chunks),
                    "pages_flagged_for_review": flagged_pages,
                },
            )
            current = next(
                run for run in self.list_extractions(document_id)
                if run["extraction_run_id"] == run_id
            )
            return {"already_extracted": False, "run": current}

        except Exception as exc:
            completed_at = _utc_now()
            with self._connection() as connection:
                connection.execute(
                    """UPDATE document_extraction_runs SET
                        status = 'failed', completed_at_utc = ?,
                        error_type = ?, error_message = ?
                       WHERE extraction_run_id = ? AND workspace_id = ?""",
                    (
                        completed_at, type(exc).__name__, str(exc)[:2000],
                        run_id, self.workspace_id,
                    ),
                )
            self._record_event(
                document_id,
                "pdf_extraction_failed",
                {
                    "extraction_run_id": run_id,
                    "error_type": type(exc).__name__,
                    "error_message": str(exc)[:2000],
                },
            )
            raise
