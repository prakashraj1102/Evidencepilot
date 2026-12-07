"""Safe local PDF intake and SQLite registry for EvidencePilot milestone M1.1.

This module validates and stores original PDF bytes. It deliberately does not
extract chunks, create embeddings, update BM25, or write to Qdrant.
"""
from __future__ import annotations

import hashlib
import json
from contextlib import closing
import os
import re
import sqlite3
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pymupdf


class PDFValidationError(ValueError):
    """Raised when an uploaded file cannot be accepted as a valid PDF."""


class RegistryIntegrityError(RuntimeError):
    """Raised when a stored file does not match its registered SHA-256 hash."""


_ALLOWED_STATUSES = {
    "validated",
    "processing",
    "indexed",
    "failed",
    "quarantined",
}


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _safe_original_filename(value: str) -> str:
    """Keep a display filename, not a user-controlled storage path."""
    normalized = str(value or "").replace("\\", "/")
    name = normalized.rsplit("/", 1)[-1].strip()
    name = re.sub(r"[\x00-\x1f\x7f]", "_", name)
    if not name:
        raise PDFValidationError("The uploaded file has no usable filename.")
    if len(name) > 255:
        suffix = Path(name).suffix[:16]
        name = name[: 255 - len(suffix)] + suffix
    return name


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_path(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file_obj:
        for block in iter(lambda: file_obj.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


class DocumentRegistry:
    """Store immutable uploaded PDFs and maintain their SQLite registry.

    Parameters
    ----------
    project_root:
        EvidencePilot repository root (the directory containing ``app.py``).
    workspace_id:
        Local workspace identifier. For this milestone, keep the app fixed to
        ``local_default``; this is not an authentication or security boundary.
    max_file_size_mb:
        Maximum size accepted for a single uploaded PDF.
    min_page_chars:
        Pages with fewer extracted characters are flagged for later review.
        They are still accepted because image-only/scanned PDFs can be valid.
    """

    def __init__(
        self,
        project_root: str | Path,
        workspace_id: str = "local_default",
        max_file_size_mb: int = 50,
        min_page_chars: int = 20,
    ) -> None:
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", workspace_id):
            raise ValueError("workspace_id may contain only letters, numbers, '_' and '-'.")
        if max_file_size_mb <= 0:
            raise ValueError("max_file_size_mb must be greater than zero.")
        if min_page_chars < 0:
            raise ValueError("min_page_chars cannot be negative.")

        self.project_root = Path(project_root).expanduser().resolve()
        self.workspace_id = workspace_id
        self.max_file_size_bytes = max_file_size_mb * 1024 * 1024
        self.min_page_chars = min_page_chars

        self.workspace_root = self.project_root / "data" / "workspaces" / workspace_id
        self.documents_dir = self.workspace_root / "documents"
        self.database_path = self.workspace_root / "document_registry.sqlite3"
        self.initialize()

    def _connect(self) -> sqlite3.Connection:
        self.workspace_root.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(self.database_path, timeout=30)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        connection.execute("PRAGMA busy_timeout = 30000")
        return connection

    def initialize(self) -> None:
        """Create the registry schema if it does not already exist."""
        self.workspace_root.mkdir(parents=True, exist_ok=True)
        with closing(self._connect()) as connection:
            connection.execute("PRAGMA journal_mode = WAL")
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS documents (
                    document_id TEXT NOT NULL,
                    workspace_id TEXT NOT NULL,
                    original_filename TEXT NOT NULL,
                    stored_filename TEXT NOT NULL,
                    source_sha256 TEXT NOT NULL CHECK(length(source_sha256) = 64),
                    file_size_bytes INTEGER NOT NULL CHECK(file_size_bytes > 0),
                    mime_type TEXT NOT NULL DEFAULT 'application/pdf',
                    page_count INTEGER NOT NULL CHECK(page_count > 0),
                    pages_with_little_or_no_text INTEGER NOT NULL DEFAULT 0,
                    pdf_title TEXT,
                    pdf_author TEXT,
                    storage_relpath TEXT NOT NULL,
                    status TEXT NOT NULL CHECK(
                        status IN ('validated', 'processing', 'indexed', 'failed', 'quarantined')
                    ),
                    uploaded_at_utc TEXT NOT NULL,
                    validation_warnings_json TEXT NOT NULL DEFAULT '[]',
                    PRIMARY KEY(workspace_id, document_id),
                    UNIQUE(workspace_id, source_sha256)
                );

                CREATE INDEX IF NOT EXISTS idx_documents_workspace_uploaded
                    ON documents(workspace_id, uploaded_at_utc DESC);

                CREATE TABLE IF NOT EXISTS document_events (
                    event_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    document_id TEXT NOT NULL,
                    workspace_id TEXT NOT NULL,
                    event_type TEXT NOT NULL,
                    event_at_utc TEXT NOT NULL,
                    details_json TEXT NOT NULL DEFAULT '{}',
                    FOREIGN KEY(workspace_id, document_id)
                        REFERENCES documents(workspace_id, document_id)
                        ON DELETE RESTRICT
                );

                CREATE INDEX IF NOT EXISTS idx_document_events_document
                    ON document_events(document_id, event_at_utc);
                """
            )

    def _validate_pdf(self, data: bytes, original_filename: str) -> dict[str, Any]:
        if not isinstance(data, bytes):
            raise TypeError("PDF content must be provided as bytes.")
        if not data:
            raise PDFValidationError("The uploaded file is empty.")
        if len(data) > self.max_file_size_bytes:
            max_mb = self.max_file_size_bytes // (1024 * 1024)
            raise PDFValidationError(f"File exceeds the {max_mb} MB per-file limit.")

        safe_name = _safe_original_filename(original_filename)
        if Path(safe_name).suffix.casefold() != ".pdf":
            raise PDFValidationError("Only files with a .pdf extension are accepted.")

        # The PDF specification permits a small amount of leading data before
        # the header; accept the signature within the first 1,024 bytes.
        if b"%PDF-" not in data[:1024]:
            raise PDFValidationError("The file does not contain a PDF header signature.")

        try:
            with pymupdf.open(stream=data, filetype="pdf") as document:
                if document.needs_pass and not document.authenticate(""):
                    raise PDFValidationError(
                        "This PDF is password-protected. Upload an accessible copy."
                    )

                page_count = len(document)
                if page_count < 1:
                    raise PDFValidationError("The PDF contains no pages.")

                low_text_pages: list[int] = []
                for page_index, page in enumerate(document):
                    extracted = page.get_text("text", sort=True)
                    normalized = re.sub(r"\s+", " ", extracted).strip()
                    if len(normalized) < self.min_page_chars:
                        low_text_pages.append(page_index + 1)

                metadata = document.metadata or {}
        except PDFValidationError:
            raise
        except Exception as exc:
            raise PDFValidationError(
                f"PyMuPDF could not open this file as a readable PDF ({type(exc).__name__})."
            ) from exc

        warnings: list[str] = []
        if low_text_pages:
            warnings.append(
                f"{len(low_text_pages)} page(s) have fewer than {self.min_page_chars} "
                "extractable text characters. They may be scanned, image-heavy, "
                "or intentionally sparse; inspect them before deciding whether OCR is needed."
            )

        return {
            "safe_filename": safe_name,
            "page_count": page_count,
            "low_text_pages": low_text_pages,
            "pdf_title": (str(metadata.get("title") or "").strip()[:512] or None),
            "pdf_author": (str(metadata.get("author") or "").strip()[:256] or None),
            "warnings": warnings,
        }

    def _write_original_atomically(self, destination: Path, data: bytes) -> bool:
        """Write original bytes once; return True only if a new file was created."""
        self.documents_dir.mkdir(parents=True, exist_ok=True)
        if destination.exists():
            if _sha256_path(destination) != destination.stem:
                raise RegistryIntegrityError(
                    "A file already exists at the content-addressed path but its hash differs. "
                    "It was not overwritten."
                )
            return False

        file_descriptor, temporary_name = tempfile.mkstemp(
            prefix=".upload_", suffix=".tmp", dir=self.documents_dir
        )
        temporary_path = Path(temporary_name)
        try:
            with os.fdopen(file_descriptor, "wb") as file_obj:
                file_obj.write(data)
                file_obj.flush()
                os.fsync(file_obj.fileno())
            os.replace(temporary_path, destination)
            return True
        except Exception:
            temporary_path.unlink(missing_ok=True)
            raise

    @staticmethod
    def _row_to_dict(row: sqlite3.Row) -> dict[str, Any]:
        record = dict(row)
        record["validation_warnings"] = json.loads(
            record.pop("validation_warnings_json") or "[]"
        )
        return record

    def register_pdf(self, data: bytes, original_filename: str) -> dict[str, Any]:
        """Validate and register a PDF without extracting/indexing it.

        Returns ``{"is_duplicate": bool, "document": {...}, "warnings": [...]}``.
        Exact duplicate bytes in the same workspace reuse the existing record.
        """
        validation = self._validate_pdf(data, original_filename)
        file_hash = _sha256_bytes(data)
        # Keep this consistent with workers/process_research_pdf.py.
        document_id = file_hash[:20]
        stored_filename = f"{file_hash}.pdf"
        destination = self.documents_dir / stored_filename
        storage_relpath = destination.relative_to(self.project_root).as_posix()
        uploaded_at = _utc_now()
        created_file = False

        connection = self._connect()
        try:
            connection.execute("BEGIN IMMEDIATE")
            existing = connection.execute(
                "SELECT * FROM documents WHERE workspace_id = ? AND source_sha256 = ?",
                (self.workspace_id, file_hash),
            ).fetchone()

            if existing is not None:
                # Restore a missing content-addressed file from the just-uploaded
                # bytes, but never overwrite a file whose current hash is wrong.
                created_file = self._write_original_atomically(destination, data)
                if created_file:
                    connection.execute(
                        "INSERT INTO document_events "
                        "(document_id, workspace_id, event_type, event_at_utc, details_json) "
                        "VALUES (?, ?, ?, ?, ?)",
                        (
                            existing["document_id"], self.workspace_id,
                            "original_file_restored", _utc_now(),
                            json.dumps({"reason": "registered file was missing"}),
                        ),
                    )
                connection.execute(
                    "INSERT INTO document_events "
                    "(document_id, workspace_id, event_type, event_at_utc, details_json) "
                    "VALUES (?, ?, ?, ?, ?)",
                    (
                        existing["document_id"], self.workspace_id,
                        "duplicate_upload_detected", _utc_now(),
                        json.dumps({"submitted_filename": validation["safe_filename"]}),
                    ),
                )
                connection.commit()
                return {
                    "is_duplicate": True,
                    "document": self._row_to_dict(existing),
                    "warnings": validation["warnings"],
                }

            # The short hash is the existing pipeline's document_id convention.
            # Detect the extremely unlikely case of a 20-character ID collision.
            id_collision = connection.execute(
                "SELECT source_sha256 FROM documents "
                "WHERE workspace_id = ? AND document_id = ?",
                (self.workspace_id, document_id),
            ).fetchone()
            if id_collision is not None and id_collision["source_sha256"] != file_hash:
                raise RegistryIntegrityError(
                    "A document_id collision was detected. No file was registered."
                )

            created_file = self._write_original_atomically(destination, data)
            connection.execute(
                """
                INSERT INTO documents (
                    document_id, workspace_id, original_filename, stored_filename,
                    source_sha256, file_size_bytes, mime_type, page_count,
                    pages_with_little_or_no_text, pdf_title, pdf_author,
                    storage_relpath, status, uploaded_at_utc,
                    validation_warnings_json
                ) VALUES (?, ?, ?, ?, ?, ?, 'application/pdf', ?, ?, ?, ?, ?, 'validated', ?, ?)
                """,
                (
                    document_id, self.workspace_id, validation["safe_filename"],
                    stored_filename, file_hash, len(data), validation["page_count"],
                    len(validation["low_text_pages"]), validation["pdf_title"],
                    validation["pdf_author"], storage_relpath, uploaded_at,
                    json.dumps(validation["warnings"], ensure_ascii=False),
                ),
            )
            connection.execute(
                """
                INSERT INTO document_events (
                    document_id, workspace_id, event_type, event_at_utc, details_json
                ) VALUES (?, ?, 'pdf_validated_and_registered', ?, ?)
                """,
                (
                    document_id, self.workspace_id, uploaded_at,
                    json.dumps(
                        {
                            "page_count": validation["page_count"],
                            "source_sha256": file_hash,
                            "pages_with_little_or_no_text": validation["low_text_pages"],
                        },
                        ensure_ascii=False,
                    ),
                ),
            )
            connection.commit()

            row = connection.execute(
                "SELECT * FROM documents WHERE document_id = ?", (document_id,)
            ).fetchone()
            assert row is not None
            return {
                "is_duplicate": False,
                "document": self._row_to_dict(row),
                "warnings": validation["warnings"],
            }
        except Exception:
            connection.rollback()
            # Remove only a file created by this call. Previously stored files
            # are never deleted as a side effect of a failed registry write.
            if created_file:
                destination.unlink(missing_ok=True)
            raise
        finally:
            connection.close()

    def list_documents(self, limit: int = 500) -> list[dict[str, Any]]:
        if limit < 1 or limit > 5000:
            raise ValueError("limit must be between 1 and 5,000.")
        with closing(self._connect()) as connection:
            rows = connection.execute(
                "SELECT * FROM documents WHERE workspace_id = ? "
                "ORDER BY uploaded_at_utc DESC LIMIT ?",
                (self.workspace_id, limit),
            ).fetchall()
        return [self._row_to_dict(row) for row in rows]

    def update_status(
        self, document_id: str, new_status: str, details: dict[str, Any] | None = None
    ) -> None:
        """Update a document's processing status and append an audit event."""
        if new_status not in _ALLOWED_STATUSES:
            raise ValueError(f"Unsupported document status: {new_status}")
        timestamp = _utc_now()
        connection = self._connect()
        try:
            connection.execute("BEGIN IMMEDIATE")
            cursor = connection.execute(
                "UPDATE documents SET status = ? "
                "WHERE document_id = ? AND workspace_id = ?",
                (new_status, document_id, self.workspace_id),
            )
            if cursor.rowcount != 1:
                raise KeyError(f"Document not found in this workspace: {document_id}")
            connection.execute(
                "INSERT INTO document_events "
                "(document_id, workspace_id, event_type, event_at_utc, details_json) "
                "VALUES (?, ?, ?, ?, ?)",
                (
                    document_id, self.workspace_id, f"status_changed_to_{new_status}",
                    timestamp, json.dumps(details or {}, ensure_ascii=False),
                ),
            )
            connection.commit()
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()

    def verify_original(self, document_id: str) -> bool:
        """Verify the stored original PDF against its registered full SHA-256."""
        with closing(self._connect()) as connection:
            row = connection.execute(
                "SELECT source_sha256, storage_relpath FROM documents "
                "WHERE document_id = ? AND workspace_id = ?",
                (document_id, self.workspace_id),
            ).fetchone()
        if row is None:
            raise KeyError(f"Document not found in this workspace: {document_id}")
        path = self.project_root / row["storage_relpath"]
        return path.is_file() and _sha256_path(path) == row["source_sha256"]
