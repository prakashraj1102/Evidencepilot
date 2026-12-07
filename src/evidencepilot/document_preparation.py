"""Audited tokenizer-aware preparation for PDFs extracted by EvidencePilot.

This module consumes the page-aware ``pages.jsonl`` and ``chunks.jsonl`` created
by DocumentExtractionService, regardless of whether the selected parser is
PyMuPDF or the isolated Docling adapter. It produces reviewable
indexable/quarantine files and does not write embeddings or Qdrant points.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import re
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Any

from evidencepilot.document_registry import DocumentRegistry, RegistryIntegrityError

DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_TARGET_TOKENS = 210


class PreparationError(RuntimeError):
    """Raised when an extraction cannot safely be prepared for embedding."""


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _read_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise PreparationError(f"Invalid JSON in {path.name}: {exc}") from exc
    if not isinstance(value, dict):
        raise PreparationError(f"Expected a JSON object in {path.name}.")
    return value


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as file_obj:
        for line_number, line in enumerate(file_obj, 1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                raise PreparationError(
                    f"Invalid JSON in {path.name}, line {line_number}: {exc}"
                ) from exc
            if not isinstance(value, dict):
                raise PreparationError(
                    f"Expected a JSON object in {path.name}, line {line_number}."
                )
            rows.append(value)
    return rows


def _write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    temporary.replace(path)


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as file_obj:
        for row in rows:
            file_obj.write(json.dumps(row, ensure_ascii=False) + "\n")
        file_obj.flush()
    temporary.replace(path)


def _collapse_whitespace_with_map(text: str) -> tuple[str, list[int], list[int]]:
    """Collapse whitespace while mapping each result character to source offsets."""
    output: list[str] = []
    starts: list[int] = []
    ends: list[int] = []
    for index, char in enumerate(text):
        if char.isspace():
            if not output or output[-1] == " ":
                if output and output[-1] == " ":
                    ends[-1] = index + 1
                continue
            output.append(" ")
            starts.append(index)
            ends.append(index + 1)
        else:
            output.append(char)
            starts.append(index)
            ends.append(index + 1)
    while output and output[0] == " ":
        output.pop(0)
        starts.pop(0)
        ends.pop(0)
    while output and output[-1] == " ":
        output.pop()
        starts.pop()
        ends.pop()
    return "".join(output), starts, ends


def _find_part_span(source_text: str, part_text: str, cursor: int = 0) -> tuple[int, int] | None:
    """Map a tokenizer-split part back to its exact character span in its source chunk."""
    source_normalized, starts, ends = _collapse_whitespace_with_map(source_text)
    part_normalized, _, _ = _collapse_whitespace_with_map(part_text)
    if not part_normalized:
        return None
    # ``cursor`` is in original source-character coordinates, while ``find``
    # operates on the whitespace-collapsed string. Translate between them.
    normalized_cursor = 0
    while normalized_cursor < len(starts) and starts[normalized_cursor] < cursor:
        normalized_cursor += 1
    found = source_normalized.find(part_normalized, normalized_cursor)
    if found < 0:
        return None
    last = found + len(part_normalized) - 1
    return starts[found], ends[last]


def _stable_chunk_id(document_id: str, original_chunk_id: str, part_index: int, text: str) -> str:
    payload = f"{document_id}|{original_chunk_id}|{part_index}|{text}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:24]


@lru_cache(maxsize=8)
def _load_splitter_helpers(script_path: str):
    """Load the existing project splitter functions without duplicating them."""
    path = Path(script_path)
    if not path.is_file():
        raise FileNotFoundError(
            "The existing tokenizer-aware splitter was not found at "
            f"{path}. Restore workers/prepare_indexable_chunks.py."
        )
    spec = importlib.util.spec_from_file_location(
        "evidencepilot_existing_chunk_preparation", path
    )
    if spec is None or spec.loader is None:
        raise PreparationError("Could not load the existing chunk preparation helpers.")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    for name in ("count_tokens", "split_text_to_target"):
        if not callable(getattr(module, name, None)):
            raise PreparationError(f"Existing chunk preparation helper {name}() is missing.")
    return module.count_tokens, module.split_text_to_target


class DocumentPreparationService:
    """Prepare one completed extraction into tokenizer-safe, reviewable chunks."""

    def __init__(
        self,
        project_root: str | Path,
        workspace_id: str = "local_default",
        model_name: str = DEFAULT_MODEL,
    ) -> None:
        self.project_root = Path(project_root).expanduser().resolve()
        self.workspace_id = workspace_id
        self.model_name = model_name
        self.registry = DocumentRegistry(
            project_root=self.project_root,
            workspace_id=workspace_id,
            max_file_size_mb=50,
        )
        self.workspace_root = self.registry.workspace_root
        self.extractions_root = self.workspace_root / "extractions"
        self.preparations_root = self.workspace_root / "preparations"
        self.database_path = self.registry.database_path
        self.splitter_path = self.project_root / "workers" / "prepare_indexable_chunks.py"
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
                CREATE TABLE IF NOT EXISTS document_preparation_runs (
                    preparation_run_id TEXT PRIMARY KEY,
                    workspace_id TEXT NOT NULL,
                    document_id TEXT NOT NULL,
                    extraction_run_id TEXT NOT NULL,
                    source_sha256 TEXT NOT NULL CHECK(length(source_sha256) = 64),
                    status TEXT NOT NULL CHECK(
                        status IN ('running', 'completed', 'completed_with_warnings', 'failed')
                    ),
                    config_json TEXT NOT NULL,
                    started_at_utc TEXT NOT NULL,
                    completed_at_utc TEXT,
                    output_relpath TEXT NOT NULL,
                    indexable_jsonl_relpath TEXT,
                    quarantined_jsonl_relpath TEXT,
                    metadata_json_relpath TEXT,
                    report_json_relpath TEXT,
                    input_chunk_count INTEGER,
                    indexable_chunk_count INTEGER,
                    quarantined_chunk_count INTEGER,
                    error_type TEXT,
                    error_message TEXT,
                    FOREIGN KEY(workspace_id, document_id)
                        REFERENCES documents(workspace_id, document_id)
                        ON DELETE RESTRICT,
                    FOREIGN KEY(extraction_run_id)
                        REFERENCES document_extraction_runs(extraction_run_id)
                        ON DELETE RESTRICT
                );

                CREATE INDEX IF NOT EXISTS idx_preparation_runs_document
                    ON document_preparation_runs(workspace_id, document_id, started_at_utc DESC);
                """
            )

    @staticmethod
    def _run_to_dict(row: sqlite3.Row) -> dict[str, Any]:
        result = dict(row)
        result["config"] = json.loads(result.pop("config_json"))
        return result

    def list_preparations(self, document_id: str | None = None) -> list[dict[str, Any]]:
        query = "SELECT * FROM document_preparation_runs WHERE workspace_id = ?"
        params: list[Any] = [self.workspace_id]
        if document_id is not None:
            query += " AND document_id = ?"
            params.append(document_id)
        query += " ORDER BY started_at_utc DESC"
        with self._connection() as connection:
            rows = connection.execute(query, params).fetchall()
        return [self._run_to_dict(row) for row in rows]

    def list_extractions(self, document_id: str | None = None) -> list[dict[str, Any]]:
        query = "SELECT * FROM document_extraction_runs WHERE workspace_id = ?"
        params: list[Any] = [self.workspace_id]
        if document_id is not None:
            query += " AND document_id = ?"
            params.append(document_id)
        query += " ORDER BY started_at_utc DESC"
        with self._connection() as connection:
            rows = connection.execute(query, params).fetchall()
        output: list[dict[str, Any]] = []
        for row in rows:
            item = dict(row)
            item["config"] = json.loads(item.pop("config_json"))
            item["pages_flagged_for_review"] = json.loads(item.pop("pages_flagged_json") or "[]")
            output.append(item)
        return output

    def _record_event(self, document_id: str, event_type: str, details: dict[str, Any]) -> None:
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

    def _get_document(self, document_id: str) -> dict[str, Any]:
        for document in self.registry.list_documents(limit=5000):
            if document["document_id"] == document_id:
                return document
        raise KeyError(f"Document not found in workspace {self.workspace_id}: {document_id}")

    def _safe_extraction_file(self, relative_path: str, extraction_dir: Path) -> Path:
        path = (self.project_root / relative_path).resolve()
        if not path.is_relative_to(extraction_dir.resolve()):
            raise PreparationError("An extraction output path escapes its registered extraction folder.")
        if not path.is_file():
            raise FileNotFoundError(f"Required extraction output is missing: {relative_path}")
        return path

    def _load_and_validate_extraction(
        self, document: dict[str, Any], extraction_run: dict[str, Any]
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any], dict[str, Any], Path]:
        document_id = document["document_id"]
        source_hash = document["source_sha256"]
        extraction_dir = (self.project_root / extraction_run["output_relpath"]).resolve()
        if not extraction_dir.is_relative_to(self.extractions_root.resolve()):
            raise PreparationError("Registered extraction folder escapes the workspace extraction directory.")
        if not extraction_dir.is_dir():
            raise FileNotFoundError(f"Extraction output folder does not exist: {extraction_dir}")

        if extraction_run.get("status") not in {"completed", "completed_with_warnings"}:
            raise PreparationError("Only completed extraction runs can be prepared.")
        if extraction_run.get("document_id") != document_id:
            raise PreparationError("The extraction run belongs to a different document.")
        if extraction_run.get("source_sha256") != source_hash:
            raise PreparationError("The extraction run SHA-256 does not match the document registry.")
        if not self.registry.verify_original(document_id):
            raise RegistryIntegrityError("The stored original PDF is missing or its SHA-256 no longer matches.")

        pages_path = self._safe_extraction_file(extraction_run["pages_jsonl_relpath"], extraction_dir)
        chunks_path = self._safe_extraction_file(extraction_run["chunks_jsonl_relpath"], extraction_dir)
        report_path = self._safe_extraction_file(extraction_run["report_json_relpath"], extraction_dir)
        manifest_path = extraction_dir / "extraction_manifest.json"
        if not manifest_path.is_file():
            raise FileNotFoundError(f"Extraction manifest is missing: {manifest_path}")

        pages = _read_jsonl(pages_path)
        chunks = _read_jsonl(chunks_path)
        report = _read_json(report_path)
        manifest = _read_json(manifest_path)

        if report.get("document_id") != document_id or report.get("source_sha256") != source_hash:
            raise PreparationError("Extraction report provenance does not match the registered PDF.")
        manifest_hash = manifest.get("source_sha256", manifest.get("source", {}).get("source_sha256"))
        if manifest.get("document_id") != document_id or manifest_hash != source_hash:
            raise PreparationError("Extraction manifest provenance does not match the registered PDF.")
        if manifest.get("extraction_run_id") != extraction_run["extraction_run_id"]:
            raise PreparationError("Extraction manifest run ID does not match the extraction registry.")
        if manifest.get("status") not in {"completed", "completed_with_warnings"}:
            raise PreparationError("Extraction manifest does not record a successful extraction.")
        expected_pages = int(document["page_count"])
        if int(report.get("page_count", -1)) != expected_pages or len(pages) != expected_pages:
            raise PreparationError("Extraction page count does not match the registered document.")
        if int(manifest.get("page_count", -1)) != expected_pages:
            raise PreparationError("Extraction manifest page count does not match the registered document.")
        if int(manifest.get("chunk_count", -1)) != len(chunks):
            raise PreparationError("Extraction manifest chunk count does not match chunks.jsonl.")
        if int(extraction_run.get("page_count") or -1) != expected_pages:
            raise PreparationError("Extraction registry page count does not match the registered document.")
        if int(extraction_run.get("chunk_count") or 0) != len(chunks):
            raise PreparationError("Extraction registry chunk count does not match chunks.jsonl.")
        if int(report.get("chunk_count", -1)) != len(chunks):
            raise PreparationError("Extraction report chunk count does not match chunks.jsonl.")

        page_map: dict[int, dict[str, Any]] = {}
        for page in pages:
            if page.get("document_id") != document_id or page.get("source_sha256") != source_hash:
                raise PreparationError("A page record has mismatched document/hash provenance.")
            page_number = int(page.get("page_number_physical", 0))
            if not 1 <= page_number <= expected_pages or page_number in page_map:
                raise PreparationError(f"Invalid or duplicate physical PDF page number: {page_number}.")
            page_text = str(page.get("normalized_text") or "")
            if int(page.get("char_count", -1)) != len(page_text):
                raise PreparationError(f"Page {page_number} character count does not match normalized text.")
            page_map[page_number] = page
        if set(page_map) != set(range(1, expected_pages + 1)):
            raise PreparationError("Page records must contain exactly one row for every physical PDF page.")

        seen_source_chunk_ids: set[str] = set()
        for chunk in chunks:
            if chunk.get("document_id") != document_id or chunk.get("source_sha256") != source_hash:
                raise PreparationError("A source chunk has mismatched document/hash provenance.")
            chunk_id = str(chunk.get("chunk_id") or "")
            if not chunk_id or chunk_id in seen_source_chunk_ids:
                raise PreparationError("Source chunk IDs must be present and unique within an extraction run.")
            seen_source_chunk_ids.add(chunk_id)
            page_number = int(chunk.get("page_number_physical", 0))
            if page_number not in page_map:
                raise PreparationError(f"Source chunk refers to invalid physical page {page_number}.")
            text = str(chunk.get("text") or "")
            if not text.strip():
                raise PreparationError(f"Source chunk {chunk_id} contains empty text.")
            start = int(chunk.get("start_char_on_page", -1))
            end = int(chunk.get("end_char_on_page", -1))
            page_text = str(page_map[page_number].get("normalized_text") or "")
            if start < 0 or end <= start or end > len(page_text):
                raise PreparationError(f"Source chunk {chunk_id} has invalid page character offsets.")
            if page_text[start:end].strip() != text:
                raise PreparationError(
                    f"Source chunk {chunk_id} text does not match its recorded page character offsets."
                )
        return pages, chunks, report, manifest, extraction_dir

    def _resolve_tokenizer(self, tokenizer: Any | None, model_max_seq_length: int | None):
        if tokenizer is not None:
            if model_max_seq_length is None:
                raise ValueError("model_max_seq_length is required when a tokenizer is injected.")
            return tokenizer, int(model_max_seq_length)
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise RuntimeError(
                "sentence-transformers is required. Activate EvidencePilot's .venv."
            ) from exc
        model = SentenceTransformer(self.model_name, device="cpu")
        return model.tokenizer, int(model.max_seq_length)

    def prepare_document(
        self,
        document_id: str,
        *,
        extraction_run_id: str | None = None,
        target_tokens: int = DEFAULT_TARGET_TOKENS,
        force: bool = False,
        tokenizer: Any | None = None,
        model_max_seq_length: int | None = None,
    ) -> dict[str, Any]:
        if target_tokens < 16:
            raise ValueError("target_tokens must be at least 16.")

        document = self._get_document(document_id)
        extraction_runs = self.list_extractions(document_id)
        if extraction_run_id is None:
            extraction_run = next(
                (row for row in extraction_runs if row["status"] in {"completed", "completed_with_warnings"}),
                None,
            )
        else:
            extraction_run = next(
                (row for row in extraction_runs if row["extraction_run_id"] == extraction_run_id),
                None,
            )
        if extraction_run is None:
            raise KeyError("No matching completed extraction run was found for this document.")

        pages, source_chunks, source_report, source_manifest, extraction_dir = (
            self._load_and_validate_extraction(document, extraction_run)
        )
        actual_tokenizer, model_max = self._resolve_tokenizer(tokenizer, model_max_seq_length)
        if model_max < 16:
            raise ValueError(f"Embedding model max_seq_length is unexpectedly small: {model_max}.")
        if target_tokens > model_max:
            raise ValueError(
                f"target_tokens ({target_tokens}) cannot exceed model max_seq_length ({model_max})."
            )

        count_tokens, split_text_to_target = _load_splitter_helpers(str(self.splitter_path))
        config = {
            "tokenizer_model": self.model_name,
            "target_tokens": int(target_tokens),
            "model_max_seq_length": int(model_max),
            "token_counts_include_special_tokens": True,
            "splitter_source": "workers/prepare_indexable_chunks.py",
            "splitter_method": "sentence_paragraph_word_then_token_offsets",
        }
        config_json = json.dumps(config, ensure_ascii=False, sort_keys=True)
        for previous in self.list_preparations(document_id):
            if (
                not force
                and previous["extraction_run_id"] == extraction_run["extraction_run_id"]
                and previous["source_sha256"] == document["source_sha256"]
                and previous["config"] == config
                and previous["status"] in {"completed", "completed_with_warnings"}
            ):
                self._record_event(
                    document_id,
                    "document_chunk_preparation_existing_run_reused",
                    {"preparation_run_id": previous["preparation_run_id"], "config": config},
                )
                return {"already_prepared": True, "run": previous}

        started_at = _utc_now()
        preparation_run_id = (
            "prepare_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
            + "_" + uuid.uuid4().hex[:8]
        )
        output_dir = self.preparations_root / document_id / preparation_run_id
        output_dir.mkdir(parents=True, exist_ok=False)
        output_relpath = output_dir.relative_to(self.project_root).as_posix()

        with self._connection() as connection:
            connection.execute(
                """INSERT INTO document_preparation_runs (
                    preparation_run_id, workspace_id, document_id, extraction_run_id,
                    source_sha256, status, config_json, started_at_utc, output_relpath
                ) VALUES (?, ?, ?, ?, ?, 'running', ?, ?, ?)""",
                (
                    preparation_run_id, self.workspace_id, document_id,
                    extraction_run["extraction_run_id"], document["source_sha256"],
                    config_json, started_at, output_relpath,
                ),
            )
        self._record_event(
            document_id,
            "document_chunk_preparation_started",
            {"preparation_run_id": preparation_run_id, "extraction_run_id": extraction_run["extraction_run_id"], "config": config},
        )

        try:
            indexable: list[dict[str, Any]] = []
            quarantined: list[dict[str, Any]] = []
            seen_text: dict[str, str] = {}
            reason_counts: dict[str, int] = {}
            split_source_count = 0
            short_chunk_count = 0
            page_map = {int(row["page_number_physical"]): row for row in pages}
            source_chunk_pages = {int(row["page_number_physical"]) for row in source_chunks}
            indexable_pages: set[int] = set()
            quarantined_pages: set[int] = set()
            token_counts: list[int] = []

            for source in source_chunks:
                original_id = str(source["chunk_id"])
                original_text = str(source["text"])
                page_number = int(source["page_number_physical"])
                parent_start = int(source["start_char_on_page"])
                parent_end = int(source["end_char_on_page"])
                parts = split_text_to_target(original_text, actual_tokenizer, int(target_tokens))
                if len(parts) > 1:
                    split_source_count += 1
                if not parts:
                    quarantined.append({
                        "original_chunk_id": original_id,
                        "document_id": document_id,
                        "source_sha256": document["source_sha256"],
                        "page_number_physical": page_number,
                        "text": original_text,
                        "quarantine_reason": "splitter_produced_no_readable_parts",
                    })
                    reason_counts["splitter_produced_no_readable_parts"] = reason_counts.get("splitter_produced_no_readable_parts", 0) + 1
                    quarantined_pages.add(page_number)
                    continue

                cursor = 0
                for part_index, part_text in enumerate(parts, start=1):
                    exact_tokens = int(count_tokens(actual_tokenizer, part_text))
                    if exact_tokens > target_tokens or exact_tokens > model_max:
                        raise PreparationError(
                            f"Tokenizer splitter returned {exact_tokens} tokens for source chunk {original_id}; "
                            f"target is {target_tokens} and model limit is {model_max}."
                        )
                    mapped_span = _find_part_span(original_text, part_text, cursor)
                    if mapped_span is None:
                        quarantined.append({
                            "original_chunk_id": original_id,
                            "document_id": document_id,
                            "source_sha256": document["source_sha256"],
                            "page_number_physical": page_number,
                            "source_chunk_start_char_on_page": parent_start,
                            "source_chunk_end_char_on_page": parent_end,
                            "text": part_text,
                            "token_count_exact": exact_tokens,
                            "quarantine_reason": "could_not_map_prepared_text_to_source_character_offsets",
                        })
                        reason_counts["could_not_map_prepared_text_to_source_character_offsets"] = reason_counts.get("could_not_map_prepared_text_to_source_character_offsets", 0) + 1
                        quarantined_pages.add(page_number)
                        continue

                    relative_start, relative_end = mapped_span
                    cursor = relative_end
                    exact_start = parent_start + relative_start
                    exact_end = parent_start + relative_end
                    page_text = str(page_map[page_number].get("normalized_text") or "")
                    if _collapse_whitespace_with_map(page_text[exact_start:exact_end])[0] != _collapse_whitespace_with_map(part_text)[0]:
                        raise PreparationError(
                            f"Prepared chunk offset verification failed for source chunk {original_id}."
                        )

                    normalized_key = re.sub(r"\s+", " ", part_text).strip().casefold()
                    if not normalized_key:
                        quarantined.append({
                            "original_chunk_id": original_id,
                            "document_id": document_id,
                            "source_sha256": document["source_sha256"],
                            "page_number_physical": page_number,
                            "text": part_text,
                            "quarantine_reason": "empty_after_whitespace_normalization",
                        })
                        reason_counts["empty_after_whitespace_normalization"] = reason_counts.get("empty_after_whitespace_normalization", 0) + 1
                        quarantined_pages.add(page_number)
                        continue
                    if normalized_key in seen_text:
                        quarantined.append({
                            "original_chunk_id": original_id,
                            "duplicate_of_chunk_id": seen_text[normalized_key],
                            "document_id": document_id,
                            "source_filename": document["original_filename"],
                            "source_sha256": document["source_sha256"],
                            "page_number_physical": page_number,
                            "start_char_on_page": exact_start,
                            "end_char_on_page": exact_end,
                            "text": part_text,
                            "token_count_exact": exact_tokens,
                            "quarantine_reason": "duplicate_exact_normalized_text",
                        })
                        reason_counts["duplicate_exact_normalized_text"] = reason_counts.get("duplicate_exact_normalized_text", 0) + 1
                        quarantined_pages.add(page_number)
                        continue

                    prepared_id = _stable_chunk_id(document_id, original_id, part_index, part_text)
                    seen_text[normalized_key] = prepared_id
                    short_warning = exact_tokens < 20
                    if short_warning:
                        short_chunk_count += 1
                    token_counts.append(exact_tokens)
                    indexable.append({
                        "chunk_id": prepared_id,
                        "document_id": document_id,
                        "document_title": document.get("pdf_title") or document["original_filename"],
                        "source_filename": document["original_filename"],
                        "source_stored_filename": document["stored_filename"],
                        "source_sha256": document["source_sha256"],
                        "source_extraction_run_id": extraction_run["extraction_run_id"],
                        "original_record_id": original_id,
                        "original_chunk_id_local": original_id,
                        "split_part_index": part_index,
                        "split_part_count": len(parts),
                        "text": part_text,
                        "token_count_exact": exact_tokens,
                        "tokenizer_model": self.model_name,
                        "token_limit": model_max,
                        "page_start": page_number,
                        "page_end": page_number,
                        "page_number_physical": page_number,
                        "start_char_on_page": exact_start,
                        "end_char_on_page": exact_end,
                        "source_chunk_start_char_on_page": parent_start,
                        "source_chunk_end_char_on_page": parent_end,
                        "section_path": [source["section"]] if source.get("section") else [],
                        "section_title": source.get("section"),
                        "content_types": ["text"],
                        "element_ids": [],
                        "table_ids": [],
                        "figure_ids": [],
                        "bounding_boxes": [],
                        "ocr_used": False,
                        "generated_kind": "text",
                        "indexing_status": "pending_manual_review",
                        "short_chunk_warning": short_warning,
                    })
                    indexable_pages.add(page_number)

            all_pages = sorted(page_map)
            pages_without_source_chunks = sorted(set(all_pages) - source_chunk_pages)
            pages_accounted = sorted(indexable_pages | quarantined_pages)
            missing_pages = sorted(set(all_pages) - set(pages_accounted) - set(pages_without_source_chunks))
            warnings: list[str] = []
            if source_report.get("pages_flagged_for_review"):
                warnings.append(
                    "The extraction stage flagged pages with little or no extractable text; inspect them before deciding whether OCR is needed."
                )
            if pages_without_source_chunks:
                warnings.append("Some pages produced no extracted text chunks.")
            if quarantined:
                warnings.append("One or more prepared chunks were quarantined and require review.")
            if short_chunk_count:
                warnings.append("Some short chunks were retained and flagged for manual review.")
            if not indexable:
                warnings.append("No chunks are currently eligible for the next manual review stage.")
            if missing_pages:
                warnings.append("Some pages with source chunks were not accounted for by prepared or quarantined outputs.")

            output_dir = self.preparations_root / document_id / preparation_run_id
            indexable_path = output_dir / "indexable_chunks.jsonl"
            quarantined_path = output_dir / "quarantined_chunks.jsonl"
            metadata_path = output_dir / "document_metadata.json"
            report_path = output_dir / "validation_report.json"
            metadata = {
                "schema_version": "1.0",
                "workspace_id": self.workspace_id,
                "document_id": document_id,
                "document_title": document.get("pdf_title") or document["original_filename"],
                "source_filename": document["original_filename"],
                "source_stored_filename": document["stored_filename"],
                "source_sha256": document["source_sha256"],
                "source_page_count": int(document["page_count"]),
                "extraction_run_id": extraction_run["extraction_run_id"],
                "preprocessing_model": self.model_name,
                "model_max_seq_length": model_max,
                "target_tokens": int(target_tokens),
                "token_counts_include_special_tokens": True,
                "source_extractor": source_report.get("extractor", "unknown"),
                "section_detection": source_report.get(
                    "section_detection", "not_performed"
                ),
                "structured_extraction_outputs": source_report.get("outputs", {}),
                "layout_extraction": source_report.get("layout_extraction", {}),
                "content_filtering": "no_layout_based_exclusions_applied",
                "indexing_policy": {
                    "preserve_original_page_and_hash_provenance": True,
                    "split_chunks_to_token_target": True,
                    "exact_normalized_duplicates_quarantined": True,
                    "short_chunks_retained_and_flagged": True,
                    "source_chunk_offsets_preserved": True,
                    "human_review_required_before_embedding": True,
                },
            }
            token_stats = {
                "min": min(token_counts) if token_counts else None,
                "max": max(token_counts) if token_counts else None,
                "mean": round(sum(token_counts) / len(token_counts), 2) if token_counts else None,
            }
            validation_report = {
                "schema_version": "1.0",
                "generated_at_utc": _utc_now(),
                "workspace_id": self.workspace_id,
                "document_id": document_id,
                "document_title": metadata["document_title"],
                "source_filename": document["original_filename"],
                "source_sha256": document["source_sha256"],
                "extraction_run_id": extraction_run["extraction_run_id"],
                "preparation_run_id": preparation_run_id,
                "model": self.model_name,
                "model_max_seq_length": model_max,
                "target_tokens": int(target_tokens),
                "input_chunk_count": len(source_chunks),
                "indexable_chunk_count": len(indexable),
                "quarantined_chunk_count": len(quarantined),
                "source_chunks_split": split_source_count,
                "short_chunks_retained_and_flagged": short_chunk_count,
                "token_count_statistics": token_stats,
                "indexable_chunks_over_target": sum(1 for value in token_counts if value > target_tokens),
                "indexable_chunks_over_model_limit": sum(1 for value in token_counts if value > model_max),
                "quarantine_reason_counts": reason_counts,
                "pages_with_indexable_chunks": sorted(indexable_pages),
                "pages_with_quarantined_chunks": sorted(quarantined_pages),
                "pages_without_source_chunks": pages_without_source_chunks,
                "pages_not_accounted_for": missing_pages,
                "qdrant_indexing_performed": False,
                "bm25_index_updated": False,
                "embeddings_created": False,
                "warnings": warnings,
                "notes": [
                    "The original PDF and extraction-stage source artifacts were not modified.",
                    "Token counts use the selected SentenceTransformer tokenizer with special tokens included.",
                    "When Docling is used, its structured document, layout provenance, table exports, and image artifacts are preserved as extraction sidecars; M1.3 currently prepares page Markdown as the retrieval text.",
                    "No front-matter, references, table, or acknowledgment exclusions were inferred.",
                    "Short but meaningful chunks are retained and flagged rather than discarded.",
                    "Every prepared chunk remains pending manual review before embedding.",
                ],
            }
            manifest = {
                "schema_version": "1.0",
                "preparation_run_id": preparation_run_id,
                "workspace_id": self.workspace_id,
                "document_id": document_id,
                "extraction_run_id": extraction_run["extraction_run_id"],
                "source_sha256": document["source_sha256"],
                "config": config,
                "status": "completed_with_warnings" if warnings else "completed",
                "input_chunk_count": len(source_chunks),
                "indexable_chunk_count": len(indexable),
                "quarantined_chunk_count": len(quarantined),
                "outputs": {
                    "indexable_chunks_jsonl": indexable_path.relative_to(self.project_root).as_posix(),
                    "quarantined_chunks_jsonl": quarantined_path.relative_to(self.project_root).as_posix(),
                    "document_metadata_json": metadata_path.relative_to(self.project_root).as_posix(),
                    "validation_report_json": report_path.relative_to(self.project_root).as_posix(),
                },
                "started_at_utc": started_at,
                "completed_at_utc": _utc_now(),
                "limitations": [
                    "No embeddings were created.",
                    "No BM25 index was updated.",
                    "No Qdrant writes were performed.",
                    "Human review is required before the next indexing milestone.",
                ],
            }

            _write_jsonl(indexable_path, indexable)
            _write_jsonl(quarantined_path, quarantined)
            _write_json(metadata_path, metadata)
            _write_json(report_path, validation_report)
            _write_json(output_dir / "preparation_manifest.json", manifest)

            if not self.registry.verify_original(document_id):
                raise RegistryIntegrityError(
                    "Original PDF integrity changed during chunk preparation."
                )

            status = manifest["status"]
            completed_at = manifest["completed_at_utc"]
            with self._connection() as connection:
                connection.execute(
                    """UPDATE document_preparation_runs SET
                        status = ?, completed_at_utc = ?,
                        indexable_jsonl_relpath = ?, quarantined_jsonl_relpath = ?,
                        metadata_json_relpath = ?, report_json_relpath = ?,
                        input_chunk_count = ?, indexable_chunk_count = ?, quarantined_chunk_count = ?
                       WHERE preparation_run_id = ? AND workspace_id = ?""",
                    (
                        status,
                        completed_at,
                        indexable_path.relative_to(self.project_root).as_posix(),
                        quarantined_path.relative_to(self.project_root).as_posix(),
                        metadata_path.relative_to(self.project_root).as_posix(),
                        report_path.relative_to(self.project_root).as_posix(),
                        len(source_chunks), len(indexable), len(quarantined),
                        preparation_run_id, self.workspace_id,
                    ),
                )
            self._record_event(
                document_id,
                "document_chunk_preparation_completed",
                {
                    "preparation_run_id": preparation_run_id,
                    "status": status,
                    "input_chunk_count": len(source_chunks),
                    "indexable_chunk_count": len(indexable),
                    "quarantined_chunk_count": len(quarantined),
                    "warnings": warnings,
                },
            )
            saved_run = next(
                row for row in self.list_preparations(document_id)
                if row["preparation_run_id"] == preparation_run_id
            )
            return {
                "already_prepared": False,
                "run": saved_run,
                "report": validation_report,
                "indexable_chunks": indexable,
                "quarantined_chunks": quarantined,
            }
        except Exception as exc:
            completed_at = _utc_now()
            with self._connection() as connection:
                connection.execute(
                    """UPDATE document_preparation_runs SET
                        status = 'failed', completed_at_utc = ?,
                        error_type = ?, error_message = ?
                       WHERE preparation_run_id = ? AND workspace_id = ?""",
                    (completed_at, type(exc).__name__, str(exc)[:2000], preparation_run_id, self.workspace_id),
                )
            self._record_event(
                document_id,
                "document_chunk_preparation_failed",
                {
                    "preparation_run_id": preparation_run_id,
                    "error_type": type(exc).__name__,
                    "error_message": str(exc)[:2000],
                },
            )
            raise
