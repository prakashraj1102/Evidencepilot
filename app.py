#!/usr/bin/env python3
"""Single-mode Streamlit interface: every submitted question is sent to Gemini."""
from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
import sys
import time
import traceback

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

try:
    from dotenv import load_dotenv

    load_dotenv(PROJECT_ROOT / ".env")
except ImportError:
    pass

from evidencepilot.app_pipeline_manager import AppPipelineManager
from evidencepilot.auto_ingestion import AutoIngestionService
from evidencepilot.generation import save_generation_report
from evidencepilot.document_registry import DocumentRegistry, PDFValidationError
from evidencepilot.document_extraction import DocumentExtractionService
from evidencepilot.document_preparation import DocumentPreparationService
from evidencepilot.document_review import DocumentChunkReviewService


def write_json(path: Path, value: dict) -> None:
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


@st.cache_resource(show_spinner=False)
def get_pipeline_manager() -> AppPipelineManager:
    """Keep one local-Qdrant-backed pipeline open and reuse it across reruns."""
    return AppPipelineManager(PROJECT_ROOT)


def render_answer(report: dict) -> None:
    answer = report["answer"]
    st.subheader("Evidence-grounded answer")

    if answer.get("insufficient_evidence"):
        st.warning(answer.get("insufficiency_reason") or "The available evidence is insufficient.")

    claims = answer.get("claims", [])
    if not claims:
        st.info("Gemini did not produce supported factual claims from the supplied evidence.")
    else:
        for i, claim in enumerate(claims, start=1):
            st.markdown(f"**{i}. {claim['text']}**")
            refs = " ".join(f"`[{sid}]`" for sid in claim["source_ids"])
            st.markdown(f"Sources: {refs}")

    unknown = report.get("citation_ids_unknown", [])
    if unknown:
        st.error(f"Unknown citation IDs: {unknown}")
    else:
        st.success("All citation IDs map to sources in the supplied context.")

    register = report.get("source_register", {})
    used = report.get("citation_ids_used", [])
    if used:
        st.markdown("### References")
        for source_id in used:
            metadata = register.get(source_id)
            if not metadata:
                st.error(f"[{source_id}] is absent from the source register.")
                continue
            start, end = metadata["page_start"], metadata["page_end"]
            pages = str(start) if start == end else f"{start}–{end}"
            st.markdown(
                f"- **[{source_id}]** {metadata['document_title']} — "
                f"pages {pages}; `{metadata['source_filename']}`"
            )

    st.caption(
        "Citation-ID validation confirms source membership, not semantic support. "
        "The answer has not automatically passed a separate faithfulness audit."
    )


def render_evidence(sources: list[dict]) -> None:
    with st.expander("Inspect retrieved evidence", expanded=False):
        for source in sources:
            start, end = source["page_start"], source["page_end"]
            pages = str(start) if start == end else f"{start}–{end}"
            with st.expander(
                f"[{source['source_id']}] {source['document_title']} · p. {pages}"
            ):
                st.write(f"**Section:** {source.get('section_title') or 'Unspecified'}")
                st.write(f"**File:** `{source['source_filename']}`")
                st.write(f"**Chunk ID:** `{source['chunk_id']}`")
                st.write(f"**SHA-256:** `{source['source_sha256']}`")
                st.markdown("**Passage**")
                st.write(source["text"])


# --- EVIDENCEPILOT_M1_1_LIBRARY_START ---
@st.cache_resource(show_spinner=False)
def get_document_registry() -> DocumentRegistry:
    """Cache the registry object; each operation opens its own SQLite connection."""
    return DocumentRegistry(
        project_root=PROJECT_ROOT,
        workspace_id="local_default",
        max_file_size_mb=50,
    )


def render_research_library() -> None:
    """Render PDF intake and a compact view of the local document registry."""
    st.markdown("### 📄 Research library")
    st.caption(
        "Upload research PDFs. Documents are extracted, prepared, reviewed and indexed "
        "before they become searchable."
    )

    with st.expander("Upload research PDFs", expanded=False):
        uploaded_files = st.file_uploader(
            "Choose one or more PDF files",
            type=["pdf"],
            accept_multiple_files=True,
            max_upload_size=50,
            key="evidencepilot_pdf_uploads_m1_1",
            help="Maximum 50 MB per file. PDFs are validated before being stored.",
        )
        if st.button(
            "Validate and add to library",
            type="secondary",
            disabled=not uploaded_files,
            key="evidencepilot_register_pdfs_m1_1",
        ):
            registry = get_document_registry()
            for uploaded_file in uploaded_files or []:
                try:
                    result = registry.register_pdf(
                        data=uploaded_file.getvalue(),
                        original_filename=uploaded_file.name,
                    )
                    record = result["document"]
                    if result["is_duplicate"]:
                        st.info(
                            f"{uploaded_file.name}: exact duplicate already registered "
                            f"(document ID `{record['document_id']}`)."
                        )
                    else:
                        st.success(
                            f"{uploaded_file.name}: validated and registered "
                            f"({record['page_count']} page(s), "
                            f"document ID `{record['document_id']}`)."
                        )
                    for warning in result.get("warnings", []):
                        st.warning(f"{uploaded_file.name}: {warning}")
                except PDFValidationError as exc:
                    st.error(f"{uploaded_file.name}: {exc}")
                except Exception as exc:
                    st.error(
                        f"{uploaded_file.name}: registration failed "
                        f"({type(exc).__name__}): {exc}"
                    )

    try:
        records = get_document_registry().list_documents()
    except Exception as exc:
        st.error(f"Could not read the local document registry: {type(exc).__name__}: {exc}")
        return

    if not records:
        st.info("Your research library is empty. Upload a PDF to register the first document.")
        return

    display_rows = [
        {
            "Filename": row["original_filename"],
            "Pages": row["page_count"],
            "Status": row["status"],
            "Low-text pages": row["pages_with_little_or_no_text"],
            "Size (MB)": round(row["file_size_bytes"] / (1024 * 1024), 2),
            "Uploaded (UTC)": row["uploaded_at_utc"],
            "Document ID": row["document_id"],
        }
        for row in records
    ]
    st.dataframe(display_rows, hide_index=True, use_container_width=True)
    st.caption(
        f"{len(records)} document(s) registered in workspace `local_default`. "
        "Status `validated` means the PDF opened successfully; it does not mean indexed."
    )
# --- EVIDENCEPILOT_M1_1_LIBRARY_END ---


# --- EVIDENCEPILOT_M1_2_EXTRACTION_START ---
@st.cache_resource(show_spinner=False)
def get_document_extraction_service() -> DocumentExtractionService:
    """Cache the local extraction service and its registry connection settings."""
    return DocumentExtractionService(
        project_root=PROJECT_ROOT,
        workspace_id="local_default",
        max_file_size_mb=50,
    )


def render_document_extraction() -> None:
    """Offer audited extraction for PDFs already registered in the library."""
    st.markdown("### ⚙️ Extract registered PDFs")
    st.caption(
        "This stage extracts page text and creates page-bounded chunks using the "
        "existing PyMuPDF pipeline. It does not create embeddings or make uploads searchable."
    )

    try:
        records = get_document_registry().list_documents()
        service = get_document_extraction_service()
    except Exception as exc:
        st.error(f"Could not initialize PDF extraction: {type(exc).__name__}: {exc}")
        return

    if not records:
        st.info("Upload and register a PDF in the Research Library before extracting it.")
        return

    lookup = {row["document_id"]: row for row in records}
    selected_id = st.selectbox(
        "Choose a registered PDF",
        options=list(lookup),
        format_func=lambda doc_id: (
            f"{lookup[doc_id]['original_filename']} · "
            f"{lookup[doc_id]['page_count']} pages · {doc_id}"
        ),
        key="m1_2_selected_document",
    )
    selected = lookup[selected_id]

    with st.expander("Extraction settings", expanded=False):
        chunk_size = st.number_input(
            "Maximum chunk size (characters)", min_value=300, max_value=5000,
            value=1200, step=100, key="m1_2_chunk_size",
        )
        overlap = st.number_input(
            "Chunk overlap (characters)", min_value=0, max_value=1000,
            value=180, step=20, key="m1_2_overlap",
        )
        min_page_chars = st.number_input(
            "Flag a page when extracted text is below (characters)",
            min_value=0, max_value=500, value=20, step=5,
            key="m1_2_min_page_chars",
        )
        force = st.checkbox(
            "Re-run extraction even when a matching successful run already exists",
            value=False, key="m1_2_force_extraction",
        )

    st.caption(
        f"Registered status: `{selected['status']}` · Original integrity will be "
        "checked before and after extraction."
    )
    if st.button("Extract text and create page-aware chunks", type="primary", key="m1_2_extract_button"):
        try:
            with st.spinner("Verifying the original PDF and extracting pages and chunks..."):
                result = service.extract_document(
                    selected_id,
                    chunk_size=int(chunk_size),
                    overlap=int(overlap),
                    min_page_chars=int(min_page_chars),
                    force=bool(force),
                )
            run = result["run"]
            if result["already_extracted"]:
                st.info("A successful extraction with these settings already exists. Reusing it.")
            else:
                st.success("PDF extraction completed and was recorded in the audit registry.")
            col1, col2, col3 = st.columns(3)
            col1.metric("Pages extracted", run.get("page_count", 0))
            col2.metric("Chunks created", run.get("chunk_count", 0))
            col3.metric("Status", run.get("status", "unknown"))
            flagged = run.get("pages_flagged_for_review", [])
            if flagged:
                st.warning(
                    f"Pages flagged for manual review: {flagged}. These may be scanned, "
                    "image-heavy, or intentionally sparse. OCR was not performed."
                )
            st.caption(f"Extraction run: `{run['extraction_run_id']}`")
            st.caption(f"Output folder: `{run['output_relpath']}`")
            st.caption(
                "The original PDF remains unchanged. The extracted chunks are not "
                "yet embedded, added to BM25, or indexed in Qdrant."
            )
        except Exception as exc:
            st.error(f"Extraction failed ({type(exc).__name__}): {exc}")

    previous_runs = service.list_extractions(selected_id)
    if previous_runs:
        with st.expander("Extraction history", expanded=False):
            history = [
                {
                    "Run ID": row["extraction_run_id"],
                    "Status": row["status"],
                    "Started (UTC)": row["started_at_utc"],
                    "Pages": row.get("page_count"),
                    "Chunks": row.get("chunk_count"),
                    "Output": row["output_relpath"],
                }
                for row in previous_runs
            ]
            st.dataframe(history, hide_index=True, use_container_width=True)
# --- EVIDENCEPILOT_M1_2_EXTRACTION_END ---


# --- EVIDENCEPILOT_M1_3_PREPARATION_START ---
@st.cache_resource(show_spinner=False)
def get_document_preparation_service(model_name: str) -> DocumentPreparationService:
    """Cache preparation configuration; model tokenizer loads on preparation."""
    return DocumentPreparationService(
        project_root=PROJECT_ROOT,
        workspace_id="local_default",
        model_name=model_name,
    )


def render_document_preparation() -> None:
    """Prepare one completed extraction into exact-token, reviewable chunks."""
    st.markdown("### 🧩 Prepare and validate chunks")
    st.caption(
        "This stage checks extraction provenance, applies the existing embedding-model "
        "tokenizer and separates indexable candidates from quarantined records. "
        "It does not create embeddings or update search indexes."
    )

    try:
        records = get_document_registry().list_documents()
        service = get_document_preparation_service("sentence-transformers/all-MiniLM-L6-v2")
    except Exception as exc:
        st.error(f"Could not initialize chunk preparation: {type(exc).__name__}: {exc}")
        return

    if not records:
        st.info("Register and extract a PDF before preparing its chunks.")
        return

    record_lookup = {row["document_id"]: row for row in records}
    extraction_by_document = {
        document_id: [
            row for row in service.list_extractions(document_id)
            if row["status"] in {"completed", "completed_with_warnings"}
        ]
        for document_id in record_lookup
    }
    eligible_documents = [doc_id for doc_id, runs in extraction_by_document.items() if runs]
    if not eligible_documents:
        st.info("No completed extraction runs are available. Complete M1.2 extraction first.")
        return

    selected_document_id = st.selectbox(
        "Choose a document with completed extraction",
        options=eligible_documents,
        format_func=lambda doc_id: (
            f"{record_lookup[doc_id]['original_filename']} · "
            f"{record_lookup[doc_id]['page_count']} pages · {doc_id}"
        ),
        key="m1_3_selected_document",
    )
    extraction_runs = extraction_by_document[selected_document_id]
    run_lookup = {row["extraction_run_id"]: row for row in extraction_runs}
    selected_extraction_id = st.selectbox(
        "Choose extraction run",
        options=list(run_lookup),
        format_func=lambda run_id: (
            f"{run_lookup[run_id]['started_at_utc']} · "
            f"{run_lookup[run_id]['chunk_count']} chunks · "
            f"{run_lookup[run_id]['status']} · {run_id}"
        ),
        key="m1_3_selected_extraction_run",
    )

    with st.expander("Chunk preparation settings", expanded=False):
        target_tokens = st.number_input(
            "Target tokens per chunk (including special tokens)",
            min_value=16, max_value=256, value=210, step=5,
            key="m1_3_target_tokens",
            help="The selected embedding model has a maximum sequence length. "
                 "Chunks are split rather than truncated.",
        )
        force = st.checkbox(
            "Create a new preparation run even when matching output already exists",
            value=False,
            key="m1_3_force_preparation",
        )

    st.caption(
        "Tokenizer: `sentence-transformers/all-MiniLM-L6-v2` · "
        f"Extraction status: `{run_lookup[selected_extraction_id]['status']}`"
    )
    if st.button(
        "Prepare chunks and run quality checks",
        type="primary",
        key="m1_3_prepare_button",
    ):
        try:
            with st.spinner(
                "Verifying extraction provenance, loading the tokenizer, splitting, and validating chunks..."
            ):
                result = service.prepare_document(
                    selected_document_id,
                    extraction_run_id=selected_extraction_id,
                    target_tokens=int(target_tokens),
                    force=bool(force),
                )
            run = result["run"]
            if result["already_prepared"]:
                st.info("A matching successful preparation already exists. Reusing that run.")
                report_path = PROJECT_ROOT / run["report_json_relpath"]
                report = json.loads(report_path.read_text(encoding="utf-8"))
            else:
                report = result["report"]
                st.success("Chunk preparation completed and was recorded in the audit registry.")

            col1, col2, col3 = st.columns(3)
            col1.metric("Input chunks", report["input_chunk_count"])
            col2.metric("Indexable candidates", report["indexable_chunk_count"])
            col3.metric("Quarantined", report["quarantined_chunk_count"])
            token_stats = report.get("token_count_statistics", {})
            st.write(
                f"**Token counts:** min {token_stats.get('min')} · "
                f"max {token_stats.get('max')} · mean {token_stats.get('mean')} · "
                f"target {report['target_tokens']} · model limit {report['model_max_seq_length']}"
            )
            if report.get("warnings"):
                for warning in report["warnings"]:
                    st.warning(warning)
            else:
                st.success("No preparation warnings were recorded.")

            output_relpath = run["output_relpath"]
            st.caption(f"Preparation run: `{run['preparation_run_id']}`")
            st.caption(f"Output folder: `{output_relpath}`")
            st.caption(
                "All indexable candidates remain pending manual review. No embeddings, "
                "BM25 updates, or Qdrant writes were performed."
            )
            indexable_path = PROJECT_ROOT / run["indexable_jsonl_relpath"]
            if indexable_path.exists():
                st.download_button(
                    "Download prepared indexable candidates (JSONL)",
                    data=indexable_path.read_bytes(),
                    file_name=f"{selected_document_id}_indexable_chunks.jsonl",
                    mime="application/jsonl",
                    key=f"m1_3_download_{run['preparation_run_id']}",
                )
        except Exception as exc:
            st.error(f"Chunk preparation failed ({type(exc).__name__}): {exc}")

    previous = service.list_preparations(selected_document_id)
    if previous:
        with st.expander("Preparation history", expanded=False):
            history = [
                {
                    "Preparation run": row["preparation_run_id"],
                    "Extraction run": row["extraction_run_id"],
                    "Status": row["status"],
                    "Input chunks": row.get("input_chunk_count"),
                    "Indexable": row.get("indexable_chunk_count"),
                    "Quarantined": row.get("quarantined_chunk_count"),
                    "Started (UTC)": row["started_at_utc"],
                }
                for row in previous
            ]
            st.dataframe(history, hide_index=True, use_container_width=True)
# --- EVIDENCEPILOT_M1_3_PREPARATION_END ---


# --- EVIDENCEPILOT_M1_3_1_CHUNK_REVIEW_START ---
@st.cache_resource(show_spinner=False)
def get_document_chunk_review_service() -> DocumentChunkReviewService:
    """Cache the local SQLite-backed human-review service."""
    return DocumentChunkReviewService(
        project_root=PROJECT_ROOT,
        workspace_id="local_default",
    )


def render_document_chunk_review() -> None:
    """Let a researcher approve or quarantine every prepared candidate."""
    st.markdown("### 🔎 Human review and approval")
    st.caption(
        "Inspect each prepared chunk against its original page context. Approvals and "
        "quarantine decisions are recorded in SQLite. Only approved chunks enter the "
        "final review snapshot; no embeddings or search indexes are changed here."
    )

    try:
        service = get_document_chunk_review_service()
        documents = service.list_documents()
    except Exception as exc:
        st.error(f"Could not initialize human review: {type(exc).__name__}: {exc}")
        return

    if not documents:
        st.info("Register a PDF, extract it, and prepare chunks before starting human review.")
        return

    document_lookup = {row["document_id"]: row for row in documents}
    preparation_runs = [
        row for row in service.list_preparations()
        if row["status"] in {"completed", "completed_with_warnings"}
        and row["document_id"] in document_lookup
    ]
    if not preparation_runs:
        st.info("No completed preparation runs are available. Complete M1.3 first.")
        return

    prep_by_document: dict[str, list[dict]] = {}
    for run in preparation_runs:
        prep_by_document.setdefault(run["document_id"], []).append(run)
    eligible_document_ids = list(prep_by_document)

    selected_document_id = st.selectbox(
        "Research document",
        options=eligible_document_ids,
        format_func=lambda doc_id: (
            f"{document_lookup[doc_id]['original_filename']} · "
            f"{document_lookup[doc_id]['page_count']} pages"
        ),
        key="m1_3_1_review_document",
    )
    selected_runs = prep_by_document[selected_document_id]
    prep_lookup = {row["preparation_run_id"]: row for row in selected_runs}
    selected_preparation_id = st.selectbox(
        "Preparation run",
        options=list(prep_lookup),
        format_func=lambda run_id: (
            f"{prep_lookup[run_id]['started_at_utc']} · "
            f"{prep_lookup[run_id]['indexable_chunk_count']} candidates · {run_id}"
        ),
        key="m1_3_1_review_preparation_run",
    )

    try:
        bundle = service.get_review_bundle(selected_preparation_id)
    except Exception as exc:
        st.error(f"Could not load review candidates ({type(exc).__name__}): {exc}")
        return

    counts = bundle["counts"]
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Approved", counts["approved"])
    col2.metric("Quarantined by reviewer", counts["quarantined"])
    col3.metric("Pending", counts["pending"])
    col4.metric("Quarantined by M1.3", len(bundle["preparation_quarantined"]))
    if bundle["preparation_quarantined"]:
        with st.expander("Inspect chunks already quarantined during preparation", expanded=False):
            st.caption(
                "These records were excluded by M1.3 quality rules before human review. "
                "They are shown for audit visibility and are not eligible for approval here."
            )
            st.dataframe(
                [
                    {
                        "Page": row.get("page_number_physical"),
                        "Reason": row.get("quarantine_reason"),
                        "Original chunk ID": row.get("original_chunk_id"),
                        "Text preview": str(row.get("text") or "")[:240],
                    }
                    for row in bundle["preparation_quarantined"]
                ],
                hide_index=True,
                use_container_width=True,
            )
    st.progress(
        (counts["approved"] + counts["quarantined"]) / max(1, len(bundle["items"])),
        text=f"{counts['approved'] + counts['quarantined']} of {len(bundle['items'])} chunks reviewed",
    )

    if not bundle["items"]:
        st.warning("This preparation run has no indexable candidates to review.")
        return

    def chunk_label(item: dict) -> str:
        chunk = item["chunk"]
        status = item["current_decision"].upper()
        return (
            f"Page {chunk['page_start']} · {chunk['token_count_exact']} tokens · "
            f"{status} · {chunk['chunk_id']}"
        )

    item_lookup = {item["chunk"]["chunk_id"]: item for item in bundle["items"]}
    selected_chunk_id = st.selectbox(
        "Prepared chunk",
        options=list(item_lookup),
        format_func=lambda chunk_id: chunk_label(item_lookup[chunk_id]),
        key=f"m1_3_1_chunk_{selected_preparation_id}",
    )
    selected_item = item_lookup[selected_chunk_id]
    chunk = selected_item["chunk"]
    current_decision = selected_item["current_decision"]

    st.markdown("#### Prepared evidence passage")
    st.write(chunk["text"])
    meta_cols = st.columns(4)
    meta_cols[0].metric("Physical page", chunk["page_number_physical"])
    meta_cols[1].metric("Exact tokens", chunk["token_count_exact"])
    meta_cols[2].metric("Character start", chunk["start_char_on_page"])
    meta_cols[3].metric("Character end", chunk["end_char_on_page"])
    st.caption(f"Chunk ID: `{chunk['chunk_id']}`")
    st.caption(f"Original extraction chunk: `{chunk['original_chunk_id_local']}`")
    st.caption(f"Source SHA-256: `{chunk['source_sha256']}`")
    if chunk.get("short_chunk_warning"):
        st.warning(
            "This chunk is shorter than 20 tokens. It was retained by the preparation "
            "pipeline; check whether it contains meaningful research evidence."
        )

    with st.expander("Inspect original page context", expanded=True):
        st.caption(
            f"Physical PDF page {chunk['page_number_physical']} · "
            f"excerpt starts at character {selected_item['source_page_excerpt_start_char']} "
            f"of {selected_item['source_page_text_length']}"
        )
        st.text(selected_item["source_page_excerpt"])
        st.caption(
            "This excerpt comes from M1.2's normalized page text. It is not a rendered PDF page image."
        )

    if current_decision == "approved":
        st.success("Current decision: APPROVED for the next indexing milestone.")
    elif current_decision == "quarantined":
        review = selected_item["current_review"] or {}
        st.warning(
            f"Current decision: QUARANTINED · {review.get('reason_code') or 'no reason'}"
        )
        if review.get("notes"):
            st.caption(f"Review note: {review['notes']}")
    else:
        st.info("Current decision: PENDING REVIEW")

    reason_labels = {
        "page_header_footer": "Page header or footer",
        "malformed_or_uninterpretable_table": "Malformed or uninterpretable table fragment",
        "not_research_evidence": "Not useful as research evidence",
        "duplicated_or_redundant": "Duplicate or redundant content",
        "extraction_artifact_or_corrupted_text": "Extraction artifact or corrupted text",
        "other": "Other (explain in notes)",
    }
    reason_codes = list(reason_labels)
    with st.form(f"m1_3_1_review_form_{selected_preparation_id}_{selected_chunk_id}"):
        action = st.selectbox(
            "Review decision",
            ["Approve for embedding", "Quarantine this chunk", "Reset to pending"],
        )
        reason_label = st.selectbox(
            "Quarantine reason (used only when quarantining)",
            options=reason_codes,
            format_func=lambda code: reason_labels[code],
        )
        notes = st.text_area(
            "Reviewer notes (optional; required for 'Other')",
            max_chars=2000,
            height=80,
        )
        submitted = st.form_submit_button("Save review decision", type="primary")

    if submitted:
        try:
            if action == "Approve for embedding":
                updated = service.record_decision(
                    selected_preparation_id, selected_chunk_id, "approved", notes=notes
                )
            elif action == "Quarantine this chunk":
                updated = service.record_decision(
                    selected_preparation_id, selected_chunk_id, "quarantined",
                    reason_code=reason_label, notes=notes,
                )
            else:
                updated = service.record_decision(
                    selected_preparation_id, selected_chunk_id, "pending", notes=notes
                )
            new_state = next(
                item["current_decision"] for item in updated["items"]
                if item["chunk"]["chunk_id"] == selected_chunk_id
            )
            st.success(f"Decision saved. Current state: {new_state.upper()}.")
            st.rerun()
        except Exception as exc:
            st.error(f"Could not save review decision ({type(exc).__name__}): {exc}")

    st.divider()
    if counts["pending"] == 0:
        latest = bundle.get("latest_snapshot")
        if latest and latest.get("status") == "completed":
            st.success(
                "Human review is finalized. The latest snapshot is active; a later decision "
                "will supersede it and require re-finalization."
            )
        else:
            st.info("Every candidate has a decision. Finalize the review to create an immutable snapshot.")
            if st.button(
                "Finalize human review",
                type="primary",
                key=f"m1_3_1_finalize_{selected_preparation_id}",
            ):
                try:
                    with st.spinner("Verifying decisions and writing the immutable review snapshot..."):
                        final = service.finalize_review(selected_preparation_id)
                    st.success(
                        f"Review finalized: {final['approved_chunk_count']} approved, "
                        f"{final['quarantined_chunk_count']} quarantined."
                    )
                    st.caption(f"Review run: `{final['review_run_id']}`")
                    st.caption(f"Snapshot: `{final['output_relpath']}`")
                    st.rerun()
                except Exception as exc:
                    st.error(f"Could not finalize human review ({type(exc).__name__}): {exc}")
    else:
        st.info(
            f"Review all {counts['pending']} remaining chunk(s). Finalization is disabled "
            "until every candidate is approved or quarantined."
        )

    snapshots = service.list_snapshots(selected_preparation_id)
    if snapshots:
        with st.expander("Review snapshot history", expanded=False):
            st.dataframe(
                [
                    {
                        "Review run": row["review_run_id"],
                        "Status": row["status"],
                        "Approved": row["approved_chunk_count"],
                        "Quarantined": row["quarantined_chunk_count"],
                        "Completed (UTC)": row["completed_at_utc"],
                    }
                    for row in snapshots
                ],
                hide_index=True,
                use_container_width=True,
            )
            latest_active = next((row for row in snapshots if row["status"] == "completed"), None)
            if latest_active:
                approved_path = PROJECT_ROOT / latest_active["output_relpath"] / "approved_chunks.jsonl"
                if approved_path.is_file():
                    st.download_button(
                        "Download approved chunks for the next milestone",
                        data=approved_path.read_bytes(),
                        file_name=f"{selected_document_id}_approved_chunks.jsonl",
                        mime="application/jsonl",
                        key=f"m1_3_1_download_approved_{latest_active['review_run_id']}",
                    )

# --- EVIDENCEPILOT_M1_3_1_CHUNK_REVIEW_END ---


# --- EVIDENCEPILOT_M1_6_AUTO_INGESTION_START ---
@st.cache_resource(show_spinner=False)
def get_auto_ingestion_service() -> AutoIngestionService:
    """Reuse the local PDF pipeline coordinator and its embedding model cache."""
    return AutoIngestionService(
        project_root=PROJECT_ROOT,
        workspace_id="local_default",
        device="auto",
    )


def render_manual_reindex_action() -> None:
    """Reindex the most recently finalized manual review snapshot on request."""
    service = get_auto_ingestion_service()
    documents = service.list_library_documents()
    if not documents:
        return
    st.markdown("#### Apply a finalized review to the search index")
    options = {
        f"{doc['original_filename']} · {doc['document_id'][:12]}": doc["document_id"]
        for doc in documents
    }
    selected_label = st.selectbox(
        "Document to re-index",
        list(options),
        key="evidencepilot_manual_reindex_document_m1_6",
    )
    st.caption(
        "Use this after changing decisions in the advanced human-review panel. "
        "The indexer uses only the latest completed review snapshot."
    )
    if st.button(
        "Apply latest finalized review to library index",
        key="evidencepilot_manual_reindex_button_m1_6",
    ):
        manager = get_pipeline_manager()
        manager.close()
        try:
            result = service.indexing.index_document(
                options[selected_label],
                review_run_id=None,
                apply=True,
                batch_size=32,
            )
            manager.close()
            st.success(
                f"Re-indexing completed: {result['approved_chunk_count']} approved chunks; "
                f"{result['qdrant_point_count_for_document']} Qdrant points verified."
            )
            st.session_state["evidencepilot_switch_to_library_m1_6"] = True
            st.rerun()
        except Exception as exc:
            manager.close()
            st.error(f"Re-indexing failed ({type(exc).__name__}): {exc}")


def render_auto_ingestion() -> None:
    """Offer a one-action upload-to-search workflow."""
    st.markdown("### 📚 Add papers to your research library")
    previous_batch = st.session_state.get("evidencepilot_last_auto_batch_m1_6")
    if previous_batch:
        with st.expander("Latest upload batch results", expanded=True):
            for item in previous_batch:
                st.write(f"**{item['filename']}** — {item['status']}: {item.get('summary', '')}")
    st.caption(
        "Upload PDFs once. EvidencePilot validates, extracts, prepares, screens, "
        "embeds and indexes them automatically. Only chunks that pass the "
        "deterministic quality policy become searchable."
    )

    # Keep the uploader outside a form. Streamlit defers form widget values
    # until submit, which makes a submit button conditionally disabled based on
    # the uploader's value deadlock: the backend sees no files until submission.
    uploaded_files = st.file_uploader(
        "Choose research papers (PDF)",
        type=["pdf"],
        accept_multiple_files=True,
        max_upload_size=50,
        key="evidencepilot_auto_pdf_uploads_m1_6",
        help="Maximum 50 MB per PDF; up to 10 PDFs and 250 MB total per batch. Original files are stored unchanged.",
    )
    selected_files = uploaded_files or []
    batch_bytes = sum(int(file.size) for file in selected_files)
    too_many_files = len(selected_files) > 10
    batch_too_large = batch_bytes > 250 * 1024 * 1024

    if too_many_files:
        st.warning("Upload at most 10 PDFs per batch. Remove extra files and try again.")
    if batch_too_large:
        st.warning("The combined batch exceeds 250 MB. Reduce the batch size and try again.")

    submitted = st.button(
        "Add papers and process automatically",
        type="primary",
        key="evidencepilot_auto_ingest_submit_m1_6",
        disabled=not selected_files or too_many_files or batch_too_large,
    )

    if submitted:
        # Repeat limits on the server side; never rely only on UI disabled state.
        if not selected_files:
            st.error("Choose at least one PDF before starting ingestion.")
            return
        if too_many_files:
            st.error("A batch can contain at most 10 PDFs.")
            return
        if batch_too_large:
            st.error("The combined batch exceeds 250 MB.")
            return
        service = get_auto_ingestion_service()
        # Local Qdrant uses embedded local storage. Close the search pipeline
        # before the ingestion/indexing service opens the same storage directory.
        manager = get_pipeline_manager()
        manager.close()
        successful = 0
        any_indexed = False
        batch_summary = []

        for uploaded_file in selected_files:
            label = f"Processing {uploaded_file.name}"
            with st.status(label, expanded=True) as status_box:
                def report_stage(stage: str, stage_status: str, details: dict) -> None:
                    message = details.get("message") or details.get("error") or ""
                    suffix = f" — {message}" if message else ""
                    status_box.write(f"**{stage.replace('_', ' ').title()}**: {stage_status}{suffix}")

                try:
                    result = service.ingest_pdf(
                        data=uploaded_file.getvalue(),
                        original_filename=uploaded_file.name,
                        callback=report_stage,
                    )
                    state = result.get("status", "unknown")
                    if state in {"completed", "completed_with_warnings", "already_indexed"}:
                        successful += 1
                        any_indexed = True
                        status_box.update(
                            label=f"{uploaded_file.name}: " + ("already in library" if state == "already_indexed" else "ready to search"),
                            state="complete",
                            expanded=False,
                        )
                        if state == "already_indexed":
                            summary = "Exact duplicate; existing index reused."
                            st.info(f"{uploaded_file.name}: {summary}")
                            batch_summary.append({"filename": uploaded_file.name, "status": state, "summary": summary})
                        else:
                            review = result.get("review", {})
                            approved = review.get("approved_chunk_count")
                            quarantined = review.get("quarantined_chunk_count")
                            index = result.get("index", {})
                            summary = f"Approved: {approved}; quarantined: {quarantined}; Qdrant points: {index.get('qdrant_point_count_for_document', approved)}."
                            st.success(f"{uploaded_file.name}: indexed and searchable. {summary}")
                            batch_summary.append({"filename": uploaded_file.name, "status": state, "summary": summary})
                            for warning in result.get("warnings", []):
                                st.warning(warning)
                    elif state == "awaiting_manual_review":
                        status_box.update(label=f"{uploaded_file.name}: manual review required", state="complete")
                        message = result.get("message", "Existing review decisions require the advanced manual review workflow.")
                        st.warning(message)
                        batch_summary.append({"filename": uploaded_file.name, "status": state, "summary": message})
                    elif state == "quarantined":
                        status_box.update(label=f"{uploaded_file.name}: no chunks passed automatic screening", state="complete")
                        message = "No chunks passed the automatic quality policy. Stored for manual review; not indexed."
                        st.warning(f"{uploaded_file.name}: {message}")
                        batch_summary.append({"filename": uploaded_file.name, "status": state, "summary": message})
                    else:
                        status_box.update(label=f"{uploaded_file.name}: {state}", state="complete")
                        message = f"Processing ended with status: {state}"
                        st.warning(f"{uploaded_file.name}: {message}")
                        batch_summary.append({"filename": uploaded_file.name, "status": state, "summary": message})
                except Exception as exc:
                    status_box.update(label=f"{uploaded_file.name}: processing failed", state="error")
                    message = f"{type(exc).__name__}: {exc}"
                    st.error(f"{uploaded_file.name}: {message}")
                    batch_summary.append({"filename": uploaded_file.name, "status": "failed", "summary": message})

        # A changed library manifest changes the manager signature. Force the
        # next Streamlit rerun to open a fresh library retriever.
        manager.close()
        st.session_state["evidencepilot_last_auto_batch_m1_6"] = batch_summary
        if any_indexed:
            st.session_state["evidencepilot_switch_to_library_m1_6"] = True
            st.rerun()
        elif successful:
            st.rerun()

    try:
        documents = get_auto_ingestion_service().list_library_documents()
    except Exception as exc:
        st.error(f"Could not load research-library status: {type(exc).__name__}: {exc}")
        return

    if not documents:
        st.info("Your research library is empty. Add a PDF above to begin.")
        return

    st.markdown("#### Library documents")
    rows = []
    for doc in documents:
        latest_status = doc.get("auto_ingestion_status") or doc.get("status")
        rows.append({
            "Paper": doc["original_filename"],
            "Pages": doc["page_count"],
            "Status": latest_status,
            "Searchable chunks": doc.get("indexed_chunks"),
            "Low-text pages": doc.get("pages_with_little_or_no_text"),
            "Document ID": doc["document_id"],
        })
    st.dataframe(rows, hide_index=True, use_container_width=True)
    st.caption(
        "Documents marked completed or completed_with_warnings have a completed index. "
        "Warnings/quarantines remain visible in the ingestion report; the original PDFs are never modified."
    )
# --- EVIDENCEPILOT_M1_6_AUTO_INGESTION_END ---


def main() -> None:
    st.set_page_config(
        page_title="EvidencePilot",
        page_icon="📚",
        layout="wide",
    )

    st.title("📚 EvidencePilot")
    st.subheader("Research evidence discovery and grounded answers")
    st.write(
        "Ask a research question. EvidencePilot retrieves and reranks research "
        "passages, assembles cited evidence, and uses Google Gemini to generate "
        "a structured answer."
    )

    with st.sidebar:
        st.header("Pipeline settings")
        device = st.selectbox("Compute device", ["auto", "cpu", "cuda"], index=0)
        if st.session_state.pop("evidencepilot_switch_to_library_m1_6", False):
            st.session_state["evidencepilot_search_scope"] = "Uploaded research library"
        search_scope = st.radio(
            "Search collection",
            ["Original baseline corpus", "Uploaded research library"],
            index=0,
            key="evidencepilot_search_scope",
            help="The baseline and your approved uploaded documents are indexed separately.",
        )
        st.caption("Uploaded-library search uses only finalized, approved document indexes.")
        candidate_k = st.number_input(
            "Hybrid candidates", min_value=5, max_value=100, value=20, step=5
        )
        top_k = st.number_input(
            "Evidence passages", min_value=1, max_value=20, value=5, step=1
        )
        context_budget = st.number_input(
            "Estimated context token budget",
            min_value=500, max_value=20000, value=6000, step=500
        )
        timeout_seconds = st.number_input(
            "Gemini request timeout (seconds)",
            min_value=10, max_value=120, value=60, step=5
        )
        st.divider()
        st.caption("LLM provider: Google Gemini")
        st.caption("Model: gemini-3.6-flash")
        st.caption("Search collection: choose the baseline research corpus or your approved uploaded research library.")

    st.info(
        "This app always uses Gemini to generate the final answer. Each submitted "
        "question makes one Gemini generation request after local retrieval and "
        "context assembly. Google free-tier quotas and service availability still apply."
    )

    render_auto_ingestion()

    with st.expander("Advanced: manual extraction, preparation and chunk review", expanded=False):
        st.caption("These controls are retained for recovery and expert inspection. Normal uploads should use the automatic workflow above.")
        render_document_extraction()
        render_document_preparation()
        render_document_chunk_review()
    with st.form("ask_evidencepilot", clear_on_submit=False):
        query = st.text_area(
            "Research question",
            placeholder="e.g. How does dense retrieval differ from BM25?",
            height=110,
        )
        submitted = st.form_submit_button("Ask EvidencePilot", type="primary")

    if submitted:
        if not query.strip():
            st.error("Enter a research question.")
            return
        if not os.getenv("GEMINI_API_KEY"):
            st.error(
                "GEMINI_API_KEY was not found. Check the project .env file "
                "or the environment used to launch Streamlit."
            )
            return

        run_id = datetime.now(timezone.utc).strftime("run_%Y%m%dT%H%M%S_%fZ")
        run_dir = PROJECT_ROOT / "results" / "streamlit_runs" / run_id
        run_dir.mkdir(parents=True, exist_ok=False)

        manifest = {
            "schema_version": "1.0",
            "run_id": run_id,
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "query": query.strip(),
            "retrieval_scope": search_scope,
            "llm_provider": "Google Gemini",
            "llm_model": "gemini-3.6-flash",
            "evaluation_labels_included": False,
            "stages": {},
        }

        try:
            selected_mode = (
                "library" if search_scope == "Uploaded research library" else "baseline"
            )
            pipeline = get_pipeline_manager().get_pipeline(
                mode=selected_mode,
                device=device,
            )

            with st.spinner(
                "Retrieving research passages, reranking, assembling evidence, and asking Gemini..."
            ):
                stage_start = time.perf_counter()
                result = pipeline.retrieve_and_assemble(
                    query=query,
                    candidate_k=int(candidate_k),
                    top_k=int(top_k),
                    max_estimated_tokens=int(context_budget),
                    question_id=run_id,
                )
                manifest["stages"]["retrieval_reranking_context"] = {
                    "status": "PASS",
                    "hybrid_candidates": len(result["hybrid_candidates"]),
                    "reranked_candidates": len(result["reranked_candidates"]),
                    "selected_sources": result["context_package"]["selected_source_count"],
                    "estimated_input_tokens": result["context_package"]["estimated_input_tokens"],
                    "token_count_is_exact": False,
                }

                write_json(run_dir / "hybrid_candidates.json", result["hybrid_candidates"])
                write_json(run_dir / "reranked_candidates.json", result["reranked_candidates"])
                write_json(run_dir / "context_package.json", result["context_package"])

                # One explicit Gemini generation step follows context assembly.
                answer, used_ids, unknown_ids = pipeline.generate(
                    result["context_package"],
                    timeout_seconds=float(timeout_seconds),
                )
                generation_json, generation_md = save_generation_report(
                    package=result["context_package"],
                    answer=answer,
                    citations_used=used_ids,
                    unknown_ids=unknown_ids,
                    context_package_path=run_dir / "context_package.json",
                    output_dir=run_dir / "answer",
                )

                report = json.loads(generation_json.read_text(encoding="utf-8"))
                manifest["stages"]["gemini_generation"] = {
                    "status": "PASS" if not unknown_ids else "FAIL_UNKNOWN_CITATION_IDS",
                    "claims": len(answer.claims),
                    "insufficient_evidence": answer.insufficient_evidence,
                    "citation_ids_used": used_ids,
                    "citation_ids_unknown": unknown_ids,
                    "answer_json": str(generation_json.relative_to(run_dir)),
                    "answer_markdown": str(generation_md.relative_to(run_dir)),
                }
                manifest["total_pipeline_seconds"] = round(
                    time.perf_counter() - stage_start, 3
                )
                manifest["overall_status"] = (
                    "PASS" if not unknown_ids else "REVIEW_UNKNOWN_CITATION_IDS"
                )
                write_json(run_dir / "run_manifest.json", manifest)

                st.session_state["evidencepilot_last_result"] = {
                    "query": query.strip(),
                    "run_id": run_id,
                    "run_dir": str(run_dir),
                    "context_package": result["context_package"],
                    "answer_report": report,
                }
                st.success("EvidencePilot completed the Gemini-grounded answer.")

        except Exception as exc:
            manifest["overall_status"] = "FAILED"
            manifest["error_type"] = type(exc).__name__
            manifest["error"] = str(exc)
            manifest["note"] = (
                "If Gemini returned HTTP 429, the free-tier quota is exhausted. "
                "No automatic retry was attempted. Any context package saved "
                "before the failure is preserved."
            )
            write_json(run_dir / "run_manifest.json", manifest)

            message = str(exc)
            if "429" in message or "RESOURCE_EXHAUSTED" in message or "RateLimit" in type(exc).__name__:
                st.error(
                    "Gemini rejected the generation request because its quota or "
                    "rate limit is currently exhausted. No answer was generated. "
                    "Submit the question again when quota is available."
                )
            else:
                st.error(f"EvidencePilot failed ({type(exc).__name__}): {exc}")

            context_path = run_dir / "context_package.json"
            if context_path.exists():
                st.caption(f"Retrieved evidence was saved at `{context_path}`.")
            st.caption(f"Run log: `{run_dir / 'run_manifest.json'}`")

    last = st.session_state.get("evidencepilot_last_result")
    if last:
        st.divider()
        st.markdown(f"## Question: {last['query']}")
        report = last["answer_report"]
        render_answer(report)
        render_evidence(last["context_package"]["sources"])

        download_data = json.dumps(report, ensure_ascii=False, indent=2)
        st.download_button(
            "Download answer report (JSON)",
            data=download_data,
            file_name="evidencepilot_answer.json",
            mime="application/json",
        )
        st.caption(f"Artifacts saved in: `{last['run_dir']}`")


if __name__ == "__main__":
    main()
