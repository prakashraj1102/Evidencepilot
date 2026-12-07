"""Independent PyMuPDF checks for Docling-primary PDF extraction.

Docling remains the source of retrieval text and structure. PyMuPDF supplies an
independent native-text comparison, page geometry/block evidence, and original
page renders for selected pages. This module never merges or rewrites parser text.
"""
from __future__ import annotations

import hashlib
import json
import re
import warnings
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pymupdf

VERIFICATION_SCHEMA_VERSION = "1.0"
TOKEN_PATTERN = re.compile(r"[^\W_]+(?:['’][^\W_]+)?", re.UNICODE)
STRUCTURAL_LABELS = {"table", "picture", "formula", "chart", "figure"}


class HybridVerificationError(RuntimeError):
    """Raised when original-source verification cannot be completed safely."""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _tokens(text: str) -> Counter[str]:
    return Counter(token.casefold() for token in TOKEN_PATTERN.findall(text or ""))


def _jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def _text_blocks(page: pymupdf.Page) -> list[dict[str, Any]]:
    """Return compact independent text-block geometry from the original PDF."""
    result: list[dict[str, Any]] = []
    data = page.get_text("dict", sort=True)
    for index, block in enumerate(data.get("blocks", [])):
        if block.get("type") != 0:
            continue
        spans = [
            span
            for line in block.get("lines", [])
            for span in line.get("spans", [])
        ]
        text = "".join(str(span.get("text", "")) for span in spans).strip()
        if not text:
            continue
        bbox = block.get("bbox")
        result.append({
            "block_index": index,
            "bbox": [round(float(value), 2) for value in bbox] if bbox else None,
            "character_count": len(text),
            "token_count": len(_tokens(text)),
            "text_preview": text[:180],
        })
    return result


def _page_elements(page_row: dict[str, Any]) -> list[dict[str, Any]]:
    value = page_row.get("layout_elements") or []
    return [item for item in value if isinstance(item, dict)]


def verify_docling_extraction(
    *,
    pdf_path: str | Path,
    pages: list[dict[str, Any]],
    output_dir: str | Path,
    expected_sha256: str,
    render_dpi: int = 144,
    max_render_pages: int = 32,
    min_reference_tokens_for_comparison: int = 30,
    low_recall_threshold: float = 0.35,
    short_extraction_ratio_threshold: float = 0.45,
) -> dict[str, Any]:
    """Cross-check Docling page output against PyMuPDF without changing it.

    Similarity metrics are diagnostic signals only. Differences are sent for
    visual review; this function never replaces Docling text or silently merges
    content from both parsers.
    """
    source = Path(pdf_path).expanduser().resolve()
    target = Path(output_dir).expanduser().resolve()
    if not source.is_file():
        raise HybridVerificationError(f"Original PDF does not exist: {source}")
    if target.exists():
        raise FileExistsError(f"Refusing to overwrite hybrid verification output: {target}")
    if render_dpi < 72 or render_dpi > 300:
        raise ValueError("render_dpi must be between 72 and 300")
    if max_render_pages < 0:
        raise ValueError("max_render_pages cannot be negative")

    source_hash = _sha256(source)
    if source_hash != expected_sha256:
        raise HybridVerificationError(
            f"Original PDF SHA-256 mismatch: expected {expected_sha256}, got {source_hash}"
        )

    page_rows: dict[int, dict[str, Any]] = {}
    for row in pages:
        page_no = int(row.get("page_number_physical", 0))
        if page_no < 1 or page_no in page_rows:
            raise HybridVerificationError(f"Invalid or duplicate Docling page record: {page_no}")
        page_rows[page_no] = row

    if not page_rows:
        raise HybridVerificationError("No Docling page records were supplied.")

    page_numbers = sorted(page_rows)
    expected_pages = list(range(1, len(page_numbers) + 1))
    if page_numbers != expected_pages:
        raise HybridVerificationError(
            f"Docling page records are not contiguous physical pages: {page_numbers}"
        )

    target.mkdir(parents=True, exist_ok=False)
    render_dir = target / "reference_pages"
    reference_rows: list[dict[str, Any]] = []
    render_candidates: list[tuple[int, bool, bool]] = []
    flagged_pages: list[int] = []
    low_coverage_pages: list[int] = []
    blocking_pages: list[int] = []
    empty_native_text_pages: list[int] = []
    structural_pages: list[int] = []
    total_docling_tokens = 0
    total_pymupdf_tokens = 0
    total_matched_tokens = 0

    try:
        with pymupdf.open(source) as document:
            if document.needs_pass and not document.authenticate(""):
                raise HybridVerificationError("Original PDF requires a password.")
            if len(document) != len(page_rows):
                raise HybridVerificationError(
                    f"PDF page count {len(document)} does not match Docling page records {len(page_rows)}."
                )

            for page_no in page_numbers:
                page = document[page_no - 1]
                page_row = page_rows[page_no]
                docling_text = str(page_row.get("normalized_text") or "")
                pymupdf_text = page.get_text("text", sort=True) or ""
                docling_tokens = _tokens(docling_text)
                pymupdf_tokens = _tokens(pymupdf_text)
                matched = sum((docling_tokens & pymupdf_tokens).values())
                docling_count = sum(docling_tokens.values())
                pymupdf_count = sum(pymupdf_tokens.values())
                recall = matched / pymupdf_count if pymupdf_count else None
                precision = matched / docling_count if docling_count else None
                char_ratio = (
                    len(docling_text) / len(pymupdf_text)
                    if pymupdf_text.strip() else None
                )

                elements = _page_elements(page_row)
                labels = sorted({str(item.get("label", "unknown")).casefold() for item in elements})
                structural_labels = sorted(set(labels) & STRUCTURAL_LABELS)
                if structural_labels:
                    structural_pages.append(page_no)

                flags: list[str] = []
                if pymupdf_count >= 10 and docling_count < 5:
                    flags.append("docling_text_missing_vs_native_pdf_text")
                if pymupdf_count >= min_reference_tokens_for_comparison:
                    if recall is not None and recall < low_recall_threshold:
                        flags.append("low_docling_token_coverage_vs_native_pdf_text")
                    if (
                        char_ratio is not None
                        and char_ratio < short_extraction_ratio_threshold
                        and docling_count < pymupdf_count * 0.5
                    ):
                        flags.append("docling_text_much_shorter_than_native_pdf_text")
                if pymupdf_count < 5 and docling_count >= 20:
                    flags.append("pymupdf_found_little_native_text_check_original_page")
                    empty_native_text_pages.append(page_no)

                # Validate the basic physical-page claims in Docling provenance.
                bad_provenance_refs = 0
                provenance_refs = 0
                for element in elements:
                    for provenance in element.get("provenance") or []:
                        if not isinstance(provenance, dict):
                            continue
                        provenance_refs += 1
                        recorded_page = provenance.get("page_no")
                        if recorded_page is not None and int(recorded_page) != page_no:
                            # An element can be associated with multiple pages;
                            # it is valid if this page is among its page list.
                            associated = element.get("page_numbers_physical") or []
                            if page_no not in [int(value) for value in associated]:
                                bad_provenance_refs += 1
                if bad_provenance_refs:
                    flags.append("layout_element_page_provenance_mismatch")

                if flags:
                    flagged_pages.append(page_no)
                blocking_flags = {
                    "docling_text_missing_vs_native_pdf_text",
                    "layout_element_page_provenance_mismatch",
                }
                severity = (
                    "blocking_review"
                    if blocking_flags.intersection(flags)
                    else "visual_review" if flags else "no_threshold_alert"
                )
                if severity == "blocking_review":
                    blocking_pages.append(page_no)

                block_rows = _text_blocks(page)
                page_rect = page.rect
                table_detection_error = None
                try:
                    with warnings.catch_warnings():
                        warnings.filterwarnings(
                            "ignore",
                            message="Consider using the pymupdf_layout package.*",
                        )
                        table_finder = page.find_tables()
                    pymupdf_table_count = len(getattr(table_finder, "tables", []))
                except Exception as exc:
                    pymupdf_table_count = None
                    table_detection_error = f"{type(exc).__name__}: {exc}"
                try:
                    pymupdf_image_count = len(page.get_images(full=True))
                except Exception:
                    pymupdf_image_count = None
                try:
                    pymupdf_drawing_count = len(page.get_drawings())
                except Exception:
                    pymupdf_drawing_count = None
                if pymupdf_table_count or pymupdf_image_count or pymupdf_drawing_count:
                    if page_no not in structural_pages:
                        structural_pages.append(page_no)
                page_record = {
                    "physical_page": page_no,
                    "docling_character_count": len(docling_text),
                    "pymupdf_character_count": len(pymupdf_text),
                    "docling_token_count": docling_count,
                    "pymupdf_token_count": pymupdf_count,
                    "matched_token_count": matched,
                    "docling_token_recall_vs_pymupdf": round(recall, 4) if recall is not None else None,
                    "docling_token_precision_vs_pymupdf": round(precision, 4) if precision is not None else None,
                    "docling_to_pymupdf_character_ratio": round(char_ratio, 4) if char_ratio is not None else None,
                    "docling_text_sha256": hashlib.sha256(docling_text.encode("utf-8")).hexdigest(),
                    "pymupdf_text_sha256": hashlib.sha256(pymupdf_text.encode("utf-8")).hexdigest(),
                    "pymupdf_reference_text": pymupdf_text,
                    "pymupdf_text_blocks": block_rows,
                    "pymupdf_text_block_count": len(block_rows),
                    "pymupdf_table_detection_count": pymupdf_table_count,
                    "pymupdf_table_detection_error": table_detection_error,
                    "pymupdf_embedded_image_count": pymupdf_image_count,
                    "pymupdf_vector_drawing_count": pymupdf_drawing_count,
                    "page_geometry_points": [round(float(page_rect.width), 2), round(float(page_rect.height), 2)],
                    "docling_element_count": len(elements),
                    "docling_element_labels": labels,
                    "structural_element_labels": structural_labels,
                    "docling_provenance_reference_count": provenance_refs,
                    "docling_provenance_page_mismatch_count": bad_provenance_refs,
                    "flags": flags,
                    "severity": severity,
                    "status": "needs_visual_review" if flags else "cross_check_no_threshold_alert",
                }
                reference_rows.append(page_record)
                total_docling_tokens += docling_count
                total_pymupdf_tokens += pymupdf_count
                total_matched_tokens += matched

                if flags or structural_labels:
                    render_candidates.append((page_no, bool(flags), bool(structural_labels)))

            # Render flagged pages first, then pages containing table/formula/figure
            # elements. This produces a compact visual-evidence set.
            render_candidates.sort(key=lambda item: (not item[1], not item[2], item[0]))
            selected_render_pages = [item[0] for item in render_candidates[:max_render_pages]]
            if selected_render_pages:
                render_dir.mkdir(parents=True, exist_ok=True)
                scale = render_dpi / 72.0
                for page_no in selected_render_pages:
                    pixmap = document[page_no - 1].get_pixmap(
                        matrix=pymupdf.Matrix(scale, scale),
                        alpha=False,
                    )
                    image_path = render_dir / f"page_{page_no:03d}.png"
                    pixmap.save(image_path)
                    next(row for row in reference_rows if row["physical_page"] == page_no)[
                        "pymupdf_reference_render"
                    ] = image_path.relative_to(target).as_posix()

    except HybridVerificationError:
        raise
    except Exception as exc:
        raise HybridVerificationError(
            f"PyMuPDF source cross-check failed: {type(exc).__name__}: {exc}"
        ) from exc

    pages_path = target / "page_verification.jsonl"
    _jsonl(pages_path, reference_rows)

    weighted_recall = (
        total_matched_tokens / total_pymupdf_tokens
        if total_pymupdf_tokens else None
    )
    report = {
        "schema_version": VERIFICATION_SCHEMA_VERSION,
        "verification_mode": "docling_primary_pymupdf_independent_source_cross_check",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_pdf": str(source),
        "source_sha256": source_hash,
        "pymupdf_package_version": getattr(pymupdf, "pymupdf_version", "unknown"),
        "mupdf_engine_version": getattr(pymupdf, "mupdf_version", "unknown"),
        "physical_page_count": len(page_numbers),
        "pages_cross_checked": len(reference_rows),
        "pages_needing_visual_review": flagged_pages,
        "pages_blocking_indexing_pending_manual_check": blocking_pages,
        "pages_with_structural_elements": structural_pages,
        "pages_with_little_native_text": empty_native_text_pages,
        "rendered_reference_pages": selected_render_pages,
        "render_dpi": render_dpi,
        "max_render_pages": max_render_pages,
        "aggregate_docling_token_count": total_docling_tokens,
        "aggregate_pymupdf_token_count": total_pymupdf_tokens,
        "aggregate_matched_token_count": total_matched_tokens,
        "aggregate_docling_token_recall_vs_pymupdf": round(weighted_recall, 4) if weighted_recall is not None else None,
        "thresholds": {
            "minimum_native_reference_tokens": min_reference_tokens_for_comparison,
            "low_recall_threshold": low_recall_threshold,
            "short_extraction_ratio_threshold": short_extraction_ratio_threshold,
        },
        "interpretation": (
            "PyMuPDF results are independent diagnostics and visual evidence, not ground truth. "
            "Low lexical overlap can reflect layout, tables, formulas, headers, or parser differences. "
            "No text was merged, replaced, or deleted. Flagged pages require human inspection."
        ),
        "outputs": {
            "page_verification_jsonl": pages_path.name,
            "reference_pages_directory": render_dir.name if selected_render_pages else None,
        },
        "status": (
            "completed_with_blocking_review"
            if blocking_pages
            else "completed_with_review_flags" if flagged_pages
            else "completed_no_threshold_alerts"
        ),
    }
    report_path = target / "verification_report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report
