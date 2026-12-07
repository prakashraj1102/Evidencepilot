#!/usr/bin/env python3
"""Auditable PDF extraction and page-aware chunking for EvidencePilot.

This first-stage pipeline:
  1. Hashes the source PDF for provenance.
  2. Extracts text page by page with PyMuPDF.
  3. Applies conservative whitespace normalization only.
  4. Flags pages with little/no extractable text for manual review/OCR.
  5. Splits each page into overlapping chunks without crossing page boundaries.
  6. Writes page records, chunk records, and an extraction report as JSON/JSONL.

It does NOT perform OCR, infer section headings, repair hyphenation, or silently
remove headers/footers. Those decisions require inspection and will be added
as separately testable stages later.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

import pymupdf


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file_obj:
        for block in iter(lambda: file_obj.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def normalize_whitespace(text: str) -> str:
    """Normalize line endings and excessive blank lines; preserve wording."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace("\x0c", "\n")
    text = text.replace("\t", "    ")
    # Strip trailing whitespace per line, but preserve indentation and spacing.
    text = "\n".join(line.rstrip() for line in text.split("\n"))
    # More than two blank lines usually come from PDF layout artefacts.
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def choose_boundary(text: str, start: int, hard_end: int, min_end: int) -> int:
    """Prefer a paragraph/line/sentence boundary near the end of the window."""
    separators = ["\n\n", "\n", ". ", "? ", "! ", "; ", ": ", " "]
    for separator in separators:
        position = text.rfind(separator, min_end, hard_end)
        if position != -1:
            return position + len(separator)
    return hard_end


def split_page_text(
    text: str,
    chunk_size: int = 1200,
    overlap: int = 180,
) -> list[dict[str, Any]]:
    """Split one page into character-bounded chunks with character overlap.

    This baseline splitter tries to end chunks at natural text boundaries.
    Character length is a proxy, not an exact model-token count. We'll add
    tokenizer-aware checks before embedding in a later project stage.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero")
    if overlap < 0:
        raise ValueError("overlap cannot be negative")
    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")

    text = text.strip()
    if not text:
        return []

    chunks: list[dict[str, Any]] = []
    start = 0
    text_length = len(text)

    while start < text_length:
        hard_end = min(start + chunk_size, text_length)
        end = hard_end

        if hard_end < text_length:
            min_end = start + int(chunk_size * 0.60)
            end = choose_boundary(text, start, hard_end, min_end)

        raw_segment = text[start:end]
        leading_trim = len(raw_segment) - len(raw_segment.lstrip())
        trailing_trimmed = raw_segment.rstrip()
        chunk_text = raw_segment.strip()

        if chunk_text:
            actual_start = start + leading_trim
            actual_end = start + len(trailing_trimmed)
            chunks.append(
                {
                    "text": chunk_text,
                    "start_char": actual_start,
                    "end_char": actual_end,
                    "char_count": len(chunk_text),
                }
            )

        if end >= text_length:
            break

        next_start = max(start + 1, end - overlap)
        # Avoid beginning the next chunk in the middle of a word.
        while next_start > start and not text[next_start - 1].isspace():
            next_start -= 1
        if next_start <= start:
            next_start = end
        start = next_start

    return chunks


def write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as file_obj:
        for record in records:
            file_obj.write(json.dumps(record, ensure_ascii=False) + "\n")


def get_pymupdf_version() -> str:
    try:
        return version("PyMuPDF")
    except PackageNotFoundError:
        return "unknown"


def process_pdf(
    pdf_path: Path,
    output_dir: Path,
    chunk_size: int,
    overlap: int,
    min_page_chars: int,
) -> dict[str, Any]:
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")
    if not pdf_path.is_file() or pdf_path.suffix.lower() != ".pdf":
        raise ValueError("Input must be an existing .pdf file")

    output_dir.mkdir(parents=True, exist_ok=True)
    file_hash = sha256_file(pdf_path)
    document_id = file_hash[:20]
    extracted_at = datetime.now(timezone.utc).isoformat()

    page_records: list[dict[str, Any]] = []
    chunk_records: list[dict[str, Any]] = []
    empty_or_short_pages: list[int] = []
    total_chars = 0

    with pymupdf.open(pdf_path) as document:
        if document.needs_pass:
            # Attempt an empty password; fail explicitly if authentication is required.
            if not document.authenticate(""):
                raise ValueError("PDF is password-protected. Provide an accessible PDF.")

        page_count = len(document)

        for page_index, page in enumerate(document):
            page_number = page_index + 1  # Physical PDF page numbering (1-based).
            raw_text = page.get_text("text", sort=True)
            normalized_text = normalize_whitespace(raw_text)
            char_count = len(normalized_text)
            total_chars += char_count

            if char_count < min_page_chars:
                empty_or_short_pages.append(page_number)

            page_records.append(
                {
                    "document_id": document_id,
                    "source_filename": pdf_path.name,
                    "source_sha256": file_hash,
                    "page_index_zero_based": page_index,
                    "page_number_physical": page_number,
                    "printed_page_number": None,
                    "raw_text": raw_text,
                    "normalized_text": normalized_text,
                    "char_count": char_count,
                }
            )

            page_chunks = split_page_text(
                normalized_text,
                chunk_size=chunk_size,
                overlap=overlap,
            )

            for chunk_index, chunk in enumerate(page_chunks):
                stable_chunk_key = (
                    f"{document_id}|{page_number}|{chunk_index}|{chunk['text']}"
                )
                chunk_id = hashlib.sha256(
                    stable_chunk_key.encode("utf-8")
                ).hexdigest()[:24]

                chunk_records.append(
                    {
                        "chunk_id": chunk_id,
                        "document_id": document_id,
                        "source_filename": pdf_path.name,
                        "source_sha256": file_hash,
                        "page_number_physical": page_number,
                        "printed_page_number": None,
                        "section": None,
                        "chunk_index_on_page": chunk_index,
                        "start_char_on_page": chunk["start_char"],
                        "end_char_on_page": chunk["end_char"],
                        "char_count": chunk["char_count"],
                        "chunking_method": "boundary_aware_character_window",
                        "chunk_size_chars": chunk_size,
                        "overlap_chars": overlap,
                        "text": chunk["text"],
                    }
                )

    pages_path = output_dir / "pages.jsonl"
    chunks_path = output_dir / "chunks.jsonl"
    report_path = output_dir / "extraction_report.json"

    write_jsonl(pages_path, page_records)
    write_jsonl(chunks_path, chunk_records)

    warnings: list[str] = []
    if empty_or_short_pages:
        warnings.append(
            "Some pages contain little or no extractable text. They may be "
            "scanned pages, image-heavy pages, or intentionally sparse pages. "
            "Inspect them before deciding whether OCR is needed."
        )

    report = {
        "document_id": document_id,
        "source_filename": pdf_path.name,
        "source_path_at_processing": str(pdf_path.resolve()),
        "source_sha256": file_hash,
        "extracted_at_utc": extracted_at,
        "extractor": "PyMuPDF",
        "pymupdf_version": get_pymupdf_version(),
        "page_count": page_count,
        "total_extracted_characters": total_chars,
        "page_count_with_little_or_no_text": len(empty_or_short_pages),
        "pages_flagged_for_review": empty_or_short_pages,
        "chunk_count": len(chunk_records),
        "chunk_size_chars": chunk_size,
        "overlap_chars": overlap,
        "min_page_chars_warning_threshold": min_page_chars,
        "cleaning_policy": (
            "Line-ending and whitespace normalization only. No OCR, "
            "dehyphenation, header/footer deletion, or semantic rewriting."
        ),
        "section_detection": "not_performed; section is null until verified",
        "printed_page_number_detection": "not_performed",
        "warnings": warnings,
        "outputs": {
            "pages_jsonl": str(pages_path),
            "chunks_jsonl": str(chunks_path),
        },
    }

    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extract and chunk a research PDF for EvidencePilot."
    )
    parser.add_argument("pdf", type=Path, help="Path to the source PDF")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/lesson4"),
        help="Directory for JSONL outputs and report (default: results/lesson4)",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=1200,
        help="Maximum chunk window in characters (default: 1200)",
    )
    parser.add_argument(
        "--overlap",
        type=int,
        default=180,
        help="Target overlap in characters (default: 180)",
    )
    parser.add_argument(
        "--min-page-chars",
        type=int,
        default=40,
        help="Flag pages below this extracted character count (default: 40)",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        report = process_pdf(
            pdf_path=args.pdf,
            output_dir=args.output_dir,
            chunk_size=args.chunk_size,
            overlap=args.overlap,
            min_page_chars=args.min_page_chars,
        )
    except Exception as exc:  # User-facing CLI error with a non-zero exit code.
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    print("\n=== EVIDENCEPILOT PDF INGESTION REPORT ===")
    print(f"Source: {report['source_filename']}")
    print(f"Document ID: {report['document_id']}")
    print(f"SHA-256: {report['source_sha256']}")
    print(f"Pages: {report['page_count']}")
    print(f"Extracted characters: {report['total_extracted_characters']}")
    print(f"Chunks created: {report['chunk_count']}")
    print(f"Pages flagged for review: {report['pages_flagged_for_review']}")
    print("\nOutputs:")
    print(f"  {report['outputs']['pages_jsonl']}")
    print(f"  {report['outputs']['chunks_jsonl']}")
    print(f"  {args.output_dir / 'extraction_report.json'}")

    if report["warnings"]:
        print("\nWARNINGS:")
        for warning in report["warnings"]:
            print(f"- {warning}")

    print("\nProcessing complete. Inspect extracted pages and chunks before indexing.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
