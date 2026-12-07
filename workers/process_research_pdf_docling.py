#!/usr/bin/env python3
"""Docling-backed, auditable PDF extraction adapter for EvidencePilot.

This worker runs only inside the dedicated .venv-docling environment. It emits
EvidencePilot's established pages.jsonl / chunks.jsonl / extraction_report.json
contract, plus lossless Docling structure and referenced image/table artifacts.
It does not modify the source PDF, SQLite, embeddings, BM25, or Qdrant.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import resource
import sys
import time
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

EXPECTED_RUNTIME_VERSIONS = {
    "docling-slim": "2.156.0",
    "docling-core": "2.109.0",
    "docling-parse": "7.28.0",
    "docling-ibm-models": "4.0.5",
}
ADAPTER_SCHEMA_VERSION = "1.0"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def normalize_whitespace(text: str) -> str:
    """Apply EvidencePilot's conservative whitespace policy to Markdown."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace("\x0c", "\n")
    text = text.replace("\t", "    ")
    text = "\n".join(line.rstrip() for line in text.split("\n"))
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def choose_boundary(text: str, start: int, hard_end: int, min_end: int) -> int:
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
    """Use the same boundary-aware character-window contract as M1.2."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be non-negative and smaller than chunk_size")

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
            chunks.append({
                "text": chunk_text,
                "start_char": actual_start,
                "end_char": actual_end,
                "char_count": len(chunk_text),
            })

        if end >= text_length:
            break
        next_start = max(start + 1, end - overlap)
        while next_start > start and not text[next_start - 1].isspace():
            next_start -= 1
        if next_start <= start:
            next_start = end
        start = next_start

    return chunks


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def _plain(value: Any) -> Any:
    if hasattr(value, "value"):
        return value.value
    return value


def _model_dict(value: Any) -> dict[str, Any]:
    if hasattr(value, "model_dump"):
        return value.model_dump(mode="json", exclude_none=True)
    if isinstance(value, dict):
        return value
    return {"value": str(value)}


def _item_provenance(item: Any) -> tuple[list[int], list[dict[str, Any]]]:
    page_numbers: set[int] = set()
    provenance: list[dict[str, Any]] = []
    for record in getattr(item, "prov", None) or []:
        data = _model_dict(record)
        page_no = data.get("page_no", getattr(record, "page_no", None))
        if page_no is not None:
            try:
                page_numbers.add(int(page_no))
            except (TypeError, ValueError):
                pass
        provenance.append(data)
    return sorted(page_numbers), provenance


def _distribution_version(name: str) -> str | None:
    try:
        return version(name)
    except PackageNotFoundError:
        return None


def process_pdf(
    pdf_path: Path,
    output_dir: Path,
    expected_page_count: int,
    chunk_size: int,
    overlap: int,
    min_page_chars: int,
    threads: int = 4,
) -> dict[str, Any]:
    pdf_path = pdf_path.expanduser().resolve()
    output_dir = output_dir.expanduser().resolve()
    if not pdf_path.is_file() or pdf_path.suffix.casefold() != ".pdf":
        raise FileNotFoundError(f"Expected an existing PDF file: {pdf_path}")
    if expected_page_count < 1:
        raise ValueError("expected_page_count must be at least one")
    if threads < 1 or threads > 8:
        raise ValueError("threads must be between 1 and 8")

    actual_runtime_versions = {
        name: _distribution_version(name) for name in EXPECTED_RUNTIME_VERSIONS
    }
    mismatches = {
        name: {"expected": expected, "found": actual_runtime_versions.get(name)}
        for name, expected in EXPECTED_RUNTIME_VERSIONS.items()
        if actual_runtime_versions.get(name) != expected
    }
    if mismatches:
        raise RuntimeError(
            "Docling runtime version mismatch. Expected pinned packages "
            f"{json.dumps(mismatches, sort_keys=True)}. "
            "Use the separately pinned .venv-docling environment."
        )
    actual_docling_version = actual_runtime_versions["docling-slim"]

    # Set CPU thread limits before importing Docling/its numerical dependencies.
    os.environ["OMP_NUM_THREADS"] = str(threads)
    os.environ["MKL_NUM_THREADS"] = str(threads)
    os.environ["OPENBLAS_NUM_THREADS"] = str(threads)

    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import PdfPipelineOptions, TableFormerMode
    from docling.document_converter import DocumentConverter, PdfFormatOption
    from docling_core.types.doc import ImageRefMode, PictureItem, TableItem

    output_dir.mkdir(parents=True, exist_ok=True)
    for required in ("pages.jsonl", "chunks.jsonl", "extraction_report.json"):
        if (output_dir / required).exists():
            raise FileExistsError(
                f"Refusing to overwrite an existing extraction artifact: {output_dir / required}"
            )

    file_hash = sha256_file(pdf_path)
    document_id = file_hash[:20]
    started_at = datetime.now(timezone.utc).isoformat()
    started = time.perf_counter()

    markdown_dir = output_dir / "markdown"
    tables_dir = output_dir / "tables"
    crops_dir = output_dir / "element_crops"
    docling_dir = output_dir / "docling"
    for directory in (markdown_dir, tables_dir, crops_dir, docling_dir):
        directory.mkdir(parents=True, exist_ok=True)

    pipeline_options = PdfPipelineOptions()
    pipeline_options.do_ocr = False
    pipeline_options.do_formula_enrichment = False
    pipeline_options.do_table_structure = True
    pipeline_options.table_structure_options.mode = TableFormerMode.ACCURATE
    pipeline_options.generate_page_images = False
    pipeline_options.generate_picture_images = True
    pipeline_options.images_scale = 1.0
    pipeline_options.enable_remote_services = False

    converter = DocumentConverter(
        format_options={
            InputFormat.PDF: PdfFormatOption(pipeline_options=pipeline_options)
        }
    )

    conversion_started = time.perf_counter()
    conversion_result = converter.convert(pdf_path)
    conversion_seconds = round(time.perf_counter() - conversion_started, 3)
    document = conversion_result.document
    conversion_status = str(_plain(getattr(conversion_result, "status", "unknown")))
    if "failure" in conversion_status.casefold():
        raise RuntimeError(f"Docling conversion failed: {conversion_status}")

    # Docling's page map is the source of physical page provenance. Do not infer
    # a page count from emitted text because blank/image-only pages are valid.
    docling_page_numbers: list[int] = []
    for key, page in document.pages.items():
        page_no = getattr(page, "page_no", key)
        docling_page_numbers.append(int(page_no))
    docling_page_numbers.sort()
    expected_numbers = list(range(1, expected_page_count + 1))
    if docling_page_numbers != expected_numbers:
        raise RuntimeError(
            "Docling page map does not match the registered PDF: "
            f"expected {expected_numbers}, got {docling_page_numbers}."
        )

    # Save the complete, reloadable Docling representation. Referenced images
    # are written to a separate artifact directory rather than embedded in JSON.
    structured_json_path = docling_dir / "docling_document.json"
    artifacts_dir = docling_dir / "docling_document_artifacts"
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    document.save_as_json(
        structured_json_path,
        artifacts_dir=artifacts_dir,
        image_mode=ImageRefMode.REFERENCED,
        indent=2,
        ensure_ascii=False,
        sort_keys=True,
    )

    elements_by_page: dict[int, list[dict[str, Any]]] = {
        page_no: [] for page_no in expected_numbers
    }
    element_rows: list[dict[str, Any]] = []
    element_type_counts: dict[str, int] = {}
    formula_text_by_page: dict[int, list[str]] = {
        page_no: [] for page_no in expected_numbers
    }
    table_count = 0
    picture_count = 0
    element_export_errors: list[str] = []

    for item_index, (item, _level) in enumerate(document.iterate_items(), start=1):
        item_type = type(item).__name__
        label = _plain(getattr(item, "label", item_type))
        label = str(label)
        element_type_counts[label] = element_type_counts.get(label, 0) + 1
        page_numbers, provenance = _item_provenance(item)
        element_id = str(getattr(item, "self_ref", f"item-{item_index}"))
        text = str(getattr(item, "text", "") or "").strip()
        original = str(getattr(item, "orig", "") or "").strip()
        record: dict[str, Any] = {
            "element_id": element_id,
            "element_type": item_type,
            "label": label,
            "page_numbers_physical": page_numbers,
            "provenance": provenance,
            "text": text,
            "original_text": original,
        }

        if label == "formula":
            formula_value = text or original
            for page_no in page_numbers:
                if formula_value and page_no in formula_text_by_page:
                    formula_text_by_page[page_no].append(formula_value)

        if isinstance(item, TableItem):
            table_count += 1
            for page_no in page_numbers[:1]:
                csv_path = tables_dir / f"page_{page_no:03d}_table_{table_count:03d}.csv"
                try:
                    dataframe = item.export_to_dataframe(doc=document)
                    dataframe.to_csv(csv_path, index=False)
                    record["table_csv"] = csv_path.relative_to(output_dir).as_posix()
                except Exception as exc:
                    element_export_errors.append(
                        f"{element_id} table CSV: {type(exc).__name__}: {exc}"
                    )
                try:
                    crop = item.get_image(document)
                    if crop is not None:
                        crop_path = crops_dir / f"page_{page_no:03d}_table_{table_count:03d}.png"
                        crop.save(crop_path)
                        record["crop_image"] = crop_path.relative_to(output_dir).as_posix()
                except Exception as exc:
                    element_export_errors.append(
                        f"{element_id} table crop: {type(exc).__name__}: {exc}"
                    )

        elif isinstance(item, PictureItem):
            picture_count += 1
            for page_no in page_numbers[:1]:
                try:
                    crop = item.get_image(document)
                    if crop is not None:
                        crop_path = crops_dir / f"page_{page_no:03d}_picture_{picture_count:03d}.png"
                        crop.save(crop_path)
                        record["picture_image"] = crop_path.relative_to(output_dir).as_posix()
                except Exception as exc:
                    element_export_errors.append(
                        f"{element_id} picture crop: {type(exc).__name__}: {exc}"
                    )

        for page_no in page_numbers:
            if page_no in elements_by_page:
                elements_by_page[page_no].append(record)
        element_rows.append(record)

    pages: list[dict[str, Any]] = []
    chunks: list[dict[str, Any]] = []
    flagged_pages: list[int] = []
    total_chars = 0

    for page_no in expected_numbers:
        # Docling's page_no filter is 1-based and preserves the parser's own
        # document order. Tables remain Markdown tables; pictures use explicit
        # placeholders while their image assets remain separately preserved.
        markdown = document.export_to_markdown(
            page_no=page_no,
            image_mode=ImageRefMode.PLACEHOLDER,
            compact_tables=False,
            traverse_pictures=False,
        )
        markdown_path = markdown_dir / f"page_{page_no:03d}.md"
        markdown_path.write_text(markdown, encoding="utf-8")

        # FormulaItem.text is LaTeX when formula enrichment supplies it. Without
        # enrichment, Docling may leave text empty and retain the source
        # transcription in orig. Append only missing transcriptions with an
        # explicit label so they are searchable but never mistaken for prose.
        formula_lines: list[str] = []
        for formula_value in formula_text_by_page[page_no]:
            if formula_value and formula_value not in markdown:
                formula_lines.append(formula_value)
        combined = markdown
        if formula_lines:
            combined += (
                "\n\n[Formula transcriptions extracted separately by Docling; "
                "verify against the original page]\n"
                + "\n".join(formula_lines)
            )

        normalized_text = normalize_whitespace(combined)
        char_count = len(normalized_text)
        total_chars += char_count
        if char_count < min_page_chars:
            flagged_pages.append(page_no)

        page_elements = elements_by_page[page_no]
        pages.append({
            "document_id": document_id,
            "source_filename": pdf_path.name,
            "source_sha256": file_hash,
            "page_index_zero_based": page_no - 1,
            "page_number_physical": page_no,
            "printed_page_number": None,
            "raw_text": markdown,
            "normalized_text": normalized_text,
            "char_count": char_count,
            "extractor": "Docling",
            "raw_text_format": "Docling Markdown",
            "structured_document_json": "docling/docling_document.json",
            "element_ids": [record["element_id"] for record in page_elements],
            "element_labels": [record["label"] for record in page_elements],
            "layout_elements": page_elements,
            "markdown_relpath": markdown_path.relative_to(output_dir).as_posix(),
        })

        page_chunks = split_page_text(
            normalized_text,
            chunk_size=chunk_size,
            overlap=overlap,
        )
        for chunk_index, chunk in enumerate(page_chunks):
            stable_key = f"{document_id}|{page_no}|{chunk_index}|{chunk['text']}"
            chunk_id = hashlib.sha256(stable_key.encode("utf-8")).hexdigest()[:24]
            chunks.append({
                "chunk_id": chunk_id,
                "document_id": document_id,
                "source_filename": pdf_path.name,
                "source_sha256": file_hash,
                "page_number_physical": page_no,
                "printed_page_number": None,
                "section": None,
                "chunk_index_on_page": chunk_index,
                "start_char_on_page": chunk["start_char"],
                "end_char_on_page": chunk["end_char"],
                "char_count": chunk["char_count"],
                "chunking_method": "boundary_aware_character_window_v1_docling_markdown",
                "chunk_size_chars": chunk_size,
                "overlap_chars": overlap,
                "text": chunk["text"],
                "extractor": "Docling",
                "structured_document_json": "docling/docling_document.json",
                "element_ids_on_page": [record["element_id"] for record in page_elements],
            })

    elements_path = output_dir / "structured_elements.jsonl"
    _write_jsonl(elements_path, element_rows)
    _write_jsonl(output_dir / "pages.jsonl", pages)
    _write_jsonl(output_dir / "chunks.jsonl", chunks)

    warnings: list[str] = []
    if flagged_pages:
        warnings.append(
            "Some pages contain fewer than the configured number of extracted characters; "
            "they may be blank, scanned, image-heavy, or intentionally sparse. OCR was not run."
        )
    if "partial" in conversion_status.casefold():
        warnings.append(f"Docling reported partial conversion status: {conversion_status}.")
    if element_export_errors:
        warnings.append("Some table/picture auxiliary exports failed; see element_export_errors.")

    try:
        peak_rss_mb = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 2)
    except Exception:
        peak_rss_mb = None

    report: dict[str, Any] = {
        "schema_version": "1.0",
        "adapter_schema_version": ADAPTER_SCHEMA_VERSION,
        "document_id": document_id,
        "source_filename": pdf_path.name,
        "source_path_at_processing": str(pdf_path),
        "source_sha256": file_hash,
        "extracted_at_utc": started_at,
        "extractor": "Docling",
        "docling_version": actual_docling_version,
        "docling_core_version": _distribution_version("docling-core"),
        "docling_parse_version": _distribution_version("docling-parse"),
        "docling_ibm_models_version": _distribution_version("docling-ibm-models"),
        "docling_runtime_versions": actual_runtime_versions,
        "python_version": sys.version.split()[0],
        "device": "CPU",
        "page_count": expected_page_count,
        "docling_page_count": len(docling_page_numbers),
        "total_extracted_characters": total_chars,
        "page_count_with_little_or_no_text": len(flagged_pages),
        "pages_flagged_for_review": flagged_pages,
        "chunk_count": len(chunks),
        "chunk_size_chars": chunk_size,
        "overlap_chars": overlap,
        "min_page_chars_warning_threshold": min_page_chars,
        "conversion_status": conversion_status,
        "conversion_seconds": conversion_seconds,
        "elapsed_seconds": round(time.perf_counter() - started, 3),
        "peak_process_rss_mb": peak_rss_mb,
        "configuration": {
            "ocr_enabled": False,
            "formula_enrichment_enabled": False,
            "table_structure_enabled": True,
            "tableformer_mode": "ACCURATE",
            "page_images_enabled": False,
            "picture_images_enabled": True,
            "remote_services_enabled": False,
            "threads": threads,
            "markdown_page_export": True,
            "formula_policy": "Use FormulaItem.text when available; otherwise preserve FormulaItem.orig as explicitly labelled fallback text.",
        },
        "layout_extraction": {
            "structured_json": "docling/docling_document.json",
            "structured_elements_jsonl": "structured_elements.jsonl",
            "tables_csv_directory": "tables",
            "element_crops_directory": "element_crops",
            "image_artifacts_directory": "docling/docling_document_artifacts",
            "page_markdown_directory": "markdown",
            "element_type_counts": element_type_counts,
            "table_item_count": table_count,
            "picture_item_count": picture_count,
            "element_export_errors": element_export_errors,
            "bounding_boxes_and_page_provenance_preserved": True,
        },
        "cleaning_policy": (
            "Conservative line-ending and whitespace normalization only. Docling Markdown structure is retained. "
            "No OCR, dehyphenation, header/footer deletion, reference deletion, or semantic rewriting."
        ),
        "section_detection": "Docling headings/layout are preserved in the structured document; chunk-level section assignment is not yet applied.",
        "printed_page_number_detection": "not_performed",
        "warnings": warnings,
        "outputs": {
            "pages_jsonl": "pages.jsonl",
            "chunks_jsonl": "chunks.jsonl",
            "extraction_report_json": "extraction_report.json",
            "structured_document_json": "docling/docling_document.json",
            "structured_elements_jsonl": "structured_elements.jsonl",
            "markdown_directory": "markdown",
            "tables_directory": "tables",
            "element_crops_directory": "element_crops",
            "image_artifacts_directory": "docling/docling_document_artifacts",
        },
    }

    report_path = output_dir / "extraction_report.json"
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pdf", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--expected-page-count", type=int, required=True)
    parser.add_argument("--chunk-size", type=int, default=1200)
    parser.add_argument("--overlap", type=int, default=180)
    parser.add_argument("--min-page-chars", type=int, default=20)
    parser.add_argument("--threads", type=int, default=4)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        report = process_pdf(
            pdf_path=args.pdf,
            output_dir=args.output_dir,
            expected_page_count=args.expected_page_count,
            chunk_size=args.chunk_size,
            overlap=args.overlap,
            min_page_chars=args.min_page_chars,
            threads=args.threads,
        )
    except Exception as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1

    print("DOCLING EXTRACTION COMPLETE")
    print("Source:", report["source_filename"])
    print("Pages:", report["page_count"])
    print("Chunks:", report["chunk_count"])
    print("Tables:", report["layout_extraction"]["table_item_count"])
    print("Pictures:", report["layout_extraction"]["picture_item_count"])
    print("Elapsed seconds:", report["elapsed_seconds"])
    print("Output:", args.output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
