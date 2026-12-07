#!/usr/bin/env python3
"""EvidencePilot Ingestion Pipeline v2.

Consumes the layout-aware outputs produced by the Lesson 4 parser and creates
an audited, tokenizer-validated text dataset ready for embedding.

This script does NOT write to Qdrant. It creates indexable and quarantined
outputs so that content can be reviewed before indexing.

Expected input files in --input-dir:
  layout_chunks.jsonl
  sections.json
  figures_review.json
  tables_review.json
  extraction_report.json (optional, but recommended)

Outputs in --output-dir:
  indexable_chunks.jsonl
  quarantined_chunks.jsonl
  tables_quarantined.jsonl
  figures_review.jsonl
  document_metadata.json
  validation_report.json

Default policy:
  - Preserve source records and provenance.
  - Exclude front matter, references, acknowledgments, headers/footers,
    heading-only records, and unvalidated table bodies from primary text search.
  - Preserve table captions as searchable text where a caption is reliably
    separable from the table body.
  - Preserve figure captions and surrounding text; flag figures without
    captions for manual/visual review.
  - Split oversized text by sentence/paragraph boundaries, then words, and
    finally tokenizer offsets as a last resort.
  - Count tokens using the selected SentenceTransformer model tokenizer with
    special tokens included. Do not silently truncate.
"""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import re
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def read_json(path: Path, required: bool = True) -> Any:
    if not path.exists():
        if required:
            raise FileNotFoundError(f"Required input file not found: {path}")
        return None
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(f"Required input file not found: {path}")
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line_number, line in enumerate(f, start=1):
            if not line.strip():
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON in {path}, line {line_number}: {exc}") from exc
            if not isinstance(obj, dict):
                raise ValueError(f"Expected a JSON object in {path}, line {line_number}")
            records.append(obj)
    return records


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
        f.write("\n")


def write_jsonl(path: Path, records: Iterable[dict[str, Any]]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            count += 1
    return count


def normalize_text(text: str) -> str:
    """Remove extraction markup while preserving actual wording/content."""
    text = html.unescape(text or "")
    text = re.sub(r"\[Figure\s+f\d+\s*:\s*\d+\s*x\s*\d+\]", " ", text, flags=re.I)
    text = re.sub(r"<br\s*/?>", "\n", text, flags=re.I)
    # Remove common presentation tags, keep their enclosed text.
    text = re.sub(r"</?(?:sup|sub|em|strong|span|b|i)(?:\s+[^>]*)?>", "", text, flags=re.I)
    # Remove Markdown heading/bold/blockquote decoration only.
    text = re.sub(r"(?m)^\s{0,3}#{1,6}\s*", "", text)
    text = text.replace("**", "")
    text = re.sub(r"(?m)^\s*>\s?", "", text)
    # Normalize whitespace without concatenating words across line breaks.
    lines = [re.sub(r"[ \t\xa0]+", " ", line).strip() for line in text.splitlines()]
    cleaned_lines: list[str] = []
    blank_pending = False
    for line in lines:
        if not line:
            if cleaned_lines and not blank_pending:
                cleaned_lines.append("")
            blank_pending = True
        else:
            cleaned_lines.append(line)
            blank_pending = False
    return "\n".join(cleaned_lines).strip()


def count_tokens(tokenizer: Any, text: str) -> int:
    """Count tokens as the model will see them, including special tokens."""
    if not text.strip():
        return 0
    return len(tokenizer.encode(text, add_special_tokens=True, truncation=False))


def split_paragraph_into_sentences(paragraph: str) -> list[str]:
    """Conservative sentence splitting; leaves punctuation attached."""
    paragraph = paragraph.strip()
    if not paragraph:
        return []
    parts = re.split(r"(?<=[.!?])\s+(?=(?:[A-Z0-9\[\(\"'“‘]))", paragraph)
    return [part.strip() for part in parts if part.strip()]


def split_into_units(text: str) -> list[str]:
    """Use line/paragraph breaks first, then sentence boundaries."""
    units: list[str] = []
    for paragraph in re.split(r"\n\s*\n|\n", text):
        paragraph = paragraph.strip()
        if not paragraph:
            continue
        units.extend(split_paragraph_into_sentences(paragraph))
    return units or ([text.strip()] if text.strip() else [])


def split_oversized_unit_by_words(unit: str, tokenizer: Any, target_tokens: int) -> list[str]:
    """Split an unusually long sentence at word boundaries, preserving text."""
    words = unit.split()
    if not words:
        return []
    output: list[str] = []
    current: list[str] = []
    for word in words:
        # Handle a single oversized word-like string explicitly.
        if count_tokens(tokenizer, word) > target_tokens:
            if current:
                output.append(" ".join(current))
                current = []
            output.extend(split_oversized_text_by_offsets(word, tokenizer, target_tokens))
            continue

        candidate = " ".join(current + [word])
        if count_tokens(tokenizer, candidate) <= target_tokens:
            current.append(word)
            continue

        if current:
            output.append(" ".join(current))
        current = [word]
    if current:
        output.append(" ".join(current))
    return output


def split_oversized_text_by_offsets(text: str, tokenizer: Any, target_tokens: int) -> list[str]:
    """Last-resort token-offset split for an oversized unbroken string."""
    try:
        encoded = tokenizer(
            text,
            add_special_tokens=False,
            return_offsets_mapping=True,
            truncation=False,
        )
        offsets = [tuple(x) for x in encoded.get("offset_mapping", []) if x[1] > x[0]]
    except Exception as exc:
        raise RuntimeError(
            "The tokenizer could not provide offset mappings for an oversized "
            "unbroken text unit. Use a fast tokenizer or inspect this record manually."
        ) from exc

    if not offsets:
        raise RuntimeError("Tokenizer returned no offsets for non-empty oversized text")

    # Reserve room for [CLS]/[SEP] or model-specific special tokens, then verify
    # every candidate with the exact tokenizer count below.
    content_window = max(1, target_tokens - 4)
    output: list[str] = []
    start_token = 0
    while start_token < len(offsets):
        end_token = min(start_token + content_window, len(offsets))
        while end_token > start_token:
            char_start = offsets[start_token][0]
            char_end = offsets[end_token - 1][1]
            candidate = text[char_start:char_end].strip()
            if candidate and count_tokens(tokenizer, candidate) <= target_tokens:
                output.append(candidate)
                break
            end_token -= 1
        if end_token <= start_token:
            raise RuntimeError("Could not create a token-safe segment from oversized text")
        start_token = end_token
    return output


def split_text_to_target(text: str, tokenizer: Any, target_tokens: int) -> list[str]:
    """Pack sentence/paragraph units into chunks no larger than target_tokens."""
    units = split_into_units(text)
    output: list[str] = []
    current = ""

    def flush() -> None:
        nonlocal current
        if current.strip():
            output.append(current.strip())
        current = ""

    for unit in units:
        if count_tokens(tokenizer, unit) > target_tokens:
            flush()
            output.extend(split_oversized_unit_by_words(unit, tokenizer, target_tokens))
            continue

        candidate = f"{current}\n{unit}" if current else unit
        if count_tokens(tokenizer, candidate) <= target_tokens:
            current = candidate
        else:
            flush()
            current = unit

    flush()

    # Final safety check and recursive fallback, not truncation.
    safe_output: list[str] = []
    for part in output:
        actual = count_tokens(tokenizer, part)
        if actual <= target_tokens:
            safe_output.append(part)
        else:
            safe_output.extend(split_oversized_unit_by_words(part, tokenizer, target_tokens))

    for part in safe_output:
        actual = count_tokens(tokenizer, part)
        if actual > target_tokens:
            raise RuntimeError(f"Internal split error: produced {actual} tokens (> {target_tokens})")
    return safe_output


def is_in_references(section_path: list[str]) -> bool:
    return any(str(item).strip().casefold() == "references" for item in section_path)


def is_acknowledgments(section_path: list[str]) -> bool:
    return any("acknowledg" in str(item).casefold() for item in section_path)


def is_front_matter(record: dict[str, Any], document_title: str) -> bool:
    path = record.get("section_path") or []
    return (
        int(record.get("page_start") or 0) == 1
        and len(path) <= 1
        and (not path or str(path[0]).strip() == document_title)
    )


def table_caption_candidate(record: dict[str, Any], table_map: dict[str, dict[str, Any]]) -> str | None:
    """Return only a clearly separable caption, never table cell contents."""
    for table_id in record.get("table_ids") or []:
        meta = table_map.get(str(table_id), {})
        caption = normalize_text(str(meta.get("caption") or ""))
        if caption:
            return caption

    raw = str(record.get("text") or "")
    marker = re.search(r"(?m)^\s*\|", raw)
    if marker:
        prefix = normalize_text(raw[:marker.start()])
        has_caption_type = "caption" in (record.get("content_types") or [])
        if prefix and has_caption_type:
            return prefix
    return None


def stable_chunk_id(document_id: str, record_id: str, part_index: int, text: str) -> str:
    payload = f"{document_id}|{record_id}|{part_index}|{text}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:24]


def make_quarantine_record(record: dict[str, Any], reason: str, **extra: Any) -> dict[str, Any]:
    result = dict(record)
    result["quarantine_reason"] = reason
    result["quarantined_at_utc"] = datetime.now(timezone.utc).isoformat()
    result.update(extra)
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description="Prepare audited, tokenizer-safe EvidencePilot chunks.")
    parser.add_argument("--input-dir", type=Path, default=Path("results/lesson4_layout"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/lesson4_v2"))
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--target-tokens", type=int, default=210)
    parser.add_argument("--max-seq-length", type=int, default=None,
                        help="Optional override; by default uses model.max_seq_length.")
    args = parser.parse_args()

    input_dir = args.input_dir
    chunks_path = input_dir / "layout_chunks.jsonl"
    sections_path = input_dir / "sections.json"
    figures_path = input_dir / "figures_review.json"
    tables_path = input_dir / "tables_review.json"
    extraction_report_path = input_dir / "extraction_report.json"

    try:
        source_chunks = read_jsonl(chunks_path)
        sections = read_json(sections_path, required=False) or []
        figures = read_json(figures_path, required=False) or []
        tables = read_json(tables_path, required=False) or []
        source_report = read_json(extraction_report_path, required=False) or {}

        if not source_chunks:
            raise ValueError(f"No chunk records found in {chunks_path}")

        # Load the exact SentenceTransformer tokenizer used by the embedding model.
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise RuntimeError(
                "sentence-transformers is not installed in this environment. "
                "Activate EvidencePilot's .venv and install the Lesson 3 dependencies."
            ) from exc

        print(f"Loading model tokenizer: {args.model}")
        model = SentenceTransformer(args.model, device="cpu")
        tokenizer = model.tokenizer
        model_max = int(args.max_seq_length or model.max_seq_length)
        target = int(args.target_tokens)
        if target < 16:
            raise ValueError("--target-tokens must be at least 16")
        if target > model_max:
            raise ValueError(
                f"Target token count ({target}) cannot exceed model maximum ({model_max})."
            )

        document_id = str(source_chunks[0].get("document_id") or source_report.get("document_id") or "unknown")
        source_filename = str(source_chunks[0].get("source_filename") or source_report.get("source_filename") or "unknown")
        source_sha256 = str(source_chunks[0].get("source_sha256") or source_report.get("source_sha256") or "")

        # Root section title becomes document metadata; front-matter chunks are retained in quarantine.
        root_sections = [s for s in sections if isinstance(s, dict) and int(s.get("level", 99)) == 1]
        document_title = str(root_sections[0].get("title")) if root_sections else source_filename
        table_map = {str(t.get("table_id")): t for t in tables if isinstance(t, dict) and t.get("table_id")}

        indexable: list[dict[str, Any]] = []
        quarantined: list[dict[str, Any]] = []
        table_quarantine: list[dict[str, Any]] = []
        seen_text: dict[str, str] = {}
        reason_counts: Counter[str] = Counter()
        split_source_count = 0
        all_input_pages: set[int] = set()
        indexable_pages: set[int] = set()
        quarantine_pages: set[int] = set()
        short_chunk_count = 0

        for record in source_chunks:
            raw_text = str(record.get("text") or "")
            section_path = [str(x) for x in (record.get("section_path") or [])]
            content_types = [str(x).casefold() for x in (record.get("content_types") or [])]
            page_start = int(record.get("page_start") or 0)
            page_end = int(record.get("page_end") or page_start)
            all_input_pages.update(range(page_start, page_end + 1))

            record_id = str(record.get("record_id") or record.get("chunk_id_local") or "unknown")
            local_id = str(record.get("chunk_id_local") or record_id)

            # Highest-priority exclusions are handled before any splitting.
            reason: str | None = None
            if "header_footer" in content_types:
                reason = "header_footer_excluded_from_primary_search"
            elif is_in_references(section_path):
                reason = "references_excluded_from_primary_search"
            elif is_acknowledgments(section_path):
                reason = "acknowledgments_excluded_from_primary_search"
            elif is_front_matter(record, document_title):
                reason = "front_matter_excluded_from_primary_search"

            if reason:
                quarantined.append(make_quarantine_record(record, reason))
                reason_counts[reason] += 1
                quarantine_pages.update(range(page_start, page_end + 1))
                continue

            # Tables are not indexed as values until their row/column structure is verified.
            if "table" in content_types or (record.get("table_ids") or []):
                caption = table_caption_candidate(record, table_map)
                table_quarantine.append({
                    "record_id": record_id,
                    "chunk_id_local": local_id,
                    "document_id": document_id,
                    "source_filename": source_filename,
                    "source_sha256": source_sha256,
                    "page_start": page_start,
                    "page_end": page_end,
                    "section_path": section_path,
                    "table_ids": record.get("table_ids") or [],
                    "raw_table_text": raw_text,
                    "caption_candidate": caption,
                    "status": "quarantined_unvalidated_table_content",
                    "reason": "Detected table extraction may have malformed headers, cells, or value alignment.",
                })
                quarantined.append(make_quarantine_record(record, "unvalidated_table_content"))
                reason_counts["unvalidated_table_content"] += 1
                quarantine_pages.update(range(page_start, page_end + 1))

                if caption:
                    candidate_base = dict(record)
                    candidate_base["text"] = caption
                    candidate_base["content_types"] = ["caption"]
                    # Keep the table IDs as provenance, but identify this as a caption-only record.
                    candidate_base["_generated_kind"] = "table_caption"
                    candidate_base["_caption_only"] = True
                    candidates = [candidate_base]
                else:
                    continue
            else:
                candidates = [record]

            for candidate in candidates:
                candidate_text = normalize_text(str(candidate.get("text") or ""))
                # Figure dimension placeholders are removed by normalize_text. Caption text remains.
                candidate_types = [str(x).casefold() for x in (candidate.get("content_types") or [])]

                if not candidate_text:
                    reason = "no_readable_text_after_placeholder_cleanup"
                    quarantined.append(make_quarantine_record(candidate, reason))
                    reason_counts[reason] += 1
                    quarantine_pages.update(range(page_start, page_end + 1))
                    continue

                if set(candidate_types) <= {"heading"}:
                    quarantined.append(make_quarantine_record(candidate, "heading_only_preserved_in_section_metadata"))
                    reason_counts["heading_only_preserved_in_section_metadata"] += 1
                    quarantine_pages.update(range(page_start, page_end + 1))
                    continue

                # Avoid indexing image-only placeholders; keep caption/paragraph text when present.
                if set(candidate_types) <= {"figure"}:
                    quarantined.append(make_quarantine_record(candidate, "figure_without_searchable_caption_or_body_text"))
                    reason_counts["figure_without_searchable_caption_or_body_text"] += 1
                    quarantine_pages.update(range(page_start, page_end + 1))
                    continue

                parts = split_text_to_target(candidate_text, tokenizer, target)
                if len(parts) > 1:
                    split_source_count += 1

                for part_index, part_text in enumerate(parts, start=1):
                    exact_tokens = count_tokens(tokenizer, part_text)
                    if exact_tokens > model_max:
                        raise RuntimeError(
                            f"Internal validation failure: chunk from {local_id} has {exact_tokens} tokens; "
                            f"model limit is {model_max}."
                        )

                    normalized_key = re.sub(r"\s+", " ", part_text).strip().casefold()
                    if normalized_key in seen_text:
                        duplicate_of = seen_text[normalized_key]
                        duplicate_record = dict(candidate)
                        duplicate_record["text"] = part_text
                        quarantined.append(make_quarantine_record(
                            duplicate_record, "duplicate_exact_normalized_text", duplicate_of=duplicate_of
                        ))
                        reason_counts["duplicate_exact_normalized_text"] += 1
                        quarantine_pages.update(range(page_start, page_end + 1))
                        continue

                    new_id = stable_chunk_id(document_id, record_id, part_index, part_text)
                    seen_text[normalized_key] = new_id
                    out = {
                        "chunk_id": new_id,
                        "document_id": document_id,
                        "document_title": document_title,
                        "source_filename": source_filename,
                        "source_sha256": source_sha256,
                        "original_record_id": record_id,
                        "original_chunk_id_local": local_id,
                        "split_part_index": part_index,
                        "split_part_count": len(parts),
                        "text": part_text,
                        "token_count_exact": exact_tokens,
                        "tokenizer_model": args.model,
                        "token_limit": model_max,
                        "page_start": page_start,
                        "page_end": page_end,
                        "section_path": section_path,
                        "section_title": section_path[-1] if section_path else None,
                        "content_types": candidate_types,
                        "element_ids": candidate.get("element_ids") or [],
                        "table_ids": candidate.get("table_ids") or [],
                        "figure_ids": candidate.get("figure_ids") or [],
                        "bounding_boxes": candidate.get("bounding_boxes") or [],
                        "ocr_used": bool(candidate.get("ocr_used", False)),
                        "generated_kind": candidate.get("_generated_kind", "text"),
                        "indexing_status": "approved_for_embedding_pending_final_review",
                        "short_chunk_warning": exact_tokens < 20,
                    }
                    indexable.append(out)
                    indexable_pages.update(range(page_start, page_end + 1))
                    if exact_tokens < 20:
                        short_chunk_count += 1

        # Add figure review states based on whether caption-bearing text survived filtering.
        figure_review_out: list[dict[str, Any]] = []
        indexable_figure_ids = {fid for r in indexable for fid in r.get("figure_ids", [])}
        for fig in figures:
            if not isinstance(fig, dict):
                continue
            item = dict(fig)
            fid = str(item.get("figure_id") or "")
            if item.get("caption"):
                item["v2_status"] = "caption_preserved_for_text_retrieval" if fid in indexable_figure_ids else "caption_requires_review"
            else:
                item["v2_status"] = "visual_review_required_no_caption"
            item["image_content_indexed"] = False
            figure_review_out.append(item)

        # Enrich table review records with the v2 quarantine decision.
        table_review_out: list[dict[str, Any]] = []
        for table in tables:
            if not isinstance(table, dict):
                continue
            item = dict(table)
            item["v2_status"] = "quarantined_pending_table_validation"
            item["indexed_as_table_values"] = False
            table_review_out.append(item)

        all_pages = int(source_report.get("page_count") or max(all_input_pages or {0}))
        pages_accounted = sorted(indexable_pages | quarantine_pages)
        missing_pages = sorted(set(range(1, all_pages + 1)) - set(pages_accounted)) if all_pages else []

        output_dir = args.output_dir
        output_dir.mkdir(parents=True, exist_ok=True)
        write_jsonl(output_dir / "indexable_chunks.jsonl", indexable)
        write_jsonl(output_dir / "quarantined_chunks.jsonl", quarantined)
        write_jsonl(output_dir / "tables_quarantined.jsonl", table_quarantine)
        write_jsonl(output_dir / "figures_review.jsonl", figure_review_out)

        document_metadata = {
            "document_id": document_id,
            "document_title": document_title,
            "source_filename": source_filename,
            "source_sha256": source_sha256,
            "source_page_count": all_pages,
            "extractor": source_report.get("extractor"),
            "extractor_version": source_report.get("pymupdf_version"),
            "preprocessing_model": args.model,
            "model_max_seq_length": model_max,
            "target_tokens": target,
            "indexing_policy": {
                "exclude_references": True,
                "exclude_acknowledgments": True,
                "exclude_front_matter_chunks": True,
                "exclude_headers_footers": True,
                "quarantine_unvalidated_tables": True,
                "preserve_searchable_figure_captions": True,
                "preserve_original_page_and_section_provenance": True,
            },
        }
        write_json(output_dir / "document_metadata.json", document_metadata)

        token_counts = [int(r["token_count_exact"]) for r in indexable]
        validation_report = {
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "source_input_dir": str(input_dir),
            "source_filename": source_filename,
            "source_sha256": source_sha256,
            "document_id": document_id,
            "document_title": document_title,
            "model": args.model,
            "model_max_seq_length": model_max,
            "target_tokens": target,
            "input_chunk_count": len(source_chunks),
            "indexable_chunk_count": len(indexable),
            "quarantined_chunk_count": len(quarantined),
            "table_records_quarantined": len(table_quarantine),
            "figure_records_reviewed": len(figure_review_out),
            "source_chunks_split": split_source_count,
            "indexable_chunks_below_20_tokens": short_chunk_count,
            "indexable_token_min": min(token_counts) if token_counts else None,
            "indexable_token_max": max(token_counts) if token_counts else None,
            "indexable_token_mean": round(sum(token_counts) / len(token_counts), 2) if token_counts else None,
            "indexable_chunks_over_model_limit": sum(1 for x in token_counts if x > model_max),
            "indexable_chunks_over_target": sum(1 for x in token_counts if x > target),
            "quarantine_reason_counts": dict(reason_counts),
            "pages_accounted_for": pages_accounted,
            "pages_missing_from_indexable_or_quarantine_outputs": missing_pages,
            "qdrant_indexing_performed": False,
            "notes": [
                "No source PDF or original layout-aware files were modified.",
                "Front-matter chunks remain in quarantined_chunks.jsonl; only the document title is copied into document_metadata.json.",
                "All tokenizer counts include the model tokenizer's special tokens."
                "Unvalidated table cell text is quarantined and not approved for embedding.",
                "Figure captions may be indexed as text; the figure images themselves are not indexed.",
                "Short but meaningful chunks are retained and flagged rather than automatically discarded.",
                "Review indexable_chunks.jsonl before any Qdrant upsert.",
            ],
        }
        write_json(output_dir / "validation_report.json", validation_report)

        print("\n=== EVIDENCEPILOT INGESTION PIPELINE V2 ===")
        print(f"Source document: {source_filename}")
        print(f"Document ID: {document_id}")
        print(f"Input chunks: {len(source_chunks)}")
        print(f"Indexable chunks: {len(indexable)}")
        print(f"Quarantined chunks: {len(quarantined)}")
        print(f"Table records quarantined: {len(table_quarantine)}")
        print(f"Figures reviewed: {len(figure_review_out)}")
        print(f"Target tokens: {target}; model limit: {model_max}")
        print(f"Maximum exact tokens in indexable chunks: {max(token_counts) if token_counts else 'n/a'}")
        print(f"Chunks over model limit: {validation_report['indexable_chunks_over_model_limit']}")
        print(f"Missing pages: {missing_pages}")
        print("\nOutputs:")
        for name in [
            "indexable_chunks.jsonl",
            "quarantined_chunks.jsonl",
            "tables_quarantined.jsonl",
            "figures_review.jsonl",
            "document_metadata.json",
            "validation_report.json",
        ]:
            print(f"  {output_dir / name}")
        print("\nNo Qdrant indexing was performed. Review the validation report and sample chunks first.")
        return 0

    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
