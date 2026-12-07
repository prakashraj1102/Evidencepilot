"""Structured, citation-validated answer generation for EvidencePilot.

The module accepts a provenance-preserving context package and returns a
Pydantic-validated answer plus a source register. It validates citation-ID
membership, not semantic support; semantic faithfulness is a separate audit.
"""
from __future__ import annotations

import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field, ValidationError


SOURCE_ID_RE = re.compile(r"S\d+\Z")
DEFAULT_TIMEOUT_SECONDS = 60.0
HTTP_TIMEOUT_BUFFER_SECONDS = 10.0


class SupportedClaim(BaseModel):
    """One concise factual statement linked to supplied evidence."""

    text: str = Field(
        description="One concise factual claim supported by the supplied research evidence."
    )
    source_ids: list[str] = Field(
        description="Source labels from the supplied evidence, such as S1 or S2."
    )


class StructuredResearchAnswer(BaseModel):
    """Structured answer returned by the language model."""

    claims: list[SupportedClaim] = Field(
        description=(
            "Answer claims. Use an empty list only when the evidence does not "
            "support an answer."
        )
    )
    insufficient_evidence: bool = Field(
        description=(
            "True when the supplied passages do not contain enough evidence "
            "to answer the question."
        )
    )
    insufficiency_reason: str = Field(
        description=(
            "Explain what evidence is missing when insufficient_evidence is true; "
            "otherwise use an empty string."
        )
    )


def load_json(path: Path) -> dict[str, Any]:
    """Load a JSON object and report malformed input clearly."""
    if not path.is_file():
        raise FileNotFoundError(f"Context package not found: {path}")
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object in {path}.")
    return value


def validate_context(package: dict[str, Any]) -> list[dict[str, Any]]:
    """Validate the context structure before sending anything to the API."""
    required = (
        "question_id",
        "query",
        "model_id",
        "system_instruction",
        "model_input",
        "sources",
    )
    missing = [key for key in required if key not in package]
    if missing:
        raise ValueError(f"Context package is missing required fields: {missing}")

    if package.get("evaluation_labels_included") is True:
        raise ValueError(
            "Refusing to generate: evaluation labels are included in context."
        )

    for key in ("query", "model_id", "system_instruction", "model_input"):
        if not isinstance(package.get(key), str) or not package[key].strip():
            raise ValueError(f"Context field {key!r} must be a non-empty string.")

    sources = package["sources"]
    if not isinstance(sources, list) or not sources:
        raise ValueError("Context package must contain a non-empty sources list.")

    seen: set[str] = set()
    required_source_fields = (
        "chunk_id",
        "document_title",
        "source_filename",
        "page_start",
        "page_end",
        "text",
    )
    for index, source in enumerate(sources, start=1):
        if not isinstance(source, dict):
            raise ValueError(f"Source record {index} is not an object.")
        source_id = source.get("source_id")
        if not isinstance(source_id, str) or not SOURCE_ID_RE.fullmatch(source_id):
            raise ValueError(f"Invalid source_id in record {index}: {source_id!r}")
        if source_id in seen:
            raise ValueError(f"Duplicate source ID in context: {source_id}")
        seen.add(source_id)

        missing_fields = [
            field for field in required_source_fields if field not in source
        ]
        if missing_fields:
            raise ValueError(
                f"Source {source_id} is missing fields: {missing_fields}"
            )
        if not isinstance(source["text"], str) or not source["text"].strip():
            raise ValueError(f"Source {source_id} contains empty text.")

    return sources


def validate_answer(
    answer: StructuredResearchAnswer,
    allowed_ids: set[str],
) -> tuple[list[str], list[str]]:
    """Validate answer consistency and check that citation IDs exist in context."""
    if not answer.insufficient_evidence and not answer.claims:
        raise ValueError(
            "The model returned no claims but marked evidence as sufficient."
        )
    if answer.insufficient_evidence and not answer.insufficiency_reason.strip():
        raise ValueError(
            "The model marked evidence insufficient but gave no insufficiency_reason."
        )
    if not answer.insufficient_evidence and answer.insufficiency_reason.strip():
        raise ValueError(
            "The model marked evidence sufficient but supplied an insufficiency_reason."
        )

    used: set[str] = set()
    unknown: set[str] = set()

    for index, claim in enumerate(answer.claims, start=1):
        if not claim.text.strip():
            raise ValueError(f"Claim {index} has empty text.")
        if not claim.source_ids:
            raise ValueError(
                f"Claim {index} has no source_ids; factual claims must be cited."
            )

        for source_id in claim.source_ids:
            if not SOURCE_ID_RE.fullmatch(source_id):
                raise ValueError(
                    f"Claim {index} contains malformed source ID: {source_id!r}"
                )
            used.add(source_id)
            if source_id not in allowed_ids:
                unknown.add(source_id)

    order = lambda value: int(value[1:])
    return sorted(used, key=order), sorted(unknown, key=order)


def make_source_register(
    sources: list[dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    """Map each source label to authoritative document and page metadata."""
    fields = (
        "chunk_id",
        "document_id",
        "document_title",
        "source_filename",
        "source_sha256",
        "page_start",
        "page_end",
        "section_title",
        "section_path",
    )
    return {
        source["source_id"]: {key: source.get(key) for key in fields}
        for source in sources
    }


def render_markdown(
    package: dict[str, Any],
    answer: StructuredResearchAnswer,
    source_register: dict[str, dict[str, Any]],
) -> str:
    """Render a readable answer with citation metadata."""
    lines = [
        "# EvidencePilot research answer",
        "",
        f"**Question:** {package['query']}",
        f"**Model:** `{package['model_id']}`",
        "",
        "## Answer",
        "",
    ]

    if answer.claims:
        for claim in answer.claims:
            citations = " ".join(f"[{source_id}]" for source_id in claim.source_ids)
            lines.append(f"- {claim.text} {citations}")
            lines.append("")
    else:
        lines.extend(["The supplied evidence was insufficient to answer the question.", ""])

    if answer.insufficient_evidence:
        lines.extend(
            [
                "## Evidence limitation",
                "",
                answer.insufficiency_reason,
                "",
            ]
        )

    lines.extend(["## Sources", ""])
    used_ids = sorted(
        {sid for claim in answer.claims for sid in claim.source_ids},
        key=lambda value: int(value[1:]),
    )
    for source_id in used_ids:
        metadata = source_register.get(source_id)
        if metadata is None:
            lines.extend(
                [
                    f"### [{source_id}] Unknown citation ID",
                    "- This ID was not present in the supplied context package.",
                    "",
                ]
            )
            continue

        pages = metadata["page_start"]
        if metadata["page_end"] != pages:
            pages = f"{pages}-{metadata['page_end']}"
        lines.extend(
            [
                f"### [{source_id}] {metadata['document_title']}",
                f"- File: `{metadata['source_filename']}`",
                f"- Pages: {pages}",
                f"- Section: {metadata.get('section_title') or 'Unspecified'}",
                f"- Chunk ID: `{metadata['chunk_id']}`",
                "",
            ]
        )

    lines.extend(
        [
            "---",
            "",
            "Citation validation confirms that cited source IDs exist in the context. "
            "It does not prove that each cited passage semantically supports its claim.",
            "",
        ]
    )
    return "\n".join(lines)


def generate_structured_answer(
    package: dict[str, Any],
    api_key: str | None = None,
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
) -> tuple[StructuredResearchAnswer, list[str], list[str]]:
    """Call Gemini Interactions API and validate the structured answer."""
    if timeout_seconds <= 0:
        raise ValueError("timeout_seconds must be positive.")

    sources = validate_context(package)
    allowed_ids = {source["source_id"] for source in sources}

    key = api_key or os.getenv("GEMINI_API_KEY")
    if not key:
        raise EnvironmentError("GEMINI_API_KEY is not set.")

    try:
        from google import genai
        from google.genai import types
    except ImportError as exc:
        raise RuntimeError(
            "google-genai is not installed in the active virtual environment."
        ) from exc

    system_instruction = (
        package["system_instruction"]
        + "\nReturn the response using the supplied JSON schema. "
        "Create one claim per factual statement. Attach only source labels that "
        "directly support that claim. If evidence is insufficient, set "
        "insufficient_evidence to true and explain the missing evidence. "
        "Do not invent sources or source labels."
    )

    response_format = {
        "type": "text",
        "mime_type": "application/json",
        "schema": StructuredResearchAnswer.model_json_schema(),
    }

    # Bound the underlying HTTP request and the complete Interactions call.
    # One attempt only: avoid hidden retry delays during interactive use.
    http_timeout_ms = int(
        (timeout_seconds + HTTP_TIMEOUT_BUFFER_SECONDS) * 1000
    )

    client = genai.Client(
        api_key=key,
        http_options=types.HttpOptions(
            timeout=http_timeout_ms,
            retry_options=types.HttpRetryOptions(attempts=1),
        ),
    )

    print(
        f"Submitting Gemini answer request (max {timeout_seconds:g}s; retries disabled)...",
        flush=True,
    )
    interaction = client.interactions.create(
        model=package["model_id"],
        system_instruction=system_instruction,
        input=package["model_input"],
        response_format=response_format,
        store=False,
        timeout=timeout_seconds,
        automatic_continuation=False,
    )

    output_text = getattr(interaction, "output_text", None)
    if not isinstance(output_text, str) or not output_text.strip():
        raise RuntimeError("Gemini returned an empty structured response.")

    try:
        answer = StructuredResearchAnswer.model_validate_json(output_text)
    except ValidationError as exc:
        raise ValueError(f"Structured answer failed Pydantic validation: {exc}") from exc

    citations_used, unknown_ids = validate_answer(answer, allowed_ids)
    return answer, citations_used, unknown_ids


def save_generation_report(
    package: dict[str, Any],
    answer: StructuredResearchAnswer,
    citations_used: list[str],
    unknown_ids: list[str],
    context_package_path: Path,
    output_dir: Path,
) -> tuple[Path, Path]:
    """Persist a generation report and readable Markdown answer."""
    sources = validate_context(package)
    source_register = make_source_register(sources)
    output_dir.mkdir(parents=True, exist_ok=True)

    question_id = str(package["question_id"])
    report = {
        "schema_version": "1.0",
        "status": (
            "PASS_STRUCTURED_OUTPUT_AND_CITATION_ID_CHECK"
            if not unknown_ids
            else "FAIL_UNKNOWN_CITATION_IDS"
        ),
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "question_id": question_id,
        "query": package["query"],
        "model_id": package["model_id"],
        "api": "Google Gemini Interactions API",
        "storage_mode": "store=false",
        "context_package": str(context_package_path),
        "evaluation_labels_included": package.get(
            "evaluation_labels_included", False
        ),
        "response_format": "application/json with Pydantic-generated JSON Schema",
        "structured_output_validation": "PASS",
        "answer": answer.model_dump(mode="json"),
        "citation_ids_used": citations_used,
        "citation_ids_unknown": unknown_ids,
        "citation_id_validation": (
            "FAIL" if unknown_ids else
            ("PASS" if citations_used else "NO_CITATIONS_FOUND")
        ),
        "semantic_support_checked": False,
        "token_count_method_for_context": package.get("token_count_method"),
        "token_count_is_exact": package.get("token_count_is_exact"),
        "limitations": [
            "Structured output validates response shape and field types, not factual correctness.",
            "Citation ID validation confirms source-register membership, not semantic support.",
            "Semantic faithfulness must be evaluated separately.",
        ],
        "source_register": source_register,
    }

    json_path = output_dir / f"structured_generation_{question_id}.json"
    markdown_path = output_dir / f"structured_answer_{question_id}.md"

    json_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    markdown_path.write_text(
        render_markdown(package, answer, source_register),
        encoding="utf-8",
    )
    return json_path, markdown_path


def run_from_file(
    context_package_path: Path,
    output_dir: Path,
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
) -> int:
    package = load_json(context_package_path)
    sources = validate_context(package)

    answer, citations_used, unknown_ids = generate_structured_answer(
        package,
        timeout_seconds=timeout_seconds,
    )
    json_path, markdown_path = save_generation_report(
        package=package,
        answer=answer,
        citations_used=citations_used,
        unknown_ids=unknown_ids,
        context_package_path=context_package_path,
        output_dir=output_dir,
    )

    print("=" * 68)
    print("EvidencePilot | Structured Answer Generation")
    print(f"Question ID: {package['question_id']}")
    print(f"Claims: {len(answer.claims)}")
    print(f"Insufficient evidence: {answer.insufficient_evidence}")
    print(f"Context sources available: {len(sources)}")
    print(f"Citation IDs used: {citations_used}")
    print(f"Unknown citation IDs: {unknown_ids}")
    print(f"Status: {'PASS' if not unknown_ids else 'FAIL_UNKNOWN_CITATION_IDS'}")
    print(f"JSON report: {json_path}")
    print(f"Readable answer: {markdown_path}")
    print("Semantic support is not established by citation-ID validation.")
    print("=" * 68)

    return 0 if not unknown_ids else 4
