# EvidencePilot v1.0

EvidencePilot is a document-grounded research assistant for uploading research PDFs, reviewing extracted content, indexing approved chunks, retrieving evidence, and generating answers with source references.

## Main capabilities

- PDF upload and document registration.
- PyMuPDF and Docling extraction.
- Extraction verification.
- Document preparation and chunk review.
- Dense vector and BM25 indexing.
- Hybrid retrieval using Reciprocal Rank Fusion.
- Cross-encoder reranking.
- Evidence context assembly.
- Gemini answer generation.
- Structured output and citation-ID validation.

## Technology

Python, Streamlit, PyMuPDF, Docling, SQLite, Qdrant, Sentence Transformers, BM25, Cross-Encoder, Pydantic, and Gemini API.

## Setup

Activate the existing environment:

    source ../.venv/bin/activate

Configure your Gemini API key in the local .env file.

Never upload .env to GitHub.

## Run

    PYTHONPATH="$PWD/src" streamlit run app.py

## Dependencies

- requirements.txt: runtime dependencies.
- requirements-dev.txt: development and testing.
- requirements-docling.txt: separate Docling environment.

## Tests

    env -u EVIDENCEPILOT_PDF_PARSER -u EVIDENCEPILOT_DOCLING_PYTHON PYTHONPATH="$PWD/src" python -m pytest -q tests/ --ignore=tests/test_auto_ingestion_integration.py

Current migration test result: 99 passed.

## Architecture

See:

docs/architecture/EVIDENCEPILOT_MASTER_ARCHITECTURE.md

## Important boundaries

- Original PDFs are preserved.
- Only approved chunks are indexed.
- Baseline and uploaded-library retrieval remain separate.
- Runtime data and secrets are excluded from Git.
- Citation-ID validation does not establish semantic support.
- NVIDIA Nemotron judging and semantic faithfulness evaluation are outside v1.0 scope.
