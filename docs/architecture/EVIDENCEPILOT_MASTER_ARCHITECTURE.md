# EvidencePilot v1.0 — Master Architecture

Status: Canonical v1.0 architecture

## 1. System Overview

EvidencePilot is a document-grounded research assistant with two main workflows:

1. Document ingestion and indexing.
2. Evidence retrieval and answer generation.

The baseline research library and user-uploaded research library remain separate retrieval scopes.

## 2. Overall Architecture

                    EVIDENCEPILOT v1.0
                            |
                       STREAMLIT UI
                            |
                  APP PIPELINE MANAGER
                     /            \
                    /              \
          DOCUMENT WORKFLOW     QA WORKFLOW
                 |                   |
            PDF UPLOAD          USER QUESTION
                 |                   |
        DOCUMENT REGISTRY      SCOPE SELECTION
                 |              /          \
        ORIGINAL PDF         BASELINE     UPLOADED
                 |           LIBRARY      LIBRARY
         PDF VALIDATION         \           /
                 |                RETRIEVAL
         PDF EXTRACTION               |
                 |              DENSE + BM25
         EXTRACTION OUTPUT             |
                 |                RRF FUSION
        EXTRACTION VERIFICATION        |
                 |              CROSS-ENCODER
        DOCUMENT PREPARATION           RERANKING
                 |                     |
          CHUNK GENERATION        CONTEXT ASSEMBLY
                 |                     |
          PREPARATION CHECKS      SOURCE REGISTER
                 |                     |
            CHUNK REVIEW         GEMINI GENERATION
                 |                     |
          APPROVED CHUNKS        PYDANTIC VALIDATION
                 |                     |
         EMBEDDING + BM25        CITATION-ID CHECK
                 |                     |
          INDEX VALIDATION       ANSWER + SOURCES
                 |
          SEARCHABLE LIBRARY

## 3. User Interface and Orchestration

### Streamlit UI — app.py

- PDF upload.
- Document library management.
- Extraction and preparation status.
- Chunk review.
- Retrieval scope selection.
- Question submission.
- Answer and source presentation.
- Pipeline status and error reporting.

### Application Pipeline Manager

Module: app_pipeline_manager.py

- Coordinates application services.
- Selects the requested retrieval scope.
- Initializes the appropriate pipeline.
- Keeps baseline and uploaded-library workflows separate.

## 4. Document Ingestion and Indexing

### 4.1 PDF Upload and Registration

Module: document_registry.py

- Register uploaded documents.
- Assign document identifiers.
- Maintain document metadata and processing status.
- Preserve document provenance.

### 4.2 Original PDF Storage and Validation

- Preserve the original uploaded PDF.
- Calculate SHA-256.
- Validate PDF input.
- Keep original files separate from derived artifacts.

### 4.3 PDF Extraction

Module: document_extraction.py

Workers:
- workers/process_research_pdf.py
- workers/process_research_pdf_docling.py

- PyMuPDF is the default extraction backend.
- Docling is available through a separate Python environment.
- Store extraction output and processing metadata.
- Record extraction errors and status.

### 4.4 Extraction Verification

Module: pymupdf_docling_verifier.py

- Independently inspect extraction output.
- Compare available extraction information.
- Record verification findings.
- Preserve issues for review.

### 4.5 Document Preparation

Module: document_preparation.py

Worker: workers/prepare_indexable_chunks.py

- Prepare extracted text.
- Generate indexable chunks.
- Preserve document and page provenance.
- Record preparation metadata.
- Quarantine problematic preparation outputs.

### 4.6 Chunk Review

Module: document_review.py

- Support automatic and manual review.
- Maintain review decisions and history.
- Separate approved chunks from rejected or quarantined chunks.
- Allow only approved chunks to proceed to indexing.

### 4.7 Indexing

Modules:
- document_indexing.py
- library_pipeline.py

- Generate dense embeddings.
- Build BM25 lexical representations.
- Store vectors in Qdrant.
- Preserve chunk identifiers and metadata.
- Validate indexing results.

Embedding model: all-MiniLM-L6-v2
Embedding dimension: 384
Lexical retrieval: BM25Okapi
Vector database: Qdrant

Uploaded-library collection:
evidencepilot_user_library_v1

## 5. Retrieval and Answer Generation

### 5.1 Query and Scope Selection

The user submits a question and selects one scope:

- Baseline research library.
- Uploaded research library.

The two retrieval scopes are separate.

### 5.2 Hybrid Retrieval

Modules:
- retrieval.py
- library_retrieval.py

Retrieval combines:
- Dense vector similarity.
- BM25 lexical search.

Candidate lists are combined using Reciprocal Rank Fusion (RRF).

### 5.3 Reranking

Module: reranking.py

- Apply a cross-encoder to retrieved candidates.
- Reorder candidates by query relevance.

Model:
cross-encoder/ms-marco-MiniLM-L6-v2

### 5.4 Context Assembly

Module: context.py

- Select relevant evidence passages.
- Apply context and token-budget constraints.
- Handle duplicate content.
- Preserve document and page provenance.
- Build a source register.

Source identifiers:
[S1], [S2], [S3], etc.

### 5.5 Answer Generation

Module: generation.py

- Send the question and assembled evidence to Gemini.
- Generate a structured answer.
- Parse output using Pydantic.
- Validate the expected output structure.
- Check cited source identifiers against the source register.

### 5.6 Citation Validation Boundary

The current implementation validates citation-ID membership.

It checks whether cited identifiers exist in the supplied source register.

It does not prove that every cited passage semantically supports its associated claim.

Semantic faithfulness evaluation and NVIDIA Nemotron judging are outside v1.0 scope.

## 6. Storage and Persistence

Local data structure:

data/
    baseline/
    qdrant_evidencepilot/
    workspaces/

Baseline collection:
evidencepilot_research_v1

Uploaded-library collection:
evidencepilot_user_library_v1

Storage responsibilities:

- Baseline corpus.
- Uploaded original PDFs.
- SQLite document registry.
- Extraction artifacts.
- Preparation artifacts.
- Chunk review decisions.
- Qdrant vector collections.
- Index manifests.
- Pipeline run records and reports.

Runtime data remains local and is not committed to the source repository.

## 7. Cross-Cutting Controls

- Document identity and provenance.
- SHA-256 tracking.
- Page-level metadata.
- Processing status and error handling.
- Chunk review and indexing validation.
- Run-level records and audit information.
- Separation of original documents and derived artifacts.
- Separation of baseline and uploaded-library retrieval.

## 8. Source-Code Responsibility Map

| Component | Responsibility |
| app.py | Streamlit interface |
| app_pipeline_manager.py | Application orchestration |
| document_registry.py | Document registration |
| document_extraction.py | PDF extraction |
| pymupdf_docling_verifier.py | Extraction verification |
| document_preparation.py | Document preparation |
| document_review.py | Chunk review |
| document_indexing.py | Dense and lexical indexing |
| auto_ingestion.py | Automated ingestion |
| library_pipeline.py | Uploaded-library pipeline |
| library_retrieval.py | Uploaded-library retrieval |
| pipeline.py | Baseline retrieval and QA pipeline |
| retrieval.py | Dense and lexical retrieval |
| reranking.py | Candidate reranking |
| context.py | Evidence context assembly |
| generation.py | Gemini generation and validation |

## 9. v1.0 Release Scope

### Included

- Streamlit application.
- PDF ingestion and extraction.
- Extraction verification.
- Document preparation.
- Chunk review.
- Dense and BM25 indexing.
- Separate baseline and uploaded-library scopes.
- Hybrid retrieval and RRF.
- Cross-encoder reranking.
- Context assembly and source registration.
- Gemini answer generation.
- Structured-output validation.
- Citation-ID validation.
- Local persistence and processing records.

### Excluded

- Semantic faithfulness evaluation.
- NVIDIA Nemotron as an LLM judge.
- Research benchmark workflows.
- Experimental OCR pipelines.
- PaddleOCR as a standard production component.
- Automatic proof of claim-to-source entailment.

## 10. Release Integrity Principles

1. Original uploaded PDFs remain preserved.
2. Derived artifacts retain document and page provenance.
3. Review decisions are maintained.
4. Only approved chunks are indexed.
5. Baseline and uploaded-library retrieval remain separate.
6. Processing failures are recorded.
7. Secrets and local runtime data are excluded from Git.
8. Experimental functionality is not represented as a released v1.0 feature.
