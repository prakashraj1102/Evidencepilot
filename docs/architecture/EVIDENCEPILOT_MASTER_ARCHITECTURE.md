# EvidencePilot v1.0 — Master Architecture

**Status:** Canonical architecture for the v1.0 release
**Audience:** Developers, reviewers, project collaborators, and anyone new to EvidencePilot

## 1. How to read this document

EvidencePilot has two main jobs:

1. **Prepare research papers:** turn uploaded PDFs into approved, searchable passages.
2. **Answer research questions:** find useful passages from one selected collection and use them to prepare an answer with references.

Read Sections 2–4 for the full flow, Section 5 for the main components, and Section 6 for the technical terms in plain language.

## 2. System at a glance

The Streamlit application is the user-facing part. The application manager opens the workflow needed for the selected search collection.

```mermaid
flowchart TB
    USER[User] --> UI[Streamlit application]
    UI --> MANAGER[Application pipeline manager]

    subgraph INGEST[Workflow A — Add and prepare PDFs]
      UPLOAD[Upload PDF] --> REGISTER[Register file and record its identity]
      REGISTER --> ORIGINAL[Keep original PDF unchanged]
      ORIGINAL --> EXTRACT[Extract text: PyMuPDF or optional Docling]
      EXTRACT --> VERIFY[Check extraction and record issues]
      VERIFY --> PREPARE[Prepare and split text into passages]
      PREPARE --> REVIEW[Automatic checks and chunk review]
      REVIEW --> APPROVED[Approved passages]
      APPROVED --> VECTOR[Dense embeddings in Qdrant]
      APPROVED --> KEYWORD[BM25 keyword-search data]
    end

    subgraph QA[Workflow B — Ask a question]
      QUESTION[Ask a question] --> SCOPE{Choose one search collection}
      SCOPE --> BASELINE[Baseline collection]
      SCOPE --> UPLOADED[Uploaded research library]
      BASELINE --> SEARCH[Dense search + BM25 search]
      UPLOADED --> SEARCH
      SEARCH --> FUSION[Combine rankings with RRF]
      FUSION --> RERANK[Reorder passages with cross-encoder]
      RERANK --> CONTEXT[Build evidence context and source list]
      CONTEXT --> GEMINI[Generate answer with Google Gemini]
      GEMINI --> CHECK[Check output structure and citation IDs]
      CHECK --> ANSWER[Answer with source references]
    end

    MANAGER --> INGEST
    MANAGER --> QA
    VECTOR --> UPLOADED
    KEYWORD --> UPLOADED
```

**Important:** Baseline and uploaded-library search are separate choices. A question is sent to one collection at a time; the two collections are not automatically combined.

## 3. Workflow A — Turn PDFs into searchable content

### Step 1. Upload and register

The user uploads a PDF in the Streamlit interface. EvidencePilot validates the file, records its details, assigns a document ID, and calculates a SHA-256 hash. The original PDF is stored separately and is not rewritten by the extraction process.

**Main module:** `src/evidencepilot/document_registry.py`

### Step 2. Extract the PDF text

EvidencePilot reads the PDF and creates page-level text and extraction records.

- **PyMuPDF** is the default parser and is part of the main environment.
- **Docling** is optional and runs in its own Python environment.

The selected parser and processing details are recorded with the extraction run.

**Main module:** `src/evidencepilot/document_extraction.py`
**Workers:** `workers/process_research_pdf.py`, `workers/process_research_pdf_docling.py`

### Step 3. Check the extraction

The extraction verification step inspects the extracted material and records findings. Problems are reported for review; the original PDF is kept unchanged.

**Main module:** `src/evidencepilot/pymupdf_docling_verifier.py`

### Step 4. Prepare passages

The extracted text is divided into smaller passages called **chunks**. Chunk records retain information such as the document, source file, page range, section, and source hash. Preparation checks identify records that should not proceed automatically.

**Main module:** `src/evidencepilot/document_preparation.py`
**Worker:** `workers/prepare_indexable_chunks.py`

### Step 5. Review chunks

The automatic review policy checks prepared chunks. The review workflow also supports human decisions when manual review is needed. Chunks that fail checks or are rejected are kept out of the searchable index.

**Main module:** `src/evidencepilot/document_review.py`

### Step 6. Index approved chunks

Approved chunks are prepared for two kinds of search:

- **Dense search:** text is converted into numerical vectors (embeddings) and stored in Qdrant.
- **Keyword search:** BM25 ranks passages using words in the question and document.

The embedding model is `sentence-transformers/all-MiniLM-L6-v2` and its vector size is 384. The uploaded-library Qdrant collection is named `evidencepilot_user_library_v1`.

**Main modules:** `src/evidencepilot/document_indexing.py`, `src/evidencepilot/library_pipeline.py`

## 4. Workflow B — Find evidence and answer a question

### Step 1. Ask a question and choose a collection

The user enters a research question and selects one search collection in the sidebar:

- **Original baseline corpus:** the prepared baseline collection, when its corpus and index have been supplied and initialized.
- **Uploaded research library:** PDFs uploaded and indexed by the current user.

The selected collection determines which documents can be searched.

### Step 2. Retrieve candidate passages

EvidencePilot runs dense search and BM25 keyword search against the selected collection. Each method returns candidate passages in its own ranking.

**Main modules:** `src/evidencepilot/retrieval.py`, `src/evidencepilot/library_retrieval.py`

### Step 3. Combine and rerank the results

Reciprocal Rank Fusion (RRF) combines the dense-search and BM25 rankings. A cross-encoder then reads the question together with each candidate passage and reorders the candidates by relevance.

**Main module:** `src/evidencepilot/reranking.py`
**Reranker:** `cross-encoder/ms-marco-MiniLM-L6-v2`

### Step 4. Build the evidence context

EvidencePilot selects the final passages, applies the context-size limit, preserves document and page information, and assigns source IDs such as `[S1]` and `[S2]`. This becomes the evidence package sent to answer generation.

**Main module:** `src/evidencepilot/context.py`

### Step 5. Generate and check the answer

The question and selected evidence are sent to Google Gemini. The returned answer is parsed into the expected Pydantic structure. EvidencePilot then checks that each cited source ID exists in the source list supplied to Gemini.

**Main module:** `src/evidencepilot/generation.py`

The application displays the answer and its references, including source document and page information.

### What citation validation does — and does not do

The current check confirms that a citation ID such as `[S1]` refers to a source that was supplied to the model. It does **not** independently prove that the source passage supports the claim made in the answer. A separate semantic faithfulness evaluation is not included in v1.0.

## 5. Main components and responsibilities

| Component | What it does |
|---|---|
| `app.py` | Displays the application and handles user interaction. |
| `app_pipeline_manager.py` | Opens the pipeline for the selected search collection. |
| `document_registry.py` | Registers PDFs and tracks their identity and status. |
| `document_extraction.py` | Runs the selected PDF text extractor. |
| `pymupdf_docling_verifier.py` | Checks extraction output and records findings. |
| `document_preparation.py` | Turns extracted text into indexable chunks. |
| `document_review.py` | Records automatic and human chunk-review decisions. |
| `document_indexing.py` | Creates and validates indexes for approved uploaded chunks. |
| `auto_ingestion.py` | Coordinates the upload-to-search workflow. |
| `library_pipeline.py` | Runs retrieval, context creation, and generation for uploaded documents. |
| `library_retrieval.py` | Searches the uploaded research library. |
| `pipeline.py` | Runs the baseline retrieval and answer workflow. |
| `retrieval.py` | Searches the baseline corpus using dense and BM25 retrieval. |
| `reranking.py` | Reorders retrieved passages by relevance. |
| `context.py` | Builds the evidence package and source list. |
| `generation.py` | Calls Gemini and validates the structured answer and citation IDs. |

## 6. Storage — where information is kept

| Location | What it contains |
|---|---|
| `data/baseline/` | The optional baseline corpus file. It is not distributed in this GitHub repository. |
| `data/qdrant_evidencepilot/` | Local Qdrant storage, including separate baseline and uploaded-library collections. |
| `data/workspaces/` | Uploaded PDFs, document records, extraction output, preparation output, review history, and uploaded-library files. |
| `results/` | Local run records, answer outputs, and reports. |
| `.env` | The user's private Gemini key and local parser settings. |

These are local runtime files. The `.gitignore` file excludes the API key, local Qdrant database, workspaces, generated results, and baseline corpus from Git.

### Baseline collection availability

The source code for the baseline retrieval workflow is in the repository, but its corpus file is not. The file `data/baseline/indexable_chunks_reviewed.jsonl` must be supplied separately by someone authorized to share it. After placing the file at that path, run `python scripts/initialize_baseline_index.py` to create the `evidencepilot_research_v1` Qdrant collection. Without that corpus, use **Uploaded research library**.

## 7. Technology in plain language

| Technology | Role in EvidencePilot |
|---|---|
| Python | Runs the application and processing code. |
| Streamlit | Provides the web-based user interface. |
| PyMuPDF | Extracts text and page information from PDFs. |
| Docling | Optional alternative PDF extraction tool. |
| SQLite | Stores local document and workflow records. |
| Qdrant | Stores vectors used for dense similarity search. |
| Sentence Transformers | Converts passages and questions into vectors. |
| BM25 | Finds passages using matching words and terms. |
| RRF | Combines the two search rankings into one list. |
| Cross-Encoder | Rechecks candidate passages against the question and reranks them. |
| Pydantic | Checks that the generated answer follows the required data structure. |
| Google Gemini | Generates the final answer using the selected evidence. |

## 8. Important v1.0 boundaries

### Included

- Streamlit application and local PDF library.
- PyMuPDF extraction; optional Docling extraction.
- Extraction verification and page-aware chunk preparation.
- Automatic and human review of chunks.
- Dense and BM25 indexing and retrieval.
- Separate baseline and uploaded-library search scopes.
- RRF result fusion and cross-encoder reranking.
- Evidence context creation and source registration.
- Gemini answer generation, structured-output validation, and citation-ID membership checks.

### Not included

- Automatic semantic proof that each claim is supported by its cited passage.
- NVIDIA Nemotron as an LLM judge.
- A semantic faithfulness evaluation stage.
- PaddleOCR as a standard production extraction path.
- The baseline corpus data file itself.

## 9. End-to-end summary

**Upload path:** PDF → registration and integrity check → text extraction → extraction verification → chunk preparation → review → approved chunks → Qdrant and BM25 indexes.

**Question path:** Question + selected collection → dense and keyword retrieval → RRF → cross-encoder reranking → evidence context and source IDs → Gemini → output and citation-ID checks → answer with references.
