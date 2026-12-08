# EvidencePilot v1.0

**A research assistant that searches PDF papers and writes answers with references to the source pages.**

EvidencePilot lets you upload research papers, turn their content into searchable passages, and ask questions about those papers. It finds relevant passages, ranks them, and sends the selected evidence to Google Gemini to prepare an answer with source references.

> **New here?** You can run EvidencePilot with your own PDFs. The optional baseline research collection is not included in this GitHub repository; see [Baseline collection (optional)](#baseline-collection-optional).

## What it does

1. Upload one or more research PDFs.
2. Extract and prepare the text as smaller passages (called *chunks*).
3. Check the passages and index the approved content.
4. Ask a research question.
5. Retrieve and rank relevant passages from the selected collection.
6. Generate an answer with source IDs and page references.

## Architecture at a glance

```mermaid
flowchart TD
    A[Upload research PDFs] --> B[Validate and register files]
    B --> C[Extract text from PDFs]
    C --> D[Prepare passages and review them]
    D --> E[Index approved passages]
    E --> F[Searchable uploaded library]

    G[Ask a question] --> H[Choose a search collection]
    H --> I[Find relevant passages]
    I --> J[Combine and rerank results]
    J --> K[Build evidence and source list]
    K --> L[Google Gemini generates an answer]
    L --> M[Check answer format and citation IDs]
    M --> N[Answer with references]
    F --> H
```

For the complete explanation, see **[Master Architecture](docs/architecture/EVIDENCEPILOT_MASTER_ARCHITECTURE.md)**.

## Quick start

### 1. Requirements

- Linux, macOS, or Windows with WSL.
- Python **3.14** (the current project environment was tested with Python 3.14.4).
- Internet access for package installation and model downloads.
- A Google Gemini API key for answer generation.

### 2. Download the project

```bash
git clone https://github.com/prakashraj1102/Evidencepilot.git
cd Evidencepilot
```

### 3. Create a Python environment and install the main dependencies

```bash
python3.14 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

On Windows PowerShell, activate the environment with:

```powershell
.venv\Scripts\Activate.ps1
```

### 4. Add your Gemini API key

Create your local configuration file:

```bash
cp .env.example .env
nano .env
```

Put your own key in `.env`:

```dotenv
GEMINI_API_KEY=put_your_own_gemini_api_key_here
EVIDENCEPILOT_PDF_PARSER=pymupdf
```

Save the file. Keep `.env` private. **Never commit it or share your API key.** Each person running the application must use their own Gemini key. Gemini quota and billing rules may apply.

### 5. Start EvidencePilot

```bash
PYTHONPATH="$PWD/src" streamlit run app.py
```

Open the local address printed by Streamlit (normally `http://localhost:8501`).

### 6. Use your own PDFs

1. In the left sidebar, set **Search collection** to **Uploaded research library**.
2. In **Add papers to your research library**, upload your PDF files.
3. Select **Add papers and process automatically**.
4. Wait for processing to finish. Successfully indexed documents become searchable.
5. Enter a question and select **Ask EvidencePilot**.

The first run may take longer because the embedding and reranking models may need to download. The app uses Gemini to generate the final answer.

## Baseline collection (optional)

The baseline corpus file is intentionally **not included** in this repository because its redistribution permission has not been established. Therefore, a fresh clone cannot use **Original baseline corpus** search until the corpus is supplied separately.

You can still run the application and use **Uploaded research library** with your own PDFs without the baseline file.

To enable baseline search, obtain an authorized copy of this file from the project owner:

```text
data/baseline/indexable_chunks_reviewed.jsonl
```

Place it at that exact path, stop the Streamlit app, activate the main `.venv`, and run:

```bash
python scripts/initialize_baseline_index.py
```

The script creates the `evidencepilot_research_v1` collection in the local Qdrant database. It does not download or recreate the baseline corpus. After successful initialization, restart the app and choose **Original baseline corpus** in the sidebar.

## Optional: use Docling instead of PyMuPDF

PyMuPDF is the default PDF parser and is included in `requirements.txt`. You do not need a separate environment for it.

Docling is optional and runs in a separate environment so its larger dependencies do not mix with the main application environment.

```bash
python3.14 -m venv .venv-docling
.venv-docling/bin/python -m pip install --upgrade pip
.venv-docling/bin/python -m pip install -r requirements-docling.txt
```

Then add or change these entries in `.env`:

```dotenv
EVIDENCEPILOT_PDF_PARSER=docling
EVIDENCEPILOT_DOCLING_PYTHON=.venv-docling/bin/python
```

Restart Streamlit after changing `.env`. To return to the default parser, set `EVIDENCEPILOT_PDF_PARSER=pymupdf`.

## Run the tests

Install the development dependencies:

```bash
python -m pip install -r requirements-dev.txt
```

Run the application tests:

```bash
env -u EVIDENCEPILOT_PDF_PARSER -u EVIDENCEPILOT_DOCLING_PYTHON \
  PYTHONPATH="$PWD/src" python -m pytest -q tests/ \
  --ignore=tests/test_auto_ingestion_integration.py
```

The v1.0 migration was checked with **99 passing tests**. The excluded integration test covers an old installation helper that is not included in the v1.0 application.

## Where your files and data go

EvidencePilot keeps its working data inside the project folder:

- `data/qdrant_evidencepilot/` — local vector database.
- `data/workspaces/` — uploaded PDFs, processing files, review records, and uploaded-library data.
- `results/` — answer reports and run records.
- `.env` — your local Gemini API key and parser settings.

These are local files and are excluded from Git. They are not automatically shared with GitHub.

## Important notes and limitations

- Baseline and uploaded research collections are separate. EvidencePilot searches the collection selected in the sidebar; it does not merge the two automatically.
- The original PDF is kept separate from extracted and prepared files.
- Only approved chunks are added to the uploaded-library index.
- Citation checking verifies that a citation ID (for example, `[S1]`) exists in the supplied source list. It does **not** prove that the cited passage semantically supports every sentence in the answer.
- The application sends the selected evidence context to Google Gemini for answer generation. Do not upload confidential or restricted documents unless you are authorized to process them using that service.
- Semantic faithfulness evaluation and NVIDIA Nemotron judging are not part of v1.0.
- A software license has not yet been added. Before granting others permission to reuse or redistribute the source code, choose and add an appropriate `LICENSE` file.

## Project structure

```text
Evidencepilot/
├── app.py                         # Streamlit application
├── requirements.txt               # Main application dependencies
├── requirements-dev.txt           # Test/development dependencies
├── requirements-docling.txt       # Optional Docling dependencies
├── .env.example                   # Safe example configuration
├── data/
│   ├── baseline/                  # Optional baseline corpus (not in Git)
│   ├── qdrant_evidencepilot/      # Local vector database (not in Git)
│   └── workspaces/                # Local uploaded-document data (not in Git)
├── docs/architecture/
│   └── EVIDENCEPILOT_MASTER_ARCHITECTURE.md
├── scripts/
│   └── initialize_baseline_index.py
├── src/evidencepilot/             # Main application services
├── tests/                         # Automated tests
└── workers/                       # PDF processing workers
```
