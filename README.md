# Document Q&A Assistant (RAG)

A Retrieval-Augmented Generation (RAG) chatbot built with **Streamlit**, **FAISS**, **Sentence Transformers**, **PyMuPDF**, **LangChain Text Splitters**, and **Groq**.

Upload one or more **PDF** or **TXT** documents per chat session, index them with the exact same chunking and embedding pipeline, and ask questions with **streaming LLM answers** and **verified inline citations**.

---

## Features

- **Multi-file document upload** — Upload multiple `.pdf` and `.txt` files at once directly in the main panel (before documents are loaded) or in the sidebar **Replace documents** section.
- **Previous processed files** — Reuse existing `data/index/` immediately or re-process saved files from `data/documents/`.
- **Unified RAG pipeline** — Uploaded files and local CLI ingestion share the same extraction (`PyMuPDF` blocks + text normalization / UTF-8), chunking (`RecursiveCharacterTextSplitter`), embedding (`all-MiniLM-L6-v2`), and cosine-similarity FAISS (`IndexFlatIP`) indexing code.
- **Multiple isolated chats** — Click **New Chat** to start a fresh conversation with its own uploaded documents and session state without mixing context across chats.
- **Streaming LLM answers** — Uses a Python generator (`yield`) with Groq `stream=True` and `st.write_stream` for token-by-token responses in both the web UI and CLI.
- **Verified citations** — Answers cite sources inline (`[1]`, `[2]`), filter displayed sources strictly to cited IDs, suppress sources on insufficient-evidence replies, and display exact filenames, page numbers, similarity scores, and matching excerpts.
- **Token & cost tracking** — Displays exact (or fallback estimated) input/output tokens, per-token rates, per-query cost, and cumulative per-chat cost based on the selected LLM, with editable **$/1M token** pricing in the sidebar.
- **Deploy-ready** — Clean `requirements.txt`, supports both `.env` / environment variables and Streamlit Secrets (`st.secrets`), auto-works even without a pre-built `data/index/`.

---

## Project Structure

```text
LabhTex_RAG_Assessment/
├── .streamlit/
│   └── config.toml              # Streamlit upload, toolbar & telemetry config
├── data/
│   ├── documents/               # Uploaded and local sample PDF/TXT files
│   └── index/                   # Saved FAISS index and metadata (gitignored)
├── results/
│   ├── chunks_preview.jsonl     # Saved chunk output JSONL
│   └── evaluation_results.md    # Generated 10-question Before/After report
├── src/
│   ├── app.py                   # Responsive Streamlit UI (upload, multi-chat, cost tracking)
│   ├── document_processor.py    # PDF/TXT extraction, normalization, chunking & persistence
│   ├── vector_store.py          # Embedding & FAISS index build/load/search
│   └── rag_pipeline.py          # Retrieval, summary sampling, streaming generator, citations & cost
├── tests/
│   ├── 01.jpg                   # Example conversation screenshot 1
│   └── 02.jpg                   # Example conversation screenshot 2
├── .env.example                 # Environment variable template
├── .gitignore
├── requirements.txt             # Direct project dependencies only
└── README.md
```

---

## Architecture & Pipeline Flow

```mermaid
flowchart TD
    A["PDF / TXT Files<br/>(Upload or data/documents/)"] --> B["Text Extraction & Normalization<br/>PyMuPDF blocks / UTF-8"]
    B --> C["Recursive Chunking<br/>CHUNK_SIZE=500, OVERLAP=80"]
    C --> D["Sentence Transformers<br/>all-MiniLM-L6-v2"]
    D --> E["FAISS IndexFlatIP<br/>(data/index/faiss.index + metadata.jsonl)"]

    Q["User Question"] --> G{"Greeting / Small Talk?"}
    G -- Yes --> GR["Direct Friendly Reply<br/>(0 LLM tokens)"]
    G -- No --> S{"Summary / Overview?"}
    S -- Yes --> SP["Evenly Spaced Sampling<br/>(up to 8 chunks)"]
    S -- No --> VS["Cosine Similarity Search<br/>(TOP_K=4, MIN_SIMILARITY=0.35)"]
    E --> VS
    E --> SP
    VS --> X{"Evidence Found?"}
    SP --> X
    X -- No --> REF["Insufficient Information Reply<br/>(0 sources, 0 LLM tokens)"]
    X -- Yes --> LLM["Groq LLM Streaming Generator<br/>(yield tokens + usage tracking)"]
    LLM --> CIT["Citation Filter<br/>(extract_cited_sources)"]
    CIT --> UI["Streamlit Chat UI<br/>(Answer, Verified Excerpts, Cost)"]
```

1. **Extraction (`src/document_processor.py`)**
   - PDF pages extracted via `pymupdf` blocks (`sort=True`) with line-wrap/hyphen normalization and `page` numbers preserved.
   - TXT files decoded via `utf-8-sig` with `page=None`.
2. **Chunking (`src/document_processor.py`)**
   - `RecursiveCharacterTextSplitter` with `CHUNK_SIZE=500`, `CHUNK_OVERLAP=80`.
3. **Embedding & Vector Store (`src/vector_store.py`)**
   - Encodes chunks with `sentence-transformers/all-MiniLM-L6-v2` (normalized `float32`).
   - Stores vectors in FAISS `IndexFlatIP` (inner product of normalized vectors = cosine similarity).
   - Uploaded documents save to `data/documents/`, chunks to `results/chunks_preview.jsonl`, and FAISS index/metadata to `data/index/` while keeping per-chat `(index, metadata)` isolated in session state.
4. **Retrieval & Grounded Generation (`src/rag_pipeline.py`)**
   - Handles standalone greetings/small talk cleanly via `get_conversational_reply()`.
   - Detects summary/overview queries (`is_summary_request()`) and samples evenly spaced chunks across the document instead of rejecting low similarity against generic phrasing.
   - Retrieves top-`4` chunks and filters by `MIN_SIMILARITY=0.35`.
   - Builds numbered citation context (`[1]`, `[2]`, ...).
   - Streams answer tokens from Groq via `generate_answer_stream()` (Python generator).
   - Matches inline `[n]` citation IDs via `extract_cited_sources()` and returns exact source metadata + excerpts.

---

## Technology Choices

| Component | Choice | Why |
| --- | --- | --- |
| PDF Extraction | `PyMuPDF` (`pymupdf`) | Fast local extraction with accurate page numbers and layout block sorting (`sort=True`). |
| Text Chunking | `RecursiveCharacterTextSplitter` | Splits along natural boundaries (`\n\n`, `\n`, `. `) with overlap to preserve context. |
| Embeddings | `all-MiniLM-L6-v2` | Lightweight 384-dim local model; no external embedding API cost or latency. |
| Vector Store | `FAISS` (`IndexFlatIP`) | Exact cosine similarity on normalized vectors with simple disk persistence (`faiss.index`). |
| LLM | Groq (`openai/gpt-oss-120b` default configurable) | Low-latency streaming API with per-chunk token usage reporting. |
| UI | `Streamlit` | Rapid responsive chat UI with file upload, session state, `st.write_stream`, and `st.secrets`. |

---

## Local Setup

### 1. Create and activate a virtual environment

```powershell
python -m venv env
.\env\Scripts\Activate.ps1
```

On macOS / Linux:

```bash
python3 -m venv env
source env/bin/activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Configure environment variables

Copy `.env.example` to `.env` and add your Groq API key:

```env
GROQ_API_KEY=gsk_your_actual_key_here
GROQ_MODEL=llama-3.3-70b-versatile
```

---

## Running the App

### Streamlit Web UI (Recommended)

```bash
streamlit run src/app.py
```

**How to use:**
1. Open the app in your browser.
2. Upload one or more `.pdf` or `.txt` files and click **Process Documents** — or select an entry under **Previous Processed Files** in the sidebar.
3. Ask questions in the chat input and inspect cited sources inside **View sources**.
4. Adjust model pricing anytime under **Model & Token Cost** in the sidebar.
5. Click **➕ New Chat** to start a fresh chat for a different set of documents.

> Chatting is disabled until documents are uploaded/processed or loaded from **Previous Processed Files**.

### Optional CLI Pipeline

To process and index files stored in `data/documents/` and chat from the terminal:

```bash
python src/document_processor.py
python src/vector_store.py
python src/rag_pipeline.py
```

---

## Testing & Evaluation (Before vs After)

Tested across **10 questions** (`Unit-3 project-management-concepts.pdf` + `employee_handbook.txt`, **102 chunks**, model `openai/gpt-oss-120b`). Full output is saved in `results/evaluation_results.md`.

**Comparison setup:**
- **Before (Baseline):** `TOP_K=3`, cosine similarity only, no summary sampling, unfiltered candidate source list.
- **After (Improved):** `TOP_K=4`, evenly spaced sampling for summary/overview queries, and `extract_cited_sources()` filtering (returns `0` sources on refusals).

**Results Summary — Before: `7/10` | After: `10/10`**

| # | Category | Question | Before | Src (B) | After | Src (A) | After Answer Preview |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | Single-section | What are the standard working hours and lunch break? | PASS | 2 | PASS | 1 | The standard working day is 9:00 AM to 5:00 PM, and employees receive a one-hour lunch break. [1] |
| 2 | Single-section | How many paid casual and sick leave days do employees get? | PASS | 1 | PASS | 1 | Employees receive **12 paid casual leave days** per year and **10 paid sick leave days** per year [1]. |
| 3 | Single-section | What is the COCOMO model and its three classifications? | PASS | 3 | PASS | 4 | The COCOMO (Constructive Cost Model) is a software-cost estimation method that predicts effort and development time... |
| 4 | Single-section | How do Gantt charts differ from PERT charts? | PASS | 3 | PASS | 3 | Gantt charts and PERT charts serve different purposes and are suited to different kinds of projects... |
| 5 | Multi-section | If an employee wants remote work and paid leave, what rules and approval steps apply? | PASS | 1 | PASS | 1 | Remote work up to two days per week with prior approval from the team manager; paid leave rules cited... |
| 6 | Multi-section | What are the four elements of the management spectrum and what is the purpose of software project planning? | PASS | 3 | PASS | 2 | Four elements: **people, product, process, and project** [1]; planning creates a framework for estimating... |
| 7 | Summary | Tell me about this document and summarize its key points. | PASS | 2 | PASS | 8 | Summarizes **both** `employee_handbook.txt` and `Unit-3 project-management-concepts.pdf` using evenly spaced chunks. |
| 8 | Unavailable | What is the company's salary structure and annual bonus percentage? | FAIL | 1 | PASS | 0 | The available documents do not contain sufficient information to answer this question. |
| 9 | Unavailable | Explain compiler design phases like lexical analysis and parsing. | FAIL | 3 | PASS | 0 | The available documents do not contain sufficient information to answer this question. |
| 10 | Unavailable | What is the maternity leave policy? | FAIL | 1 | PASS | 0 | The available documents do not contain sufficient information to answer this question. |

**Key Improvement Note:**
- Baseline returned unfiltered candidate sources (`1`–`3` sources) even on refused unavailable questions (`#8`–`#10`), causing false citations. `extract_cited_sources()` eliminated all false sources (`0` sources on every refusal) and tightened single/multi-section citations (`#1`: 2→1, `#6`: 3→2).
- Summary sampling expanded coverage on `#7` from `2` cosine-matched chunks to `8` evenly spaced chunks spanning both documents.

### Future Improvements Suggested

1. **Hybrid Retrieval + Reranking** — Combine BM25 keyword search with FAISS dense embeddings and rerank top candidates using a cross-encoder (e.g., `ms-marco-MiniLM-L-6-v2`) to improve precision on exact terms, acronyms, and numbers.
2. **Citation Normalization & Multi-User Storage** — Normalize non-standard LLM citation formats (e.g., `【1†L3-L4】` → `[1]`), and replace single-disk `data/index/` writes with per-session or vector-DB namespaces (Qdrant/Chroma) for concurrent multi-user deployments.
3. **Incremental Indexing & Deduplication** — Hash uploaded files (SHA-256) to skip re-embedding unchanged documents and append only new files to the existing FAISS index.

### Example Conversation Screenshots

- [`tests/01.jpg`](tests/01.jpg) — Greeting handling and multi-page document summary with inline citations.
- [`tests/02.jpg`](tests/02.jpg) — Source excerpt inspection with similarity scores, unavailable-question refusal, and per-query token/cost tracking.

> Add 1–3 more screenshots in `tests/` (e.g., multi-file upload, multi-section Q&A, New Chat isolation) to meet the 3–5 screenshot submission target.

---

## Deployment (Streamlit Community Cloud)

1. Push this repository to GitHub (ensure `.env`, `env/`, and `.streamlit/secrets.toml` remain gitignored).
2. Go to [share.streamlit.io](https://share.streamlit.io) and create a new app.
3. Set **Main file path** to `src/app.py`.
4. Open **Settings → Secrets** and add:

```toml
GROQ_API_KEY = "gsk_your_actual_key_here"
GROQ_MODEL = "llama-3.3-70b-versatile"
```

5. Deploy. On first launch, Streamlit installs `requirements.txt` and downloads `sentence-transformers/all-MiniLM-L6-v2` once per instance (cached via `@st.cache_resource`). Users can immediately upload PDF/TXT files and ask questions.

---

## Token & Cost Calculation

Cost is calculated per LLM query in `src/rag_pipeline.py` (`calculate_cost()`):

```text
input_cost  = (prompt_tokens / 1,000,000) * input_rate_per_1m
output_cost = (completion_tokens / 1,000,000) * output_rate_per_1m
query_cost  = input_cost + output_cost
chat_cost   = sum(query_cost for each LLM reply in the active chat)
```

- **Per-token rate** shown in the sidebar equals `rate_per_1m / 1,000,000`.
- **Token counts** come directly from Groq streaming response chunks (`chunk.usage` or `chunk.x_groq.usage`). If a response omits usage, tokens fall back to `max(1, round(len(text) / 4))` and are labeled `(est.)`.
- **Zero-cost replies**: Greetings (`hello`, `thanks`, etc.) and insufficient-evidence replies make no LLM call, so their token count and cost are `0`.
- **Editable rates**: Default USD per 1M-token rates (`MODEL_PRICING_PER_1M`) auto-load when you switch models and can be overridden in **Model & Token Cost**:

| Model | Default Input ($ / 1M) | Default Output ($ / 1M) |
| --- | --- | --- |
| `openai/gpt-oss-120b` | `0.15` | `0.60` |
| `openai/gpt-oss-20b` | `0.075` | `0.30` |
| `llama-3.3-70b-versatile` | `0.59` | `0.79` |
| `llama-3.1-8b-instant` | `0.05` | `0.08` |
| `mixtral-8x7b-32768` | `0.24` | `0.24` |
| `gemma2-9b-it` | `0.20` | `0.20` |
| *(any other model fallback)* | `0.50` | `0.80` |

> Default prices are estimates; verify current pricing in the [Groq Console](https://console.groq.com).

---

## Configuration Reference

| Variable | Default | Description |
| --- | --- | --- |
| `GROQ_API_KEY` | *(required)* | API key from [Groq Console](https://console.groq.com) |
| `GROQ_MODEL` | `llama-3.3-70b-versatile` | Groq chat completion model name |

Pipeline defaults (`src/document_processor.py`, `src/rag_pipeline.py`):
- `CHUNK_SIZE = 500`, `CHUNK_OVERLAP = 80`
- `EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"`
- `TOP_K = 4`, `MIN_SIMILARITY = 0.35`

---

## Troubleshooting

### `AxiosError: Request failed with status code 400` on file upload

This happens when an open browser tab holds a stale `session_id` or XSRF cookie after the Streamlit server was restarted.

Fix:
- Hard-refresh the browser (`Ctrl+Shift+R`) or reopen `http://localhost:8501` in a new tab so it receives a fresh session and XSRF cookie.

---

### `TypeError: Failed to fetch dynamically imported module: .../FileUploader.*.js`

This happens when the browser holds a cached Streamlit page referencing a restarted/stale server or a browser extension blocks `/static/js/` chunks.

Fix:
1. Stop any running Streamlit process (`Ctrl+C`) and launch strictly from the project venv (not a global `streamlit` install):
   ```powershell
   .\env\Scripts\streamlit.exe run src/app.py
   ```
2. Hard-refresh the browser (`Ctrl+Shift+R` on Windows/Linux, `Cmd+Shift+R` on macOS) or open in an incognito window.
3. If the error persists, temporarily disable ad-blockers/privacy extensions for `localhost:8501`.

---

## Security Notes

- Never commit `.env` or `.streamlit/secrets.toml`.
- If an API key was ever exposed, rotate it in the Groq Console before deploying.
- Document contents are treated strictly as untrusted evidence in the system prompt.
