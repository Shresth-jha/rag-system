# PDF RAG System — Complete Documentation (Part 1)
# Architecture, Models, Libraries & Data Flow

---

## Table of Contents (Part 1)
1. [System Overview](#1-system-overview)
2. [AI Models Used](#2-ai-models-used)
3. [Python Libraries & Their Roles](#3-python-libraries--their-roles)
4. [Database Architecture](#4-database-architecture)
5. [File-by-File Breakdown: Ingestion Pipeline](#5-file-by-file-breakdown-ingestion-pipeline)
6. [End-to-End Data Flow: Upload](#6-end-to-end-data-flow-upload)

---

## 1. System Overview

This is a **Retrieval-Augmented Generation (RAG)** chatbot that lets users upload PDF documents and ask questions about them. The system extracts text and tables from PDFs, chunks them intelligently, creates semantic embeddings, stores everything in PostgreSQL with pgvector, and uses a hybrid retrieval pipeline (dense + BM25) with reranking and corrective logic to produce grounded, cited answers.

### High-Level Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                        FRONTEND (Browser)                       │
│  index.html + app.js + style.css                                │
│  Upload PDF → Select Document → Ask Questions → View Answers    │
└──────────────────────────────┬──────────────────────────────────┘
                               │ HTTP (REST API)
┌──────────────────────────────▼──────────────────────────────────┐
│                     FLASK APP (app.py)                           │
│  Orchestrates the full pipeline for upload and chat              │
├─────────────────────────────────────────────────────────────────┤
│                                                                  │
│  INGESTION PIPELINE              QUERY PIPELINE                  │
│  ┌──────────────┐                ┌──────────────────┐            │
│  │pdf_processor │                │ query_processor   │            │
│  │  (extract)   │                │ (classify/expand) │            │
│  └──────┬───────┘                └────────┬─────────┘            │
│  ┌──────▼───────┐                ┌────────▼─────────┐            │
│  │  chunker     │                │   cache.py        │            │
│  │  (split)     │                │ (TTL memory cache)│            │
│  └──────┬───────┘                └────────┬─────────┘            │
│  ┌──────▼───────┐                ┌────────▼─────────┐            │
│  │  embeddings  │                │   retriever       │            │
│  │  (vectorize) │                │ (dense+BM25+RRF)  │            │
│  └──────┬───────┘                └────────┬─────────┘            │
│  ┌──────▼───────┐                ┌────────▼─────────┐            │
│  │    db.py     │                │   reranker        │            │
│  │  (store)     │                │ (cross-encoder)   │            │
│  └──────────────┘                └────────┬─────────┘            │
│                                  ┌────────▼─────────┐            │
│                                  │ corrective_rag    │            │
│                                  │ (quality + retry) │            │
│                                  └────────┬─────────┘            │
│                                  ┌────────▼─────────┐            │
│                                  │     llm.py       │            │
│                                  │ (generate answer) │            │
│                                  └────────┬─────────┘            │
│                                  ┌────────▼─────────┐            │
│                                  │  confidence.py   │            │
│                                  │ (score quality)   │            │
│                                  └──────────────────┘            │
└─────────────────────────────────────────────────────────────────┘
                               │
              ┌────────────────▼────────────────┐
              │   PostgreSQL + pgvector          │
              │   Tables: documents, chunks,     │
              │           ocr_cache              │
              │   Indexes: GIN, HNSW, B-tree     │
              └─────────────────────────────────┘
```

---

## 2. AI Models Used

This system uses **3 AI models**, each serving a different purpose:

### Model 1: `all-MiniLM-L6-v2` (Embedding Model)

| Property | Value |
|---|---|
| **Purpose** | Convert text chunks into 384-dimensional dense vectors |
| **Provider** | HuggingFace / sentence-transformers |
| **Runs** | Locally on CPU (no API needed) |
| **Architecture** | 6-layer MiniLM (distilled from BERT) |
| **Output** | 384-float vector per text input |
| **Size** | ~80 MB |
| **Used in** | `embeddings.py` |

**What it does**: Takes any piece of text (a chunk from a PDF, or a user's question) and converts it into a list of 384 numbers (a "vector"). Texts with similar meaning produce vectors that are close together in vector space. This enables **semantic search** — finding relevant chunks even when the exact words don't match.

**How it works internally**: The model tokenizes the input text into subword tokens, passes them through 6 transformer layers, and produces a contextual embedding for each token. It then mean-pools all token embeddings into a single 384-dim vector and L2-normalizes it. This normalized vector can be compared using cosine similarity.

**Example**:
```
"The company's revenue grew by 15%"  →  [0.043, 0.096, -0.002, 0.078, ...]  (384 floats)
"Sales increased significantly"       →  [0.041, 0.089, -0.005, 0.081, ...]  (very similar vector!)
"The sky is blue"                     →  [0.112, -0.034, 0.056, -0.023, ...] (very different vector)
```

### Model 2: `cross-encoder/ms-marco-MiniLM-L-6-v2` (Reranker Model)

| Property | Value |
|---|---|
| **Purpose** | Score the relevance of a (query, chunk) pair |
| **Provider** | HuggingFace / sentence-transformers CrossEncoder |
| **Runs** | Locally on CPU |
| **Architecture** | 6-layer MiniLM cross-encoder |
| **Output** | Single relevance score (float) |
| **Size** | ~90 MB |
| **Used in** | `reranker.py` |

**What it does**: Takes a query and a chunk **together** as a single input and outputs a relevance score. Unlike the embedding model (which encodes query and chunk separately), a cross-encoder sees both simultaneously, enabling much deeper semantic matching.

**Why it's needed**: Embedding-based retrieval (Model 1) is fast but approximate. The cross-encoder is slower but significantly more accurate. So we use a two-stage approach:
1. **Stage 1** (fast): Embedding model retrieves 20 candidate chunks
2. **Stage 2** (accurate): Cross-encoder reranks them and keeps the best 8

**Example**:
```
("What is the revenue?", "Revenue was $10M in 2024")  →  score: 7.2  (highly relevant)
("What is the revenue?", "The CEO joined in 2019")    →  score: -3.5 (not relevant)
("What is the revenue?", "The sky is blue")            →  score: -10.8 (completely irrelevant)
```

### Model 3: `google/gemma-4-31b-it` (LLM via OpenRouter)

| Property | Value |
|---|---|
| **Purpose** | Generate natural language answers from retrieved context |
| **Provider** | OpenRouter API (cloud) |
| **Runs** | Remotely via API |
| **Architecture** | 31B parameter Gemma instruction-tuned model |
| **Used in** | `llm.py`, `query_processor.py` (for query rewriting) |

**What it does**: Receives the user's question + retrieved context chunks and generates a grounded, cited answer. Also used by `query_processor.py` to rewrite vague queries into more specific, search-friendly versions.

**How it's called**: Via the OpenRouter REST API (`https://openrouter.ai/api/v1/chat/completions`), which provides a unified OpenAI-compatible interface to many LLMs. We send a system prompt (with citation rules) + user message (with context + question) and receive a generated answer.

---

## 3. Python Libraries & Their Roles

### Core Application
| Library | Purpose | Used In |
|---|---|---|
| `flask` | Web framework — serves API endpoints and static files | `app.py` |
| `flask-cors` | Enables Cross-Origin Resource Sharing for the API | `app.py` |
| `python-dotenv` | Loads environment variables from `.env` file | `config.py` |
| `requests` | Makes HTTP calls to OpenRouter API | `llm.py`, `query_processor.py`, `reranker.py` |

### PDF Extraction
| Library | Purpose | Used In |
|---|---|---|
| `PyMuPDF` (fitz) | Primary PDF text extraction — fast, accurate text blocks | `pdf_processor.py` |
| `pdfplumber` | Table detection and extraction from PDFs | `pdf_processor.py` |
| `camelot-py` | Fallback table extraction for lattice-style tables | `pdf_processor.py` |
| `easyocr` | OCR for scanned/image-based PDFs | `pdf_processor.py` |
| `img2table` | Table detection in scanned images | `pdf_processor.py` |

### AI & Machine Learning
| Library | Purpose | Used In |
|---|---|---|
| `sentence-transformers` | Loads and runs both embedding and cross-encoder models | `embeddings.py`, `reranker.py` |
| `torch` (PyTorch) | Backend for sentence-transformers neural network inference | Implicit dependency |
| `numpy` | Numerical operations for embedding vectors | `embeddings.py` |

### Database
| Library | Purpose | Used In |
|---|---|---|
| `psycopg2-binary` | PostgreSQL database driver with connection pooling | `db.py` |
| `pgvector` | Python support for the pgvector PostgreSQL extension | `db.py` (schema) |
| `supabase` | Supabase client (legacy, connection via psycopg2 now) | Available but not actively used |

---

## 4. Database Architecture

The system uses **PostgreSQL** (hosted on Supabase) with the **pgvector** extension for vector similarity search.

### Schema

```sql
-- Extension for vector operations
CREATE EXTENSION IF NOT EXISTS vector;

-- Stores uploaded document metadata
CREATE TABLE documents (
    id                SERIAL PRIMARY KEY,
    filename          TEXT NOT NULL,
    uploaded_at       TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    file_size         INTEGER,
    page_count        INTEGER,
    file_hash         TEXT DEFAULT '',      -- Used for idempotent ingestion
    processing_status TEXT DEFAULT 'pending'-- 'pending', 'processed', 'failed'
);

-- Stores chunked content with embeddings
CREATE TABLE chunks (
    id                SERIAL PRIMARY KEY,
    document_id       INTEGER REFERENCES documents(id) ON DELETE CASCADE,
    content           TEXT NOT NULL,          -- The actual chunk text
    chunk_type        TEXT DEFAULT 'text',    -- 'text' or 'table'
    page_number       INTEGER,               -- Source page in PDF
    chunk_index       INTEGER,               -- Order within document
    metadata          JSONB DEFAULT '{}',    -- Headers, row counts, etc.
    section_title     TEXT DEFAULT '',        -- Detected section heading
    parent_content    TEXT DEFAULT '',        -- Broader context window
    content_hash      TEXT DEFAULT '',        -- SHA-256 for dedup / change tracking
    embedding_model   TEXT DEFAULT '',        -- Tracks which model made the vector
    embedding_status  TEXT DEFAULT 'pending', -- 'pending', 'embedded', 'failed'
    table_json        JSONB DEFAULT NULL,     -- Structured table data (if table chunk)
    ocr_source        BOOLEAN DEFAULT FALSE,  -- True if chunk came from OCR
    embedding         vector(384),           -- Dense vector from MiniLM
    search_vector     TSVECTOR GENERATED ALWAYS AS (
        to_tsvector('english', content)    -- Auto-generated for BM25
    ) STORED
);

-- Caches OCR extraction results per page to avoid re-running slow OCR models
CREATE TABLE ocr_cache (
    id          SERIAL PRIMARY KEY,
    document_id INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    page_number INTEGER NOT NULL,
    ocr_text    TEXT DEFAULT '',
    ocr_tables  JSONB DEFAULT '[]',
    created_at  TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    UNIQUE(document_id, page_number)
);
```

### Indexes (6 total)

| Index | Type | Purpose |
|---|---|---|
| `idx_chunks_document` | B-tree on `document_id` | Fast lookup of chunks by document |
| `idx_chunks_type` | B-tree on `(document_id, chunk_type)` | Filter by text vs table |
| `idx_chunks_search` | GIN on `search_vector` | Fast full-text search (BM25) |
| `idx_chunks_embedding` | HNSW on `embedding` | Fast approximate nearest neighbor vector search |
| `idx_chunks_content_hash` | B-tree on `content_hash` | Deduplication tracking |
| `idx_chunks_type_filter` | B-tree (partial) on `chunk_type='table'` | Fast table-only retrieval |

### How the Two Search Methods Work

**BM25 (Full-Text Search)**: PostgreSQL's built-in `tsvector` / `tsquery` system. The `search_vector` column is auto-generated from `content` and tokenizes the text into stems (e.g., "running" → "run"). When you search, PostgreSQL uses the GIN index to find matching documents and ranks them using `ts_rank()`.

**Dense Vector Search (pgvector)**: The `embedding` column stores a 384-dim vector. When you search, pgvector uses the HNSW index to find the closest vectors by cosine distance (`<=>` operator). The HNSW (Hierarchical Navigable Small World) index is an approximate nearest-neighbor algorithm that trades a tiny bit of accuracy for massive speed improvements.

---

## 5. File-by-File Breakdown: Ingestion Pipeline

### `config.py` — Central Configuration

**What**: Loads all configuration from the `.env` file and provides typed constants used across the codebase.

**Key constants**:
- `OPENROUTER_API_KEY` / `OPENROUTER_MODEL` — LLM API credentials
- `DATABASE_URL` — PostgreSQL connection string
- `EMBEDDING_MODEL` / `EMBEDDING_DIM` — Which model to use and its output dimension
- `CHUNK_SIZE=500` / `CHUNK_OVERLAP=50` / `PARENT_CHUNK_SIZE=1500` — Chunking parameters
- `TOP_K_CANDIDATES=20` / `TOP_K_FINAL=8` — Retrieval pool vs final count
- `DENSE_WEIGHT=0.6` / `BM25_WEIGHT=0.4` — Hybrid search balance
- `RERANK_ENABLED=true` / `RERANK_METHOD=cross-encoder` — Reranking config
- `CORRECTIVE_RAG_ENABLED=true` / `CONFIDENCE_THRESHOLD_LOW=0.35` — Corrective RAG config

---

### `pdf_processor.py` — PDF Content Extraction

**What**: Extracts raw text and tables from uploaded PDF files.

**How it works**:
1. Opens the PDF with **PyMuPDF** (`fitz`) and iterates page by page
2. For each page, extracts text blocks using `page.get_text("blocks")` — this returns positioned text regions
3. Cleans extracted text (removes excessive whitespace, fixes encoding issues)
4. Uses **pdfplumber** to detect and extract tables — converts each table to a Markdown string preserving headers and rows
5. If pdfplumber finds no tables, falls back to **Camelot** (if installed) for lattice-style tables
6. If a page has no extractable text (scanned PDF), falls back to **EasyOCR** for optical character recognition

**Output format** (returned to `app.py`):
```python
{
    "page_count": 11,
    "pages": [
        {
            "page_number": 1,
            "text": "This is the extracted text...",
            "is_scanned": False,
            "tables": [
                {
                    "markdown": "| Header1 | Header2 |\n|---|---|\n| val1 | val2 |",
                    "headers": ["Header1", "Header2"],
                    "row_count": 5,
                    "col_count": 2,
                    "json_rows": [{"Header1": "val1", "Header2": "val2"}]  # Structured data
                }
            ]
        },
        ...
    ],
    "ocr_pages": []  # List of pages that were freshly OCR'd (for caching)
}
```

---

### `chunker.py` — Structure-Aware Chunking

**What**: Splits extracted text into retrieval-ready chunks that respect document structure. It assigns hashes and metadata for idempotent ingestion.

**The Problem it Solves**: Naive chunking (split every N tokens) breaks in the middle of sentences, headings, or lists, creating chunks that lose context. Structure-aware chunking ensures each chunk is a semantically coherent unit.

**How it works — 4 steps**:

**Step 1: Structural Block Detection** (`_split_into_structural_blocks`)
- Scans the text line-by-line looking for structural markers:
  - Markdown headings (`# Title`, `## Subtitle`)
  - Numbered sections (`1.2 Introduction`)
  - ALL-CAPS titles (`FINANCIAL OVERVIEW`)
- Groups lines into blocks, splitting at structural boundaries
- Each block gets a `section_title` and `type` (heading/list/text)

**Step 2: Size-Bounded Chunking** (`_split_text_into_chunks`)
- Takes structural blocks and groups them into chunks of ~500 tokens
- If a block exceeds the limit, splits it at sentence boundaries (`.!?`)
- Maintains overlap: the last block of a chunk is repeated at the start of the next (50 tokens)
- Tables are kept whole (never split a table across chunks)

**Step 3: Parent-Child Building** (`_build_parent_chunks`)
- Groups consecutive child chunks (500 tokens each) into larger parent chunks (~1500 tokens)
- Each child chunk gets a `parent_content` field containing the parent's full text
- During generation, the LLM receives the parent content, giving it broader context

**Step 4: Metadata & Hashing Attachment** (`create_chunks`)
- Generates a `content_hash` (SHA-256) for each chunk
- Assigns `document_id`, `page_number`, `chunk_index`, `chunk_type`
- Sets `ocr_source` based on the page's `is_scanned` flag
- Tables get extra metadata: `table_json` (structured dictionary) and formatted column annotations
- Returns a list of chunk dicts ready for `db.insert_chunks()`

---

### `embeddings.py` — Semantic Embedding Provider

**What**: Converts text strings into 384-dimensional vectors using a local neural network.

**How it works**:

1. **Lazy Loading**: The model is loaded only on first use (`_get_model()`). Once loaded, it's cached as a module-level singleton (`_model`). This avoids loading the 80MB model at startup if it's never needed.

2. **Three encoding functions**:
   - `embed_text(text)` — Embed a single document chunk. For BGE models, prepends `"Represent this sentence for retrieval: "`.
   - `embed_query(query)` — Embed a user query. For BGE models, uses a different prefix: `"Represent this sentence for retrieving relevant passages: "`.
   - `embed_batch(texts, batch_size=32)` — Embed multiple texts efficiently in batches of 32. Used during upload to vectorize all chunks at once.

3. **Normalization**: All embeddings are L2-normalized (`normalize_embeddings=True`), which means cosine similarity becomes equivalent to dot product, enabling efficient comparison.

---

### `db.py` — Database Layer

**What**: Manages all PostgreSQL interactions — connection pooling, schema, CRUD, and both search methods.

**Key functions**:
- `init_db()` — Creates tables, enables pgvector extension, creates indexes
- `migrate_db()` — Adds new columns to existing tables (idempotent, safe to rerun)
- `insert_document()` / `insert_chunks()` — Store document and chunk records
- `search_chunks(doc_id, query, top_k)` — BM25 full-text search
- `vector_search(doc_id, query_embedding, top_k)` — Dense vector search using pgvector
- `table_search(doc_id, query, top_k)` — Table-priority BM25 search
- `batch_update_embeddings()` — Write embedding vectors for multiple chunks and tracks `embedding_model`
- `get_document_by_hash(file_hash)` — Fast-path check for existing identical documents
- `get_cached_ocr()` / `store_ocr_cache()` — Persistent storage for OCR text results

---

## 6. End-to-End Data Flow: Upload

When a user uploads a PDF, here's exactly what happens:

```
User drops PDF in browser
        │
        ▼
POST /api/upload (app.py)
        │
        ├─ Validate: file type (.pdf), size (< 3MB), not empty
        ├─ Compute file_hash (SHA-256)
        ├─ get_document_by_hash() → If found, return existing (Idempotency)
        ├─ Save to disk: uploads/filename.pdf
        │
        ▼
process_pdf(filepath)  ← pdf_processor.py
        │
        ├─ PyMuPDF: Extract text blocks per page
        ├─ pdfplumber: Detect and extract tables → Markdown + JSON
        ├─ Check if scanned → if yes, check ocr_cache table
        ├─ (Fallback: EasyOCR if cache misses → yield ocr_pages for caching)
        │
        ▼
insert_document(filename, file_hash)  ← db.py
        │  Returns: doc_id (e.g., 5)
        ▼
create_chunks(doc_id, processed_pdf)  ← chunker.py
        │
        ├─ Split text into structural blocks
        ├─ Compute content_hash for every chunk
        ├─ Attach table_json and ocr_source
        │
        ▼
insert_chunks(chunks)  ← db.py
        │  Stores all chunks in PostgreSQL
        ▼
_embed_chunks(doc_id)  ← app.py
        │
        ├─ get_chunks_without_embeddings(doc_id)  ← db.py
        ├─ embed_batch(texts)  ← embeddings.py
        │      └─ MiniLM model encodes all chunk texts → 384-dim vectors
        ├─ batch_update_embeddings(ids, vectors, model_name)  ← db.py
        │
        ▼
Return JSON response:
{
    "document": {
        "id": 5,
        "filename": "report.pdf",
        "page_count": 11,
        "text_chunks": 35,
        "table_chunks": 5,
        ...
    }
}
```

> **See Part 2** for the complete Query Pipeline documentation (query processing, retrieval, reranking, corrective RAG, generation, confidence scoring, and the frontend).
