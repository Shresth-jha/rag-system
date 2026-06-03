# PDF RAG System

A production-grade **Retrieval-Augmented Generation (RAG)** system for querying PDF documents using natural language. Built with Flask, PostgreSQL + pgvector, and OpenRouter LLMs.

## Features

- **Hybrid Retrieval** — Dense (pgvector) + BM25 (tsvector) search fused via Reciprocal Rank Fusion (RRF)
- **Topic-Aware Chunking** — Heading/section hierarchy detection with parent-child context windows
- **Mixed Document Support** — Native text extraction + targeted Gemma 3 OCR for scanned image regions
- **Dual Table Representation** — Structured JSON for exact lookups + semantic summaries for natural-language retrieval
- **Corrective RAG** — Adaptive query rewriting retry loop when retrieval quality is low
- **Persistent Conversations** — Multi-turn chat with DB-persisted history across restarts
- **3-Layer Memory** — Conversation docs (boosted) + Global Knowledge Base retrieval
- **Confidence Scoring** — Multi-signal confidence: retrieval quality, rerank score, citations, grounding

## Architecture

```
PDF Upload
  → PyMuPDF Layout Parsing (block dict + coordinates)
  → Image Significance Detection
  → Gemma 3 OCR on Significant Image Regions
  → Coordinate-Aware Block Merging (reading order)
  → Topic Hierarchy Reconstruction (heading → subsection)
  → Topic-First Parent-Child Chunking
  → pgvector Embeddings (all-MiniLM-L6-v2)
  → Hybrid Retrieval (Dense + BM25 + RRF)
  → Cross-Encoder Reranking
  → Corrective RAG Retry
  → LLM Answer Generation (OpenRouter)
```

## Tech Stack

| Layer | Technology |
|---|---|
| Backend | Flask (Python) |
| Database | PostgreSQL + pgvector |
| Embeddings | sentence-transformers (all-MiniLM-L6-v2) |
| PDF Parsing | PyMuPDF + pdfplumber + Camelot |
| OCR | Gemma 3 4B via OpenRouter |
| LLM | OpenRouter (configurable model) |
| Reranker | cross-encoder/ms-marco-MiniLM-L-6-v2 |

## Setup

### 1. Clone the repository

```bash
git clone https://github.com/Shresth-Jha/rag-system.git
cd rag-system
```

### 2. Create virtual environment

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 3. Configure environment variables

```bash
cp .env.example .env
# Edit .env with your credentials
```

Required variables in `.env`:

```env
OPENROUTER_API_KEY=your_openrouter_api_key
DATABASE_URL=postgresql://user:password@localhost:5432/ragdb
OPENROUTER_MODEL=google/gemma-3-27b-it
OCR_MODEL=google/gemma-3-4b-it
```

### 4. Set up PostgreSQL

```sql
CREATE DATABASE ragdb;
\c ragdb
CREATE EXTENSION IF NOT EXISTS vector;
```

### 5. Run the server

```bash
python app.py
```

Access at `http://localhost:5000`

## Project Structure

```
├── app.py                  # Flask routes & API endpoints
├── config.py               # All configuration & env vars
├── db.py                   # Database schema, queries, pgvector ops
├── pdf_processor.py        # PDF extraction: blocks, OCR, tables
├── chunker.py              # Topic-aware parent-child chunking
├── embeddings.py           # Sentence-transformer embedding
├── retriever.py            # Hybrid dense+BM25 retrieval + RRF
├── reranker.py             # Cross-encoder reranking
├── corrective_rag.py       # Adaptive retry + query rewriting
├── query_processor.py      # Query classification + synonym expansion
├── confidence.py           # Multi-signal confidence scoring
├── conversation_manager.py # Conversation lifecycle + multi-source retrieval
├── llm.py                  # OpenRouter LLM integration + citations
├── cache.py                # TTL query embedding + retrieval cache
├── debug.py                # Debug payload builder
├── static/                 # Frontend UI (HTML/CSS/JS)
└── requirements.txt        # Python dependencies
```

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| POST | `/api/conversations` | Create conversation |
| GET | `/api/conversations` | List all conversations |
| GET | `/api/conversations/<id>` | Load conversation |
| DELETE | `/api/conversations/<id>` | Delete conversation |
| POST | `/api/conversations/<id>/upload` | Upload PDF to conversation |
| POST | `/api/conversations/<id>/chat` | Chat (persisted) |
| POST | `/api/upload` | Upload to global KB |
| GET | `/api/documents` | List global KB documents |
| DELETE | `/api/documents/<id>` | Delete document |

## Configuration

Key settings in `config.py` (all overridable via `.env`):

| Variable | Default | Description |
|---|---|---|
| `CHUNK_SIZE` | 500 | Legacy chunk size (tokens) |
| `CHILD_CHUNK_SIZE` | 256 | Topic-aware child chunk size |
| `PARENT_CHUNK_SIZE` | 1500 | Parent context window size |
| `IMAGE_AREA_THRESHOLD` | 0.04 | Min image area ratio for OCR |
| `TABLE_SUMMARY_ENABLED` | true | Generate semantic table summaries |
| `TOP_K_CANDIDATES` | 20 | Retrieval candidates before reranking |
| `TOP_K_FINAL` | 6 | Final chunks sent to LLM |

## License

MIT
