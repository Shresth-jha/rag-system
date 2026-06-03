# PDF RAG System — Complete Documentation (Part 2)
# Query Pipeline, Generation, Scoring, Frontend & Configuration

---

## Table of Contents (Part 2)
7. [File-by-File Breakdown: Query Pipeline](#7-file-by-file-breakdown-query-pipeline)
8. [End-to-End Data Flow: Chat Query](#8-end-to-end-data-flow-chat-query)
9. [Frontend Architecture](#9-frontend-architecture)
10. [Configuration Reference](#10-configuration-reference)
11. [Key Design Decisions](#11-key-design-decisions)

---

## 7. File-by-File Breakdown: Query Pipeline

### `query_processor.py` — Pre-Retrieval Query Enhancement

**What**: Transforms raw user queries into retrieval-optimized forms before searching.

**Three capabilities**:

#### 7.1 Query Classification (`classify_query`)
Uses regex pattern matching to categorize every query into one of 5 types:

| Type | Pattern Examples | Impact |
|---|---|---|
| `factual` | "What is the revenue?", "Who is the CEO?" | Skip rewriting (already specific) |
| `summary` | "Summarize this", "What is this about?" | Trigger rewriting to make specific |
| `table_lookup` | "How much was spent?", "List all values" | Prioritize table chunks in retrieval |
| `comparison` | "Compare A vs B", "What's the difference?" | Expand to cover both items |
| `general` | Anything else | Trigger rewriting |

**How classification works**: Each query type has a list of regex patterns. The function tests the query against each pattern list in order (summary → table_lookup → comparison → factual → general). First match wins.

#### 7.2 Query Rewriting (`rewrite_query`)
Sends vague queries to the LLM (Gemma via OpenRouter) with a system prompt instructing it to make the query more search-friendly.

**Example transformations**:
```
"What happened?"     →  "What are the key events described in the document?"
"Tell me about revenue" →  "What is the total revenue, revenue breakdown, and trends?"
"Any risks?"         →  "What are the identified risks and risk mitigation strategies?"
```

**Safety guards**:
- Skipped if query is already specific (factual + 8+ words)
- Falls back to original query if LLM call fails
- Sanity checks rewritten length (5-500 chars) and rejects if starts with "I "
- Timeout: 10 seconds

#### 7.3 Query Expansion (`expand_query`)
Appends synonyms from a static dictionary to improve BM25 recall:

```python
SYNONYM_MAP = {
    "revenue": ["income", "sales", "earnings", "turnover"],
    "profit": ["net income", "earnings", "gain", "surplus"],
    "cost": ["expense", "expenditure", "spending", "outlay"],
    # ... 18 domain terms total
}
```

**Example**: `"What is the revenue?"` → `"What is the revenue? (income, sales)"`

#### 7.4 Full Pipeline (`process_query`)
Combines classification and expansion and returns:
```python
{
    "original": "Any risks?",
    "rewritten": "Any risks?",  # Unchanged in v2 for latency (LLM rewrite moved to corrective_rag)
    "expanded": "Any risks? (threat, vulnerability)",
    "query_type": "general",
    "search_queries": [<expanded>, <original>]  # deduplicated
}
```

> **Performance Note**: In v2, `process_query()` strictly avoids LLM calls. It runs in ~0ms (down from 1-2s). Query rewriting is now deferred to the corrective retry loop.

---

### `cache.py` — In-Memory TTL Cache (v2)

**What**: Accelerates repeated and similar queries by caching outputs.

- **Query Embeddings**: Caches the 384-dim vector for identical queries (case-insensitive) to skip re-encoding (saves ~100ms). TTL is 10 minutes.
- **Retrieval Results**: Caches the final list of chunks for a specific `(document_id, query)` pair to skip the entire retrieve+rerank pipeline (saves up to 2 seconds). TTL is 5 minutes.
- **Eviction**: Uses LRU with maximum sizes configured by `QUERY_CACHE_SIZE`.

---

### `retriever.py` — Hybrid Retrieval (Dense + BM25)

**What**: The core search engine. Finds the most relevant chunks for a given query using two complementary search methods, then fuses them.

#### 7.5 Dense Retrieval (Semantic Search)
```python
query_embedding = embed_query(query)          # → 384-dim vector
dense_results = vector_search(doc_id, query_embedding, top_k=20)
```
- Encodes the query into a vector using the MiniLM model
- Searches PostgreSQL using pgvector's cosine distance operator (`<=>`)
- Returns chunks ordered by semantic similarity
- **Strength**: Finds semantically similar content even with different words
- **Weakness**: Can retrieve tangentially related content

#### 7.6 BM25 Retrieval (Keyword Search)
```python
bm25_results = search_chunks(doc_id, query, top_k=20)
```
- Uses PostgreSQL's built-in full-text search (`tsvector` / `tsquery`)
- `websearch_to_tsquery` parses the query into searchable tokens
- `ts_rank` scores documents by term frequency and inverse document frequency
- **Strength**: Precise keyword matching, great for specific terms/names
- **Weakness**: Misses paraphrases and synonyms

#### 7.7 Table-Priority Retrieval (v2)
If the query type is `table_lookup`, the retriever fetches results exclusively from table chunks in parallel, boosting them in the final merged results to ensure data precision.

#### 7.8 Reciprocal Rank Fusion (RRF)
When both methods return results, RRF combines them:

```
RRF_score(chunk) = Σ  1 / (k + rank_i(chunk))
```

Where `k=60` (standard constant) and `rank_i` is the chunk's position in the i-th ranked list.

**Why RRF works**: A chunk that appears at rank 2 in dense and rank 5 in BM25 gets a higher combined score than one at rank 1 in dense but absent from BM25. This rewards chunks that are relevant by BOTH methods.

#### 7.9 Fallback Chain
If both searches return nothing, the retriever has fallbacks:
1. **Keyword fallback**: Counts how many query words appear in each chunk (simple word overlap)
2. **Broad query fallback**: For queries like "summarize this", returns the first N chunks of the document
3. **Final fallback**: Returns the first N chunks regardless (ensures the LLM always has some context)

#### 7.10 Context Formatting (`format_context`)
Formats retrieved chunks into a citation-ready string.
For tables, it appends the exact JSON structured data to improve LLM accuracy:
```
[Source 1 — TEXT — Page 3 — Section: "Financial Overview" — report.pdf — Chunk #5]
Revenue grew by 15% year-over-year, reaching $10M in total...

---

[Source 2 — TABLE — Page 7 — report.pdf — Chunk #12]
[TABLE on page 7]
| Year | Revenue | Growth |
|------|---------|--------|
| 2024 | $10M    | 15%    |
[END TABLE]

[STRUCTURED DATA (JSON)]:
[
  { "Year": "2024", "Revenue": "$10M", "Growth": "15%" }
]
```

This format lets the LLM cite sources as `[1]`, `[2]`, etc. and accurately extract numerical data from JSON rather than parsing markdown.


### `reranker.py` — Post-Retrieval Reranking

**What**: Takes the 12-20 candidate chunks from retrieval and re-scores them using a more accurate model, returning only the top 8.

#### 7.11 Cross-Encoder Method (Default)
```python
pairs = [(query, chunk["content"][:512]) for chunk in chunks]
scores = cross_encoder.predict(pairs)  # → array of float scores
```

**Why it's more accurate than embeddings**: The embedding model encodes query and document independently — they never "see" each other. The cross-encoder takes both as a single input, allowing full attention between query tokens and document tokens.

#### 7.12 LLM-Based Fallback
If the cross-encoder can't load, falls back to asking the LLM to score each chunk's relevance on a 0-10 scale.

---

### `corrective_rag.py` — Quality Check & Conditional Logic

**What**: Evaluates retrieval quality, skips reranking when possible (v2), and retries with a rewritten query if results are weak.

#### 7.13 Conditional Reranking (Fast Path)
Before running the expensive cross-encoder, it checks the dense embedding scores of the top 3 chunks.
If the query is `"factual"` or `"table_lookup"` AND all top 3 scores are > 0.7 (`DENSE_SCORE_SKIP_RERANK`), it skips the cross-encoder entirely, saving ~1.5 seconds per query.

#### 7.14 Quality Scoring (`_score_retrieval_quality`)
After retrieval + reranking, scores the overall quality:
```python
quality = 0.6 * best_chunk_score + 0.4 * avg_chunk_score
```
Normalized to [0, 1]. If `quality < 0.35`, the system considers retrieval weak.

#### 7.15 Corrective Loop (with deferred LLM Rewrite)
```
1. Retrieve + (Conditionally) Rerank → score quality
2. If quality < 0.35:
   a. rewrite_query() via LLM (deferred to here in v2)
   b. Re-retrieve + Re-rerank with rewritten query
   c. Compare quality: keep whichever is better
```

---

### `llm.py` — LLM Answer Generation

**What**: Sends the formatted context + query to the Gemma LLM via OpenRouter and processes the response.

#### 7.16 System Prompt Engineering
The system prompt enforces rules, including 5 table-specific disciplines:
1. Answer ONLY from provided context (no external knowledge)
2. ALWAYS cite using `[1]`, `[2]`, etc.
3. Use JSON structured data for exact values instead of parsing markdown
4. Match column headers precisely (do not guess)
5. Extract exact numbers (no approximation)
6. Locate rows before reading columns
7. Attribute values to specific tables
8. Note conflicting information with sources

#### 7.17 Citation Extraction (`_extract_citations`)
After the LLM generates its response, parses out all `[N]` references:
```python
re.findall(r'\[(\d+)\]', answer)  # → [1, 2, 3, 5]
```
Validates that each cited index actually exists in the provided chunks.

#### 7.16 Grounding Validation
Determines if the answer is properly grounded:
```python
grounded = len(citations) > 0 and not is_insufficient
```
An answer is grounded if it cites at least one source AND doesn't contain "insufficient evidence".

#### 7.17 Source List Building (`_build_source_list`)
Converts cited indices into structured source objects:
```python
{"index": 1, "filename": "report.pdf", "page": 3, "section": "Revenue",
 "chunk_type": "text", "preview": "Revenue grew by 15%..."}
```

---

### `confidence.py` — Multi-Signal Confidence Estimation

**What**: Combines 4 independent signals into a single confidence score.

#### 7.20 The Four Signals

| Signal | Weight | How It's Computed |
|---|---|---|
| **Retrieval Quality** | 25% | From corrective RAG's quality score [0-1] |
| **Reranker Score** | 30% | Average of top-3 cross-encoder scores, normalized to [0-1] |
| **Citation Coverage** | 25% | Ratio of cited sources to total sources provided |
| **Grounding Strength** | 20% | 0.9 if grounded, 0.2 if not |

**Weighted formula**:
```
score = 0.25 × retrieval + 0.30 × rerank + 0.25 × citation + 0.20 × grounding
```

**Level thresholds**:
- `score >= 0.75` → **High** confidence
- `0.35 <= score < 0.75` → **Medium** confidence
- `score < 0.35` → **Low** confidence

**Example**: Factual query with good retrieval:
```
retrieval=1.0, rerank=0.72, citation=0.9, grounding=0.9
score = 0.25(1.0) + 0.30(0.72) + 0.25(0.9) + 0.20(0.9) = 0.25 + 0.216 + 0.225 + 0.18 = 0.871 → High
```

---

### `debug.py` — Observability Layer

**What**: Collects timing data and pipeline metadata for developer debugging.

#### 7.21 DebugCollector Class
A stopwatch + data bag that tracks each pipeline step:
```python
debug = DebugCollector()
debug.start_timer("retrieval")
# ... do retrieval ...
debug.stop_timer("retrieval")  # Records: latency_ms.retrieval = 2683.2
debug.set("retrieval_method", "hybrid_rrf")
```

#### 7.22 `build_debug_payload`
Assembles the full debug payload from all pipeline stages into a single dict containing:
- Query processing details (original, rewritten, expanded, type)
- Cache stats and `reranking_skipped` flag
- Retrieval method and scores (BM25 count, dense count, fusion scores)
- Corrective RAG info (retries, quality score, was it weak?)
- Chunk details (rerank scores, previews, page numbers)
- Confidence breakdown (all 4 signals)
- LLM info (model used, token usage, citations found)
- Latency breakdown (query_processing, retrieval, llm_generation, confidence, total)

---

## 8. End-to-End Data Flow: Chat Query

When a user asks "What are the non-current assets for 2010?":

```
User types query in browser
        │
        ▼
POST /api/chat { query, document_id, debug: true }
        │
        ▼
Step 1: QUERY PROCESSING (query_processor.py)
        ├─ classify_query("What are the non-current assets for 2010?")
        │   → "factual"
        ├─ expand_query() → no synonyms match
        │   Result: query_type="factual", search_queries=["What are the non-current assets for 2010?"]
        │
        ▼
Step 2: CORRECTIVE RETRIEVAL (corrective_rag.py)
        │
        ├─ retrieve(doc_id, query, top_k=12)  ← retriever.py
        │   ├─ Check cache → MISS
        │   ├─ embed_query(query) → 384-dim vector
        │   ├─ vector_search(doc_id, embedding, top_k=12) → 12 dense results
        │   ├─ search_chunks(doc_id, query, top_k=12) → 0 BM25 results
        │   └─ Cache retrieval output for 5 mins
        │
        ├─ _should_skip_reranking(top_dense_scores)
        │   ├─ Query is "factual" AND top 3 scores > 0.7 → TRUE
        │   └─ Skip cross-encoder reranking entirely!
        │
        ├─ _score_retrieval_quality(chunks)
        │   quality = 1.000 >= 0.35 threshold → NO corrective retry needed
        │
        ▼
Step 3: FORMAT CONTEXT (retriever.py)
        └─ format_context(8 chunks) → builds citation-labeled text block
           "[Source 1 — TEXT — Page 3 — report.pdf] ..."
           "[Source 2 — TABLE — Page 3 — report.pdf] ..."
           ... × 8 sources
        │
        ▼
Step 4: LLM GENERATION (llm.py)
        ├─ System prompt: "You are a precise document assistant..."
        ├─ User message: "DOCUMENT CONTEXT:\n{context}\n\nUSER QUESTION:\n{query}"
        ├─ POST to OpenRouter API (Gemma 4 31B)
        ├─ Parse response → extract answer text
        ├─ _extract_citations(answer) → [1, 2, 3, 4, 5, 6, 7]
        ├─ _build_source_list(chunks, citations) → structured source objects
        └─ grounded = True (citations exist, no "insufficient evidence")
        │
        ▼
Step 5: CONFIDENCE SCORING (confidence.py)
        ├─ retrieval_quality = 1.000
        ├─ rerank_signal = avg top 3 cross-encoder scores, normalized
        ├─ citation_coverage = 7/8 = 0.875 → signal = 0.9
        ├─ grounding = True → signal = 0.9
        ├─ score = 0.25(1.0) + 0.30(0.72) + 0.25(0.9) + 0.20(0.9) = 0.831
        └─ level = "High"
        │
        ▼
Return JSON response:
{
    "answer": "The non-current assets for 2010 are:\n- Property: 345k [1]\n...",
    "confidence": {"score": 0.831, "level": "High"},
    "citations": [1, 2, 3, 4, 5, 6, 7],
    "sources": [{"index": 1, "filename": "sample-tables_1.pdf", "page": 3, ...}],
    "grounded": true,
    "debug": { ... full pipeline debug payload ... }
}
```

---

## 9. Frontend Architecture

### `static/index.html`
- Single-page app layout with sidebar + main chat area
- Sidebar: PDF upload zone (drag & drop), document list, debug toggle
- Main area: Welcome screen with feature badges → transforms to chat interface
- Loads `style.css` and `app.js`

### `static/app.js`
- Handles file upload via FormData / fetch
- Manages document selection and chat state
- Renders AI responses with:
  - **Confidence badge** (High/Medium/Low with color coding)
  - **Markdown rendering** (bold, lists, code blocks)
  - **Citation block** (`📑 SOURCES` section listing each cited source with page and type)
  - **Debug panel** (collapsible `<details>` element showing the full debug JSON)
- Passes `debug: true` when the Debug Mode checkbox is checked

### `static/style.css`
- Dark theme with CSS custom properties (variables)
- Glassmorphism effects on cards
- Responsive layout (sidebar + main)
- Component styles for: confidence badges, citation boxes, debug panels, feature pills

---

## 10. Configuration Reference

All values are set via environment variables (`.env` file) with sensible defaults:

### API & Model
| Variable | Default | Description |
|---|---|---|
| `OPENROUTER_API_KEY` | `""` | API key for OpenRouter (required for chat) |
| `OPENROUTER_MODEL` | `google/gemma-4-31b-it` | LLM model for generation |
| `DATABASE_URL` | `postgresql://raguser:ragpass@localhost:5432/ragdb` | PostgreSQL connection |

### Embeddings
| Variable | Default | Description |
|---|---|---|
| `EMBEDDING_MODEL` | `all-MiniLM-L6-v2` | HuggingFace model for embeddings |
| `EMBEDDING_DIM` | `384` | Embedding vector dimension |

### Chunking
| Variable | Default | Description |
|---|---|---|
| `CHUNK_SIZE` | `500` | Target tokens per retrieval chunk |
| `CHUNK_OVERLAP` | `50` | Overlap tokens between chunks |
| `PARENT_CHUNK_SIZE` | `1500` | Parent context window tokens |

### Retrieval
| Variable | Default | Description |
|---|---|---|
| `TOP_K_CANDIDATES` | `20` | Candidates retrieved before reranking |
| `TOP_K_FINAL` | `8` | Final chunks after reranking |
| `DENSE_WEIGHT` | `0.6` | Weight for dense search in hybrid mode |
| `BM25_WEIGHT` | `0.4` | Weight for BM25 in hybrid mode |

### Reranking
| Variable | Default | Description |
|---|---|---|
| `RERANK_ENABLED` | `true` | Enable/disable reranking |
| `RERANK_METHOD` | `cross-encoder` | `cross-encoder` or `llm` |

### Caching & Performance (v2)
| Variable | Default | Description |
|---|---|---|
| `QUERY_CACHE_SIZE` | `128` | Number of recent queries to cache |
| `QUERY_CACHE_TTL` | `300` | Seconds to cache retrieval results |
| `FAST_PATH_ENABLED` | `true` | Enable bypassing reranker for high confidence |
| `FAST_PATH_TOP_K` | `12` | Candidates retrieved during fast path |
| `DENSE_SCORE_SKIP_RERANK`| `0.7` | Threshold score to skip reranking |

### Corrective RAG
| Variable | Default | Description |
|---|---|---|
| `CORRECTIVE_RAG_ENABLED` | `true` | Enable/disable corrective retry |
| `CONFIDENCE_THRESHOLD_HIGH` | `0.75` | Score threshold for "High" confidence |
| `CONFIDENCE_THRESHOLD_LOW` | `0.35` | Score threshold for "Low" / triggers retry |
| `MAX_CORRECTIVE_RETRIES` | `1` | Maximum retry attempts |

---

## 11. Key Design Decisions

### Why Local Models for Embeddings/Reranking?
- **Privacy**: Document content never leaves the server for embeddings/reranking
- **Cost**: No per-token API costs for the most frequent operations
- **Latency**: Local inference is faster than API round-trips
- **Reliability**: No API rate limits or outages for search

### Why OpenRouter for the LLM?
- Provides a single API to access many models (Gemma, Llama, Claude, etc.)
- Easy to switch models by changing one config variable
- No need to host a 31B parameter model locally

### Why Hybrid Search (Dense + BM25)?
- Dense search excels at semantic matching ("revenue" finds "income")
- BM25 excels at exact term matching ("EBITDA" finds "EBITDA")
- Combining both covers more retrieval scenarios than either alone
- RRF is simple, effective, and doesn't require tuning weights

### Why Two-Stage Retrieval (Retrieve → Rerank)?
- Stage 1 (embeddings) is fast but approximate — can use indexes to search all chunks
- Stage 2 (cross-encoder) is accurate but slow — can only process ~20 pairs
- This bi-encoder → cross-encoder pattern is industry standard for production search

### Why Corrective RAG?
- Without it, vague queries silently return poor results
- The retry mechanism automatically improves retrieval for ambiguous questions
- When retries can't help, the system honestly flags the answer as "weak"

### Why Confidence Scoring?
- Users need to know when to trust the answer
- "High" confidence means: good retrieval + good relevance + proper citations + grounded
- "Low" confidence signals: the answer may be incomplete or based on weak evidence
