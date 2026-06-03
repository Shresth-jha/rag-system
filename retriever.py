"""
Retriever — Hybrid retrieval with dense + BM25 fusion.

v2 upgrades:
  - Query embedding cache (avoids re-encoding identical queries)
  - Retrieval result cache (TTL-based, avoids re-searching)
  - Table-priority search path for table_lookup queries
  - format_context includes structured JSON for tables
  - query_type parameter for adaptive retrieval
"""
import re
import json
import logging
from db import (
    search_chunks, vector_search, get_all_chunks, get_document_filename,
    table_search, table_vector_search,
)
from embeddings import embed_query as _raw_embed_query
from cache import (
    get_cached_query_embedding, cache_query_embedding,
    get_cached_retrieval, cache_retrieval,
)
from config import (
    TOP_K_CHUNKS, TOP_K_CANDIDATES,
    DENSE_WEIGHT, BM25_WEIGHT,
    FAST_PATH_TOP_K,
)

logger = logging.getLogger(__name__)


def _embed_query_cached(query: str):
    """Embed a query with caching — avoids re-encoding identical queries."""
    cached = get_cached_query_embedding(query)
    if cached is not None:
        return cached
    embedding = _raw_embed_query(query)
    cache_query_embedding(query, embedding)
    return embedding


# ── Score Normalization ─────────────────────────────────────

def _min_max_normalize(scores):
    """Normalize a list of scores to [0, 1] range."""
    if not scores:
        return scores
    min_s = min(scores)
    max_s = max(scores)
    if max_s == min_s:
        return [1.0] * len(scores)
    return [(s - min_s) / (max_s - min_s) for s in scores]


def _reciprocal_rank_fusion(ranked_lists, k=60):
    """
    Combine multiple ranked lists using Reciprocal Rank Fusion.

    RRF(d) = Σ 1 / (k + rank_i(d))

    Args:
        ranked_lists: List of ranked chunk lists, each sorted best-first.
        k: RRF constant (default 60, standard value).

    Returns:
        Merged list of chunks with 'fusion_score' added, sorted by fusion score.
    """
    scores = {}  # chunk_id → fusion_score
    chunks_by_id = {}  # chunk_id → chunk dict

    for ranked_list in ranked_lists:
        for rank, chunk in enumerate(ranked_list):
            chunk_id = chunk.get("id", id(chunk))

            if chunk_id not in chunks_by_id:
                chunks_by_id[chunk_id] = chunk.copy()
                scores[chunk_id] = 0

            scores[chunk_id] += 1.0 / (k + rank + 1)

    # Attach fusion scores and sort
    result = []
    for chunk_id, chunk in chunks_by_id.items():
        chunk["fusion_score"] = scores[chunk_id]
        chunk["score"] = scores[chunk_id]  # Use fusion score as primary
        result.append(chunk)

    result.sort(key=lambda x: x["fusion_score"], reverse=True)
    return result


# ── Metadata Filtering ──────────────────────────────────────

def _apply_metadata_filters(chunks, filters):
    """
    Filter chunks by metadata criteria.

    Supported filters:
        - page: int or list[int] — filter by page number
        - chunk_type: str — 'text' or 'table'
        - section: str — partial match on section_title
    """
    if not filters:
        return chunks

    filtered = chunks

    # Filter by page
    if "page" in filters and filters["page"] is not None:
        pages = filters["page"] if isinstance(filters["page"], list) else [filters["page"]]
        filtered = [c for c in filtered if c.get("page_number") in pages]

    # Filter by chunk type
    if "chunk_type" in filters and filters["chunk_type"]:
        filtered = [c for c in filtered if c.get("chunk_type") == filters["chunk_type"]]

    # Filter by section title (partial match)
    if "section" in filters and filters["section"]:
        section_lower = filters["section"].lower()
        filtered = [
            c for c in filtered
            if section_lower in (c.get("section_title", "") or "").lower()
        ]

    return filtered


# ── Keyword Fallback (preserved from original) ──────────────

def _keyword_fallback(document_id, query, top_k):
    """
    Simple keyword matching fallback when FTS fails.

    Scores chunks by counting how many query words appear in them.
    """
    query_words = set(
        w.lower() for w in re.sub(r'[^\w\s]', ' ', query).split()
        if len(w) >= 2
    )

    if not query_words:
        return []

    all_chunks = get_all_chunks(document_id)

    scored = []
    for chunk in all_chunks:
        content_lower = chunk["content"].lower()
        score = sum(1 for w in query_words if w in content_lower)
        if score > 0:
            chunk["score"] = score / len(query_words)  # Normalized
            scored.append(chunk)

    scored.sort(key=lambda x: x["score"], reverse=True)
    return scored[:top_k]


def _is_broad_query(query):
    """
    Detect broad/generic queries like 'summarize', 'what is this about', etc.
    """
    broad_patterns = [
        r'\bsummar',
        r'\boverview\b',
        r'\bwhat.{0,15}(about|document|pdf|file|this)',
        r'\btell me.{0,15}(about|everything)',
        r'\bdescribe\b',
        r'\bexplain.{0,10}(document|pdf|file|this|everything)',
        r'\bmain.{0,10}(point|topic|content|idea)',
        r'\bkey.{0,10}(point|takeaway|finding|insight)',
        r'\bhighlight',
        r'\bgist\b',
        r'\bwhat.{0,5}does.{0,10}(say|contain|cover)',
        r'\btl;?dr\b',
    ]
    query_lower = query.lower().strip()
    return any(re.search(p, query_lower) for p in broad_patterns)


# ── Table-Priority Retrieval ────────────────────────────────

def _retrieve_table_priority(document_id, query, query_embedding, top_k):
    """
    Retrieve with table chunks prioritized.
    Used for table_lookup query types.
    
    Returns merged results where table chunks get a score boost.
    """
    # Get table-specific results
    table_bm25 = []
    table_dense = []
    try:
        table_bm25 = table_search(document_id, query, top_k=top_k)
    except Exception as e:
        logger.debug(f"Table BM25 search failed: {e}")

    try:
        table_dense = table_vector_search(document_id, query_embedding, top_k=top_k)
    except Exception as e:
        logger.debug(f"Table vector search failed: {e}")

    # Also get normal results as fallback
    dense_results = []
    try:
        dense_results = vector_search(document_id, query_embedding, top_k=top_k)
    except Exception:
        pass

    bm25_results = []
    try:
        bm25_results = search_chunks(document_id, query, top_k=top_k)
    except Exception:
        pass

    # Merge table + general results with table boost
    # Give table results a higher rank by putting them first
    table_merged = _reciprocal_rank_fusion([table_dense, table_bm25]) if (table_dense or table_bm25) else []
    general_merged = _reciprocal_rank_fusion([dense_results, bm25_results]) if (dense_results or bm25_results) else []

    # Boost table chunks' scores
    for c in table_merged:
        c["score"] = c.get("score", 0) * 1.5  # 50% boost
        c["fusion_score"] = c.get("fusion_score", 0) * 1.5

    # Combine, deduplicate by ID, sort
    seen_ids = set()
    combined = []
    for c in table_merged + general_merged:
        cid = c.get("id")
        if cid not in seen_ids:
            seen_ids.add(cid)
            combined.append(c)

    combined.sort(key=lambda x: x.get("score", 0), reverse=True)
    return combined[:top_k]


# ── Main Retrieval ──────────────────────────────────────────

def retrieve(document_id, query, top_k=None, filters=None,
             return_debug=False, query_type=None):
    """
    Retrieve the most relevant chunks using hybrid search.

    v2 additions:
        - query_type parameter for adaptive retrieval
        - Embedding cache (avoids re-encoding identical queries)
        - Retrieval result cache (TTL-based)
        - Table-priority path for table_lookup queries

    Pipeline:
        1. Check retrieval cache
        2. Dense retrieval (pgvector cosine similarity)
        3. BM25 retrieval (PostgreSQL tsvector)
        4. Reciprocal Rank Fusion to combine
        5. Optional metadata filtering

    Args:
        document_id: ID of the document to search in.
        query: User's question (or rewritten query).
        top_k: Number of candidates to retrieve (before reranking).
        filters: Optional dict with metadata filters.
        return_debug: If True, return debug info alongside results.
        query_type: Optional query classification for adaptive retrieval.

    Returns:
        List of chunk dicts sorted by relevance.
        If return_debug=True, returns (chunks, debug_info).
    """
    if top_k is None:
        top_k = TOP_K_CANDIDATES

    if not query.strip():
        return ([], {}) if return_debug else []

    # ── Check retrieval cache ──────────────────────────────
    cached_results = get_cached_retrieval(document_id, query)
    if cached_results is not None:
        debug_info = {"method": "cached", "cache_hit": True}
        if return_debug:
            return cached_results[:top_k], debug_info
        return cached_results[:top_k]

    debug_info = {
        "bm25_results": 0,
        "dense_results": 0,
        "fusion_results": 0,
        "method": "hybrid",
        "bm25_scores": [],
        "dense_scores": [],
        "cache_hit": False,
    }

    # ── Embed query (cached) ───────────────────────────────
    query_embedding = _embed_query_cached(query)

    # ── Table-priority path ────────────────────────────────
    if query_type == "table_lookup":
        results = _retrieve_table_priority(document_id, query, query_embedding, top_k)
        debug_info["method"] = "table_priority"
        debug_info["fusion_results"] = len(results)

        if results:
            # Attach filename and cache
            try:
                filename = get_document_filename(document_id)
                for c in results:
                    c["source_filename"] = filename
            except Exception:
                pass
            cache_retrieval(document_id, query, results)
            if return_debug:
                return results, debug_info
            return results
        # Fall through to normal retrieval if no table results

    # ── 1. Dense retrieval ──────────────────────────────────
    dense_results = []
    try:
        dense_results = vector_search(document_id, query_embedding, top_k=top_k)
        debug_info["dense_results"] = len(dense_results)
        debug_info["dense_scores"] = [
            round(c.get("score", 0), 4) for c in dense_results[:10]
        ]
    except Exception as e:
        logger.warning(f"Dense retrieval failed: {e}")
        debug_info["method"] = "bm25_only"

    # ── 2. BM25 retrieval ───────────────────────────────────
    bm25_results = []
    try:
        bm25_results = search_chunks(document_id, query, top_k=top_k)
        debug_info["bm25_results"] = len(bm25_results)
        debug_info["bm25_scores"] = [
            round(c.get("score", 0), 4) for c in bm25_results[:10]
        ]
    except Exception as e:
        logger.warning(f"BM25 search failed: {e}")
        bm25_results = _keyword_fallback(document_id, query, top_k)

    # If BM25 returned nothing, try keyword fallback
    if not bm25_results:
        bm25_results = _keyword_fallback(document_id, query, top_k)

    # ── 3. Fusion ───────────────────────────────────────────
    if dense_results and bm25_results:
        results = _reciprocal_rank_fusion([dense_results, bm25_results])
        debug_info["method"] = "hybrid_rrf"
    elif dense_results:
        results = dense_results
        debug_info["method"] = "dense_only"
    elif bm25_results:
        results = bm25_results
        debug_info["method"] = "bm25_only"
    else:
        results = []

    debug_info["fusion_results"] = len(results)

    # ── 4. Apply metadata filters ───────────────────────────
    if filters:
        results = _apply_metadata_filters(results, filters)

    # ── 5. Broad query fallback ─────────────────────────────
    if not results and _is_broad_query(query):
        logger.info("Broad query detected with no search hits — returning first chunks")
        results = get_all_chunks(document_id)[:top_k]
        debug_info["method"] = "broad_fallback"

    # Even for non-broad queries with 0 results, provide context
    if not results:
        all_chunks = get_all_chunks(document_id)
        if all_chunks:
            logger.info("No search hits — returning first chunks as fallback context")
            results = all_chunks[:top_k]
            debug_info["method"] = "fallback"

    # Limit to top_k
    results = results[:top_k]

    # Attach document filename to each chunk
    try:
        filename = get_document_filename(document_id)
        for c in results:
            c["source_filename"] = filename
    except Exception:
        pass

    logger.info(
        f"Retrieved {len(results)} chunks via {debug_info['method']} "
        f"for query: {query[:80]}..."
    )

    # Cache results
    cache_retrieval(document_id, query, results)

    if return_debug:
        return results, debug_info
    return results


def format_context(chunks):
    """
    Format retrieved chunks into a citation-ready context string for the LLM.

    v2: Table chunks now include structured JSON data alongside markdown
    so the LLM can access exact values.
    """
    if not chunks:
        return "No relevant content found in the document."

    context_parts = []
    for i, chunk in enumerate(chunks, 1):
        chunk_type = chunk.get("chunk_type", "text").upper()
        page = chunk.get("page_number", "?")
        section = chunk.get("section_title", "") or ""
        filename = chunk.get("source_filename", "")
        chunk_id = chunk.get("chunk_index", chunk.get("id", "?"))

        # Build header with all available info
        header_parts = [f"Source {i}"]
        header_parts.append(chunk_type)
        header_parts.append(f"Page {page}")
        if section:
            header_parts.append(f'Section: "{section}"')
        if filename:
            header_parts.append(filename)
        header_parts.append(f"Chunk #{chunk_id}")

        header = "[" + " — ".join(header_parts) + "]"

        # Use parent content if available for richer context
        content = chunk.get("parent_content", "") or chunk["content"]

        # For table chunks, append structured JSON data
        if chunk.get("chunk_type") == "table":
            table_json = chunk.get("table_json")
            # table_json might be stored as string from DB
            if isinstance(table_json, str):
                try:
                    table_json = json.loads(table_json)
                except (json.JSONDecodeError, TypeError):
                    table_json = None

            if table_json and isinstance(table_json, list) and len(table_json) > 0:
                content += f"\n\n[STRUCTURED DATA (JSON) — Use this for exact values]:\n{json.dumps(table_json, indent=2)}"

        context_parts.append(f"{header}\n{content}")

    return "\n\n---\n\n".join(context_parts)
