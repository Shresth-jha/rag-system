"""
Corrective RAG — Retrieval quality scoring with adaptive reranking & retry.

v2 upgrades:
  - Conditional reranking: skip cross-encoder when dense scores are strong
  - LLM query rewrite absorbed into retry loop (not pre-retrieval)
  - query_type-aware fast path for specific factual queries

Pipeline:
    Question → Retrieve → Score quality →
    → If strong & factual: skip reranking → return
    → If moderate: rerank → return
    → If weak: rewrite query → re-retrieve → rerank → return
"""
import logging
from config import (
    CORRECTIVE_RAG_ENABLED, CONFIDENCE_THRESHOLD_LOW,
    MAX_CORRECTIVE_RETRIES, TOP_K_CANDIDATES, TOP_K_FINAL,
    FAST_PATH_ENABLED, DENSE_SCORE_SKIP_RERANK,
)
from retriever import retrieve
from query_processor import rewrite_query
from reranker import rerank

logger = logging.getLogger(__name__)


def _score_retrieval_quality(chunks: list) -> float:
    """
    Score the overall quality of retrieved chunks.

    Uses multiple signals:
    - Average retrieval score
    - Best chunk score
    - Score variance (low variance with high mean = good)

    Returns a quality score in [0, 1].
    """
    if not chunks:
        return 0.0

    scores = []
    for c in chunks:
        # Use the best available score
        score = c.get("rerank_score") or c.get("fusion_score") or c.get("score", 0)
        scores.append(float(score))

    if not scores:
        return 0.0

    avg_score = sum(scores) / len(scores)
    best_score = max(scores)

    # Weighted combination: best score matters more than average
    quality = 0.6 * best_score + 0.4 * avg_score

    # Normalize to [0, 1] — clamp since scores can vary
    quality = max(0.0, min(1.0, quality))

    return quality


def _should_skip_reranking(chunks: list, query_type: str) -> bool:
    """
    Determine if reranking can be skipped.
    
    Skip when:
    - Fast path is enabled
    - Query is factual or table_lookup (specific)
    - Top-3 dense retrieval scores are all above threshold
    """
    if not FAST_PATH_ENABLED:
        return False

    if query_type not in ("factual", "table_lookup"):
        return False

    if len(chunks) < 3:
        return False

    top_scores = [c.get("score", 0) for c in chunks[:3]]
    return all(s > DENSE_SCORE_SKIP_RERANK for s in top_scores)


def corrective_retrieve(document_id: str, query: str,
                        filters=None, query_type: str = None) -> dict:
    """
    Corrective RAG pipeline: retrieve with adaptive reranking and quality-based retry.

    v2 changes:
    - Accepts query_type for fast-path decisions
    - Skips reranking when dense scores are strong enough
    - LLM query rewrite only happens in retry loop (not pre-retrieval)

    Args:
        document_id: Document to search.
        query: User's query (original or expanded).
        filters: Optional metadata filters.
        query_type: Query classification ('factual', 'table_lookup', etc.)

    Returns:
        dict with:
            - chunks: list of final chunks
            - quality_score: float (retrieval quality)
            - retries: int (number of corrective retries performed)
            - query_used: str (final query that produced results)
            - retrieval_debug: dict (debug info from retrieval)
            - is_weak: bool (whether retrieval quality is below threshold)
            - reranking_skipped: bool (whether reranking was skipped)
    """
    # ── Initial retrieval ───────────────────────────────────
    chunks, retrieval_debug = retrieve(
        document_id, query, top_k=TOP_K_CANDIDATES,
        filters=filters, return_debug=True, query_type=query_type
    )

    # ── Fast path: skip reranking if dense scores are strong ─
    reranking_skipped = False
    if _should_skip_reranking(chunks, query_type or ""):
        logger.info(
            f"Fast path: skipping reranking for {query_type} query "
            f"(top dense scores: {[round(c.get('score', 0), 3) for c in chunks[:3]]})"
        )
        chunks = chunks[:TOP_K_FINAL]
        for c in chunks:
            c["rerank_score"] = c.get("score", 0)
        reranking_skipped = True
    else:
        # Normal path: rerank
        chunks = rerank(query, chunks, top_k=TOP_K_FINAL)

    # Score quality
    quality = _score_retrieval_quality(chunks)
    logger.info(f"Initial retrieval quality: {quality:.3f} (threshold: {CONFIDENCE_THRESHOLD_LOW})")

    retries = 0
    query_used = query

    # ── Corrective retry loop (only if enabled and quality is low) ─
    if (CORRECTIVE_RAG_ENABLED
            and quality < CONFIDENCE_THRESHOLD_LOW
            and chunks
            and query_type not in ("factual",)):  # Don't retry specific factual queries
        for retry in range(MAX_CORRECTIVE_RETRIES):
            retries += 1
            logger.info(f"Corrective retry {retries}: rewriting query...")

            # LLM rewrite happens HERE — not in process_query()
            rewritten = rewrite_query(query)

            if rewritten == query:
                # Rewriting didn't change anything, try with expanded version
                rewritten = f"{query} details specifics information"

            # Re-retrieve with rewritten query
            retry_chunks, retry_debug = retrieve(
                document_id, rewritten, top_k=TOP_K_CANDIDATES,
                filters=filters, return_debug=True, query_type=query_type
            )

            # Rerank retry results (always rerank on retry)
            retry_chunks = rerank(rewritten, retry_chunks, top_k=TOP_K_FINAL)

            # Check if retry improved quality
            retry_quality = _score_retrieval_quality(retry_chunks)
            logger.info(
                f"Retry {retries} quality: {retry_quality:.3f} "
                f"(was {quality:.3f})"
            )

            if retry_quality > quality:
                chunks = retry_chunks
                quality = retry_quality
                query_used = rewritten
                retrieval_debug = retry_debug

            # If quality is now above threshold, stop retrying
            if quality >= CONFIDENCE_THRESHOLD_LOW:
                break

    is_weak = quality < CONFIDENCE_THRESHOLD_LOW

    if is_weak:
        logger.warning(
            f"Retrieval quality remains weak ({quality:.3f}) "
            f"after {retries} retries"
        )

    return {
        "chunks": chunks,
        "quality_score": quality,
        "retries": retries,
        "query_used": query_used,
        "retrieval_debug": retrieval_debug,
        "is_weak": is_weak,
        "reranking_skipped": reranking_skipped,
    }
