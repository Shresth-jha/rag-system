"""
Reranker — Post-retrieval relevance reranking.

Supports two modes:
  1. Cross-encoder (default) — Uses a local cross-encoder model from HuggingFace
     for accurate, efficient relevance scoring.
  2. LLM-based — Uses OpenRouter LLM to score query-chunk relevance
     (slower but requires no additional model download).

Retrieves TOP_K_CANDIDATES, reranks, returns TOP_K_FINAL best chunks.
"""
import logging
import requests
import re
from config import (
    OPENROUTER_API_KEY, OPENROUTER_MODEL, OPENROUTER_BASE_URL,
    RERANK_ENABLED, RERANK_METHOD, TOP_K_FINAL,
)

logger = logging.getLogger(__name__)

# ── Lazy-loaded cross-encoder model ─────────────────────────
_cross_encoder = None


def _get_cross_encoder():
    """Load cross-encoder model on first use."""
    global _cross_encoder

    if _cross_encoder is not None:
        return _cross_encoder

    try:
        from sentence_transformers import CrossEncoder

        model_name = "cross-encoder/ms-marco-MiniLM-L-6-v2"
        logger.info(f"Loading cross-encoder model: {model_name} ...")
        _cross_encoder = CrossEncoder(model_name, max_length=512)
        logger.info(f"✓ Cross-encoder loaded: {model_name}")
        return _cross_encoder

    except ImportError:
        logger.warning(
            "sentence-transformers not available for cross-encoder. "
            "Falling back to LLM-based reranking."
        )
        return None
    except Exception as e:
        logger.warning(f"Failed to load cross-encoder: {e}. Using LLM fallback.")
        return None


def _rerank_cross_encoder(query: str, chunks: list, top_k: int) -> list:
    """
    Rerank chunks using a cross-encoder model.
    Very fast and accurate for relevance scoring.
    """
    model = _get_cross_encoder()
    if model is None:
        # Fallback to LLM-based reranking
        return _rerank_llm(query, chunks, top_k)

    # Prepare query-chunk pairs
    pairs = [(query, c["content"][:512]) for c in chunks]

    try:
        scores = model.predict(pairs, show_progress_bar=False)

        # Attach scores
        for chunk, score in zip(chunks, scores):
            chunk["rerank_score"] = float(score)

        # Sort by rerank score (descending)
        chunks.sort(key=lambda x: x.get("rerank_score", 0), reverse=True)

        logger.info(
            f"Cross-encoder reranked {len(chunks)} → top {top_k} "
            f"(best={chunks[0].get('rerank_score', 0):.3f})"
        )

        return chunks[:top_k]

    except Exception as e:
        logger.warning(f"Cross-encoder reranking failed: {e}. Using LLM fallback.")
        return _rerank_llm(query, chunks, top_k)


def _rerank_llm(query: str, chunks: list, top_k: int) -> list:
    """
    Rerank chunks using the OpenRouter LLM.

    Scores each chunk on a 0-10 relevance scale in a single batched call.
    """
    if not OPENROUTER_API_KEY:
        logger.warning("No API key for LLM reranking. Returning original order.")
        for c in chunks:
            c["rerank_score"] = c.get("score", 0)
        return chunks[:top_k]

    # Build the scoring prompt with all chunks
    chunks_text = ""
    for i, chunk in enumerate(chunks):
        preview = chunk["content"][:300].replace("\n", " ")
        chunks_text += f"\n[Chunk {i+1}]: {preview}\n"

    scoring_prompt = f"""Score each chunk's relevance to the query on a scale of 0-10.
Return ONLY a comma-separated list of scores, one per chunk, in order.

Query: {query}

Chunks:{chunks_text}

Scores (comma-separated, e.g. "8,3,7,5,..."):"""

    try:
        headers = {
            "Authorization": f"Bearer {OPENROUTER_API_KEY}",
            "Content-Type": "application/json",
        }

        payload = {
            "model": OPENROUTER_MODEL,
            "messages": [
                {"role": "user", "content": scoring_prompt},
            ],
            "temperature": 0.0,
            "max_tokens": 200,
        }

        response = requests.post(
            OPENROUTER_BASE_URL,
            headers=headers,
            json=payload,
            timeout=15,
        )
        response.raise_for_status()
        data = response.json()

        if "choices" not in data or not data["choices"]:
            raise ValueError("Empty LLM response")

        scores_text = data["choices"][0]["message"]["content"].strip()

        # Parse scores (handle various formats)
        score_values = re.findall(r'(\d+(?:\.\d+)?)', scores_text)
        scores = [float(s) for s in score_values[:len(chunks)]]

        # Pad with 0 if we got fewer scores than chunks
        while len(scores) < len(chunks):
            scores.append(0)

        # Attach scores
        for chunk, score in zip(chunks, scores):
            chunk["rerank_score"] = score / 10.0  # Normalize to 0-1

        # Sort by rerank score
        chunks.sort(key=lambda x: x.get("rerank_score", 0), reverse=True)

        logger.info(
            f"LLM reranked {len(chunks)} → top {top_k} "
            f"(best={chunks[0].get('rerank_score', 0):.3f})"
        )

        return chunks[:top_k]

    except Exception as e:
        logger.warning(f"LLM reranking failed: {e}. Returning original order.")
        for c in chunks:
            c["rerank_score"] = c.get("score", 0)
        return chunks[:top_k]


# ── Public API ──────────────────────────────────────────────

def rerank(query: str, chunks: list, top_k: int = None) -> list:
    """
    Rerank retrieved chunks by relevance to the query.

    Args:
        query: The user's question.
        chunks: List of chunk dicts from retrieval.
        top_k: Number of chunks to return after reranking.

    Returns:
        Reranked list of chunks (top_k best), each with 'rerank_score'.
    """
    if top_k is None:
        top_k = TOP_K_FINAL

    if not RERANK_ENABLED or not chunks:
        for c in chunks:
            c["rerank_score"] = c.get("score", 0)
        return chunks[:top_k]

    if len(chunks) <= top_k:
        # No need to rerank if we have fewer chunks than requested
        for c in chunks:
            c["rerank_score"] = c.get("score", 0)
        return chunks

    if RERANK_METHOD == "cross-encoder":
        return _rerank_cross_encoder(query, chunks, top_k)
    else:
        return _rerank_llm(query, chunks, top_k)
