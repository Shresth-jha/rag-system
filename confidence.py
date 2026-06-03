"""
Confidence Scoring — Multi-signal answer confidence estimation.

Combines multiple signals to produce a confidence level:
  - Retrieval quality score (from hybrid retriever)
  - Reranker score (from cross-encoder / LLM reranker)
  - Citation coverage (how many sources were cited by the LLM)
  - Grounding strength (whether the answer is properly grounded)

Returns: High / Medium / Low confidence with a numeric score.
"""
import logging
from config import CONFIDENCE_THRESHOLD_HIGH, CONFIDENCE_THRESHOLD_LOW

logger = logging.getLogger(__name__)

# Signal weights for confidence computation
WEIGHTS = {
    "retrieval": 0.25,
    "rerank": 0.30,
    "citation": 0.25,
    "grounding": 0.20,
}


def compute_confidence(
    retrieval_quality: float = 0.0,
    chunks: list = None,
    citations: list = None,
    num_context_chunks: int = 0,
    grounded: bool = False,
) -> dict:
    """
    Compute answer confidence from multiple signals.

    Args:
        retrieval_quality: Quality score from corrective RAG [0, 1].
        chunks: List of final chunks (with rerank_score).
        citations: List of cited source indices.
        num_context_chunks: Total chunks provided to the LLM.
        grounded: Whether the LLM answer was properly grounded.

    Returns:
        dict with:
            - score: float in [0, 1]
            - level: 'High' | 'Medium' | 'Low'
            - signals: dict of individual signal scores
            - explanation: str (human-readable explanation)
    """
    chunks = chunks or []
    citations = citations or []

    # ── Signal 1: Retrieval quality ─────────────────────────
    retrieval_signal = min(1.0, max(0.0, retrieval_quality))

    # ── Signal 2: Reranker score ────────────────────────────
    rerank_scores = [
        c.get("rerank_score", 0) for c in chunks
        if c.get("rerank_score") is not None
    ]

    if rerank_scores:
        # Use top-3 average for stability
        top_scores = sorted(rerank_scores, reverse=True)[:3]
        rerank_signal = sum(top_scores) / len(top_scores)
        # Normalize cross-encoder scores (typically in [-10, 10] range)
        # If scores are already in [0, 1], this is a no-op
        if rerank_signal > 1.0:
            rerank_signal = min(1.0, rerank_signal / 10.0)
        elif rerank_signal < 0:
            rerank_signal = 0.0
    else:
        rerank_signal = retrieval_signal  # Fallback to retrieval score

    # ── Signal 3: Citation coverage ─────────────────────────
    if num_context_chunks > 0 and citations:
        # What fraction of context was actually useful (cited)
        citation_ratio = len(citations) / num_context_chunks
        # Sweet spot: citing 30-60% of chunks is ideal
        if citation_ratio > 0.6:
            citation_signal = 0.9
        elif citation_ratio > 0.2:
            citation_signal = 0.7 + (citation_ratio - 0.2) * 0.5
        else:
            citation_signal = citation_ratio * 3.5  # Scale up low ratios
        citation_signal = min(1.0, citation_signal)
    elif citations:
        citation_signal = 0.5  # Citations exist but no context count
    else:
        citation_signal = 0.1  # No citations at all

    # ── Signal 4: Grounding ─────────────────────────────────
    grounding_signal = 0.9 if grounded else 0.2

    # ── Weighted combination ────────────────────────────────
    score = (
        WEIGHTS["retrieval"] * retrieval_signal +
        WEIGHTS["rerank"] * rerank_signal +
        WEIGHTS["citation"] * citation_signal +
        WEIGHTS["grounding"] * grounding_signal
    )

    score = max(0.0, min(1.0, score))

    # ── Determine level ─────────────────────────────────────
    if score >= CONFIDENCE_THRESHOLD_HIGH:
        level = "High"
    elif score >= CONFIDENCE_THRESHOLD_LOW:
        level = "Medium"
    else:
        level = "Low"

    # ── Build explanation ───────────────────────────────────
    signals = {
        "retrieval_quality": round(retrieval_signal, 3),
        "reranker_score": round(rerank_signal, 3),
        "citation_coverage": round(citation_signal, 3),
        "grounding_strength": round(grounding_signal, 3),
    }

    explanations = []
    if retrieval_signal < 0.3:
        explanations.append("weak retrieval matches")
    if rerank_signal < 0.3:
        explanations.append("low relevance scores")
    if citation_signal < 0.3:
        explanations.append("few sources cited")
    if not grounded:
        explanations.append("answer may not be fully grounded")

    explanation = (
        f"{level} confidence ({score:.2f}). "
        + (("Concerns: " + "; ".join(explanations) + ".") if explanations else "All signals strong.")
    )

    result = {
        "score": round(score, 3),
        "level": level,
        "signals": signals,
        "explanation": explanation,
    }

    logger.info(f"Confidence: {level} ({score:.3f}) — {explanation}")

    return result
