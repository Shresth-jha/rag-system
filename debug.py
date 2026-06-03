"""
Debug / Observability Layer — Developer debugging info for every query.

Collects timing, scores, chunk details, and pipeline state into a
structured debug payload that can be returned with API responses.
"""
import time
import logging

logger = logging.getLogger(__name__)


class DebugCollector:
    """
    Collects debug information throughout the RAG pipeline.

    Usage:
        debug = DebugCollector()
        debug.start_timer("retrieval")
        # ... do retrieval ...
        debug.stop_timer("retrieval")
        debug.set("retrieval_method", "hybrid_rrf")
        payload = debug.to_dict()
    """

    def __init__(self, enabled=True):
        self.enabled = enabled
        self._data = {}
        self._timers = {}
        self._start_time = time.time()

    def start_timer(self, name: str):
        """Start a named timer."""
        if self.enabled:
            self._timers[name] = time.time()

    def stop_timer(self, name: str):
        """Stop a named timer and record elapsed ms."""
        if self.enabled and name in self._timers:
            elapsed = (time.time() - self._timers[name]) * 1000
            self._data.setdefault("latency_ms", {})[name] = round(elapsed, 1)
            del self._timers[name]

    def set(self, key: str, value):
        """Set a debug value."""
        if self.enabled:
            self._data[key] = value

    def append(self, key: str, value):
        """Append to a list-type debug value."""
        if self.enabled:
            self._data.setdefault(key, []).append(value)

    def merge(self, data: dict):
        """Merge a dict of debug values."""
        if self.enabled:
            self._data.update(data)

    def to_dict(self) -> dict:
        """
        Return the full debug payload.

        Automatically adds total latency.
        """
        if not self.enabled:
            return {}

        total_ms = (time.time() - self._start_time) * 1000
        self._data.setdefault("latency_ms", {})["total"] = round(total_ms, 1)

        return self._data


def build_debug_payload(
    query_info: dict = None,
    retrieval_debug: dict = None,
    corrective_info: dict = None,
    confidence_info: dict = None,
    chunks: list = None,
    llm_result: dict = None,
    debug_collector: DebugCollector = None,
) -> dict:
    """
    Build a comprehensive debug payload from all pipeline stages.

    Args:
        query_info: Output from query_processor.process_query()
        retrieval_debug: Debug info from retriever
        corrective_info: Output from corrective_rag.corrective_retrieve()
        confidence_info: Output from confidence.compute_confidence()
        chunks: Final chunks used for generation
        llm_result: Output from llm.generate_answer()
        debug_collector: DebugCollector with timing info

    Returns:
        dict with full debug payload
    """
    payload = {}

    # Query processing info
    if query_info:
        payload["query_original"] = query_info.get("original", "")
        payload["query_rewritten"] = query_info.get("rewritten", "")
        payload["query_expanded"] = query_info.get("expanded", "")
        payload["query_type"] = query_info.get("query_type", "")

    # Retrieval info
    if retrieval_debug:
        payload["retrieval_method"] = retrieval_debug.get("method", "")
        payload["bm25_results"] = retrieval_debug.get("bm25_results", 0)
        payload["dense_results"] = retrieval_debug.get("dense_results", 0)
        payload["bm25_scores"] = retrieval_debug.get("bm25_scores", [])
        payload["dense_scores"] = retrieval_debug.get("dense_scores", [])

    # Corrective RAG info
    if corrective_info:
        payload["corrective_retries"] = corrective_info.get("retries", 0)
        payload["retrieval_quality"] = round(corrective_info.get("quality_score", 0), 3)
        payload["query_used_for_retrieval"] = corrective_info.get("query_used", "")
        payload["is_weak_retrieval"] = corrective_info.get("is_weak", False)

    # Chunk details
    if chunks:
        payload["candidates_retrieved"] = len(chunks)
        payload["rerank_scores"] = [
            round(c.get("rerank_score", 0), 4) for c in chunks
        ]
        payload["fusion_scores"] = [
            round(c.get("fusion_score", 0), 4) for c in chunks
            if "fusion_score" in c
        ]
        payload["final_chunks"] = [
            {
                "chunk_id": c.get("chunk_index", c.get("id", "?")),
                "page": c.get("page_number", "?"),
                "type": c.get("chunk_type", "text"),
                "section": c.get("section_title", ""),
                "score": round(c.get("score", 0), 4),
                "rerank_score": round(c.get("rerank_score", 0), 4),
                "preview": c["content"][:100] + "..." if len(c["content"]) > 100 else c["content"],
            }
            for c in chunks
        ]

    # Confidence info
    if confidence_info:
        payload["confidence"] = confidence_info

    # LLM info
    if llm_result:
        payload["citations_found"] = llm_result.get("citations", [])
        payload["grounded"] = llm_result.get("grounded", False)
        payload["model_used"] = llm_result.get("model", "")
        payload["token_usage"] = llm_result.get("usage", {})

    # Timing info from collector
    if debug_collector:
        payload["latency_ms"] = debug_collector.to_dict().get("latency_ms", {})

    return payload
