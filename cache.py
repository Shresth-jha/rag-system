"""
In-memory query cache with TTL.

Caches:
  - Query embeddings (avoid re-encoding identical queries)
  - Retrieval results (avoid re-searching for repeated queries within TTL)

Uses a simple dict-based LRU with per-key TTL expiry.
Lost on restart — this is intentional for a single-process Flask app.
"""
import time
import hashlib
import threading
import logging

from config import QUERY_CACHE_SIZE, QUERY_CACHE_TTL

logger = logging.getLogger(__name__)


class TTLCache:
    """Thread-safe dict-based cache with per-key TTL expiry and max size."""

    def __init__(self, max_size=128, ttl=300):
        self.max_size = max_size
        self.ttl = ttl
        self._store = {}       # key → (value, expire_time)
        self._lock = threading.Lock()

    def get(self, key):
        """Return cached value or None if expired/missing."""
        with self._lock:
            entry = self._store.get(key)
            if entry is None:
                return None
            value, expire_time = entry
            if time.time() > expire_time:
                del self._store[key]
                return None
            return value

    def set(self, key, value):
        """Store a value with TTL. Evicts oldest if at capacity."""
        with self._lock:
            # Evict expired entries first
            now = time.time()
            expired = [k for k, (_, exp) in self._store.items() if now > exp]
            for k in expired:
                del self._store[k]

            # Evict oldest if still at capacity
            if len(self._store) >= self.max_size:
                oldest_key = min(self._store, key=lambda k: self._store[k][1])
                del self._store[oldest_key]

            self._store[key] = (value, now + self.ttl)

    def clear(self):
        """Clear all entries."""
        with self._lock:
            self._store.clear()

    @property
    def size(self):
        return len(self._store)


def _make_key(*args):
    """Create a stable hash key from args."""
    raw = "|".join(str(a) for a in args)
    return hashlib.sha256(raw.encode()).hexdigest()[:24]


# ── Module-level singletons ─────────────────────────────────
_embedding_cache = TTLCache(max_size=256, ttl=600)       # 10 min for embeddings
_retrieval_cache = TTLCache(max_size=QUERY_CACHE_SIZE, ttl=QUERY_CACHE_TTL)


# ── Public API: Query Embeddings ────────────────────────────

def get_cached_query_embedding(query: str):
    """Return cached query embedding vector or None."""
    key = _make_key("emb", query.strip().lower())
    result = _embedding_cache.get(key)
    if result is not None:
        logger.debug(f"Embedding cache HIT for query: {query[:50]}...")
    return result


def cache_query_embedding(query: str, embedding):
    """Store query embedding in cache."""
    key = _make_key("emb", query.strip().lower())
    _embedding_cache.set(key, embedding)


# ── Public API: Retrieval Results ───────────────────────────

def get_cached_retrieval(document_id, query: str):
    """Return cached retrieval results or None."""
    key = _make_key("ret", document_id, query.strip().lower())
    result = _retrieval_cache.get(key)
    if result is not None:
        logger.debug(f"Retrieval cache HIT for doc={document_id}, query: {query[:50]}...")
    return result


def cache_retrieval(document_id, query: str, chunks: list):
    """Store retrieval results in cache."""
    key = _make_key("ret", document_id, query.strip().lower())
    _retrieval_cache.set(key, chunks)


# ── Cache management ────────────────────────────────────────

def clear_all_caches():
    """Clear all caches. Called when documents change."""
    _embedding_cache.clear()
    _retrieval_cache.clear()
    logger.info("All query caches cleared")


def clear_document_cache(document_id):
    """
    Invalidate retrieval cache entries for a specific document.
    Note: TTLCache doesn't support partial invalidation, so we clear all retrieval.
    """
    _retrieval_cache.clear()
    logger.debug(f"Retrieval cache cleared for document {document_id}")


def cache_stats() -> dict:
    """Return cache sizes for debugging."""
    return {
        "embedding_cache_size": _embedding_cache.size,
        "retrieval_cache_size": _retrieval_cache.size,
    }
