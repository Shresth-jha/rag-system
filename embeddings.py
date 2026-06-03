"""
Embedding Provider — Local semantic embeddings using sentence-transformers.

Supports configurable models (BGE, MiniLM, E5, etc.) with lazy loading,
batch encoding, and dimension tracking.

OpenRouter does not serve embedding endpoints, so we use HuggingFace models
locally via sentence-transformers. This keeps provider management simple —
one local model for embeddings, OpenRouter for everything else.
"""
import logging
import numpy as np
from config import EMBEDDING_MODEL, EMBEDDING_DIM

logger = logging.getLogger(__name__)

# ── Lazy-loaded model singleton ─────────────────────────────
_model = None
_model_name = None


def _get_model():
    """Load the embedding model on first use. Cached for subsequent calls."""
    global _model, _model_name

    if _model is not None and _model_name == EMBEDDING_MODEL:
        return _model

    try:
        from sentence_transformers import SentenceTransformer

        logger.info(f"Loading embedding model: {EMBEDDING_MODEL} ...")
        _model = SentenceTransformer(EMBEDDING_MODEL)
        _model_name = EMBEDDING_MODEL

        # Verify dimension
        test_emb = _model.encode(["test"], show_progress_bar=False)
        actual_dim = len(test_emb[0])
        if actual_dim != EMBEDDING_DIM:
            logger.warning(
                f"Embedding dimension mismatch: config says {EMBEDDING_DIM}, "
                f"model produces {actual_dim}. Using actual dimension."
            )

        logger.info(
            f"✓ Embedding model loaded: {EMBEDDING_MODEL} "
            f"(dim={actual_dim})"
        )
        return _model

    except ImportError:
        logger.error(
            "sentence-transformers not installed. "
            "Run: pip install sentence-transformers"
        )
        raise
    except Exception as e:
        logger.error(f"Failed to load embedding model '{EMBEDDING_MODEL}': {e}")
        raise


def get_embedding_dim():
    """Return the actual embedding dimension from the loaded model."""
    model = _get_model()
    test = model.encode(["dim check"], show_progress_bar=False)
    return len(test[0])


def embed_text(text: str) -> list[float]:
    """
    Embed a single text string.

    For BGE models, prepends the recommended query prefix.

    Returns:
        List of floats (embedding vector).
    """
    if not text or not text.strip():
        return [0.0] * EMBEDDING_DIM

    model = _get_model()

    # BGE models benefit from a task-specific prefix
    if "bge" in EMBEDDING_MODEL.lower():
        text = f"Represent this sentence for retrieval: {text}"

    embedding = model.encode(
        [text],
        show_progress_bar=False,
        normalize_embeddings=True,
    )

    return embedding[0].tolist()


def embed_query(query: str) -> list[float]:
    """
    Embed a query string (uses query-specific prefix for BGE models).

    Returns:
        List of floats (embedding vector).
    """
    if not query or not query.strip():
        return [0.0] * EMBEDDING_DIM

    model = _get_model()

    # BGE models use different prefix for queries vs documents
    if "bge" in EMBEDDING_MODEL.lower():
        query = f"Represent this sentence for retrieving relevant passages: {query}"

    embedding = model.encode(
        [query],
        show_progress_bar=False,
        normalize_embeddings=True,
    )

    return embedding[0].tolist()


def embed_batch(texts: list[str], batch_size: int = 32) -> list[list[float]]:
    """
    Embed multiple texts in batches for efficiency.

    Args:
        texts: List of text strings to embed.
        batch_size: Number of texts per batch.

    Returns:
        List of embedding vectors (each a list of floats).
    """
    if not texts:
        return []

    model = _get_model()

    # Prepare texts with prefix for BGE models
    prepared = []
    for t in texts:
        if not t or not t.strip():
            prepared.append("")
        elif "bge" in EMBEDDING_MODEL.lower():
            prepared.append(f"Represent this sentence for retrieval: {t}")
        else:
            prepared.append(t)

    embeddings = model.encode(
        prepared,
        batch_size=batch_size,
        show_progress_bar=len(texts) > 50,
        normalize_embeddings=True,
    )

    return [emb.tolist() for emb in embeddings]


def embedding_model_info() -> dict:
    """Return metadata about the current embedding model."""
    return {
        "model_name": EMBEDDING_MODEL,
        "dimension": EMBEDDING_DIM,
        "loaded": _model is not None,
        "provider": "sentence-transformers (local)",
    }
