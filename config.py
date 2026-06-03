"""
Application configuration — loads from .env file.
"""
import os
from dotenv import load_dotenv

load_dotenv()

# ── OpenRouter ──────────────────────────────────────────────
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY", "")
OPENROUTER_MODEL = os.getenv("OPENROUTER_MODEL", "google/gemma-4-31b-it")
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1/chat/completions"

# ── OCR (VLM-based, replaces EasyOCR for scanned pages) ─────
# Model used for page-level OCR of scanned PDFs via OpenRouter.
# Tested working: google/gemma-3-4b-it, nvidia/nemotron-nano-12b-v2-vl:free
OCR_MODEL = os.getenv("OCR_MODEL", "google/gemma-3-4b-it")
OCR_MAX_IMAGE_PX = int(os.getenv("OCR_MAX_IMAGE_PX", "1024"))   # resize longest side before sending
OCR_TIMEOUT_SECS = int(os.getenv("OCR_TIMEOUT_SECS", "120"))


# ── File handling ───────────────────────────────────────────
MAX_FILE_SIZE_MB = int(os.getenv("MAX_FILE_SIZE_MB", "3"))
MAX_FILE_SIZE_BYTES = MAX_FILE_SIZE_MB * 1024 * 1024
UPLOAD_FOLDER = os.getenv("UPLOAD_FOLDER", "uploads")
ALLOWED_EXTENSIONS = {"pdf"}

# ── Database ────────────────────────────────────────────────
DATABASE_URL = os.getenv("DATABASE_URL", "postgresql://raguser:ragpass@localhost:5432/ragdb")

# ── Embeddings ──────────────────────────────────────────────
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")
EMBEDDING_DIM = int(os.getenv("EMBEDDING_DIM", "384"))

# ── Chunking ───────────────────────────────────────────
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "500"))              # approximate tokens per retrieval chunk
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "50"))         # overlap tokens between consecutive chunks
PARENT_CHUNK_SIZE = int(os.getenv("PARENT_CHUNK_SIZE", "1500"))  # parent context window (tokens)
CHILD_CHUNK_SIZE = int(os.getenv("CHILD_CHUNK_SIZE", "256"))  # topic-aware child chunk target (tokens)

# ── Image OCR (significant region detection) ────────────
# Fraction of page area an image must cover to be worth OCR-ing.
# Logos/icons are typically < 2%; scanned inserts are > 5%.
IMAGE_AREA_THRESHOLD = float(os.getenv("IMAGE_AREA_THRESHOLD", "0.04"))  # 4% of page area
IMAGE_MIN_WIDTH_PX   = int(os.getenv("IMAGE_MIN_WIDTH_PX", "80"))       # pixel threshold
IMAGE_MIN_HEIGHT_PX  = int(os.getenv("IMAGE_MIN_HEIGHT_PX", "60"))

# ── Table Summaries ──────────────────────────────────────
# When True, generates a semantic natural-language summary for every table.
# Summaries are used as the embedding content for table chunks.
TABLE_SUMMARY_ENABLED = os.getenv("TABLE_SUMMARY_ENABLED", "true").lower() == "true"
# When True, calls the LLM to write richer table summaries (slower, costs tokens).
TABLE_LLM_SUMMARY     = os.getenv("TABLE_LLM_SUMMARY", "false").lower() == "true"

# ── Retrieval ───────────────────────────────────────────────
TOP_K_CHUNKS = int(os.getenv("TOP_K_CHUNKS", "8"))            # legacy alias for TOP_K_FINAL
TOP_K_CANDIDATES = int(os.getenv("TOP_K_CANDIDATES", "20"))   # candidates before reranking
TOP_K_FINAL = int(os.getenv("TOP_K_FINAL", "8"))              # final chunks after reranking
DENSE_WEIGHT = float(os.getenv("DENSE_WEIGHT", "0.6"))        # hybrid retrieval: dense weight
BM25_WEIGHT = float(os.getenv("BM25_WEIGHT", "0.4"))          # hybrid retrieval: BM25 weight

# ── Reranking ───────────────────────────────────────────────
RERANK_ENABLED = os.getenv("RERANK_ENABLED", "true").lower() == "true"
RERANK_METHOD = os.getenv("RERANK_METHOD", "cross-encoder")   # "cross-encoder" or "llm"

# ── Corrective RAG ─────────────────────────────────────────
CORRECTIVE_RAG_ENABLED = os.getenv("CORRECTIVE_RAG_ENABLED", "true").lower() == "true"
CONFIDENCE_THRESHOLD_HIGH = float(os.getenv("CONFIDENCE_THRESHOLD_HIGH", "0.75"))
CONFIDENCE_THRESHOLD_LOW = float(os.getenv("CONFIDENCE_THRESHOLD_LOW", "0.35"))
MAX_CORRECTIVE_RETRIES = int(os.getenv("MAX_CORRECTIVE_RETRIES", "1"))

# ── Caching ─────────────────────────────────────────────────
QUERY_CACHE_SIZE = int(os.getenv("QUERY_CACHE_SIZE", "128"))
QUERY_CACHE_TTL = int(os.getenv("QUERY_CACHE_TTL", "300"))    # seconds

# ── Fast Path ───────────────────────────────────────────────
FAST_PATH_ENABLED = os.getenv("FAST_PATH_ENABLED", "true").lower() == "true"
FAST_PATH_TOP_K = int(os.getenv("FAST_PATH_TOP_K", "12"))
RERANK_MIN_CANDIDATES = int(os.getenv("RERANK_MIN_CANDIDATES", "4"))
DENSE_SCORE_SKIP_RERANK = float(os.getenv("DENSE_SCORE_SKIP_RERANK", "0.7"))
