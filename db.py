"""
Database Layer — PostgreSQL with pgvector for hybrid search.

Manages connection pooling, schema initialization, CRUD operations,
full-text search (BM25/tsvector), and dense vector search (pgvector).

v2: Added content_hash, embedding tracking, ocr_cache, table_json,
    idempotent ingestion helpers, and table-specific search.
v3: Added 3-layer persistent conversation memory:
    - Layer 1: conversations, conversation_messages
    - Layer 2: conversation_documents, conversation_chunks, conversation_ocr
    - Layer 3: documents, chunks, ocr_cache (permanent knowledge base — unchanged)
"""
import psycopg2
from psycopg2 import pool
from psycopg2.extras import DictCursor, Json
import logging
import json
from contextlib import contextmanager
from config import DATABASE_URL, EMBEDDING_DIM

logger = logging.getLogger(__name__)

# Initialize connection pool globally
# Min 1 connection, max 10 connections
try:
    db_pool = psycopg2.pool.ThreadedConnectionPool(1, 10, DATABASE_URL)
except Exception as e:
    logger.error(f"Failed to initialize PostgreSQL connection pool: {e}")
    db_pool = None


@contextmanager
def get_db():
    """Context manager for database connections from the pool."""
    if not db_pool:
        raise Exception("Database pool not initialized. Check DATABASE_URL.")
    
    conn = db_pool.getconn()
    try:
        # Use DictCursor to get dict-like rows (similar to sqlite3.Row)
        with conn.cursor(cursor_factory=DictCursor) as cursor:
            yield cursor
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        db_pool.putconn(conn)


def init_db():
    """Create all tables, indexes, and extensions."""
    if not db_pool:
        logger.error("Cannot initialize database: connection pool not ready.")
        return

    try:
        with get_db() as cursor:
            # Enable pgvector extension
            cursor.execute("CREATE EXTENSION IF NOT EXISTS vector;")

            cursor.execute(f"""
                -- Main documents table
                CREATE TABLE IF NOT EXISTS documents (
                    id               SERIAL PRIMARY KEY,
                    filename         TEXT NOT NULL,
                    uploaded_at      TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    file_size        INTEGER,
                    page_count       INTEGER,
                    file_hash        TEXT DEFAULT '',
                    processing_status TEXT DEFAULT 'pending'
                );

                -- Content chunks with metadata + embeddings
                CREATE TABLE IF NOT EXISTS chunks (
                    id              SERIAL PRIMARY KEY,
                    document_id     INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
                    content         TEXT NOT NULL,
                    chunk_type      TEXT NOT NULL DEFAULT 'text',
                    page_number     INTEGER,
                    chunk_index     INTEGER,
                    metadata        JSONB DEFAULT '{{}}'::jsonb,
                    section_title   TEXT DEFAULT '',
                    parent_content  TEXT DEFAULT '',
                    embedding       vector({EMBEDDING_DIM}),
                    search_vector   TSVECTOR GENERATED ALWAYS AS (
                        to_tsvector('english', content)
                    ) STORED,
                    content_hash    TEXT DEFAULT '',
                    embedding_model TEXT DEFAULT '',
                    embedding_status TEXT DEFAULT 'pending',
                    table_json      JSONB DEFAULT NULL,
                    ocr_source      BOOLEAN DEFAULT FALSE
                );

                -- OCR cache — stores OCR output per page permanently
                CREATE TABLE IF NOT EXISTS ocr_cache (
                    id          SERIAL PRIMARY KEY,
                    document_id INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
                    page_number INTEGER NOT NULL,
                    ocr_text    TEXT DEFAULT '',
                    ocr_tables  JSONB DEFAULT '[]'::jsonb,
                    created_at  TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    UNIQUE(document_id, page_number)
                );

                CREATE INDEX IF NOT EXISTS idx_chunks_document ON chunks(document_id);
                CREATE INDEX IF NOT EXISTS idx_chunks_type ON chunks(document_id, chunk_type);
                CREATE INDEX IF NOT EXISTS idx_chunks_search ON chunks USING gin(search_vector);
                CREATE INDEX IF NOT EXISTS idx_chunks_content_hash ON chunks(content_hash);
                CREATE INDEX IF NOT EXISTS idx_docs_file_hash ON documents(file_hash);
            """)

            # Create HNSW index for vector similarity search (idempotent)
            try:
                cursor.execute(f"""
                    CREATE INDEX IF NOT EXISTS idx_chunks_embedding
                    ON chunks USING hnsw (embedding vector_cosine_ops)
                    WITH (m = 16, ef_construction = 64);
                """)
            except Exception as e:
                logger.warning(f"Could not create HNSW index (may already exist or need data first): {e}")

            # ── Layer 1: Conversation Memory ─────────────────────────────
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS conversations (
                    id          TEXT PRIMARY KEY,
                    title       TEXT DEFAULT 'New Conversation',
                    created_at  TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    updated_at  TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                );

                CREATE TABLE IF NOT EXISTS conversation_messages (
                    id              SERIAL PRIMARY KEY,
                    conversation_id TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
                    role            TEXT NOT NULL,
                    content         TEXT NOT NULL,
                    sources         JSONB DEFAULT '[]'::jsonb,
                    confidence      JSONB DEFAULT NULL,
                    created_at      TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                );
                CREATE INDEX IF NOT EXISTS idx_conv_msgs_conv
                    ON conversation_messages(conversation_id, created_at);
            """)

            # ── Layer 2: Conversation Document Memory ─────────────────────
            cursor.execute(f"""
                CREATE TABLE IF NOT EXISTS conversation_documents (
                    id              SERIAL PRIMARY KEY,
                    conversation_id TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
                    filename        TEXT NOT NULL,
                    file_path       TEXT NOT NULL,
                    file_hash       TEXT DEFAULT '',
                    file_size       INTEGER,
                    page_count      INTEGER DEFAULT 0,
                    processing_status TEXT DEFAULT 'pending',
                    uploaded_at     TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                );
                CREATE INDEX IF NOT EXISTS idx_conv_docs_conv
                    ON conversation_documents(conversation_id);
                CREATE INDEX IF NOT EXISTS idx_conv_docs_hash
                    ON conversation_documents(conversation_id, file_hash);

                CREATE TABLE IF NOT EXISTS conversation_chunks (
                    id              SERIAL PRIMARY KEY,
                    conv_doc_id     INTEGER NOT NULL REFERENCES conversation_documents(id) ON DELETE CASCADE,
                    conversation_id TEXT NOT NULL,
                    content         TEXT NOT NULL,
                    chunk_type      TEXT NOT NULL DEFAULT 'text',
                    page_number     INTEGER,
                    chunk_index     INTEGER,
                    metadata        JSONB DEFAULT '{{}}'::jsonb,
                    section_title   TEXT DEFAULT '',
                    parent_content  TEXT DEFAULT '',
                    content_hash    TEXT DEFAULT '',
                    embedding_model TEXT DEFAULT '',
                    embedding_status TEXT DEFAULT 'pending',
                    table_json      JSONB DEFAULT NULL,
                    ocr_source      BOOLEAN DEFAULT FALSE,
                    embedding       vector({EMBEDDING_DIM}),
                    search_vector   TSVECTOR GENERATED ALWAYS AS (
                        to_tsvector('english', content)
                    ) STORED
                );
                CREATE INDEX IF NOT EXISTS idx_conv_chunks_doc
                    ON conversation_chunks(conv_doc_id);
                CREATE INDEX IF NOT EXISTS idx_conv_chunks_conv
                    ON conversation_chunks(conversation_id);
                CREATE INDEX IF NOT EXISTS idx_conv_chunks_search
                    ON conversation_chunks USING gin(search_vector);
                CREATE INDEX IF NOT EXISTS idx_conv_chunks_type
                    ON conversation_chunks(conversation_id, chunk_type);

                CREATE TABLE IF NOT EXISTS conversation_ocr (
                    id          SERIAL PRIMARY KEY,
                    conv_doc_id INTEGER NOT NULL REFERENCES conversation_documents(id) ON DELETE CASCADE,
                    page_number INTEGER NOT NULL,
                    ocr_text    TEXT DEFAULT '',
                    ocr_tables  JSONB DEFAULT '[]'::jsonb,
                    created_at  TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    UNIQUE(conv_doc_id, page_number)
                );
            """)

            # HNSW index for conversation chunks
            try:
                cursor.execute(f"""
                    CREATE INDEX IF NOT EXISTS idx_conv_chunks_embedding
                    ON conversation_chunks USING hnsw (embedding vector_cosine_ops)
                    WITH (m = 16, ef_construction = 64);
                """)
            except Exception as e:
                logger.warning(f"Could not create HNSW index for conv_chunks: {e}")

        logger.info("✓ PostgreSQL database initialized with pgvector support")
    except Exception as e:
        logger.error(f"Error initializing PostgreSQL database: {e}")


# ── Migration helper ────────────────────────────────────────
def migrate_db():
    """
    Add new columns to existing tables if they don't exist.
    Safe to run multiple times (idempotent).
    """
    if not db_pool:
        return

    migrations = [
        # chunks table
        ("chunks", "section_title",    "ALTER TABLE chunks ADD COLUMN IF NOT EXISTS section_title TEXT DEFAULT '';"),
        ("chunks", "parent_content",   "ALTER TABLE chunks ADD COLUMN IF NOT EXISTS parent_content TEXT DEFAULT '';"),
        ("chunks", "embedding",        f"ALTER TABLE chunks ADD COLUMN IF NOT EXISTS embedding vector({EMBEDDING_DIM});"),
        ("chunks", "content_hash",     "ALTER TABLE chunks ADD COLUMN IF NOT EXISTS content_hash TEXT DEFAULT '';"),
        ("chunks", "embedding_model",  "ALTER TABLE chunks ADD COLUMN IF NOT EXISTS embedding_model TEXT DEFAULT '';"),
        ("chunks", "embedding_status", "ALTER TABLE chunks ADD COLUMN IF NOT EXISTS embedding_status TEXT DEFAULT 'pending';"),
        ("chunks", "table_json",       "ALTER TABLE chunks ADD COLUMN IF NOT EXISTS table_json JSONB DEFAULT NULL;"),
        ("chunks", "ocr_source",       "ALTER TABLE chunks ADD COLUMN IF NOT EXISTS ocr_source BOOLEAN DEFAULT FALSE;"),
        # documents table
        ("documents", "file_hash",          "ALTER TABLE documents ADD COLUMN IF NOT EXISTS file_hash TEXT DEFAULT '';"),
        ("documents", "processing_status",  "ALTER TABLE documents ADD COLUMN IF NOT EXISTS processing_status TEXT DEFAULT 'pending';"),
    ]

    index_migrations = [
        "CREATE INDEX IF NOT EXISTS idx_chunks_content_hash ON chunks(content_hash);",
        "CREATE INDEX IF NOT EXISTS idx_docs_file_hash ON documents(file_hash);",
    ]

    try:
        with get_db() as cursor:
            for table, col, sql in migrations:
                try:
                    cursor.execute(sql)
                    logger.debug(f"Migration OK: {table}.{col}")
                except Exception as e:
                    logger.debug(f"Migration skipped {table}.{col}: {e}")

            for idx_sql in index_migrations:
                try:
                    cursor.execute(idx_sql)
                except Exception:
                    pass

            # Create ocr_cache table if not exists
            try:
                cursor.execute("""
                    CREATE TABLE IF NOT EXISTS ocr_cache (
                        id          SERIAL PRIMARY KEY,
                        document_id INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
                        page_number INTEGER NOT NULL,
                        ocr_text    TEXT DEFAULT '',
                        ocr_tables  JSONB DEFAULT '[]'::jsonb,
                        created_at  TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                        UNIQUE(document_id, page_number)
                    );
                """)
            except Exception:
                pass

            # v3: Create conversation tables for existing deployments
            try:
                cursor.execute("""
                    CREATE TABLE IF NOT EXISTS conversations (
                        id TEXT PRIMARY KEY,
                        title TEXT DEFAULT 'New Conversation',
                        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                        updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                    );
                    CREATE TABLE IF NOT EXISTS conversation_messages (
                        id SERIAL PRIMARY KEY,
                        conversation_id TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
                        role TEXT NOT NULL,
                        content TEXT NOT NULL,
                        sources JSONB DEFAULT '[]'::jsonb,
                        confidence JSONB DEFAULT NULL,
                        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                    );
                    CREATE INDEX IF NOT EXISTS idx_conv_msgs_conv
                        ON conversation_messages(conversation_id, created_at);
                    CREATE TABLE IF NOT EXISTS conversation_documents (
                        id SERIAL PRIMARY KEY,
                        conversation_id TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
                        filename TEXT NOT NULL,
                        file_path TEXT NOT NULL,
                        file_hash TEXT DEFAULT '',
                        file_size INTEGER,
                        page_count INTEGER DEFAULT 0,
                        processing_status TEXT DEFAULT 'pending',
                        uploaded_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                    );
                    CREATE INDEX IF NOT EXISTS idx_conv_docs_conv
                        ON conversation_documents(conversation_id);
                """)
            except Exception as e:
                logger.debug(f"Conversation table migration: {e}")

    except Exception as e:
        logger.warning(f"Migration failed: {e}")


# ── Document CRUD ───────────────────────────────────────────

def insert_document(filename, file_size, page_count, file_hash=""):
    """Insert a document record and return its ID."""
    with get_db() as cursor:
        cursor.execute(
            """INSERT INTO documents (filename, file_size, page_count, file_hash, processing_status)
               VALUES (%s, %s, %s, %s, 'processing') RETURNING id""",
            (filename, file_size, page_count, file_hash)
        )
        return cursor.fetchone()[0]


def update_document_status(doc_id, status):
    """Set processing_status for a document."""
    with get_db() as cursor:
        cursor.execute(
            "UPDATE documents SET processing_status = %s WHERE id = %s",
            (status, doc_id)
        )


def get_document_by_hash(file_hash):
    """Find an existing document by its file hash. Returns dict or None."""
    if not file_hash:
        return None
    with get_db() as cursor:
        cursor.execute(
            """SELECT id, filename, uploaded_at, file_size, page_count, file_hash, processing_status
               FROM documents WHERE file_hash = %s AND processing_status = 'processed'
               ORDER BY uploaded_at DESC LIMIT 1""",
            (file_hash,)
        )
        row = cursor.fetchone()
        return dict(row) if row else None


def insert_chunks(chunks):
    """Bulk insert chunks. Each chunk is a dict with keys matching the table columns."""
    with get_db() as cursor:
        for c in chunks:
            embedding = c.get("embedding")
            embedding_str = None
            if embedding:
                embedding_str = f"[{','.join(str(v) for v in embedding)}]"

            table_json = c.get("table_json")

            cursor.execute(
                """INSERT INTO chunks
                   (document_id, content, chunk_type, page_number, chunk_index,
                    metadata, section_title, parent_content, embedding,
                    content_hash, embedding_model, embedding_status, table_json, ocr_source)
                   VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)""",
                (
                    c["document_id"],
                    c["content"],
                    c["chunk_type"],
                    c["page_number"],
                    c["chunk_index"],
                    Json(c.get("metadata", {})),
                    c.get("section_title", ""),
                    c.get("parent_content", ""),
                    embedding_str,
                    c.get("content_hash", ""),
                    c.get("embedding_model", ""),
                    c.get("embedding_status", "pending"),
                    Json(table_json) if table_json is not None else None,
                    c.get("ocr_source", False),
                )
            )


def update_chunk_embedding(chunk_id, embedding):
    """Update the embedding for a single chunk."""
    with get_db() as cursor:
        embedding_str = f"[{','.join(str(v) for v in embedding)}]"
        cursor.execute(
            "UPDATE chunks SET embedding = %s WHERE id = %s",
            (embedding_str, chunk_id)
        )


def batch_update_embeddings(chunk_ids, embeddings, model_name=""):
    """Batch update embeddings for multiple chunks, tracking model name."""
    with get_db() as cursor:
        for chunk_id, embedding in zip(chunk_ids, embeddings):
            embedding_str = f"[{','.join(str(v) for v in embedding)}]"
            cursor.execute(
                """UPDATE chunks SET embedding = %s, embedding_model = %s, embedding_status = 'embedded'
                   WHERE id = %s""",
                (embedding_str, model_name, chunk_id)
            )


# ── Search Functions ────────────────────────────────────────

def search_chunks(document_id, query, top_k=8):
    """Full-text search over chunks using PostgreSQL tsvector with ts_rank."""
    with get_db() as cursor:
        cursor.execute(
            """
            SELECT id, content, chunk_type, page_number, chunk_index,
                   metadata, section_title, parent_content, table_json,
                   ts_rank(search_vector, websearch_to_tsquery('english', %s)) AS score
            FROM chunks
            WHERE document_id = %s
              AND search_vector @@ websearch_to_tsquery('english', %s)
            ORDER BY score DESC
            LIMIT %s
            """,
            (query, document_id, query, top_k)
        )
        
        return [dict(r) for r in cursor.fetchall()]


def vector_search(document_id, query_embedding, top_k=8):
    """
    Dense vector similarity search using pgvector cosine distance.

    Returns:
        List of chunk dicts with 'score' (cosine similarity, higher is better).
    """
    with get_db() as cursor:
        embedding_str = f"[{','.join(str(v) for v in query_embedding)}]"
        cursor.execute(
            """
            SELECT id, content, chunk_type, page_number, chunk_index,
                   metadata, section_title, parent_content, table_json,
                   1 - (embedding <=> %s::vector) AS score
            FROM chunks
            WHERE document_id = %s
              AND embedding IS NOT NULL
            ORDER BY embedding <=> %s::vector
            LIMIT %s
            """,
            (embedding_str, document_id, embedding_str, top_k)
        )

        return [dict(r) for r in cursor.fetchall()]


def table_search(document_id, query, top_k=8):
    """Search only table chunks using BM25. For table-priority retrieval."""
    with get_db() as cursor:
        cursor.execute(
            """
            SELECT id, content, chunk_type, page_number, chunk_index,
                   metadata, section_title, parent_content, table_json,
                   ts_rank(search_vector, websearch_to_tsquery('english', %s)) AS score
            FROM chunks
            WHERE document_id = %s
              AND chunk_type = 'table'
              AND search_vector @@ websearch_to_tsquery('english', %s)
            ORDER BY score DESC
            LIMIT %s
            """,
            (query, document_id, query, top_k)
        )
        return [dict(r) for r in cursor.fetchall()]


def table_vector_search(document_id, query_embedding, top_k=8):
    """Dense vector search filtered to table chunks only."""
    with get_db() as cursor:
        embedding_str = f"[{','.join(str(v) for v in query_embedding)}]"
        cursor.execute(
            """
            SELECT id, content, chunk_type, page_number, chunk_index,
                   metadata, section_title, parent_content, table_json,
                   1 - (embedding <=> %s::vector) AS score
            FROM chunks
            WHERE document_id = %s
              AND chunk_type = 'table'
              AND embedding IS NOT NULL
            ORDER BY embedding <=> %s::vector
            LIMIT %s
            """,
            (embedding_str, document_id, embedding_str, top_k)
        )
        return [dict(r) for r in cursor.fetchall()]


def get_chunks_without_embeddings(document_id):
    """Return chunks that don't have embeddings yet (for re-indexing)."""
    with get_db() as cursor:
        cursor.execute(
            """SELECT id, content, chunk_type, page_number, chunk_index,
                      metadata, section_title
               FROM chunks
               WHERE document_id = %s AND (embedding IS NULL OR embedding_status = 'pending')
               ORDER BY page_number, chunk_index""",
            (document_id,)
        )
        return [dict(r) for r in cursor.fetchall()]


def get_chunks_needing_reembed(document_id, current_model):
    """Return chunks embedded with a different model (need re-embedding)."""
    with get_db() as cursor:
        cursor.execute(
            """SELECT id, content, chunk_type, page_number, chunk_index,
                      metadata, section_title
               FROM chunks
               WHERE document_id = %s
                 AND embedding IS NOT NULL
                 AND embedding_model != %s
               ORDER BY page_number, chunk_index""",
            (document_id, current_model)
        )
        return [dict(r) for r in cursor.fetchall()]


def get_all_chunks(document_id):
    """Return all chunks for a document, ordered by page and index."""
    with get_db() as cursor:
        cursor.execute(
            """SELECT id, content, chunk_type, page_number, chunk_index,
                      metadata, section_title, parent_content, table_json
               FROM chunks
               WHERE document_id = %s
               ORDER BY page_number, chunk_index""",
            (document_id,)
        )
        return [dict(r) for r in cursor.fetchall()]


# ── OCR Cache ───────────────────────────────────────────────

def get_cached_ocr(document_id, page_number):
    """Retrieve cached OCR output for a page. Returns dict or None."""
    with get_db() as cursor:
        cursor.execute(
            """SELECT ocr_text, ocr_tables FROM ocr_cache
               WHERE document_id = %s AND page_number = %s""",
            (document_id, page_number)
        )
        row = cursor.fetchone()
        if row:
            return {"ocr_text": row["ocr_text"], "ocr_tables": row["ocr_tables"]}
        return None


def store_ocr_cache(document_id, page_number, ocr_text, ocr_tables=None):
    """Persist OCR output for a page. Upserts on conflict."""
    with get_db() as cursor:
        cursor.execute(
            """INSERT INTO ocr_cache (document_id, page_number, ocr_text, ocr_tables)
               VALUES (%s, %s, %s, %s)
               ON CONFLICT (document_id, page_number)
               DO UPDATE SET ocr_text = EXCLUDED.ocr_text, ocr_tables = EXCLUDED.ocr_tables""",
            (document_id, page_number, ocr_text, Json(ocr_tables or []))
        )


# ── Document Queries ────────────────────────────────────────

def get_documents():
    """Return all uploaded documents."""
    with get_db() as cursor:
        cursor.execute(
            "SELECT id, filename, uploaded_at, file_size, page_count FROM documents ORDER BY uploaded_at DESC"
        )
        return [dict(r) for r in cursor.fetchall()]


def get_document(doc_id):
    """Return a single document by ID."""
    with get_db() as cursor:
        cursor.execute(
            "SELECT id, filename, uploaded_at, file_size, page_count, file_hash, processing_status FROM documents WHERE id = %s",
            (doc_id,)
        )
        row = cursor.fetchone()
        return dict(row) if row else None


def get_document_filename(doc_id):
    """Return just the filename for a document."""
    doc = get_document(doc_id)
    return doc["filename"] if doc else "unknown"


def delete_document(doc_id):
    """Delete a document and all its chunks (cascade)."""
    with get_db() as cursor:
        cursor.execute("DELETE FROM documents WHERE id = %s", (doc_id,))


def get_embedding_stats(document_id):
    """Return embedding statistics for a document."""
    with get_db() as cursor:
        cursor.execute(
            """SELECT
                 COUNT(*) as total_chunks,
                 COUNT(embedding) as embedded_chunks,
                 COUNT(CASE WHEN embedding_status = 'embedded' THEN 1 END) as confirmed_embedded
               FROM chunks WHERE document_id = %s""",
            (document_id,)
        )
        row = cursor.fetchone()
        return dict(row) if row else {"total_chunks": 0, "embedded_chunks": 0, "confirmed_embedded": 0}


# ═══════════════════════════════════════════════════════════════
# LAYER 1: Conversation Memory Helpers
# ═══════════════════════════════════════════════════════════════

def create_conversation(conv_id: str, title: str = "New Conversation"):
    """Create a new conversation record. Idempotent (does nothing if exists)."""
    with get_db() as cursor:
        cursor.execute(
            """INSERT INTO conversations (id, title)
               VALUES (%s, %s)
               ON CONFLICT (id) DO NOTHING""",
            (conv_id, title)
        )


def get_conversation(conv_id: str):
    """Return conversation metadata dict or None."""
    with get_db() as cursor:
        cursor.execute(
            "SELECT id, title, created_at, updated_at FROM conversations WHERE id = %s",
            (conv_id,)
        )
        row = cursor.fetchone()
        return dict(row) if row else None


def list_conversations():
    """Return all conversations ordered by most recently updated."""
    with get_db() as cursor:
        cursor.execute(
            """SELECT c.id, c.title, c.created_at, c.updated_at,
                      COUNT(m.id) AS message_count
               FROM conversations c
               LEFT JOIN conversation_messages m ON m.conversation_id = c.id
               GROUP BY c.id
               ORDER BY c.updated_at DESC"""
        )
        return [dict(r) for r in cursor.fetchall()]


def update_conversation_title(conv_id: str, title: str):
    """Update conversation title and bump updated_at."""
    with get_db() as cursor:
        cursor.execute(
            """UPDATE conversations
               SET title = %s, updated_at = CURRENT_TIMESTAMP
               WHERE id = %s""",
            (title, conv_id)
        )


def touch_conversation(conv_id: str):
    """Bump updated_at timestamp (called on every new message)."""
    with get_db() as cursor:
        cursor.execute(
            "UPDATE conversations SET updated_at = CURRENT_TIMESTAMP WHERE id = %s",
            (conv_id,)
        )


def delete_conversation(conv_id: str):
    """Delete a conversation and all its data (cascade)."""
    with get_db() as cursor:
        cursor.execute("DELETE FROM conversations WHERE id = %s", (conv_id,))


def save_message(conv_id: str, role: str, content: str,
                 sources=None, confidence=None) -> int:
    """Persist a chat message. Returns the new message ID."""
    with get_db() as cursor:
        cursor.execute(
            """INSERT INTO conversation_messages
               (conversation_id, role, content, sources, confidence)
               VALUES (%s, %s, %s, %s, %s)
               RETURNING id""",
            (conv_id, role, content,
             Json(sources or []),
             Json(confidence) if confidence else None)
        )
        msg_id = cursor.fetchone()[0]
    touch_conversation(conv_id)
    return msg_id


def get_messages(conv_id: str):
    """Return all messages for a conversation in chronological order."""
    with get_db() as cursor:
        cursor.execute(
            """SELECT id, role, content, sources, confidence, created_at
               FROM conversation_messages
               WHERE conversation_id = %s
               ORDER BY created_at ASC""",
            (conv_id,)
        )
        return [dict(r) for r in cursor.fetchall()]


# ═══════════════════════════════════════════════════════════════
# LAYER 2: Conversation Document Memory Helpers
# ═══════════════════════════════════════════════════════════════

def insert_conv_document(conv_id: str, filename: str, file_path: str,
                         file_hash: str, file_size: int) -> int:
    """Insert a conversation-scoped document. Returns new doc ID."""
    with get_db() as cursor:
        cursor.execute(
            """INSERT INTO conversation_documents
               (conversation_id, filename, file_path, file_hash,
                file_size, processing_status)
               VALUES (%s, %s, %s, %s, %s, 'processing')
               RETURNING id""",
            (conv_id, filename, file_path, file_hash, file_size)
        )
        return cursor.fetchone()[0]


def get_conv_document_by_hash(conv_id: str, file_hash: str):
    """Find an existing conv document by hash within the same conversation."""
    if not file_hash:
        return None
    with get_db() as cursor:
        cursor.execute(
            """SELECT id, filename, file_path, file_size, page_count,
                      file_hash, processing_status, uploaded_at
               FROM conversation_documents
               WHERE conversation_id = %s
                 AND file_hash = %s
                 AND processing_status = 'processed'
               ORDER BY uploaded_at DESC LIMIT 1""",
            (conv_id, file_hash)
        )
        row = cursor.fetchone()
        return dict(row) if row else None


def get_conv_documents(conv_id: str):
    """Return all documents in a conversation."""
    with get_db() as cursor:
        cursor.execute(
            """SELECT id, filename, file_path, file_size, page_count,
                      file_hash, processing_status, uploaded_at
               FROM conversation_documents
               WHERE conversation_id = %s
               ORDER BY uploaded_at ASC""",
            (conv_id,)
        )
        return [dict(r) for r in cursor.fetchall()]


def update_conv_document_status(conv_doc_id: int, status: str,
                                page_count: int = None):
    """Update processing status and optionally page count."""
    with get_db() as cursor:
        if page_count is not None:
            cursor.execute(
                """UPDATE conversation_documents
                   SET processing_status = %s, page_count = %s
                   WHERE id = %s""",
                (status, page_count, conv_doc_id)
            )
        else:
            cursor.execute(
                "UPDATE conversation_documents SET processing_status = %s WHERE id = %s",
                (status, conv_doc_id)
            )


def delete_conv_document(conv_doc_id: int):
    """Delete a conversation document and all its chunks/OCR (cascade)."""
    with get_db() as cursor:
        cursor.execute(
            "DELETE FROM conversation_documents WHERE id = %s", (conv_doc_id,)
        )


def insert_conv_chunks(chunks):
    """Bulk insert chunks into conversation_chunks table."""
    with get_db() as cursor:
        for c in chunks:
            embedding = c.get("embedding")
            embedding_str = None
            if embedding:
                embedding_str = f"[{','.join(str(v) for v in embedding)}]"

            table_json = c.get("table_json")

            cursor.execute(
                """INSERT INTO conversation_chunks
                   (conv_doc_id, conversation_id, content, chunk_type,
                    page_number, chunk_index, metadata, section_title,
                    parent_content, embedding, content_hash, embedding_model,
                    embedding_status, table_json, ocr_source)
                   VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s,
                           %s, %s, %s, %s, %s)""",
                (
                    c["conv_doc_id"],
                    c["conversation_id"],
                    c["content"],
                    c["chunk_type"],
                    c["page_number"],
                    c["chunk_index"],
                    Json(c.get("metadata", {})),
                    c.get("section_title", ""),
                    c.get("parent_content", ""),
                    embedding_str,
                    c.get("content_hash", ""),
                    c.get("embedding_model", ""),
                    c.get("embedding_status", "pending"),
                    Json(table_json) if table_json is not None else None,
                    c.get("ocr_source", False),
                )
            )


def get_conv_chunks_without_embeddings(conv_doc_id: int):
    """Return conversation chunks missing embeddings."""
    with get_db() as cursor:
        cursor.execute(
            """SELECT id, content, chunk_type, page_number, chunk_index, metadata
               FROM conversation_chunks
               WHERE conv_doc_id = %s
                 AND (embedding IS NULL OR embedding_status = 'pending')
               ORDER BY page_number, chunk_index""",
            (conv_doc_id,)
        )
        return [dict(r) for r in cursor.fetchall()]


def batch_update_conv_embeddings(chunk_ids, embeddings, model_name=""):
    """Batch update embeddings in conversation_chunks."""
    with get_db() as cursor:
        for chunk_id, embedding in zip(chunk_ids, embeddings):
            embedding_str = f"[{','.join(str(v) for v in embedding)}]"
            cursor.execute(
                """UPDATE conversation_chunks
                   SET embedding = %s, embedding_model = %s, embedding_status = 'embedded'
                   WHERE id = %s""",
                (embedding_str, model_name, chunk_id)
            )


def get_all_conv_chunks(conv_id: str):
    """Return all chunks for a conversation ordered by doc, page, index."""
    with get_db() as cursor:
        cursor.execute(
            """SELECT cc.id, cc.content, cc.chunk_type, cc.page_number,
                      cc.chunk_index, cc.metadata, cc.section_title,
                      cc.parent_content, cc.table_json, cc.conv_doc_id,
                      cd.filename AS source_filename
               FROM conversation_chunks cc
               JOIN conversation_documents cd ON cd.id = cc.conv_doc_id
               WHERE cc.conversation_id = %s
               ORDER BY cc.conv_doc_id, cc.page_number, cc.chunk_index""",
            (conv_id,)
        )
        return [dict(r) for r in cursor.fetchall()]


# ── Search: Conversation Layer ──────────────────────────────

def search_conv_chunks(conv_id: str, query: str, top_k: int = 8):
    """BM25 full-text search over a conversation's chunks."""
    with get_db() as cursor:
        cursor.execute(
            """
            SELECT cc.id, cc.content, cc.chunk_type, cc.page_number,
                   cc.chunk_index, cc.metadata, cc.section_title,
                   cc.parent_content, cc.table_json, cc.conv_doc_id,
                   cd.filename AS source_filename,
                   ts_rank(cc.search_vector,
                           websearch_to_tsquery('english', %s)) AS score
            FROM conversation_chunks cc
            JOIN conversation_documents cd ON cd.id = cc.conv_doc_id
            WHERE cc.conversation_id = %s
              AND cc.search_vector @@ websearch_to_tsquery('english', %s)
            ORDER BY score DESC
            LIMIT %s
            """,
            (query, conv_id, query, top_k)
        )
        return [dict(r) for r in cursor.fetchall()]


def vector_search_conv(conv_id: str, query_embedding, top_k: int = 8):
    """Dense vector search over a conversation's chunks."""
    with get_db() as cursor:
        embedding_str = f"[{','.join(str(v) for v in query_embedding)}]"
        cursor.execute(
            """
            SELECT cc.id, cc.content, cc.chunk_type, cc.page_number,
                   cc.chunk_index, cc.metadata, cc.section_title,
                   cc.parent_content, cc.table_json, cc.conv_doc_id,
                   cd.filename AS source_filename,
                   1 - (cc.embedding <=> %s::vector) AS score
            FROM conversation_chunks cc
            JOIN conversation_documents cd ON cd.id = cc.conv_doc_id
            WHERE cc.conversation_id = %s
              AND cc.embedding IS NOT NULL
            ORDER BY cc.embedding <=> %s::vector
            LIMIT %s
            """,
            (embedding_str, conv_id, embedding_str, top_k)
        )
        return [dict(r) for r in cursor.fetchall()]


def table_search_conv(conv_id: str, query: str, top_k: int = 8):
    """BM25 search restricted to table chunks in a conversation."""
    with get_db() as cursor:
        cursor.execute(
            """
            SELECT cc.id, cc.content, cc.chunk_type, cc.page_number,
                   cc.chunk_index, cc.metadata, cc.section_title,
                   cc.parent_content, cc.table_json, cc.conv_doc_id,
                   cd.filename AS source_filename,
                   ts_rank(cc.search_vector,
                           websearch_to_tsquery('english', %s)) AS score
            FROM conversation_chunks cc
            JOIN conversation_documents cd ON cd.id = cc.conv_doc_id
            WHERE cc.conversation_id = %s
              AND cc.chunk_type = 'table'
              AND cc.search_vector @@ websearch_to_tsquery('english', %s)
            ORDER BY score DESC
            LIMIT %s
            """,
            (query, conv_id, query, top_k)
        )
        return [dict(r) for r in cursor.fetchall()]


def table_vector_search_conv(conv_id: str, query_embedding, top_k: int = 8):
    """Dense search restricted to table chunks in a conversation."""
    with get_db() as cursor:
        embedding_str = f"[{','.join(str(v) for v in query_embedding)}]"
        cursor.execute(
            """
            SELECT cc.id, cc.content, cc.chunk_type, cc.page_number,
                   cc.chunk_index, cc.metadata, cc.section_title,
                   cc.parent_content, cc.table_json, cc.conv_doc_id,
                   cd.filename AS source_filename,
                   1 - (cc.embedding <=> %s::vector) AS score
            FROM conversation_chunks cc
            JOIN conversation_documents cd ON cd.id = cc.conv_doc_id
            WHERE cc.conversation_id = %s
              AND cc.chunk_type = 'table'
              AND cc.embedding IS NOT NULL
            ORDER BY cc.embedding <=> %s::vector
            LIMIT %s
            """,
            (embedding_str, conv_id, embedding_str, top_k)
        )
        return [dict(r) for r in cursor.fetchall()]


# ── OCR: Conversation Layer ─────────────────────────────────

def store_conv_ocr(conv_doc_id: int, page_number: int,
                   ocr_text: str, ocr_tables=None):
    """Persist OCR output for a conversation document page."""
    with get_db() as cursor:
        cursor.execute(
            """INSERT INTO conversation_ocr
               (conv_doc_id, page_number, ocr_text, ocr_tables)
               VALUES (%s, %s, %s, %s)
               ON CONFLICT (conv_doc_id, page_number)
               DO UPDATE SET ocr_text = EXCLUDED.ocr_text,
                             ocr_tables = EXCLUDED.ocr_tables""",
            (conv_doc_id, page_number, ocr_text, Json(ocr_tables or []))
        )


def get_conv_ocr(conv_doc_id: int, page_number: int):
    """Retrieve cached OCR for a conversation document page."""
    with get_db() as cursor:
        cursor.execute(
            """SELECT ocr_text, ocr_tables FROM conversation_ocr
               WHERE conv_doc_id = %s AND page_number = %s""",
            (conv_doc_id, page_number)
        )
        row = cursor.fetchone()
        if row:
            return {"ocr_text": row["ocr_text"], "ocr_tables": row["ocr_tables"]}
        return None


if __name__ == "__main__":
    init_db()
