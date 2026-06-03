"""
conversation_manager.py — Orchestrates all conversation-scoped operations.

Handles the full ingestion pipeline for conversation-level documents:
  1. Idempotent file-hash check
  2. OCR on EVERY page (native text + OCR always both run)
  3. Reconcile native + OCR text per page
  4. Chunking with content_hash, table_json, ocr_source
  5. Embedding generation and storage

Also provides multi-source retrieval that fuses:
  - Conversation document chunks (Layer 2) — boosted 1.5×
  - Permanent knowledge base chunks (Layer 3)
"""
import os
import uuid
import logging
from config import UPLOAD_FOLDER, EMBEDDING_MODEL, TOP_K_CANDIDATES

from db import (
    create_conversation, get_conversation, list_conversations,
    insert_conv_document, get_conv_document_by_hash, get_conv_documents,
    update_conv_document_status,
    insert_conv_chunks, get_conv_chunks_without_embeddings,
    batch_update_conv_embeddings, get_all_conv_chunks,
    store_conv_ocr, get_conv_ocr,
    save_message, get_messages,
    delete_conversation as _delete_conversation,
    delete_conv_document as _delete_conv_doc,
)
from pdf_processor import process_pdf, compute_file_hash
from chunker import create_chunks
from embeddings import embed_batch, embed_query

logger = logging.getLogger(__name__)


# ── Conversation Lifecycle ───────────────────────────────────

def new_conversation(title: str = "New Conversation") -> dict:
    """Create a new persistent conversation. Returns the conversation dict."""
    conv_id = "conv_" + uuid.uuid4().hex[:16]
    create_conversation(conv_id, title)
    logger.info(f"Created conversation: {conv_id}")
    return {"id": conv_id, "title": title}


def load_conversation(conv_id: str) -> dict:
    """
    Load a full conversation: metadata + messages + documents.
    Returns a dict ready to send to the frontend.
    """
    conv = get_conversation(conv_id)
    if not conv:
        return None

    messages = get_messages(conv_id)
    documents = get_conv_documents(conv_id)

    # Convert timestamps to ISO strings for JSON serialisation
    def _to_str(v):
        return v.isoformat() if hasattr(v, "isoformat") else str(v) if v else None

    return {
        "id": conv["id"],
        "title": conv["title"],
        "created_at": _to_str(conv["created_at"]),
        "updated_at": _to_str(conv["updated_at"]),
        "messages": [
            {
                "id": m["id"],
                "role": m["role"],
                "content": m["content"],
                "sources": m["sources"] or [],
                "confidence": m["confidence"],
                "created_at": _to_str(m["created_at"]),
            }
            for m in messages
        ],
        "documents": [
            {
                "id": d["id"],
                "filename": d["filename"],
                "file_size": d["file_size"],
                "page_count": d["page_count"],
                "processing_status": d["processing_status"],
                "uploaded_at": _to_str(d["uploaded_at"]),
            }
            for d in documents
        ],
    }


def delete_conversation_and_data(conv_id: str):
    """Delete a conversation and ALL associated data (cascade in DB)."""
    _delete_conversation(conv_id)
    logger.info(f"Deleted conversation {conv_id} and all associated data")


def delete_conv_document_and_data(conv_doc_id: int):
    """Delete a single conversation document and its chunks/OCR (cascade)."""
    _delete_conv_doc(conv_doc_id)
    logger.info(f"Deleted conversation document {conv_doc_id}")


# ── Ingestion Pipeline ───────────────────────────────────────

def _reconcile_page_text(native_text: str, ocr_text: str) -> str:
    """
    Merge native text and OCR text for a page.
    Strategy: use whichever is longer (more content), appending unique
    lines from the shorter source that aren't already present.
    """
    native = (native_text or "").strip()
    ocr = (ocr_text or "").strip()

    if not native and not ocr:
        return ""
    if not native:
        return ocr
    if not ocr:
        return native

    # Use the longer one as base, add unique lines from the shorter one
    base, extra = (native, ocr) if len(native) >= len(ocr) else (ocr, native)
    base_lower = base.lower()

    extra_lines = []
    for line in extra.split("\n"):
        stripped = line.strip()
        if stripped and stripped.lower() not in base_lower:
            extra_lines.append(stripped)

    if extra_lines:
        return base + "\n" + " ".join(extra_lines)
    return base


def _embed_conv_chunks(conv_doc_id: int) -> int:
    """Generate and store embeddings for un-embedded conversation chunks."""
    chunks = get_conv_chunks_without_embeddings(conv_doc_id)
    if not chunks:
        return 0

    texts = [c["content"] for c in chunks]
    chunk_ids = [c["id"] for c in chunks]

    logger.info(f"Embedding {len(texts)} chunks for conv_doc {conv_doc_id}...")
    embeddings = embed_batch(texts)
    batch_update_conv_embeddings(chunk_ids, embeddings, model_name=EMBEDDING_MODEL)
    logger.info(f"✓ Stored {len(embeddings)} embeddings for conv_doc {conv_doc_id}")
    return len(embeddings)


def ingest_conv_document(conv_id: str, filepath: str,
                          filename: str, file_size: int) -> dict:
    """
    Full ingestion pipeline for a file uploaded to a conversation.

    Steps:
      1. Compute file hash — skip if same file already in this conversation
      2. Insert conversation_documents record
      3. Extract native text + run OCR on EVERY page
      4. Reconcile native + OCR per page
      5. Cache OCR output to conversation_ocr
      6. Chunk reconciled content (with table_json, content_hash, ocr_source)
      7. Remap chunks to conversation_chunks schema
      8. Insert chunks → embed → mark processed

    Returns summary dict.
    """
    file_hash = compute_file_hash(filepath)

    # Idempotent check — same file already in this conversation
    existing = get_conv_document_by_hash(conv_id, file_hash)
    if existing:
        logger.info(f"File already in conversation {conv_id}: {existing['filename']}")
        return {
            "already_exists": True,
            "document": {
                "id": existing["id"],
                "filename": existing["filename"],
                "page_count": existing["page_count"],
            }
        }

    # Insert document record
    conv_doc_id = insert_conv_document(
        conv_id=conv_id,
        filename=filename,
        file_path=filepath,
        file_hash=file_hash,
        file_size=file_size,
    )

    try:
        logger.info(f"Processing PDF for conversation {conv_id}: {filename}")

        # OCR cache loader for this conv document
        def ocr_cache_loader(page_number):
            return get_conv_ocr(conv_doc_id, page_number)

        # Run extraction — OCR runs on EVERY page (per user clarification)
        processed = process_pdf(
            filepath,
            ocr_cache_loader=ocr_cache_loader,
            ocr_all_pages=True,   # always OCR, even native pages
        )

        page_count = processed["page_count"]

        # Persist OCR output for every page that was freshly OCR'd
        for ocr_page in processed.get("ocr_pages", []):
            store_conv_ocr(
                conv_doc_id,
                ocr_page["page_number"],
                ocr_page["ocr_text"],
                ocr_page.get("ocr_tables", []),
            )

        # Update page count
        update_conv_document_status(conv_doc_id, "processing", page_count=page_count)

        # Use chunker with a sentinel document_id; we remap to conv schema below
        _SENTINEL_DOC_ID = -1
        raw_chunks = create_chunks(_SENTINEL_DOC_ID, processed)

        # Remap chunks to conversation_chunks schema
        conv_chunks = []
        for c in raw_chunks:
            conv_chunk = dict(c)
            conv_chunk["conv_doc_id"] = conv_doc_id
            conv_chunk["conversation_id"] = conv_id
            # Remove the permanent-doc field (not needed in conv schema)
            conv_chunk.pop("document_id", None)
            conv_chunks.append(conv_chunk)

        if conv_chunks:
            insert_conv_chunks(conv_chunks)

        # Embed
        embed_count = _embed_conv_chunks(conv_doc_id)

        # Mark complete
        update_conv_document_status(conv_doc_id, "processed", page_count=page_count)

        text_chunks = sum(1 for c in conv_chunks if c["chunk_type"] == "text")
        table_chunks = sum(1 for c in conv_chunks if c["chunk_type"] == "table")
        ocr_pages_cached = len(processed.get("ocr_pages", []))

        logger.info(
            f"✓ Conv doc processed: {filename} — "
            f"{page_count}p, {text_chunks}t, {table_chunks}tbl, "
            f"{embed_count} embeddings, {ocr_pages_cached} OCR pages cached"
        )

        return {
            "already_exists": False,
            "document": {
                "id": conv_doc_id,
                "filename": filename,
                "page_count": page_count,
                "text_chunks": text_chunks,
                "table_chunks": table_chunks,
                "total_chunks": len(conv_chunks),
                "embeddings": embed_count,
                "ocr_pages_cached": ocr_pages_cached,
            }
        }

    except Exception as e:
        update_conv_document_status(conv_doc_id, "failed")
        logger.error(f"Ingestion failed for {filename}: {e}", exc_info=True)
        raise


# ── Multi-Source Retrieval ───────────────────────────────────

from db import (
    search_conv_chunks, vector_search_conv,
    table_search_conv, table_vector_search_conv,
    search_chunks, vector_search, table_search, table_vector_search,
    get_all_chunks,
)
from cache import (
    get_cached_query_embedding, cache_query_embedding,
    get_cached_retrieval, cache_retrieval,
)


def _embed_query_cached(query: str):
    cached = get_cached_query_embedding(query)
    if cached is not None:
        return cached
    embedding = embed_query(query)
    cache_query_embedding(query, embedding)
    return embedding


def _rrf(ranked_lists, k=60):
    """Reciprocal Rank Fusion over multiple ranked chunk lists."""
    scores = {}
    chunks_by_id = {}
    for ranked_list in ranked_lists:
        for rank, chunk in enumerate(ranked_list):
            cid = chunk.get("id", id(chunk))
            if cid not in chunks_by_id:
                chunks_by_id[cid] = chunk.copy()
                scores[cid] = 0.0
            scores[cid] += 1.0 / (k + rank + 1)
    result = []
    for cid, chunk in chunks_by_id.items():
        chunk["score"] = scores[cid]
        chunk["fusion_score"] = scores[cid]
        result.append(chunk)
    result.sort(key=lambda x: x["fusion_score"], reverse=True)
    return result


def retrieve_for_conversation(
    conv_id: str,
    query: str,
    top_k: int = None,
    query_type: str = None,
    global_doc_ids: list = None,
    return_debug: bool = False,
):
    """
    Multi-source hybrid retrieval fusing:
      - Conversation-level chunks (Layer 2) — boosted 1.5×
      - Permanent knowledge base chunks (Layer 3) for specified doc_ids

    Per user clarification: chat is scoped to conversation docs + permanent KB.

    Args:
        conv_id: Conversation ID.
        query: User's query.
        top_k: Total candidates to return.
        query_type: 'factual', 'table_lookup', 'general', etc.
        global_doc_ids: List of permanent KB doc IDs to also search.
        return_debug: If True, return (chunks, debug_info).
    """
    if top_k is None:
        top_k = TOP_K_CANDIDATES

    # ── Cache check ──────────────────────────────────────────
    cache_key = f"{conv_id}|{query}"
    cached = get_cached_retrieval(conv_id, query)
    if cached is not None:
        debug_info = {"method": "cached", "cache_hit": True}
        result = cached[:top_k]
        return (result, debug_info) if return_debug else result

    debug_info = {
        "method": "multi_source",
        "cache_hit": False,
        "conv_results": 0,
        "global_results": 0,
    }

    query_embedding = _embed_query_cached(query)
    is_table_query = query_type == "table_lookup"

    # ── Layer 2: Conversation document search ───────────────
    conv_dense, conv_bm25 = [], []
    try:
        conv_dense = vector_search_conv(conv_id, query_embedding, top_k=top_k)
    except Exception as e:
        logger.debug(f"Conv dense search failed: {e}")
    try:
        conv_bm25 = search_conv_chunks(conv_id, query, top_k=top_k)
    except Exception as e:
        logger.debug(f"Conv BM25 search failed: {e}")

    # Table-priority boost for table queries
    if is_table_query:
        try:
            tbl_dense = table_vector_search_conv(conv_id, query_embedding, top_k=top_k)
            tbl_bm25 = table_search_conv(conv_id, query, top_k=top_k)
            # Prefix table results to give them higher rank in RRF
            conv_dense = tbl_dense + [c for c in conv_dense
                                       if c["id"] not in {x["id"] for x in tbl_dense}]
            conv_bm25 = tbl_bm25 + [c for c in conv_bm25
                                      if c["id"] not in {x["id"] for x in tbl_bm25}]
        except Exception as e:
            logger.debug(f"Conv table search failed: {e}")

    conv_fused = _rrf([conv_dense, conv_bm25]) if (conv_dense or conv_bm25) else []

    # Apply 1.5× score boost to conversation chunks (higher priority)
    for c in conv_fused:
        c["score"] = c.get("score", 0) * 1.5
        c["fusion_score"] = c.get("fusion_score", 0) * 1.5
        c["_source_layer"] = "conversation"

    debug_info["conv_results"] = len(conv_fused)

    # ── Layer 3: Permanent KB search ─────────────────────────
    global_fused = []
    if global_doc_ids:
        for doc_id in global_doc_ids:
            try:
                g_dense = vector_search(doc_id, query_embedding, top_k=top_k // 2)
                g_bm25 = search_chunks(doc_id, query, top_k=top_k // 2)
                if is_table_query:
                    g_tbl = table_search(doc_id, query, top_k=top_k // 2)
                    g_tbl_dense = table_vector_search(doc_id, query_embedding, top_k=top_k // 2)
                    g_dense = g_tbl_dense + [x for x in g_dense
                                              if x["id"] not in {y["id"] for y in g_tbl_dense}]
                    g_bm25 = g_tbl + [x for x in g_bm25
                                       if x["id"] not in {y["id"] for y in g_tbl}]
                fused = _rrf([g_dense, g_bm25])
                for c in fused:
                    c["_source_layer"] = "global"
                global_fused.extend(fused)
            except Exception as e:
                logger.debug(f"Global KB search for doc {doc_id} failed: {e}")

        # Sort global results by score
        global_fused.sort(key=lambda x: x.get("score", 0), reverse=True)
        global_fused = global_fused[:top_k]

    debug_info["global_results"] = len(global_fused)

    # ── Merge: dedup by ID, sort by score ────────────────────
    seen_ids = set()
    combined = []
    for c in conv_fused + global_fused:
        cid = c.get("id")
        if cid not in seen_ids:
            seen_ids.add(cid)
            combined.append(c)

    combined.sort(key=lambda x: x.get("score", 0), reverse=True)
    results = combined[:top_k]

    # Fallback: if nothing found anywhere, return first conv chunks
    if not results:
        results = get_all_conv_chunks(conv_id)[:top_k]
        debug_info["method"] = "fallback"

    cache_retrieval(conv_id, query, results)

    logger.info(
        f"Retrieved {len(results)} chunks for conv {conv_id} "
        f"({debug_info['conv_results']} conv, {debug_info['global_results']} global) "
        f"via {debug_info['method']}"
    )

    return (results, debug_info) if return_debug else results
