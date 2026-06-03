"""
Flask Application — Main entry point for the PDF RAG Chatbot.

v3 upgrades:
  - Persistent ChatGPT-style conversation system
  - 3-layer memory: conversations → conv documents → permanent KB
  - All chat history and uploaded files survive restarts
  - Multi-source retrieval: conversation docs (boosted) + global KB
  - Messages persisted to DB on every turn
  - Explicit-only deletion (no auto-cleanup)

Endpoints:
    GET  /                                           → Serve UI
    POST /api/conversations                          → Create conversation
    GET  /api/conversations                          → List all conversations
    GET  /api/conversations/<id>                     → Load conversation (messages + docs)
    DELETE /api/conversations/<id>                   → Delete conversation + all data
    PATCH /api/conversations/<id>/title              → Rename conversation
    POST /api/conversations/<id>/upload              → Upload file to conversation
    GET  /api/conversations/<id>/documents           → List docs in conversation
    DELETE /api/conversations/<id>/documents/<doc_id>→ Delete one conv document
    POST /api/conversations/<id>/chat                → Chat in conversation (persisted)
    GET  /api/documents                              → List global KB documents
    POST /api/upload                                 → Upload to global KB
    DELETE /api/documents/<id>                       → Delete from global KB
    POST /api/documents/<id>/reindex                 → Reindex global KB doc
"""
import os
import time
import logging
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
from werkzeug.utils import secure_filename

from config import (
    UPLOAD_FOLDER, MAX_FILE_SIZE_BYTES, MAX_FILE_SIZE_MB, ALLOWED_EXTENSIONS,
    TOP_K_CANDIDATES, TOP_K_FINAL, EMBEDDING_MODEL,
)
from db import (
    init_db, migrate_db,
    insert_document, insert_chunks, get_documents, get_document, delete_document,
    get_chunks_without_embeddings, batch_update_embeddings, get_embedding_stats,
    get_document_by_hash, update_document_status,
    get_cached_ocr, store_ocr_cache,
    # Conversation helpers
    list_conversations, get_conversation, delete_conversation,
    update_conversation_title, get_conv_documents,
    save_message, get_messages,
    delete_conv_document as _db_delete_conv_doc,
)
from conversation_manager import (
    new_conversation, load_conversation, ingest_conv_document,
    retrieve_for_conversation,
    delete_conversation_and_data, delete_conv_document_and_data,
)
from pdf_processor import process_pdf, compute_file_hash
from chunker import create_chunks
from embeddings import embed_batch, embed_query, embedding_model_info
from retriever import retrieve, format_context
from query_processor import process_query
from reranker import rerank
from corrective_rag import corrective_retrieve
from confidence import compute_confidence
from llm import generate_answer
from debug import DebugCollector, build_debug_payload
from cache import clear_document_cache, cache_stats

# ── Setup ─────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
)
logger = logging.getLogger(__name__)

app = Flask(__name__, static_folder="static")
CORS(app)

os.makedirs(UPLOAD_FOLDER, exist_ok=True)

init_db()
migrate_db()


def _allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


def _safe_save(file_data, filename) -> tuple:
    """Save uploaded bytes to disk with dedup filename. Returns (filepath, filename)."""
    filename = secure_filename(filename)
    filepath = os.path.join(UPLOAD_FOLDER, filename)
    base, ext = os.path.splitext(filename)
    counter = 1
    while os.path.exists(filepath):
        filename = f"{base}_{counter}{ext}"
        filepath = os.path.join(UPLOAD_FOLDER, filename)
        counter += 1
    with open(filepath, "wb") as f:
        f.write(file_data)
    return filepath, filename


def _embed_chunks(doc_id):
    """Generate and store embeddings for un-embedded global KB chunks."""
    chunks = get_chunks_without_embeddings(doc_id)
    if not chunks:
        return 0
    texts = [c["content"] for c in chunks]
    chunk_ids = [c["id"] for c in chunks]
    logger.info(f"Embedding {len(texts)} chunks for doc {doc_id}...")
    embeddings = embed_batch(texts)
    batch_update_embeddings(chunk_ids, embeddings, model_name=EMBEDDING_MODEL)
    return len(embeddings)


def _read_file(file) -> tuple:
    """Read, validate and return (file_data, filename, file_size) or raise."""
    file_data = file.read()
    file_size = len(file_data)
    if file_size > MAX_FILE_SIZE_BYTES:
        raise ValueError(f"File too large. Maximum size is {MAX_FILE_SIZE_MB} MB.")
    if file_size == 0:
        raise ValueError("File is empty.")
    if not _allowed_file(file.filename):
        raise ValueError("Only PDF files are allowed.")
    return file_data, file.filename, file_size


def _timestamps_to_str(d: dict) -> dict:
    """Convert any datetime values in a dict to ISO strings."""
    out = {}
    for k, v in d.items():
        out[k] = v.isoformat() if hasattr(v, "isoformat") else v
    return out


# ── Static Files ──────────────────────────────────────────────
@app.route("/")
def index():
    return send_from_directory("static", "index.html")


@app.route("/static/<path:filename>")
def serve_static(filename):
    return send_from_directory("static", filename)


# ═══════════════════════════════════════════════════════════════
# CONVERSATION ENDPOINTS
# ═══════════════════════════════════════════════════════════════

@app.route("/api/conversations", methods=["POST"])
def create_conv():
    """Create a new persistent conversation."""
    data = request.get_json() or {}
    title = data.get("title", "New Conversation")
    conv = new_conversation(title=title)
    return jsonify({"success": True, "conversation": conv}), 201


@app.route("/api/conversations", methods=["GET"])
def list_convs():
    """List all conversations ordered by most recent activity."""
    convs = list_conversations()
    return jsonify({"conversations": [_timestamps_to_str(c) for c in convs]})


@app.route("/api/conversations/<conv_id>", methods=["GET"])
def get_conv(conv_id):
    """
    Load a full conversation: metadata + messages + documents.
    Used when the user clicks a conversation in the sidebar.
    """
    data = load_conversation(conv_id)
    if not data:
        return jsonify({"error": "Conversation not found"}), 404
    return jsonify(data)


@app.route("/api/conversations/<conv_id>", methods=["DELETE"])
def delete_conv(conv_id):
    """
    Explicitly delete a conversation and ALL its associated data.
    Cascades: messages, conv_documents, conv_chunks, conversation_ocr.
    Permanent KB (documents/chunks) is NEVER affected.
    """
    conv = get_conversation(conv_id)
    if not conv:
        return jsonify({"error": "Conversation not found"}), 404
    delete_conversation_and_data(conv_id)
    return jsonify({"success": True, "message": f"Conversation '{conv['title']}' deleted."})


@app.route("/api/conversations/<conv_id>/title", methods=["PATCH"])
def rename_conv(conv_id):
    """Rename a conversation."""
    data = request.get_json() or {}
    title = data.get("title", "").strip()
    if not title:
        return jsonify({"error": "title is required"}), 400
    conv = get_conversation(conv_id)
    if not conv:
        return jsonify({"error": "Conversation not found"}), 404
    update_conversation_title(conv_id, title)
    return jsonify({"success": True, "title": title})


# ── Conversation Upload ───────────────────────────────────────

@app.route("/api/conversations/<conv_id>/upload", methods=["POST"])
def upload_to_conv(conv_id):
    """
    Upload a PDF to a specific conversation.
    Idempotent: same file in the same conversation is not re-processed.
    OCR runs on every page (per user requirement).
    Files and their data persist across restarts.
    """
    conv = get_conversation(conv_id)
    if not conv:
        return jsonify({"error": "Conversation not found"}), 404

    if "file" not in request.files:
        return jsonify({"error": "No file provided"}), 400

    file = request.files["file"]
    try:
        file_data, filename, file_size = _read_file(file)
    except ValueError as e:
        return jsonify({"error": str(e)}), 400

    filepath, filename = _safe_save(file_data, filename)

    try:
        result = ingest_conv_document(
            conv_id=conv_id,
            filepath=filepath,
            filename=filename,
            file_size=file_size,
        )
        return jsonify({"success": True, **result})
    except Exception as e:
        logger.error(f"Conv upload failed: {e}", exc_info=True)
        if os.path.exists(filepath):
            os.remove(filepath)
        return jsonify({"error": f"Failed to process PDF: {str(e)}"}), 500


@app.route("/api/conversations/<conv_id>/documents", methods=["GET"])
def list_conv_docs(conv_id):
    """List all documents uploaded to a conversation."""
    conv = get_conversation(conv_id)
    if not conv:
        return jsonify({"error": "Conversation not found"}), 404
    docs = get_conv_documents(conv_id)
    return jsonify({"documents": [_timestamps_to_str(d) for d in docs]})


@app.route("/api/conversations/<conv_id>/documents/<int:conv_doc_id>",
           methods=["DELETE"])
def delete_conv_doc_endpoint(conv_id, conv_doc_id):
    """
    Explicitly delete one document from a conversation.
    Cascades: conv_chunks, conversation_ocr.
    Does NOT touch permanent KB.
    """
    conv = get_conversation(conv_id)
    if not conv:
        return jsonify({"error": "Conversation not found"}), 404
    try:
        delete_conv_document_and_data(conv_doc_id)
        return jsonify({"success": True, "message": "Document deleted from conversation."})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


# ── Conversation Chat ─────────────────────────────────────────

@app.route("/api/conversations/<conv_id>/chat", methods=["POST"])
def conv_chat(conv_id):
    """
    Chat within a conversation.

    Retrieval sources (per user clarification):
      1. Conversation-uploaded documents (Layer 2) — boosted 1.5×
      2. Permanent knowledge base documents (Layer 3)

    Every message is persisted to the DB — history survives restarts.
    """
    conv = get_conversation(conv_id)
    if not conv:
        return jsonify({"error": "Conversation not found"}), 404

    data = request.get_json()
    if not data:
        return jsonify({"error": "Request body must be JSON"}), 400

    query = data.get("query", "").strip()
    include_debug = data.get("debug", False)
    # Optional: caller can restrict to specific global KB docs
    global_doc_ids = data.get("global_doc_ids")
    # If not specified, search all global KB docs (send empty list = no global search)
    # Default: include all global KB documents
    if global_doc_ids is None:
        # Fetch all global KB doc IDs
        global_docs = get_documents()
        global_doc_ids = [d["id"] for d in global_docs]

    if not query:
        return jsonify({"error": "Query cannot be empty"}), 400

    try:
        debug = DebugCollector(enabled=include_debug)

        # ── Step 1: Query Processing ───────────────────────
        debug.start_timer("query_processing")
        query_info = process_query(query)
        debug.stop_timer("query_processing")

        # ── Step 2: Multi-source Retrieval ─────────────────
        debug.start_timer("retrieval")
        chunks, retrieval_debug = retrieve_for_conversation(
            conv_id=conv_id,
            query=query_info["expanded"],
            top_k=TOP_K_CANDIDATES,
            query_type=query_info["query_type"],
            global_doc_ids=global_doc_ids,
            return_debug=True,
        )
        debug.stop_timer("retrieval")

        # ── Step 3: Rerank ─────────────────────────────────
        debug.start_timer("reranking")
        chunks = rerank(query, chunks, top_k=TOP_K_FINAL)
        debug.stop_timer("reranking")

        # ── Step 4: Format Context ──────────────────────────
        context = format_context(chunks)

        # ── Step 5: Build history for LLM (last 6 turns) ───
        # Load from DB — always fresh, survives restarts
        db_messages = get_messages(conv_id)
        history = [
            {"role": m["role"], "content": m["content"]}
            for m in db_messages[-12:]  # last 12 messages = 6 turns
        ]

        # ── Step 6: Generate Answer ─────────────────────────
        debug.start_timer("llm_generation")
        result = generate_answer(query, context, history, chunks=chunks)
        debug.stop_timer("llm_generation")

        # ── Step 7: Confidence ──────────────────────────────
        quality_score = sum(c.get("score", 0) for c in chunks[:3]) / max(len(chunks[:3]), 1)
        confidence_result = compute_confidence(
            retrieval_quality=min(quality_score, 1.0),
            chunks=chunks,
            citations=result.get("citations", []),
            num_context_chunks=len(chunks),
            grounded=result.get("grounded", False),
        )

        # ── Step 8: Persist messages to DB ─────────────────
        save_message(conv_id, "user", query)
        save_message(
            conv_id, "assistant", result["answer"],
            sources=result.get("sources", []),
            confidence=confidence_result,
        )

        # ── Build Response ──────────────────────────────────
        response = {
            "answer": result["answer"],
            "model": result["model"],
            "confidence": confidence_result,
            "sources": result.get("sources", []),
            "citations": result.get("citations", []),
            "grounded": result.get("grounded", False),
            "chunks_used": len(chunks),
        }

        if include_debug:
            debug_payload = build_debug_payload(
                query_info=query_info,
                retrieval_debug=retrieval_debug,
                corrective_info={"chunks": chunks, "quality_score": quality_score},
                confidence_info=confidence_result,
                chunks=chunks,
                llm_result=result,
                debug_collector=debug,
            )
            debug_payload["cache_stats"] = cache_stats()
            debug_payload["retrieval_layers"] = {
                "conv_results": retrieval_debug.get("conv_results", 0),
                "global_results": retrieval_debug.get("global_results", 0),
            }
            response["debug"] = debug_payload

        return jsonify(response)

    except Exception as e:
        logger.error(f"Error in conv_chat: {e}", exc_info=True)
        return jsonify({"error": f"Failed to generate answer: {str(e)}"}), 500


# ═══════════════════════════════════════════════════════════════
# PERMANENT KB ENDPOINTS (unchanged from v2)
# ═══════════════════════════════════════════════════════════════

@app.route("/api/upload", methods=["POST"])
def upload_pdf():
    """Upload a PDF to the permanent global knowledge base."""
    if "file" not in request.files:
        return jsonify({"error": "No file provided"}), 400
    file = request.files["file"]
    try:
        file_data, filename, file_size = _read_file(file)
    except ValueError as e:
        return jsonify({"error": str(e)}), 400

    filepath, filename = _safe_save(file_data, filename)

    try:
        file_hash = compute_file_hash(filepath)
        existing = get_document_by_hash(file_hash)
        if existing:
            if os.path.exists(filepath):
                os.remove(filepath)
            return jsonify({
                "success": True,
                "already_exists": True,
                "message": f"Already uploaded as '{existing['filename']}'",
                "document": {
                    "id": existing["id"],
                    "filename": existing["filename"],
                    "page_count": existing.get("page_count", 0),
                }
            })

        doc_id = insert_document(
            filename=filename,
            file_size=file_size,
            page_count=0,
            file_hash=file_hash,
        )

        def ocr_cache_loader(page_number):
            return get_cached_ocr(doc_id, page_number)

        processed = process_pdf(filepath, ocr_cache_loader=ocr_cache_loader)

        from db import get_db
        with get_db() as cursor:
            cursor.execute(
                "UPDATE documents SET page_count = %s WHERE id = %s",
                (processed["page_count"], doc_id)
            )

        for ocr_page in processed.get("ocr_pages", []):
            store_ocr_cache(
                doc_id, ocr_page["page_number"],
                ocr_page["ocr_text"], ocr_page.get("ocr_tables", []),
            )

        chunks = create_chunks(doc_id, processed)
        if chunks:
            insert_chunks(chunks)

        embed_count = _embed_chunks(doc_id)
        update_document_status(doc_id, "processed")

        text_chunks = sum(1 for c in chunks if c["chunk_type"] == "text")
        table_chunks = sum(1 for c in chunks if c["chunk_type"] == "table")

        return jsonify({
            "success": True,
            "document": {
                "id": doc_id,
                "filename": filename,
                "page_count": processed["page_count"],
                "text_chunks": text_chunks,
                "table_chunks": table_chunks,
                "total_chunks": len(chunks),
                "embeddings": embed_count,
                "ocr_pages_cached": len(processed.get("ocr_pages", [])),
            }
        })

    except Exception as e:
        logger.error(f"Error processing PDF: {e}", exc_info=True)
        if os.path.exists(filepath):
            os.remove(filepath)
        return jsonify({"error": f"Failed to process PDF: {str(e)}"}), 500


@app.route("/api/documents", methods=["GET"])
def list_documents():
    docs = get_documents()
    return jsonify({"documents": docs})


@app.route("/api/documents/<int:doc_id>", methods=["DELETE"])
def remove_document(doc_id):
    doc = get_document(doc_id)
    if not doc:
        return jsonify({"error": "Document not found"}), 404
    delete_document(doc_id)
    clear_document_cache(doc_id)
    filepath = os.path.join(UPLOAD_FOLDER, doc["filename"])
    if os.path.exists(filepath):
        os.remove(filepath)
    return jsonify({"success": True, "message": f"Document '{doc['filename']}' deleted"})


@app.route("/api/documents/<int:doc_id>/reindex", methods=["POST"])
def reindex_document(doc_id):
    doc = get_document(doc_id)
    if not doc:
        return jsonify({"error": "Document not found"}), 404
    try:
        embed_count = _embed_chunks(doc_id)
        stats = get_embedding_stats(doc_id)
        clear_document_cache(doc_id)
        return jsonify({
            "success": True,
            "document_id": doc_id,
            "embeddings_generated": embed_count,
            "total_chunks": stats["total_chunks"],
            "embedded_chunks": stats["embedded_chunks"],
            "embedding_model": embedding_model_info(),
        })
    except Exception as e:
        logger.error(f"Error reindexing: {e}", exc_info=True)
        return jsonify({"error": f"Reindexing failed: {str(e)}"}), 500


# ── Run ───────────────────────────────────────────────────────
if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
