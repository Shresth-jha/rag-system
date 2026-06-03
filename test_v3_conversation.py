"""
test_v3_conversation.py — Tests for persistent conversation memory system.
Tests DB helpers, conversation lifecycle, ingestion pipeline, and multi-source retrieval.
"""
import unittest
import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

# ── Unit tests (no DB required) ──────────────────────────────

class TestCache(unittest.TestCase):
    def test_embedding_cache(self):
        import cache
        cache.cache_query_embedding("conv_test_q", [0.1, 0.2, 0.3])
        emb = cache.get_cached_query_embedding("conv_test_q")
        self.assertEqual(emb, [0.1, 0.2, 0.3])

    def test_retrieval_cache(self):
        import cache
        chunks = [{"id": 99, "content": "hello"}]
        cache.cache_retrieval("conv_abc", "test query", chunks)
        res = cache.get_cached_retrieval("conv_abc", "test query")
        self.assertEqual(res, chunks)


class TestQueryProcessor(unittest.TestCase):
    def test_factual_classification(self):
        from query_processor import process_query
        q = process_query("What is the revenue for 2023?")
        self.assertEqual(q["query_type"], "factual")
        self.assertEqual(q["original"], "What is the revenue for 2023?")
        self.assertEqual(q["rewritten"], q["original"])  # no LLM rewrite on hot path

    def test_table_classification(self):
        from query_processor import process_query
        q = process_query("Show me the table of expenses by quarter")
        self.assertIn(q["query_type"], ["table_lookup", "factual", "general"])


class TestChunkerV3(unittest.TestCase):
    def _make_processed(self, with_ocr=False):
        page = {
            "page_number": 1,
            "text": "Revenue increased in 2023 due to product expansion.",
            "native_text": "Revenue increased in 2023 due to product expansion.",
            "ocr_text": "Revenue increased in 2023." if with_ocr else "",
            "is_scanned": False,
            "ocr_augmented": with_ocr,
            "tables": [
                {
                    "markdown": "| Year | Revenue |\n|------|------|\n| 2023 | 500 |",
                    "headers": ["Year", "Revenue"],
                    "row_count": 1,
                    "col_count": 2,
                    "json_rows": [{"Year": "2023", "Revenue": "500"}],
                }
            ],
        }
        return {"page_count": 1, "pages": [page]}

    def test_chunks_have_content_hash(self):
        from chunker import create_chunks
        chunks = create_chunks(1, self._make_processed())
        for c in chunks:
            self.assertIn("content_hash", c)
            self.assertGreater(len(c["content_hash"]), 0)

    def test_table_chunk_has_json(self):
        from chunker import create_chunks
        chunks = create_chunks(1, self._make_processed())
        table_chunks = [c for c in chunks if c["chunk_type"] == "table"]
        self.assertGreater(len(table_chunks), 0)
        self.assertIsNotNone(table_chunks[0]["table_json"])
        self.assertEqual(table_chunks[0]["table_json"][0]["Year"], "2023")

    def test_ocr_augmented_page_accepted(self):
        from chunker import create_chunks
        chunks = create_chunks(1, self._make_processed(with_ocr=True))
        self.assertGreater(len(chunks), 0)


class TestPdfProcessorSignature(unittest.TestCase):
    """Check pdf_processor.process_pdf accepts ocr_all_pages kwarg."""
    def test_signature_has_ocr_all_pages(self):
        import inspect
        from pdf_processor import process_pdf
        sig = inspect.signature(process_pdf)
        self.assertIn("ocr_all_pages", sig.parameters)


class TestConversationManagerHelpers(unittest.TestCase):
    """Test conversation_manager reconcile helper in isolation."""
    def test_reconcile_prefers_longer(self):
        from conversation_manager import _reconcile_page_text
        native = "Short text."
        ocr    = "Much longer OCR extracted text with more words and detail."
        result = _reconcile_page_text(native, ocr)
        # The longer (OCR) string is used as base; unique lines from native may be appended
        self.assertTrue(result.startswith(ocr))
        self.assertIn("Much longer OCR", result)

    def test_reconcile_appends_unique_lines(self):
        from conversation_manager import _reconcile_page_text
        native = "Line one.\nLine two."
        ocr    = "Line one.\nNew line from OCR."
        result = _reconcile_page_text(native, ocr)
        self.assertIn("New line from OCR", result)

    def test_reconcile_empty_native(self):
        from conversation_manager import _reconcile_page_text
        result = _reconcile_page_text("", "OCR only text")
        self.assertEqual(result, "OCR only text")

    def test_reconcile_empty_ocr(self):
        from conversation_manager import _reconcile_page_text
        result = _reconcile_page_text("Native only", "")
        self.assertEqual(result, "Native only")

    def test_reconcile_both_empty(self):
        from conversation_manager import _reconcile_page_text
        result = _reconcile_page_text("", "")
        self.assertEqual(result, "")


# ── Integration tests (require live PostgreSQL) ───────────────

class TestDBConversationLayer(unittest.TestCase):
    """Integration tests against live DB. Skip if no connection."""

    @classmethod
    def setUpClass(cls):
        try:
            from db import db_pool, init_db, migrate_db
            if db_pool is None:
                raise Exception("no pool")
            init_db()
            migrate_db()
            cls.db_ok = True
        except Exception as e:
            cls.db_ok = False
            cls.skip_reason = str(e)

    def setUp(self):
        if not self.db_ok:
            self.skipTest(f"DB unavailable: {self.skip_reason}")

    def test_create_and_get_conversation(self):
        from db import create_conversation, get_conversation, delete_conversation
        cid = "conv_test_" + __import__("uuid").uuid4().hex[:8]
        create_conversation(cid, "Test Title")
        conv = get_conversation(cid)
        self.assertIsNotNone(conv)
        self.assertEqual(conv["title"], "Test Title")
        delete_conversation(cid)
        self.assertIsNone(get_conversation(cid))

    def test_save_and_get_messages(self):
        from db import create_conversation, save_message, get_messages, delete_conversation
        cid = "conv_msg_" + __import__("uuid").uuid4().hex[:8]
        create_conversation(cid, "Msg Test")
        save_message(cid, "user", "Hello!")
        save_message(cid, "assistant", "World!")
        msgs = get_messages(cid)
        self.assertEqual(len(msgs), 2)
        self.assertEqual(msgs[0]["role"], "user")
        self.assertEqual(msgs[1]["content"], "World!")
        delete_conversation(cid)

    def test_list_conversations_includes_message_count(self):
        from db import create_conversation, save_message, list_conversations, delete_conversation
        cid = "conv_list_" + __import__("uuid").uuid4().hex[:8]
        create_conversation(cid, "List Test")
        save_message(cid, "user", "Q1")
        save_message(cid, "assistant", "A1")
        convs = {c["id"]: c for c in list_conversations()}
        self.assertIn(cid, convs)
        self.assertEqual(convs[cid]["message_count"], 2)
        delete_conversation(cid)

    def test_insert_and_retrieve_conv_document(self):
        from db import (create_conversation, insert_conv_document,
                        get_conv_documents, delete_conversation)
        cid = "conv_doc_" + __import__("uuid").uuid4().hex[:8]
        create_conversation(cid, "Doc Test")
        doc_id = insert_conv_document(
            cid, "test.pdf", "/tmp/test.pdf", "hash_abc", 1024
        )
        self.assertIsInstance(doc_id, int)
        docs = get_conv_documents(cid)
        self.assertEqual(len(docs), 1)
        self.assertEqual(docs[0]["filename"], "test.pdf")
        delete_conversation(cid)

    def test_conversation_cascade_delete(self):
        """Deleting a conversation must cascade to messages and docs."""
        from db import (create_conversation, save_message, insert_conv_document,
                        get_messages, get_conv_documents, delete_conversation)
        cid = "conv_cascade_" + __import__("uuid").uuid4().hex[:8]
        create_conversation(cid, "Cascade Test")
        save_message(cid, "user", "cascade test msg")
        insert_conv_document(cid, "f.pdf", "/tmp/f.pdf", "hash_xyz", 512)
        delete_conversation(cid)
        self.assertEqual(get_messages(cid), [])
        self.assertEqual(get_conv_documents(cid), [])

    def test_conv_document_idempotent_hash_check(self):
        """get_conv_document_by_hash returns None for unprocessed docs."""
        from db import (create_conversation, insert_conv_document,
                        get_conv_document_by_hash, delete_conversation)
        cid = "conv_idem_" + __import__("uuid").uuid4().hex[:8]
        create_conversation(cid, "Idem Test")
        insert_conv_document(cid, "x.pdf", "/tmp/x.pdf", "hash_idem", 200)
        # Status is 'processing', not 'processed' — should return None
        result = get_conv_document_by_hash(cid, "hash_idem")
        self.assertIsNone(result)
        delete_conversation(cid)

    def test_conv_ocr_store_and_retrieve(self):
        from db import (create_conversation, insert_conv_document,
                        store_conv_ocr, get_conv_ocr, delete_conversation)
        cid = "conv_ocr_" + __import__("uuid").uuid4().hex[:8]
        create_conversation(cid, "OCR Test")
        doc_id = insert_conv_document(cid, "o.pdf", "/tmp/o.pdf", "hash_ocr", 100)
        store_conv_ocr(doc_id, 1, "page one ocr text", [{"markdown": "| A |"}])
        result = get_conv_ocr(doc_id, 1)
        self.assertIsNotNone(result)
        self.assertEqual(result["ocr_text"], "page one ocr text")
        self.assertEqual(len(result["ocr_tables"]), 1)
        delete_conversation(cid)

    def test_conv_chunk_insert_and_query(self):
        from db import (create_conversation, insert_conv_document,
                        insert_conv_chunks, get_all_conv_chunks, delete_conversation)
        cid = "conv_chunk_" + __import__("uuid").uuid4().hex[:8]
        create_conversation(cid, "Chunk Test")
        doc_id = insert_conv_document(cid, "c.pdf", "/tmp/c.pdf", "hash_chk", 100)
        chunks = [
            {
                "conv_doc_id": doc_id,
                "conversation_id": cid,
                "content": "Revenue in Q1 was 500 million.",
                "chunk_type": "text",
                "page_number": 1,
                "chunk_index": 0,
                "metadata": {"source": "test"},
                "section_title": "Financials",
                "parent_content": "",
                "content_hash": "abc123",
                "embedding_model": "",
                "embedding_status": "pending",
                "table_json": None,
                "ocr_source": False,
            }
        ]
        insert_conv_chunks(chunks)
        all_chunks = get_all_conv_chunks(cid)
        self.assertEqual(len(all_chunks), 1)
        self.assertEqual(all_chunks[0]["content"], "Revenue in Q1 was 500 million.")
        self.assertEqual(all_chunks[0]["source_filename"], "c.pdf")
        delete_conversation(cid)


# ── API Integration Tests (require Flask running) ─────────────

class TestFlaskConversationAPI(unittest.TestCase):
    """HTTP-level tests against the live Flask server."""
    BASE = "http://127.0.0.1:5000"

    @classmethod
    def setUpClass(cls):
        import requests
        try:
            r = requests.get(f"{cls.BASE}/api/conversations", timeout=3)
            cls.server_ok = r.status_code == 200
        except Exception:
            cls.server_ok = False

    def setUp(self):
        if not self.server_ok:
            self.skipTest("Flask server not running on :5000")

    def test_create_list_delete_conversation(self):
        import requests
        r = requests.post(f"{self.BASE}/api/conversations",
                          json={"title": "API Test Conv"})
        self.assertEqual(r.status_code, 201)
        cid = r.json()["conversation"]["id"]
        self.assertTrue(cid.startswith("conv_"))

        # Appears in list
        r2 = requests.get(f"{self.BASE}/api/conversations")
        ids = [c["id"] for c in r2.json()["conversations"]]
        self.assertIn(cid, ids)

        # Load it
        r3 = requests.get(f"{self.BASE}/api/conversations/{cid}")
        self.assertEqual(r3.status_code, 200)
        data = r3.json()
        self.assertEqual(data["title"], "API Test Conv")
        self.assertEqual(data["messages"], [])
        self.assertEqual(data["documents"], [])

        # Delete it
        r4 = requests.delete(f"{self.BASE}/api/conversations/{cid}")
        self.assertEqual(r4.status_code, 200)

        # Gone
        r5 = requests.get(f"{self.BASE}/api/conversations/{cid}")
        self.assertEqual(r5.status_code, 404)

    def test_rename_conversation(self):
        import requests
        r = requests.post(f"{self.BASE}/api/conversations",
                          json={"title": "Old Title"})
        cid = r.json()["conversation"]["id"]
        r2 = requests.patch(f"{self.BASE}/api/conversations/{cid}/title",
                            json={"title": "New Title"})
        self.assertEqual(r2.status_code, 200)
        r3 = requests.get(f"{self.BASE}/api/conversations/{cid}")
        self.assertEqual(r3.json()["title"], "New Title")
        requests.delete(f"{self.BASE}/api/conversations/{cid}")

    def test_chat_persists_messages(self):
        import requests
        r = requests.post(f"{self.BASE}/api/conversations",
                          json={"title": "Chat Persist Test"})
        cid = r.json()["conversation"]["id"]

        r2 = requests.post(f"{self.BASE}/api/conversations/{cid}/chat",
                           json={"query": "What is 2+2?"})
        self.assertEqual(r2.status_code, 200)
        self.assertIn("answer", r2.json())

        # Reload conversation — messages must be in DB
        r3 = requests.get(f"{self.BASE}/api/conversations/{cid}")
        msgs = r3.json()["messages"]
        self.assertEqual(len(msgs), 2)  # user + assistant
        self.assertEqual(msgs[0]["role"], "user")
        self.assertEqual(msgs[0]["content"], "What is 2+2?")
        self.assertEqual(msgs[1]["role"], "assistant")
        requests.delete(f"{self.BASE}/api/conversations/{cid}")

    def test_global_kb_endpoint_intact(self):
        import requests
        r = requests.get(f"{self.BASE}/api/documents")
        self.assertEqual(r.status_code, 200)
        self.assertIn("documents", r.json())


if __name__ == "__main__":
    unittest.main(verbosity=2)
