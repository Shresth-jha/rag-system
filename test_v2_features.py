import unittest
import hashlib
import time

class TestV2Features(unittest.TestCase):

    def test_cache(self):
        import cache
        
        # Test query embedding cache
        cache.cache_query_embedding("test_query", [0.1, 0.2, 0.3])
        emb = cache.get_cached_query_embedding("test_query")
        self.assertEqual(emb, [0.1, 0.2, 0.3])
        
        # Test retrieval cache
        fake_chunks = [{"id": 1, "content": "test"}]
        cache.cache_retrieval(1, "test_query", fake_chunks)
        res = cache.get_cached_retrieval(1, "test_query")
        self.assertEqual(res, fake_chunks)
        print("✓ Cache tests passed")

    def test_query_processor_fast_path(self):
        import query_processor
        
        # 'What' query should be factual
        q_info = query_processor.process_query("What is the revenue for 2010?")
        
        # In v2, process_query doesn't run LLM, it just expands and classifies
        self.assertEqual(q_info["query_type"], "factual")
        self.assertEqual(q_info["original"], "What is the revenue for 2010?")
        # rewritten is identical to original since rewrite is deferred
        self.assertEqual(q_info["rewritten"], "What is the revenue for 2010?")
        print("✓ Query Processor fast path tests passed")
        
    def test_chunker_features(self):
        import chunker
        
        fake_page = {
            "page_number": 1,
            "text": "This is a simple text.",
            "is_scanned": False,
            "tables": [{
                "markdown": "| A | B |\n| 1 | 2 |",
                "headers": ["A", "B"],
                "row_count": 1,
                "col_count": 2,
                "json_rows": [{"A": "1", "B": "2"}]
            }]
        }
        
        chunks = chunker.create_chunks(document_id=1, processed_pdf={"page_count": 1, "pages": [fake_page]})
        
        self.assertGreater(len(chunks), 0)
        
        has_table = False
        for c in chunks:
            self.assertIn("content_hash", c) # hash must be present
            self.assertTrue(len(c["content_hash"]) > 0)
            
            if c["chunk_type"] == "table":
                has_table = True
                self.assertIsNotNone(c["table_json"])
                self.assertEqual(c["table_json"][0]["A"], "1")
                
        self.assertTrue(has_table)
        print("✓ Chunker v2 metadata tests passed")
        
if __name__ == "__main__":
    unittest.main(verbosity=2)
