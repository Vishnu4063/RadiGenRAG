import sys
import unittest
from pathlib import Path

# Add project root to sys.path
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from backend.app.services.vector_store import VectorStoreManager

class TestVectorQueries(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.vstore = VectorStoreManager()

    def test_01_collection_stats(self):
        """Verify vector store stats and total indexed chunks"""
        stats = self.vstore.get_collection_stats()
        print("\n=== Vector Store Stats ===")
        print(f"Collection Name: {stats['collection_name']}")
        print(f"Total Chunks: {stats['total_chunks']}")
        print(f"Embedding Provider: {stats['embedding_provider']}")
        
        self.assertGreater(stats["total_chunks"], 0, "Vector store should contain indexed chunks.")
        self.assertEqual(stats["collection_name"], "radigenrag_guidelines")

    def test_02_idh_semantic_search(self):
        """Verify semantic retrieval for IDH mutation queries"""
        query = "IDH mutant clinical significance and prognosis in diffuse glioma"
        results = self.vstore.search_guidelines(query_text=query, n_results=3, category_filter="IDH")
        
        print("\n=== IDH Query Results ===")
        for res in results:
            print(f"[{res['source']} p.{res['page']}] Score: {res['similarity_score']} | Cat: {res['biomarker_category']}")
            print(f"Snippet: {res['text'][:120]}...\n")
            
        self.assertTrue(len(results) > 0, "Query should return results.")
        self.assertIn("source", results[0])
        self.assertGreaterEqual(results[0]["similarity_score"], 0.0)

    def test_03_mgmt_semantic_search(self):
        """Verify semantic retrieval for MGMT methylation queries"""
        query = "MGMT promoter methylation temozolomide chemotherapy response"
        results = self.vstore.search_guidelines(query_text=query, n_results=3, category_filter="MGMT")
        
        print("\n=== MGMT Query Results ===")
        for res in results:
            print(f"[{res['source']} p.{res['page']}] Score: {res['similarity_score']} | Cat: {res['biomarker_category']}")
            print(f"Snippet: {res['text'][:120]}...\n")
            
        self.assertTrue(len(results) > 0, "MGMT query should return results.")
        self.assertTrue(any("mgmt" in r["text"].lower() or "methylated" in r["text"].lower() for r in results))

    def test_04_nccn_treatment_search(self):
        """Verify treatment guidelines retrieval"""
        query = "Glioblastoma standard radiation and temozolomide Stupp regimen"
        results = self.vstore.search_guidelines(query_text=query, n_results=3)
        
        print("\n=== Treatment Query Results ===")
        for res in results:
            print(f"[{res['source']} p.{res['page']}] Score: {res['similarity_score']}")
            print(f"Snippet: {res['text'][:120]}...\n")
            
        self.assertTrue(len(results) > 0)

if __name__ == "__main__":
    unittest.main()
