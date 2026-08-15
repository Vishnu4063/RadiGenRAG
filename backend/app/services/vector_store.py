import sys
from pathlib import Path
from typing import List, Dict, Any, Optional

# Ensure project root is in sys.path
ROOT_DIR = Path(__file__).resolve().parent.parent.parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import chromadb
from backend.app.core.config import settings
from backend.app.services.embedding_service import UnifiedEmbeddingFunction

class VectorStoreManager:
    """
    Manager class providing search, retrieval, and health check interfaces
    for the persistent ChromaDB guidelines collection.
    """
    def __init__(self, chroma_db_dir: str = None, collection_name: str = None):
        self.chroma_db_dir = Path(chroma_db_dir or settings.CHROMA_DB_DIR)
        self.collection_name = collection_name or settings.COLLECTION_NAME
        self.embedding_fn = UnifiedEmbeddingFunction()
        
        self.client = chromadb.PersistentClient(path=str(self.chroma_db_dir))
        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"}
        )

    def search_guidelines(
        self,
        query_text: str,
        n_results: int = 3,
        category_filter: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        """
        Performs semantic similarity search against the indexed guidelines.
        """
        query_embedding = self.embedding_fn.embed_documents([query_text])[0]
        
        where_clause = None
        if category_filter:
            where_clause = {"biomarker_category": category_filter}
            
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=n_results,
            where=where_clause
        )
        
        formatted_results = []
        if results and "documents" in results and results["documents"]:
            docs = results["documents"][0]
            metadatas = results["metadatas"][0] if "metadatas" in results else [{}] * len(docs)
            distances = results["distances"][0] if "distances" in results else [0.0] * len(docs)
            ids = results["ids"][0] if "ids" in results else [""] * len(docs)
            
            for doc, meta, dist, chunk_id in zip(docs, metadatas, distances, ids):
                # Convert distance to similarity score
                similarity = round(1.0 - float(dist), 4) if dist is not None else 1.0
                formatted_results.append({
                    "id": chunk_id,
                    "text": doc,
                    "source": meta.get("source", "Unknown"),
                    "page": meta.get("page", 1),
                    "biomarker_category": meta.get("biomarker_category", "GENERAL"),
                    "similarity_score": max(0.0, similarity),
                    "distance": round(float(dist), 4) if dist is not None else 0.0
                })
                
        return formatted_results

    def get_collection_stats(self) -> Dict[str, Any]:
        """Returns statistics on the current vector store collection"""
        count = self.collection.count()
        return {
            "collection_name": self.collection_name,
            "total_chunks": count,
            "embedding_provider": self.embedding_fn.provider,
            "chroma_db_dir": str(self.chroma_db_dir)
        }
