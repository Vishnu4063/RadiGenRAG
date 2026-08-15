import os
import sys
import re
from pathlib import Path
from typing import List, Dict, Any

# Ensure project root is in sys.path
ROOT_DIR = Path(__file__).resolve().parent.parent.parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import chromadb
from langchain_text_splitters import RecursiveCharacterTextSplitter

from backend.app.core.config import settings
from backend.app.services.embedding_service import UnifiedEmbeddingFunction

class GuidelineIndexer:
    """
    Service responsible for reading clinical guideline literature,
    performing semantic text chunking, metadata extraction,
    and vector indexing into persistent ChromaDB.
    """
    def __init__(self, guidelines_dir: str = None, chroma_db_dir: str = None, collection_name: str = None):
        self.guidelines_dir = Path(guidelines_dir or settings.GUIDELINES_DIR)
        self.chroma_db_dir = Path(chroma_db_dir or settings.CHROMA_DB_DIR)
        self.collection_name = collection_name or settings.COLLECTION_NAME
        
        # Ensure directories exist
        self.guidelines_dir.mkdir(parents=True, exist_ok=True)
        self.chroma_db_dir.mkdir(parents=True, exist_ok=True)
        
        # Initialize ChromaDB persistent client and embedding function
        self.embedding_fn = UnifiedEmbeddingFunction()
        self.chroma_client = chromadb.PersistentClient(path=str(self.chroma_db_dir))
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=500,
            chunk_overlap=50,
            separators=["\n\n", "\n", " ", ""]
        )

    def _infer_biomarker_category(self, text: str) -> str:
        """Categorize chunk by target molecular biomarker or clinical scope"""
        lower_text = text.lower()
        if "idh" in lower_text or "idh1" in lower_text or "idh2" in lower_text:
            return "IDH"
        elif "mgmt" in lower_text or "methylated" in lower_text or "unmethylated" in lower_text:
            return "MGMT"
        elif "1p/19q" in lower_text or "codelet" in lower_text or "oligodendroglioma" in lower_text:
            return "1p19q"
        elif "grade" in lower_text or "astrocytoma" in lower_text or "glioblastoma" in lower_text:
            return "WHO_GRADE"
        elif "resection" in lower_text or "temozolomide" in lower_text or "radiotherapy" in lower_text or "stupp" in lower_text:
            return "TREATMENT"
        return "GENERAL_ONCOLOGY"

    def load_documents(self) -> List[Dict[str, Any]]:
        """Reads all PDF and text files in guidelines directory"""
        documents = []
        
        for file_path in self.guidelines_dir.glob("*"):
            if file_path.suffix.lower() in [".txt", ".md"]:
                with open(file_path, "r", encoding="utf-8") as f:
                    content = f.read()
                documents.append({
                    "source": file_path.name,
                    "content": content,
                    "file_type": file_path.suffix[1:]
                })
            elif file_path.suffix.lower() == ".pdf":
                try:
                    import pdfplumber
                    with pdfplumber.open(file_path) as pdf:
                        for page_num, page in enumerate(pdf.pages, start=1):
                            text = page.extract_text()
                            if text:
                                documents.append({
                                    "source": file_path.name,
                                    "content": text,
                                    "page": page_num,
                                    "file_type": "pdf"
                                })
                except ImportError:
                    # Fallback to PyPDF if pdfplumber is missing
                    from langchain_community.document_loaders import PyPDFLoader
                    loader = PyPDFLoader(str(file_path))
                    pages = loader.load()
                    for page in pages:
                        documents.append({
                            "source": file_path.name,
                            "content": page.page_content,
                            "page": page.metadata.get("page", 1),
                            "file_type": "pdf"
                        })
        return documents

    def index_guidelines(self, recreate_collection: bool = True) -> int:
        """Chunks, embeds, and indexes guidelines into ChromaDB"""
        docs = self.load_documents()
        if not docs:
            print(f"[GuidelineIndexer] No documents found in {self.guidelines_dir}")
            return 0

        # Handle collection creation/recreation
        if recreate_collection:
            try:
                self.chroma_client.delete_collection(name=self.collection_name)
            except Exception:
                pass

        collection = self.chroma_client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"}
        )

        all_chunks = []
        all_metadatas = []
        all_ids = []

        chunk_counter = 0
        for doc in docs:
            source = doc["source"]
            content = doc["content"]
            page = doc.get("page", 1)

            # Chunk document
            chunks = self.splitter.split_text(content)
            for idx, chunk in enumerate(chunks):
                chunk_counter += 1
                chunk_id = f"{source}_p{page}_c{idx}"
                category = self._infer_biomarker_category(chunk)

                all_chunks.append(chunk)
                all_metadatas.append({
                    "source": source,
                    "page": page,
                    "biomarker_category": category,
                    "chunk_id": chunk_id
                })
                all_ids.append(chunk_id)

        # Batch embed and store into ChromaDB
        print(f"[GuidelineIndexer] Computing embeddings for {len(all_chunks)} chunks via {self.embedding_fn.provider} provider...")
        embeddings = self.embedding_fn.embed_documents(all_chunks)

        collection.add(
            ids=all_ids,
            embeddings=embeddings,
            documents=all_chunks,
            metadatas=all_metadatas
        )

        print(f"[GuidelineIndexer] Successfully indexed {len(all_chunks)} guideline chunks into ChromaDB collection '{self.collection_name}'.")
        return len(all_chunks)

if __name__ == "__main__":
    indexer = GuidelineIndexer()
    total_indexed = indexer.index_guidelines(recreate_collection=True)
    print(f"Index complete! Total chunks indexed: {total_indexed}")
