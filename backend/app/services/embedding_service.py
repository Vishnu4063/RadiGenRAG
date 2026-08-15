import os
import requests
from typing import List
from chromadb.api.types import EmbeddingFunction, Documents, Embeddings
from backend.app.core.config import settings

class UnifiedEmbeddingFunction(EmbeddingFunction):
    """
    ChromaDB-compatible embedding function that supports:
    1. Google AI Studio Embeddings ('models/gemini-embedding-001') via REST API
    2. OpenAI Embeddings ('text-embedding-3-small') via openai SDK
    """
    def __init__(self, provider: str = None):
        self.provider = provider or settings.get_embedding_provider()
        self.google_api_key = settings.GOOGLE_API_KEY
        self.openai_api_key = settings.OPENAI_API_KEY
        
        # Test provider connection
        if self.provider == "google" or not self.openai_api_key or self.openai_api_key.startswith("sk-or-v1-"):
            self.provider = "google"

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        if self.provider == "google":
            return self._embed_google(texts)
        else:
            try:
                return self._embed_openai(texts)
            except Exception as e:
                print(f"[EmbeddingService] OpenAI embedding failed ({e}). Falling back to Google GenAI embeddings.")
                return self._embed_google(texts)

    def __call__(self, input: Documents) -> Embeddings:
        """ChromaDB EmbeddingFunction signature requirement"""
        return self.embed_documents(list(input))

    def _embed_google(self, texts: List[str]) -> List[List[float]]:
        embeddings = []
        url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-embedding-001:embedContent?key={self.google_api_key}"
        headers = {"Content-Type": "application/json"}
        
        for text in texts:
            payload = {
                "model": "models/gemini-embedding-001",
                "content": {
                    "parts": [{"text": text}]
                }
            }
            response = requests.post(url, headers=headers, json=payload, timeout=15)
            if response.status_code == 200:
                data = response.json()
                vec = data["embedding"]["values"]
                embeddings.append(vec)
            else:
                raise RuntimeError(f"Google GenAI Embedding API Error ({response.status_code}): {response.text}")
        return embeddings

    def _embed_openai(self, texts: List[str]) -> List[List[float]]:
        import openai
        client = openai.OpenAI(api_key=self.openai_api_key)
        response = client.embeddings.create(
            model="text-embedding-3-small",
            input=texts
        )
        return [item.embedding for item in response.data]
