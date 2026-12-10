"""
Simple but solid local RAG engine.
"""

from typing import List, Dict
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
from pathlib import Path
import json


class SimpleRAG:
    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        self.model = SentenceTransformer(model_name)
        self.dimension = self.model.get_sentence_embedding_dimension()
        self.index = faiss.IndexFlatL2(self.dimension)
        self.documents: List[str] = []
        self.metadatas: List[Dict] = []

    def add_documents(self, texts: List[str], metadatas: List[Dict] = None):
        if not texts:
            return
        embeddings = self.model.encode(texts, show_progress_bar=False)
        embeddings = np.array(embeddings).astype("float32")
        self.index.add(embeddings)
        self.documents.extend(texts)
        self.metadatas.extend(metadatas or [{} for _ in texts])

    def search(self, query: str, top_k: int = 4) -> List[Dict]:
        if not self.documents:
            return []
        q_emb = self.model.encode([query]).astype("float32")
        distances, indices = self.index.search(q_emb, min(top_k, len(self.documents)))
        results = []
        for dist, idx in zip(distances[0], indices[0]):
            if idx < 0:
                continue
            results.append({
                "text": self.documents[idx],
                "metadata": self.metadatas[idx],
                "score": float(dist)
            })
        return results

    def save(self, path: str = "data/rag_index"):
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(path / "index.faiss"))
        with open(path / "docs.json", "w", encoding="utf-8") as f:
            json.dump({"documents": self.documents, "metadatas": self.metadatas}, f, ensure_ascii=False, indent=2)

    def load(self, path: str = "data/rag_index"):
        path = Path(path)
        if not path.exists():
            return False
        self.index = faiss.read_index(str(path / "index.faiss"))
        with open(path / "docs.json", "r", encoding="utf-8") as f:
            data = json.load(f)
            self.documents = data["documents"]
            self.metadatas = data["metadatas"]
        return True
