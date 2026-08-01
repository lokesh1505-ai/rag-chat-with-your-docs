import numpy as np
import faiss
from sentence_transformers import SentenceTransformer

_MODEL_NAME = "all-MiniLM-L6-v2"


def load_embedding_model():
    """Load once and cache in the app layer (e.g. st.cache_resource)."""
    return SentenceTransformer(_MODEL_NAME)


class VectorStore:
    """Holds text chunks + their embeddings, and supports similarity search."""

    def __init__(self, model):
        self.model = model
        self.chunks = []
        self.chunk_sources = []  # e.g. filename each chunk came from
        self.index = None

    def add_documents(self, chunks, source_name):
        embeddings = self.model.encode(chunks, normalize_embeddings=True)
        embeddings = np.array(embeddings, dtype="float32")

        if self.index is None:
            dim = embeddings.shape[1]
            self.index = faiss.IndexFlatIP(dim)  # inner product on normalized vectors = cosine similarity

        self.index.add(embeddings)
        self.chunks.extend(chunks)
        self.chunk_sources.extend([source_name] * len(chunks))

    def search(self, query, top_k=4):
        if self.index is None or len(self.chunks) == 0:
            return []

        query_embedding = self.model.encode([query], normalize_embeddings=True)
        query_embedding = np.array(query_embedding, dtype="float32")

        scores, indices = self.index.search(query_embedding, min(top_k, len(self.chunks)))

        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx == -1:
                continue
            results.append({
                "text": self.chunks[idx],
                "source": self.chunk_sources[idx],
                "score": float(score),
            })
        return results
