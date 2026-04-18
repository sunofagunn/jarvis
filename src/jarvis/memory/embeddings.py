# src/jarvis/memory/embeddings.py
from __future__ import annotations
import hashlib
from typing import Protocol
import numpy as np

class Embedder(Protocol):
    dim: int
    def embed(self, text: str) -> np.ndarray: ...
    def embed_batch(self, texts: list[str]) -> np.ndarray: ...

class FakeEmbedder:
    """Deterministic hash-based embedder for tests. Not semantic, but stable."""
    def __init__(self, dim: int = 384):
        self.dim = dim
    def embed(self, text: str) -> np.ndarray:
        h = hashlib.sha256(text.encode()).digest()
        # expand hash to dim floats in [-1, 1]
        raw = np.frombuffer((h * ((self.dim // len(h)) + 1))[: self.dim], dtype=np.uint8)
        v = (raw.astype(np.float32) - 127.5) / 127.5
        n = np.linalg.norm(v) or 1.0
        return v / n
    def embed_batch(self, texts: list[str]) -> np.ndarray:
        return np.stack([self.embed(t) for t in texts])

class APIEmbedder:
    """OpenAI text-embedding-3-small. Used when JARVIS_EMBED=api."""
    def __init__(self, model: str = "text-embedding-3-small", dim: int = 1536):
        from openai import OpenAI
        self.client = OpenAI()
        self.model = model
        self.dim = dim
    def embed(self, text: str) -> np.ndarray:
        return self.embed_batch([text])[0]
    def embed_batch(self, texts: list[str]) -> np.ndarray:
        resp = self.client.embeddings.create(model=self.model, input=texts)
        return np.array([d.embedding for d in resp.data], dtype=np.float32)

class MLXEmbedder:
    """Local bge-m3 via MLX. Lazy-loads the model."""
    def __init__(self, model_name: str = "BAAI/bge-m3"):
        self._model_name = model_name
        self._model = None
        self.dim = 1024
    def _ensure_loaded(self):
        if self._model is None:
            from mlx_embeddings import load
            self._model = load(self._model_name)
    def embed(self, text: str) -> np.ndarray:
        return self.embed_batch([text])[0]
    def embed_batch(self, texts: list[str]) -> np.ndarray:
        self._ensure_loaded()
        import numpy as np
        # mlx_embeddings returns mlx.array; convert via np.asarray
        out = self._model.encode(texts)
        return np.asarray(out, dtype=np.float32)

def default_embedder() -> Embedder:
    import os
    backend = os.environ.get("JARVIS_EMBED", "fake").lower()
    if backend == "api":
        return APIEmbedder()
    if backend == "mlx":
        return MLXEmbedder()
    return FakeEmbedder()
